#include "ninfer/ops/layer_norm.h"

#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"
#include "ops/normalization/arc_b70/rmsnorm_common.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

namespace nrm = arc_b70::norm;

bool vector_of(const Tensor& t, std::int32_t d) {
    return t.ne[0] == d && t.ne[1] == 1 && t.ne[2] == 1 && t.ne[3] == 1;
}

// Reduce across a 128-thread (8 SG16) work-group using 1 barrier and 8 SLM floats.
inline float reduce_wg128_sum(sycl::nd_item<1> item, float* smem8, float local_sum) noexcept {
    auto sg                   = item.get_sub_group();
    const std::uint32_t sg_id = sg.get_group_linear_id();
    const std::uint32_t lane  = sg.get_local_linear_id();
    const float sg_sum        = sycl::reduce_over_group(sg, local_sum, sycl::plus<float>());
    if (lane == 0) { smem8[sg_id] = sg_sum; }
    sycl::group_barrier(item.get_group());
    const float v = lane < 8u ? smem8[lane] : 0.0f;
    return sycl::reduce_over_group(sg, v, sycl::plus<float>());
}

inline float reduce_wg256_sum(sycl::nd_item<1> item, float* smem16, float local_sum) noexcept {
    auto sg                   = item.get_sub_group();
    const std::uint32_t sg_id = sg.get_group_linear_id();
    const std::uint32_t lane  = sg.get_local_linear_id();
    const float sg_sum        = sycl::reduce_over_group(sg, local_sum, sycl::plus<float>());
    if (lane == 0) { smem16[sg_id] = sg_sum; }
    sycl::group_barrier(item.get_group());
    return sycl::reduce_over_group(sg, smem16[lane], sycl::plus<float>());
}

} // namespace

void layer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps, Tensor& out,
                CudaExecutionView execution) {
    if (x.dtype != DType::BF16 || weight.dtype != DType::BF16 || bias.dtype != DType::BF16 ||
        out.dtype != DType::BF16) {
        throw std::invalid_argument("layer_norm: x/weight/bias/out must be BF16");
    }
    if (!(eps > 0.0f) || !std::isfinite(eps)) {
        throw std::invalid_argument("layer_norm: eps must be positive and finite");
    }
    const std::int64_t n = common::operand::numel(x, "layer_norm");
    (void)common::operand::numel(weight, "layer_norm");
    (void)common::operand::numel(bias, "layer_norm");
    (void)common::operand::numel(out, "layer_norm");
    for (int i = 0; i < 4; ++i) {
        if (out.ne[i] != x.ne[i]) {
            throw std::invalid_argument("layer_norm: x/out shapes must match");
        }
    }
    if (!vector_of(weight, x.ne[0]) || !vector_of(bias, x.ne[0])) {
        throw std::invalid_argument("layer_norm: weight/bias must have shape [x.ne[0]]");
    }
    if (n == 0) { return; }
    if (x.device != execution.device() || weight.device != execution.device() ||
        bias.device != execution.device() || out.device != execution.device()) {
        throw std::invalid_argument("layer_norm: operands must belong to the execution device");
    }
    if (!x.is_contiguous() || !weight.is_contiguous() || !bias.is_contiguous() ||
        !out.is_contiguous()) {
        throw std::invalid_argument("layer_norm: tensors must be contiguous");
    }
    if (x.data == nullptr || weight.data == nullptr || bias.data == nullptr ||
        out.data == nullptr) {
        throw std::invalid_argument("layer_norm: tensor data must be non-null");
    }
    const auto xr = common::operand::range(x, "layer_norm");
    const auto wr = common::operand::range(weight, "layer_norm");
    const auto br = common::operand::range(bias, "layer_norm");
    const auto or_r = common::operand::range(out, "layer_norm");
    common::operand::disjoint(std::array{xr, wr, br, or_r}, "layer_norm");

    const std::int32_t d    = x.ne[0];
    const std::int64_t rows = n / d;
    auto& q                 = sycl_detail::queue_from(execution);
    const bool aligned16    = common::operand::aligned(x.data, 16) &&
                              common::operand::aligned(weight.data, 16) &&
                              common::operand::aligned(bias.data, 16) &&
                              common::operand::aligned(out.data, 16);

    // Fast anchored register-cached 16B vectorized path for D <= 4096, D % 8 == 0
    // (covers Muse Glimmer Vision D=1536 and Qwen Vision D=1152 with single global read of x!).
    if (aligned16 && (d % 8) == 0 && d <= 4096) {
        const std::int32_t vecs   = d / 8;
        constexpr std::size_t kWg = 128; // 8 SG16s -> up to 4 uint4/thread for D <= 4096
        const auto* x_u4          = static_cast<const sycl::uint4*>(x.data);
        const auto* w_u4          = static_cast<const sycl::uint4*>(weight.data);
        const auto* b_u4          = static_cast<const sycl::uint4*>(bias.data);
        auto* o_u4                = static_cast<sycl::uint4*>(out.data);
        const auto* x_u16         = static_cast<const std::uint16_t*>(x.data);
        const float inv_d         = 1.0f / static_cast<float>(d);

        q.submit([&](sycl::handler& h) {
            // Separate 8-float scratch slots for mean and variance avoid an extra barrier.
            sycl::local_accessor<float, 1> smem(sycl::range<1>(16), h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<std::size_t>(rows) * kWg, kWg),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::int64_t row  = static_cast<std::int64_t>(item.get_group(0));
                    const std::int32_t tid  = static_cast<std::int32_t>(item.get_local_id(0));
                    const std::int64_t base = row * vecs;
                    float* smem_ptr = smem.get_multi_ptr<sycl::access::decorated::no>().get();

                    // Center around the first represented element to eliminate cancellation on
                    // near-constant rows with large offsets. Keep raw BF16x8 in 4 scalar uint4
                    // GRF registers (zero dynamic array indexing / scratch spills on Xe2).
                    const float anchor    = nrm::bf16_bits_to_f32(x_u16[row * d]);
                    const std::int32_t v0 = tid;
                    const std::int32_t v1 = tid + 128;
                    const std::int32_t v2 = tid + 256;
                    const std::int32_t v3 = tid + 384;
                    sycl::uint4 r0{}, r1{}, r2{}, r3{};

                    const auto sum_centered = [&](const sycl::uint4& rv, float acc) noexcept {
                        float xf[8];
                        nrm::unpack_bf16x8(rv, xf);
#pragma unroll
                        for (int k = 0; k < 8; ++k) { acc += (xf[k] - anchor); }
                        return acc;
                    };
                    float sum = 0.0f;
                    if (v0 < vecs) { r0 = x_u4[base + v0]; sum = sum_centered(r0, sum); }
                    if (v1 < vecs) { r1 = x_u4[base + v1]; sum = sum_centered(r1, sum); }
                    if (v2 < vecs) { r2 = x_u4[base + v2]; sum = sum_centered(r2, sum); }
                    if (v3 < vecs) { r3 = x_u4[base + v3]; sum = sum_centered(r3, sum); }
                    const float mean = reduce_wg128_sum(item, smem_ptr, sum) * inv_d;

                    const auto sum_sq_diff = [&](const sycl::uint4& rv, float acc) noexcept {
                        float xf[8];
                        nrm::unpack_bf16x8(rv, xf);
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const float diff = (xf[k] - anchor) - mean;
                            acc              = sycl::fma(diff, diff, acc);
                        }
                        return acc;
                    };
                    float sq = 0.0f;
                    if (v0 < vecs) { sq = sum_sq_diff(r0, sq); }
                    if (v1 < vecs) { sq = sum_sq_diff(r1, sq); }
                    if (v2 < vecs) { sq = sum_sq_diff(r2, sq); }
                    if (v3 < vecs) { sq = sum_sq_diff(r3, sq); }
                    const float inv =
                        sycl::rsqrt(reduce_wg128_sum(item, smem_ptr + 8, sq) * inv_d + eps);

                    const auto write_out = [&](std::int32_t v, const sycl::uint4& rv) noexcept {
                        float xf[8], wf[8], bf[8], of[8];
                        nrm::unpack_bf16x8(rv, xf);
                        nrm::unpack_bf16x8(w_u4[v], wf);
                        nrm::unpack_bf16x8(b_u4[v], bf);
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            of[k] = sycl::fma(((xf[k] - anchor) - mean) * inv, wf[k], bf[k]);
                        }
                        o_u4[base + v] = nrm::pack_bf16x8_rn(of);
                    };
                    if (v0 < vecs) { write_out(v0, r0); }
                    if (v1 < vecs) { write_out(v1, r1); }
                    if (v2 < vecs) { write_out(v2, r2); }
                    if (v3 < vecs) { write_out(v3, r3); }
                });
        });
        return;
    }

    // General / unaligned anchored two-pass WG256 scalar path.
    constexpr std::size_t kWg = 256;
    const auto* x_u16         = static_cast<const std::uint16_t*>(x.data);
    const auto* w_u16         = static_cast<const std::uint16_t*>(weight.data);
    const auto* b_u16         = static_cast<const std::uint16_t*>(bias.data);
    auto* o_u16               = static_cast<std::uint16_t*>(out.data);
    const float inv_d         = 1.0f / static_cast<float>(d);

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(32), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(rows) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int64_t row  = static_cast<std::int64_t>(item.get_group(0));
                const std::int32_t tid  = static_cast<std::int32_t>(item.get_local_id(0));
                const std::int64_t base = row * d;
                float* smem_ptr = smem.get_multi_ptr<sycl::access::decorated::no>().get();

                const float anchor = nrm::bf16_bits_to_f32(x_u16[base]);
                float sum          = 0.0f;
                for (std::int32_t i = tid; i < d; i += 256) {
                    sum += nrm::bf16_bits_to_f32(x_u16[base + i]) - anchor;
                }
                const float mean = reduce_wg256_sum(item, smem_ptr, sum) * inv_d;

                float sq = 0.0f;
                for (std::int32_t i = tid; i < d; i += 256) {
                    const float diff = (nrm::bf16_bits_to_f32(x_u16[base + i]) - anchor) - mean;
                    sq               = sycl::fma(diff, diff, sq);
                }
                const float inv =
                    sycl::rsqrt(reduce_wg256_sum(item, smem_ptr + 16, sq) * inv_d + eps);

                for (std::int32_t i = tid; i < d; i += 256) {
                    const float diff = (nrm::bf16_bits_to_f32(x_u16[base + i]) - anchor) - mean;
                    const float w    = nrm::bf16_bits_to_f32(w_u16[i]);
                    const float b    = nrm::bf16_bits_to_f32(b_u16[i]);
                    o_u16[base + i]  = nrm::f32_to_bf16_rn_bits(sycl::fma(diff * inv, w, b));
                }
            });
    });
}

} // namespace ninfer::ops
