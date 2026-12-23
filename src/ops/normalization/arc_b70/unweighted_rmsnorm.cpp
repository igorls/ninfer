#include "ninfer/ops/rmsnorm.h"

#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/math.h"
#include "ops/normalization/arc_b70/rmsnorm_common.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

namespace nrm = arc_b70::norm;

inline sycl::uint4 scale_bf16x8(const sycl::uint4& raw, float inv) noexcept {
    float v[8];
    nrm::unpack_bf16x8(raw, v);
#pragma unroll
    for (int k = 0; k < 8; ++k) { v[k] *= inv; }
    return nrm::pack_bf16x8_rn(v);
}

} // namespace

void unweighted_rmsnorm(const Tensor& x, float eps, Tensor& out, CudaExecutionView execution) {
    namespace op        = common::operand;
    constexpr auto name = "unweighted_rmsnorm";
    const int width = x.ne[0], columns = x.ne[1];
    if (width <= 0 || (width % 8) != 0 || columns < 0 || !(eps > 0.0f) || !std::isfinite(eps)) {
        throw std::invalid_argument("unweighted_rmsnorm: invalid extents or epsilon");
    }
    if (columns == 0) { return; }
    op::tensor(x, DType::BF16, {width, columns}, 2, name, "input", execution.device());
    op::tensor(out, DType::BF16, {width, columns}, 2, name, "output", execution.device());
    if (out.data != x.data) { op::disjoint(op::range(x, name), op::range(out, name), name); }

    auto& q              = sycl_detail::queue_from(execution);
    const bool aligned16 = op::aligned(x.data, 16) && op::aligned(out.data, 16);

    if (aligned16 && width <= nrm::kSg16MaxVecWidth) {
        const std::int32_t vecs           = width / 8;
        constexpr std::size_t kWg         = 256;
        constexpr std::int64_t kRowsPerWg = 16;
        const std::size_t groups =
            static_cast<std::size_t>(common::div_up(static_cast<std::int64_t>(columns), kRowsPerWg));
        const auto* x_u4 = static_cast<const sycl::uint4*>(x.data);
        auto* o_u4       = static_cast<sycl::uint4*>(out.data);
        q.parallel_for(
            sycl::nd_range<1>(groups * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg                   = item.get_sub_group();
                const std::uint32_t sg_id = sg.get_group_linear_id();
                const std::uint32_t lane  = sg.get_local_linear_id();
                const std::int64_t row =
                    static_cast<std::int64_t>(item.get_group(0)) * kRowsPerWg + sg_id;
                if (row >= columns) { return; }

                const std::int64_t base = row * vecs;
                const std::int32_t v0   = static_cast<std::int32_t>(lane);
                const std::int32_t v1   = v0 + 16;
                const std::int32_t v2   = v0 + 32;
                const std::int32_t v3   = v0 + 48;
                sycl::uint4 r0{}, r1{}, r2{}, r3{};
                float sum = 0.0f;
                if (v0 < vecs) { r0 = x_u4[base + v0]; sum = nrm::sum_sq_u4(r0, sum); }
                if (v1 < vecs) { r1 = x_u4[base + v1]; sum = nrm::sum_sq_u4(r1, sum); }
                if (v2 < vecs) { r2 = x_u4[base + v2]; sum = nrm::sum_sq_u4(r2, sum); }
                if (v3 < vecs) { r3 = x_u4[base + v3]; sum = nrm::sum_sq_u4(r3, sum); }
                const float inv = nrm::reduce_sg16_inv_rms(sg, sum, width, eps);
                if (v0 < vecs) { o_u4[base + v0] = scale_bf16x8(r0, inv); }
                if (v1 < vecs) { o_u4[base + v1] = scale_bf16x8(r1, inv); }
                if (v2 < vecs) { o_u4[base + v2] = scale_bf16x8(r2, inv); }
                if (v3 < vecs) { o_u4[base + v3] = scale_bf16x8(r3, inv); }
            });
        return;
    }

    if (aligned16) {
        const std::int32_t vecs   = width / 8;
        constexpr std::size_t kWg = 256;
        const auto* x_u4          = static_cast<const sycl::uint4*>(x.data);
        auto* o_u4                = static_cast<sycl::uint4*>(out.data);
        if (width <= nrm::kRegCacheMaxD) {
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> smem(sycl::range<1>(16), h);
                h.parallel_for(
                    sycl::nd_range<1>(static_cast<std::size_t>(columns) * kWg, kWg),
                    [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                        const std::int64_t row  = static_cast<std::int64_t>(item.get_group(0));
                        const std::int32_t tid  = static_cast<std::int32_t>(item.get_local_id(0));
                        const std::int64_t base = row * vecs;
                        const std::int32_t v0   = tid;
                        const std::int32_t v1   = tid + 256;
                        const std::int32_t v2   = tid + 512;
                        const std::int32_t v3   = tid + 768;
                        sycl::uint4 r0{}, r1{}, r2{}, r3{};
                        float sum = 0.0f;
                        if (v0 < vecs) { r0 = x_u4[base + v0]; sum = nrm::sum_sq_u4(r0, sum); }
                        if (v1 < vecs) { r1 = x_u4[base + v1]; sum = nrm::sum_sq_u4(r1, sum); }
                        if (v2 < vecs) { r2 = x_u4[base + v2]; sum = nrm::sum_sq_u4(r2, sum); }
                        if (v3 < vecs) { r3 = x_u4[base + v3]; sum = nrm::sum_sq_u4(r3, sum); }
                        const float inv = nrm::reduce_wg256_inv_rms(
                            item, smem.get_multi_ptr<sycl::access::decorated::no>().get(), sum,
                            width, eps);
                        if (v0 < vecs) { o_u4[base + v0] = scale_bf16x8(r0, inv); }
                        if (v1 < vecs) { o_u4[base + v1] = scale_bf16x8(r1, inv); }
                        if (v2 < vecs) { o_u4[base + v2] = scale_bf16x8(r2, inv); }
                        if (v3 < vecs) { o_u4[base + v3] = scale_bf16x8(r3, inv); }
                    });
            });
            return;
        }

        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smem(sycl::range<1>(16), h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<std::size_t>(columns) * kWg, kWg),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::int64_t row  = static_cast<std::int64_t>(item.get_group(0));
                    const std::int32_t tid  = static_cast<std::int32_t>(item.get_local_id(0));
                    const std::int64_t base = row * vecs;

                    float sum = 0.0f;
                    for (std::int32_t v = tid; v < vecs; v += 256) {
                        sum = nrm::sum_sq_u4(x_u4[base + v], sum);
                    }
                    const float inv = nrm::reduce_wg256_inv_rms(
                        item, smem.get_multi_ptr<sycl::access::decorated::no>().get(), sum, width,
                        eps);
                    for (std::int32_t v = tid; v < vecs; v += 256) {
                        o_u4[base + v] = scale_bf16x8(x_u4[base + v], inv);
                    }
                });
        });
        return;
    }

    constexpr std::size_t kWg = 256;
    const auto* x_u16         = static_cast<const std::uint16_t*>(x.data);
    auto* o_u16               = static_cast<std::uint16_t*>(out.data);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(16), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(columns) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int64_t row  = static_cast<std::int64_t>(item.get_group(0));
                const std::int32_t tid  = static_cast<std::int32_t>(item.get_local_id(0));
                const std::int64_t base = row * width;

                float sum = 0.0f;
                for (std::int32_t i = tid; i < width; i += 256) {
                    const float v = nrm::bf16_bits_to_f32(x_u16[base + i]);
                    sum           = sycl::fma(v, v, sum);
                }
                const float inv = nrm::reduce_wg256_inv_rms(
                    item, smem.get_multi_ptr<sycl::access::decorated::no>().get(), sum, width, eps);
                for (std::int32_t i = tid; i < width; i += 256) {
                    const float v   = nrm::bf16_bits_to_f32(x_u16[base + i]);
                    o_u16[base + i] = nrm::f32_to_bf16_rn_bits(v * inv);
                }
            });
    });
}

} // namespace ninfer::ops
