#include "ninfer/ops/rmsnorm.h"

#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/math.h"
#include "ops/normalization/arc_b70/rmsnorm_common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

namespace nrm = arc_b70::norm;

enum class RmsEpilogue { Plain, Offset, SiluGated, SigmoidGated };

inline bool is_gated(RmsEpilogue e) noexcept {
    return e == RmsEpilogue::SiluGated || e == RmsEpilogue::SigmoidGated;
}

void require_norm(bool cond, const char* op, const char* msg) {
    if (!cond) { throw std::invalid_argument(std::string(op) + ": " + msg); }
}

std::int64_t validate_elements(const Tensor& tensor, bool require_positive, const char* op) {
    bool empty = false;
    for (int d = 0; d < 4; ++d) {
        require_norm(tensor.ne[d] >= 0 && (!require_positive || tensor.ne[d] > 0), op,
                     "invalid tensor extent");
        empty |= tensor.ne[d] == 0;
    }
    if (empty) { return 0; }
    std::int64_t count = 1;
    for (int d = 0; d < 4; ++d) {
        if (count > std::numeric_limits<std::int64_t>::max() / tensor.ne[d]) {
            throw std::overflow_error(std::string(op) + ": element count overflows");
        }
        count *= tensor.ne[d];
    }
    return count;
}

void validate_same_shape(const Tensor& a, const Tensor& b, const char* op) {
    for (int d = 0; d < 4; ++d) { require_norm(a.ne[d] == b.ne[d], op, "tensor shapes must match"); }
}

template <RmsEpilogue Kind>
inline float eval_gate(float z) noexcept {
    if constexpr (Kind == RmsEpilogue::SiluGated) {
        const float e = sycl::exp(-sycl::fabs(z));
        return z >= 0.0f ? (z / (1.0f + e)) : ((z * e) / (1.0f + e));
    } else {
        const float e = sycl::exp(-sycl::fabs(z));
        return z >= 0.0f ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
    }
}

template <RmsEpilogue Kind>
inline sycl::uint4 apply_epilogue_u4(const sycl::uint4& x_raw, const sycl::uint4& w_raw,
                                     const sycl::uint4& z_raw, float inv) noexcept {
    if constexpr (Kind == RmsEpilogue::Plain) {
        return nrm::apply_rmsnorm_u4<false>(x_raw, w_raw, inv);
    } else if constexpr (Kind == RmsEpilogue::Offset) {
        return nrm::apply_rmsnorm_u4<true>(x_raw, w_raw, inv);
    } else {
        float x[8], w[8], z[8], o[8];
        nrm::unpack_bf16x8(x_raw, x);
        nrm::unpack_bf16x8(w_raw, w);
        nrm::unpack_bf16x8(z_raw, z);
#pragma unroll
        for (int k = 0; k < 8; ++k) { o[k] = (x[k] * inv) * w[k] * eval_gate<Kind>(z[k]); }
        return nrm::pack_bf16x8_rn(o);
    }
}

template <RmsEpilogue Kind>
inline std::uint16_t apply_epilogue_scalar(std::uint16_t x_bits, std::uint16_t w_bits,
                                           std::uint16_t z_bits, float inv) noexcept {
    if constexpr (Kind == RmsEpilogue::Plain) {
        return nrm::apply_rmsnorm_scalar<false>(x_bits, w_bits, inv);
    } else if constexpr (Kind == RmsEpilogue::Offset) {
        return nrm::apply_rmsnorm_scalar<true>(x_bits, w_bits, inv);
    } else {
        const float xv = nrm::bf16_bits_to_f32(x_bits);
        const float wv = nrm::bf16_bits_to_f32(w_bits);
        const float zv = nrm::bf16_bits_to_f32(z_bits);
        return nrm::f32_to_bf16_rn_bits((xv * inv) * wv * eval_gate<Kind>(zv));
    }
}

template <RmsEpilogue Kind>
void dispatch_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor* gate, float eps,
                      Tensor& out, Tensor* inverse, std::int32_t d, std::int64_t rows,
                      bool aligned16, sycl::queue& q) {
    const auto* w_u4   = static_cast<const sycl::uint4*>(weight.data);
    const auto* w_u16  = static_cast<const std::uint16_t*>(weight.data);
    float* inv_ptr     = inverse ? static_cast<float*>(inverse->data) : nullptr;
    const bool has_inv = inv_ptr != nullptr;

    // 1) Fast SG16-per-row path for D <= 512, D % 8 == 0, 16B aligned (zero SLM, zero barriers).
    if (aligned16 && (d % 8) == 0 && d <= nrm::kSg16MaxVecWidth) {
        const std::int32_t vecs = d / 8;
        constexpr std::size_t kWg = 256;
        constexpr std::int64_t kRowsPerWg = 16; // 256 / 16
        const std::size_t groups = static_cast<std::size_t>(common::div_up(rows, kRowsPerWg));
        const auto* x_u4 = static_cast<const sycl::uint4*>(x.data);
        const auto* z_u4 = gate ? static_cast<const sycl::uint4*>(gate->data) : nullptr;
        auto* o_u4       = static_cast<sycl::uint4*>(out.data);

        q.parallel_for(
            sycl::nd_range<1>(groups * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg                   = item.get_sub_group();
                const std::uint32_t sg_id = sg.get_group_linear_id();
                const std::uint32_t lane  = sg.get_local_linear_id();
                const std::int64_t row =
                    static_cast<std::int64_t>(item.get_group(0)) * kRowsPerWg + sg_id;
                if (row >= rows) { return; }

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
                const float inv = nrm::reduce_sg16_inv_rms(sg, sum, d, eps);
                if (has_inv && lane == 0) { inv_ptr[row] = inv; }

                if (v0 < vecs) {
                    o_u4[base + v0] = apply_epilogue_u4<Kind>(
                        r0, w_u4[v0], is_gated(Kind) ? z_u4[base + v0] : sycl::uint4{}, inv);
                }
                if (v1 < vecs) {
                    o_u4[base + v1] = apply_epilogue_u4<Kind>(
                        r1, w_u4[v1], is_gated(Kind) ? z_u4[base + v1] : sycl::uint4{}, inv);
                }
                if (v2 < vecs) {
                    o_u4[base + v2] = apply_epilogue_u4<Kind>(
                        r2, w_u4[v2], is_gated(Kind) ? z_u4[base + v2] : sycl::uint4{}, inv);
                }
                if (v3 < vecs) {
                    o_u4[base + v3] = apply_epilogue_u4<Kind>(
                        r3, w_u4[v3], is_gated(Kind) ? z_u4[base + v3] : sycl::uint4{}, inv);
                }
            });
        return;
    }

    // 2) Fast WG256-per-row vectorized path for D > 512, D % 8 == 0, 16B aligned.
    if (aligned16 && (d % 8) == 0) {
        const std::int32_t vecs   = d / 8;
        constexpr std::size_t kWg = 256;
        const auto* x_u4          = static_cast<const sycl::uint4*>(x.data);
        const auto* z_u4          = gate ? static_cast<const sycl::uint4*>(gate->data) : nullptr;
        auto* o_u4                = static_cast<sycl::uint4*>(out.data);

        if (d <= nrm::kRegCacheMaxD) {
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> smem(sycl::range<1>(16), h);
                h.parallel_for(
                    sycl::nd_range<1>(static_cast<std::size_t>(rows) * kWg, kWg),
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
                        const float inv =
                            nrm::reduce_wg256_inv_rms(item, smem.get_multi_ptr<sycl::access::decorated::no>().get(),
                                                      sum, d, eps);
                        if (has_inv && tid == 0) { inv_ptr[row] = inv; }

                        if (v0 < vecs) {
                            o_u4[base + v0] = apply_epilogue_u4<Kind>(
                                r0, w_u4[v0], is_gated(Kind) ? z_u4[base + v0] : sycl::uint4{}, inv);
                        }
                        if (v1 < vecs) {
                            o_u4[base + v1] = apply_epilogue_u4<Kind>(
                                r1, w_u4[v1], is_gated(Kind) ? z_u4[base + v1] : sycl::uint4{}, inv);
                        }
                        if (v2 < vecs) {
                            o_u4[base + v2] = apply_epilogue_u4<Kind>(
                                r2, w_u4[v2], is_gated(Kind) ? z_u4[base + v2] : sycl::uint4{}, inv);
                        }
                        if (v3 < vecs) {
                            o_u4[base + v3] = apply_epilogue_u4<Kind>(
                                r3, w_u4[v3], is_gated(Kind) ? z_u4[base + v3] : sycl::uint4{}, inv);
                        }
                    });
            });
            return;
        }

        // Large D > 8192 (e.g. D=10240, D=20480): two streaming passes, zero register spills.
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smem(sycl::range<1>(16), h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<std::size_t>(rows) * kWg, kWg),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::int64_t row  = static_cast<std::int64_t>(item.get_group(0));
                    const std::int32_t tid  = static_cast<std::int32_t>(item.get_local_id(0));
                    const std::int64_t base = row * vecs;

                    float sum = 0.0f;
                    for (std::int32_t v = tid; v < vecs; v += 256) {
                        sum = nrm::sum_sq_u4(x_u4[base + v], sum);
                    }
                    const float inv = nrm::reduce_wg256_inv_rms(
                        item, smem.get_multi_ptr<sycl::access::decorated::no>().get(), sum, d, eps);
                    if (has_inv && tid == 0) { inv_ptr[row] = inv; }

                    for (std::int32_t v = tid; v < vecs; v += 256) {
                        const sycl::uint4 zv = is_gated(Kind) ? z_u4[base + v] : sycl::uint4{};
                        o_u4[base + v] = apply_epilogue_u4<Kind>(x_u4[base + v], w_u4[v], zv, inv);
                    }
                });
        });
        return;
    }

    // 3) General / unaligned scalar WG256-per-row path.
    constexpr std::size_t kWg = 256;
    const auto* x_u16         = static_cast<const std::uint16_t*>(x.data);
    const auto* z_u16         = gate ? static_cast<const std::uint16_t*>(gate->data) : nullptr;
    auto* o_u16               = static_cast<std::uint16_t*>(out.data);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(16), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(rows) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int64_t row  = static_cast<std::int64_t>(item.get_group(0));
                const std::int32_t tid  = static_cast<std::int32_t>(item.get_local_id(0));
                const std::int64_t base = row * d;

                float sum = 0.0f;
                for (std::int32_t i = tid; i < d; i += 256) {
                    const float v = nrm::bf16_bits_to_f32(x_u16[base + i]);
                    sum           = sycl::fma(v, v, sum);
                }
                const float inv = nrm::reduce_wg256_inv_rms(
                    item, smem.get_multi_ptr<sycl::access::decorated::no>().get(), sum, d, eps);
                if (has_inv && tid == 0) { inv_ptr[row] = inv; }

                for (std::int32_t i = tid; i < d; i += 256) {
                    const std::uint16_t zv = is_gated(Kind) ? z_u16[base + i] : 0u;
                    o_u16[base + i] = apply_epilogue_scalar<Kind>(x_u16[base + i], w_u16[i], zv, inv);
                }
            });
    });
}

void execute_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor* gate, float eps,
                     RmsEpilogue kind, Tensor& out, Tensor* inverse, CudaExecutionView execution,
                     const char* op) {
    require_norm(x.dtype == DType::BF16 && weight.dtype == DType::BF16 &&
                     out.dtype == DType::BF16 && (!gate || gate->dtype == DType::BF16),
                 op, "operands must be BF16");
    require_norm(eps > 0.0f && std::isfinite(eps), op, "epsilon must be positive and finite");
    const auto count = validate_elements(x, is_gated(kind), op);
    validate_same_shape(x, out, op);
    if (gate) { validate_same_shape(x, *gate, op); }
    require_norm(weight.ne[0] == x.ne[0] && weight.ne[1] == 1 && weight.ne[2] == 1 &&
                     weight.ne[3] == 1,
                 op, "weight must be a vector of the reduced dimension");
    if (inverse) {
        require_norm(inverse->dtype == DType::FP32, op, "inverse must be FP32");
        require_norm(inverse->ne[0] == x.ne[1] && inverse->ne[1] == x.ne[2] &&
                         inverse->ne[2] == x.ne[3] && inverse->ne[3] == 1,
                     op, "inverse shape must match the trailing input extents");
    }
    if (!count) { return; }

    const std::array<const Tensor*, 4> tensors{&x, &weight, &out, gate};
    std::uintptr_t addresses = 0;
    for (const auto* t : tensors) {
        if (!t) { continue; }
        require_norm(t->device == execution.device(), op, "operand belongs to another device");
        require_norm(t->is_contiguous() && common::operand::aligned(t->data, 2), op,
                     "operands require contiguous BF16-aligned backing");
        addresses |= reinterpret_cast<std::uintptr_t>(t->data);
    }

    const auto bytes  = common::operand::bytes(static_cast<std::uint64_t>(count), 2, op);
    const auto input  = common::operand::range(x.data, bytes, op);
    const auto gain   = common::operand::range(
        weight.data, common::operand::bytes(static_cast<std::uint64_t>(x.ne[0]), 2, op), op);
    const auto output = common::operand::range(out.data, bytes, op);
    common::operand::disjoint(output, input, op);
    common::operand::disjoint(output, gain, op);
    if (gate) {
        common::operand::disjoint(output, common::operand::range(gate->data, bytes, op), op);
    } else {
        common::operand::disjoint(input, gain, op);
    }

    const std::int32_t d    = x.ne[0];
    const std::int64_t rows = count / d;
    if (inverse) {
        require_norm(inverse->device == execution.device(), op, "inverse belongs to another device");
        require_norm(inverse->is_contiguous() && common::operand::aligned(inverse->data, sizeof(float)),
                     op, "inverse requires contiguous FP32-aligned backing");
        const auto saved = common::operand::range(
            inverse->data, common::operand::bytes(static_cast<std::uint64_t>(rows), sizeof(float), op),
            op);
        common::operand::disjoint(saved, input, op);
        common::operand::disjoint(saved, gain, op);
        common::operand::disjoint(saved, output, op);
        if (gate) {
            common::operand::disjoint(saved, common::operand::range(gate->data, bytes, op), op);
        }
    }

    const bool aligned16 = (addresses & 15u) == 0;
    auto& q              = sycl_detail::queue_from(execution);
    switch (kind) {
    case RmsEpilogue::Plain:
        dispatch_rmsnorm<RmsEpilogue::Plain>(x, weight, gate, eps, out, inverse, d, rows, aligned16, q);
        break;
    case RmsEpilogue::Offset:
        dispatch_rmsnorm<RmsEpilogue::Offset>(x, weight, gate, eps, out, inverse, d, rows, aligned16, q);
        break;
    case RmsEpilogue::SiluGated:
        dispatch_rmsnorm<RmsEpilogue::SiluGated>(x, weight, gate, eps, out, inverse, d, rows, aligned16, q);
        break;
    case RmsEpilogue::SigmoidGated:
        dispatch_rmsnorm<RmsEpilogue::SigmoidGated>(x, weight, gate, eps, out, inverse, d, rows, aligned16, q);
        break;
    }
}

template <bool UnitOffset>
void dispatch_prescaled(const Tensor& x, const Tensor& weight, float eps, float input_scale,
                        Tensor& out, std::int32_t d, std::int64_t rows, bool aligned16,
                        sycl::queue& q) {
    if (aligned16 && (d % 8) == 0 && d <= nrm::kSg16MaxVecWidth) {
        const std::int32_t vecs           = d / 8;
        constexpr std::size_t kWg         = 256;
        constexpr std::int64_t kRowsPerWg = 16;
        const std::size_t groups = static_cast<std::size_t>(common::div_up(rows, kRowsPerWg));
        const auto* x_u4         = static_cast<const sycl::uint4*>(x.data);
        const auto* w_u4         = static_cast<const sycl::uint4*>(weight.data);
        auto* o_u4               = static_cast<sycl::uint4*>(out.data);
        q.parallel_for(
            sycl::nd_range<1>(groups * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg                   = item.get_sub_group();
                const std::uint32_t sg_id = sg.get_group_linear_id();
                const std::uint32_t lane  = sg.get_local_linear_id();
                const std::int64_t row =
                    static_cast<std::int64_t>(item.get_group(0)) * kRowsPerWg + sg_id;
                if (row >= rows) { return; }

                const std::int64_t base = row * vecs;
                float s_reg[4][8];
                float sum = 0.0f;
                int reg_k = 0;
                for (std::int32_t v = static_cast<std::int32_t>(lane); v < vecs; v += 16) {
                    float xf[8];
                    nrm::unpack_bf16x8(x_u4[base + v], xf);
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float sv = xf[k] * input_scale;
                        s_reg[reg_k][k] = sv;
                        sum             = sycl::fma(sv, sv, sum);
                    }
                    ++reg_k;
                }
                const float inv = nrm::reduce_sg16_inv_rms(sg, sum, d, eps);
                reg_k           = 0;
                for (std::int32_t v = static_cast<std::int32_t>(lane); v < vecs; v += 16) {
                    float wf[8], of[8];
                    nrm::unpack_bf16x8(w_u4[v], wf);
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float g = UnitOffset ? (1.0f + wf[k]) : wf[k];
                        of[k]         = (s_reg[reg_k][k] * inv) * g;
                    }
                    o_u4[base + v] = nrm::pack_bf16x8_rn(of);
                    ++reg_k;
                }
            });
        return;
    }

    constexpr std::size_t kWg = 256;
    const auto* x_u16         = static_cast<const std::uint16_t*>(x.data);
    const auto* w_u16         = static_cast<const std::uint16_t*>(weight.data);
    auto* o_u16               = static_cast<std::uint16_t*>(out.data);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(16), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(rows) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int64_t row  = static_cast<std::int64_t>(item.get_group(0));
                const std::int32_t tid  = static_cast<std::int32_t>(item.get_local_id(0));
                const std::int64_t base = row * d;

                float sum = 0.0f;
                for (std::int32_t i = tid; i < d; i += 256) {
                    const float s = nrm::bf16_bits_to_f32(x_u16[base + i]) * input_scale;
                    sum           = sycl::fma(s, s, sum);
                }
                const float inv = nrm::reduce_wg256_inv_rms(
                    item, smem.get_multi_ptr<sycl::access::decorated::no>().get(), sum, d, eps);
                // Safe for exact in-place alias (out == x): barrier finished all first-pass reads,
                // and each thread owns disjoint indices i = tid + 256*k.
                for (std::int32_t i = tid; i < d; i += 256) {
                    const float s = nrm::bf16_bits_to_f32(x_u16[base + i]) * input_scale;
                    const float w = nrm::bf16_bits_to_f32(w_u16[i]);
                    const float g = UnitOffset ? (1.0f + w) : w;
                    o_u16[base + i] = nrm::f32_to_bf16_rn_bits((s * inv) * g);
                }
            });
    });
}

} // namespace

void rmsnorm(const Tensor& x, const Tensor& weight, float eps, bool unit_offset, Tensor& out,
             CudaExecutionView execution) {
    execute_rmsnorm(x, weight, nullptr, eps,
                    unit_offset ? RmsEpilogue::Offset : RmsEpilogue::Plain, out, nullptr,
                    execution, "rmsnorm");
}

void rmsnorm(const Tensor& x, const Tensor& weight, float eps, bool unit_offset, Tensor& out,
             Tensor& inverse, CudaExecutionView execution) {
    execute_rmsnorm(x, weight, nullptr, eps,
                    unit_offset ? RmsEpilogue::Offset : RmsEpilogue::Plain, out, &inverse,
                    execution, "rmsnorm");
}

void rmsnorm(const Tensor& x, const Tensor& weight, float eps, bool unit_offset, float input_scale,
             Tensor& out, CudaExecutionView execution) {
    constexpr const char* op = "rmsnorm";
    require_norm(x.dtype == DType::BF16 && weight.dtype == DType::BF16 && out.dtype == DType::BF16,
                 op, "operands must be BF16");
    require_norm(eps > 0.0f && std::isfinite(eps), op, "epsilon must be positive and finite");
    require_norm(std::isfinite(input_scale), op, "input_scale must be finite");
    const std::int64_t count = common::operand::numel(x, op);
    validate_same_shape(x, out, op);
    require_norm(weight.ne[0] == x.ne[0] && weight.ne[1] == 1 && weight.ne[2] == 1 &&
                     weight.ne[3] == 1,
                 op, "weight must be a vector of the reduced dimension");
    if (count == 0) { return; }

    const Device device = execution.device();
    for (const Tensor* t : std::array<const Tensor*, 3>{&x, &weight, &out}) {
        require_norm(t->device == device, op, "operand belongs to another device");
        require_norm(t->is_contiguous() && common::operand::aligned(t->data, 2), op,
                     "operands require contiguous BF16-aligned backing");
    }
    const auto bytes     = common::operand::bytes(static_cast<std::uint64_t>(count), 2, op);
    const auto x_range   = common::operand::range(x.data, bytes, op);
    const auto out_range = common::operand::range(out.data, bytes, op);
    const auto w_range   = common::operand::range(
        weight.data, common::operand::bytes(static_cast<std::uint64_t>(x.ne[0]), 2, op), op);
    common::operand::disjoint(out_range, w_range, op);
    common::operand::disjoint(x_range, w_range, op);
    if (out.data != x.data) { common::operand::disjoint(out_range, x_range, op); }

    const std::int32_t d    = x.ne[0];
    const std::int64_t rows = count / d;
    const bool aligned16    = common::operand::aligned(x.data, 16) &&
                              common::operand::aligned(weight.data, 16) &&
                              common::operand::aligned(out.data, 16);
    auto& q = sycl_detail::queue_from(execution);
    if (unit_offset) {
        dispatch_prescaled<true>(x, weight, eps, input_scale, out, d, rows, aligned16, q);
    } else {
        dispatch_prescaled<false>(x, weight, eps, input_scale, out, d, rows, aligned16, q);
    }
}

void silu_gated_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor& z, float eps,
                        Tensor& out, CudaExecutionView execution) {
    execute_rmsnorm(x, weight, &z, eps, RmsEpilogue::SiluGated, out, nullptr, execution,
                    "silu_gated_rmsnorm");
}

void sigmoid_gated_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor& z, float eps,
                           Tensor& out, CudaExecutionView execution) {
    execute_rmsnorm(x, weight, &z, eps, RmsEpilogue::SigmoidGated, out, nullptr, execution,
                    "sigmoid_gated_rmsnorm");
}

} // namespace ninfer::ops
