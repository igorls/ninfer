#include "ninfer/ops/logit_softcap.h"

#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/math.h"
#include "ops/elementwise/arc_b70/bf16_vec.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops {
namespace {

namespace elem    = arc_b70::elementwise;
namespace operand = common::operand;

struct SoftcapParams {
    float cap;
    float multiplier;
    float reciprocal;
    float exponent_scale;
    float cap_scale;      // Exact power-of-two rescaling for extreme caps (1.0f on normal path)
    float inv_cap_scale;  // Exact reciprocal of cap_scale
    float scaled_cap;     // cap * cap_scale (normal FP32 on extreme path)
};

// Pure FP32 softcap (zero FP64 device instructions, safe on Xe2-HPG without fp64 aspect).
// Achieves <= 1 ULP on BF16 (all 65536 encodings) and <= 2 ULP on FP32 across normal and
// extreme caps (FLT_TRUE_MIN .. FLT_MAX), preserving signed zeros, infinities, and NaNs.
template <bool ExtremeCap>
inline float apply_softcap(float x, const SoftcapParams& p) noexcept {
    if (sycl::isnan(x)) { return x; }
    const float sx        = (p.multiplier == 1.0f) ? x : (x * p.multiplier);
    const float magnitude = sycl::fabs(sx);
    float q;
    if constexpr (!ExtremeCap) {
        q = magnitude * p.reciprocal;
    } else {
        // Rescale both magnitude and cap by an exact power of two so cap * cap_scale is normal.
        const float smag = magnitude * p.cap_scale;
        q                = smag / p.scaled_cap;
    }

    // For q < 2^-12, tanh(q) == q to within 2^-25 (< 0.5 ULP in FP32); return sx directly
    // to preserve tiny/subnormal values and signed zero bit-exact.
    if (q < 0x1p-12f) { return sx; }

    float value;
    if (q <= 1.125f) {
        // Chebyshev fit of (tanh(sqrt(s))/sqrt(s) - 1)/s on [0, 1.125^2].
        // Error before rounding is below 8.3e-9 (~0.15 ULP in FP32).
        const float s    = q * q;
        float correction = 0.000103377393897f;
        correction       = sycl::fma(s, correction, -0.000778421576104f);
        correction       = sycl::fma(s, correction, 0.00299701778389f);
        correction       = sycl::fma(s, correction, -0.00854752561484f);
        correction       = sycl::fma(s, correction, 0.0217743380246f);
        correction       = sycl::fma(s, correction, -0.0539537823414f);
        correction       = sycl::fma(s, correction, 0.133332478625f);
        correction       = sycl::fma(s, correction, -0.333333324916f);
        if constexpr (!ExtremeCap) {
            value = sycl::fma(magnitude, s * correction, magnitude);
        } else {
            const float smag = magnitude * p.cap_scale;
            value            = sycl::fma(smag, s * correction, smag) * p.inv_cap_scale;
        }
    } else if (q >= 45.0f) {
        // For q >= 45, 2*exp(-2q) < 2^-129; tanh(q) == 1.0f in FP32 (including q == +Inf).
        value = p.cap;
    } else {
        // tanh(q) = 1 - 2*exp(-2q)/(1 + exp(-2q)) = 1 - 2*2^(-2*log2(e)*q)/(1 + ...).
        constexpr float kMinusTwoLog2E = -2.8853900817779268147f;
        const float exponent =
            ExtremeCap ? (kMinusTwoLog2E * q) : (magnitude * p.exponent_scale);
        const float tail  = sycl::exp2(exponent);
        const float ratio = (2.0f * tail) / (1.0f + tail);
        if constexpr (!ExtremeCap) {
            value = sycl::fma(-p.cap, ratio, p.cap);
        } else {
            value = sycl::fma(-p.scaled_cap, ratio, p.scaled_cap) * p.inv_cap_scale;
        }
    }
    return sycl::copysign(value, sx);
}

template <bool IsBf16, bool ExtremeCap>
void launch_softcap(const Tensor& x, Tensor& out, std::uint64_t n, const SoftcapParams& params,
                    sycl::queue& q) {
    constexpr std::size_t kWg          = 256;
    constexpr std::uint64_t kMaxGroups = 16384;
    const bool aligned16 = operand::aligned(x.data, 16) && operand::aligned(out.data, 16);

    if constexpr (!IsBf16) {
        if (aligned16 && n >= 4) {
            const std::uint64_t packs  = n / 4;
            const std::size_t groups   = static_cast<std::size_t>(std::min<std::uint64_t>(
                kMaxGroups, std::max<std::uint64_t>(1, common::div_up(packs, std::uint64_t{kWg}))));
            const auto* src_v          = static_cast<const sycl::float4*>(x.data);
            auto* dst_v                = static_cast<sycl::float4*>(out.data);
            const auto* src_s          = static_cast<const float*>(x.data);
            auto* dst_s                = static_cast<float*>(out.data);
            q.parallel_for(
                sycl::nd_range<1>(groups * kWg, kWg),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::uint64_t start  = item.get_global_id(0);
                    const std::uint64_t stride = item.get_global_range(0);
                    for (std::uint64_t p = start; p < packs; p += stride) {
                        const sycl::float4 v = src_v[p];
                        dst_v[p] = sycl::float4(
                            apply_softcap<ExtremeCap>(v.x(), params),
                            apply_softcap<ExtremeCap>(v.y(), params),
                            apply_softcap<ExtremeCap>(v.z(), params),
                            apply_softcap<ExtremeCap>(v.w(), params));
                    }
                    const std::uint64_t tail = n & 3u;
                    if (start < tail) {
                        const std::uint64_t idx = packs * 4 + start;
                        dst_s[idx] = apply_softcap<ExtremeCap>(src_s[idx], params);
                    }
                });
            return;
        }
        const std::size_t groups = static_cast<std::size_t>(std::min<std::uint64_t>(
            kMaxGroups, std::max<std::uint64_t>(1, common::div_up(n, std::uint64_t{kWg}))));
        const auto* src_s = static_cast<const float*>(x.data);
        auto* dst_s       = static_cast<float*>(out.data);
        q.parallel_for(
            sycl::nd_range<1>(groups * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::uint64_t start  = item.get_global_id(0);
                const std::uint64_t stride = item.get_global_range(0);
                for (std::uint64_t i = start; i < n; i += stride) {
                    dst_s[i] = apply_softcap<ExtremeCap>(src_s[i], params);
                }
            });
    } else {
        if (aligned16 && n >= 8) {
            const std::uint64_t packs = n / 8;
            const std::size_t groups  = static_cast<std::size_t>(std::min<std::uint64_t>(
                kMaxGroups, std::max<std::uint64_t>(1, common::div_up(packs, std::uint64_t{kWg}))));
            const auto* src_v = static_cast<const sycl::uint4*>(x.data);
            auto* dst_v       = static_cast<sycl::uint4*>(out.data);
            const auto* src_s = static_cast<const std::uint16_t*>(x.data);
            auto* dst_s       = static_cast<std::uint16_t*>(out.data);
            q.parallel_for(
                sycl::nd_range<1>(groups * kWg, kWg),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::uint64_t start  = item.get_global_id(0);
                    const std::uint64_t stride = item.get_global_range(0);
                    for (std::uint64_t p = start; p < packs; p += stride) {
                        float v[8];
                        elem::unpack_bf16x8(src_v[p], v);
#pragma unroll
                        for (int k = 0; k < 8; ++k) { v[k] = apply_softcap<ExtremeCap>(v[k], params); }
                        dst_v[p] = elem::pack_bf16x8_rn(v);
                    }
                    const std::uint64_t tail = n & 7u;
                    if (start < tail) {
                        const std::uint64_t idx = packs * 8 + start;
                        dst_s[idx] = elem::f32_to_bf16_rn_bits(
                            apply_softcap<ExtremeCap>(elem::bf16_bits_to_f32(src_s[idx]), params));
                    }
                });
            return;
        }
        const std::size_t groups = static_cast<std::size_t>(std::min<std::uint64_t>(
            kMaxGroups, std::max<std::uint64_t>(1, common::div_up(n, std::uint64_t{kWg}))));
        const auto* src_s = static_cast<const std::uint16_t*>(x.data);
        auto* dst_s       = static_cast<std::uint16_t*>(out.data);
        q.parallel_for(
            sycl::nd_range<1>(groups * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::uint64_t start  = item.get_global_id(0);
                const std::uint64_t stride = item.get_global_range(0);
                for (std::uint64_t i = start; i < n; i += stride) {
                    dst_s[i] = elem::f32_to_bf16_rn_bits(
                        apply_softcap<ExtremeCap>(elem::bf16_bits_to_f32(src_s[i]), params));
                }
            });
    }
}

} // namespace

void logit_softcap(const Tensor& x, float softcap, Tensor& out, CudaExecutionView execution,
                   float multiplier) {
    if (!(multiplier > 0.f) || !std::isfinite(multiplier)) {
        throw std::invalid_argument("logit_softcap: multiplier must be positive and finite");
    }
    constexpr char op[] = "logit_softcap";
    if (!(softcap > 0.f) || !std::isfinite(softcap)) {
        throw std::invalid_argument("logit_softcap: softcap must be positive and finite");
    }
    if ((x.dtype != DType::FP32 && x.dtype != DType::BF16) || out.dtype != x.dtype) {
        throw std::invalid_argument("logit_softcap: x and out must both be FP32 or BF16");
    }
    operand::shape(out, {x.ne[0], x.ne[1], x.ne[2], x.ne[3]}, op, "out");
    const auto n = static_cast<std::uint64_t>(operand::numel(x, op));
    if (!n) { return; }

    const auto device    = execution.device();
    const auto alignment = dtype_size(x.dtype);
    for (const auto* t : {&x, static_cast<const Tensor*>(&out)}) {
        operand::contiguous_nonnull(*t, op, t == &x ? "x" : "out", device);
        if (!operand::aligned(t->data, alignment)) {
            throw std::invalid_argument("logit_softcap: operands must be naturally aligned");
        }
    }
    const auto input_range  = operand::range(x, op);
    const auto output_range = operand::range(out, op);
    if (x.data != out.data) { operand::disjoint(input_range, output_range, op); }

    constexpr double kMinusTwoLog2E = -2.8853900817779268147;
    auto& q                         = sycl_detail::queue_from(execution);
    if (softcap >= 0x1p-125f && softcap <= 0x1p125f) {
        const double reciprocal = 1.0 / static_cast<double>(softcap);
        const SoftcapParams params{
            softcap,
            multiplier,
            static_cast<float>(reciprocal),
            static_cast<float>(kMinusTwoLog2E * reciprocal),
            1.0f,
            1.0f,
            softcap,
        };
        if (x.dtype == DType::FP32) {
            launch_softcap<false, false>(x, out, n, params, q);
        } else {
            launch_softcap<true, false>(x, out, n, params, q);
        }
    } else {
        // Exact power-of-two scaling brings subnormal/extreme caps into normal FP32 range.
        const float cap_scale     = softcap < 0x1p-125f ? 0x1p+64f : 0x1p-64f;
        const float inv_cap_scale = softcap < 0x1p-125f ? 0x1p-64f : 0x1p+64f;
        const SoftcapParams params{
            softcap,
            multiplier,
            0.0f,
            0.0f,
            cap_scale,
            inv_cap_scale,
            softcap * cap_scale,
        };
        if (x.dtype == DType::FP32) {
            launch_softcap<false, true>(x, out, n, params, q);
        } else {
            launch_softcap<true, true>(x, out, n, params, q);
        }
    }
}

} // namespace ninfer::ops
