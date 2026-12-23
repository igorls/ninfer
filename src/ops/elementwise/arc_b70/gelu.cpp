#include "ninfer/ops/gelu.h"

#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/math.h"
#include "ops/elementwise/arc_b70/bf16_vec.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

namespace elem = arc_b70::elementwise;

template <bool TanhApprox>
inline float eval_gelu(float z) noexcept {
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    constexpr float kSqrt2Pi  = 0.79788456080286535588f;
    if constexpr (TanhApprox) {
        return 0.5f * z * (1.0f + sycl::tanh(kSqrt2Pi * (z + 0.044715f * z * z * z)));
    }
    return 0.5f * z * (1.0f + sycl::erf(z * kInvSqrt2));
}

template <bool TanhApprox>
inline sycl::uint4 eval_gelu_u4(const sycl::uint4& raw) noexcept {
    float v[8];
    elem::unpack_bf16x8(raw, v);
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = eval_gelu<TanhApprox>(v[i]); }
    return elem::pack_bf16x8_rn(v);
}

template <bool TanhApprox>
inline sycl::uint4 eval_gelu_mul_u4(const sycl::uint4& g_raw, const sycl::uint4& u_raw) noexcept {
    float g[8], u[8], o[8];
    elem::unpack_bf16x8(g_raw, g);
    elem::unpack_bf16x8(u_raw, u);
#pragma unroll
    for (int i = 0; i < 8; ++i) { o[i] = eval_gelu<TanhApprox>(g[i]) * u[i]; }
    return elem::pack_bf16x8_rn(o);
}

template <bool TanhApprox>
void launch_gelu_impl(Tensor& x, std::int64_t n, sycl::queue& q) {
    constexpr std::size_t kWg         = 256;
    constexpr std::int64_t kMaxGroups = 16384;
    if ((n % 8) == 0 && common::operand::aligned(x.data, 16)) {
        const std::int64_t packs = n / 8;
        const std::size_t groups = static_cast<std::size_t>(std::min<std::int64_t>(
            kMaxGroups, std::max<std::int64_t>(1, common::div_up(packs, static_cast<std::int64_t>(kWg)))));
        auto* ptr = static_cast<sycl::uint4*>(x.data);
        q.parallel_for(
            sycl::nd_range<1>(groups * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
                const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
                for (std::int64_t i = start; i < packs; i += stride) {
                    ptr[i] = eval_gelu_u4<TanhApprox>(ptr[i]);
                }
            });
        return;
    }

    const std::size_t groups = static_cast<std::size_t>(std::min<std::int64_t>(
        kMaxGroups, std::max<std::int64_t>(1, common::div_up(n, static_cast<std::int64_t>(kWg)))));
    auto* ptr = static_cast<std::uint16_t*>(x.data);
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
            const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
            for (std::int64_t i = start; i < n; i += stride) {
                ptr[i] = elem::f32_to_bf16_rn_bits(eval_gelu<TanhApprox>(elem::bf16_bits_to_f32(ptr[i])));
            }
        });
}

void require_gelu_mul_strides(const Tensor& t, const char* name) {
    if (t.nb[0] != 2) {
        throw std::invalid_argument(std::string("gelu_mul: ") + name +
                                    " must have contiguous ne[0] (nb[0] == 2)");
    }
    for (int d = 1; d < 4; ++d) {
        if (t.nb[d] <= 0 || (t.nb[d] % 2) != 0) {
            throw std::invalid_argument(std::string("gelu_mul: ") + name +
                                        " outer strides must be positive and BF16-aligned");
        }
    }
}

template <bool TanhApprox>
void dispatch_gelu_mul_impl(const Tensor& gate, const Tensor& up, Tensor& out, std::int64_t n,
                            sycl::queue& q) {
    constexpr std::size_t kWg         = 256;
    constexpr std::int64_t kMaxGroups = 16384;
    const bool aligned16 = common::operand::aligned(gate.data, 16) &&
                           common::operand::aligned(up.data, 16) &&
                           common::operand::aligned(out.data, 16);

    if (gate.is_contiguous() && up.is_contiguous() && aligned16 && (n % 8) == 0) {
        const std::int64_t packs = n / 8;
        const std::size_t groups = static_cast<std::size_t>(std::min<std::int64_t>(
            kMaxGroups, std::max<std::int64_t>(1, common::div_up(packs, static_cast<std::int64_t>(kWg)))));
        const auto* g_ptr = static_cast<const sycl::uint4*>(gate.data);
        const auto* u_ptr = static_cast<const sycl::uint4*>(up.data);
        auto* o_ptr       = static_cast<sycl::uint4*>(out.data);
        q.parallel_for(
            sycl::nd_range<1>(groups * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
                const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
                for (std::int64_t i = start; i < packs; i += stride) {
                    o_ptr[i] = eval_gelu_mul_u4<TanhApprox>(g_ptr[i], u_ptr[i]);
                }
            });
        return;
    }

    if (gate.ne[2] == 1 && gate.ne[3] == 1 && aligned16 && (gate.ne[0] % 8) == 0 &&
        (gate.nb[1] % 16) == 0 && (up.nb[1] % 16) == 0 && (out.nb[1] % 16) == 0) {
        const std::int32_t row_packs   = gate.ne[0] / 8;
        const std::int64_t total_packs = static_cast<std::int64_t>(row_packs) * gate.ne[1];
        const std::size_t groups = static_cast<std::size_t>(std::min<std::int64_t>(
            kMaxGroups, std::max<std::int64_t>(1, common::div_up(total_packs, static_cast<std::int64_t>(kWg)))));
        const auto* g_bytes = static_cast<const std::uint8_t*>(gate.data);
        const auto* u_bytes = static_cast<const std::uint8_t*>(up.data);
        auto* o_bytes       = static_cast<std::uint8_t*>(out.data);
        const std::int64_t g_stride = gate.nb[1];
        const std::int64_t u_stride = up.nb[1];
        const std::int64_t o_stride = out.nb[1];
        q.parallel_for(
            sycl::nd_range<1>(groups * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
                const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
                for (std::int64_t idx = start; idx < total_packs; idx += stride) {
                    const std::int64_t col  = idx / row_packs;
                    const std::int32_t pack = static_cast<std::int32_t>(idx - col * row_packs);
                    const auto* gp = reinterpret_cast<const sycl::uint4*>(g_bytes + col * g_stride) + pack;
                    const auto* up_p = reinterpret_cast<const sycl::uint4*>(u_bytes + col * u_stride) + pack;
                    auto* op = reinterpret_cast<sycl::uint4*>(o_bytes + col * o_stride) + pack;
                    *op = eval_gelu_mul_u4<TanhApprox>(*gp, *up_p);
                }
            });
        return;
    }

    const std::size_t groups = static_cast<std::size_t>(std::min<std::int64_t>(
        kMaxGroups, std::max<std::int64_t>(1, common::div_up(n, static_cast<std::int64_t>(kWg)))));
    const auto* g_bytes = static_cast<const std::uint8_t*>(gate.data);
    const auto* u_bytes = static_cast<const std::uint8_t*>(up.data);
    auto* o_ptr         = static_cast<std::uint16_t*>(out.data);
    const std::int32_t ne0 = gate.ne[0], ne1 = gate.ne[1], ne2 = gate.ne[2];
    const std::int64_t gnb0 = gate.nb[0], gnb1 = gate.nb[1], gnb2 = gate.nb[2], gnb3 = gate.nb[3];
    const std::int64_t unb0 = up.nb[0], unb1 = up.nb[1], unb2 = up.nb[2], unb3 = up.nb[3];
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
            const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
            for (std::int64_t i = start; i < n; i += stride) {
                std::int64_t rem = i;
                const auto d0    = static_cast<std::int32_t>(rem % ne0);
                rem /= ne0;
                const auto d1 = static_cast<std::int32_t>(rem % ne1);
                rem /= ne1;
                const auto d2 = static_cast<std::int32_t>(rem % ne2);
                const auto d3 = static_cast<std::int32_t>(rem / ne2);
                const std::int64_t goff =
                    d0 * gnb0 + d1 * gnb1 + d2 * gnb2 + d3 * gnb3;
                const std::int64_t uoff =
                    d0 * unb0 + d1 * unb1 + d2 * unb2 + d3 * unb3;
                const auto gv = *reinterpret_cast<const std::uint16_t*>(g_bytes + goff);
                const auto uv = *reinterpret_cast<const std::uint16_t*>(u_bytes + uoff);
                o_ptr[i] = elem::f32_to_bf16_rn_bits(
                    eval_gelu<TanhApprox>(elem::bf16_bits_to_f32(gv)) * elem::bf16_bits_to_f32(uv));
            }
        });
}

} // namespace

void gelu(Tensor& x, GeluMode mode, CudaExecutionView execution) {
    if (x.dtype != DType::BF16) { throw std::invalid_argument("gelu: x must be BF16"); }
    if (mode != GeluMode::Exact && mode != GeluMode::Tanh) {
        throw std::invalid_argument("gelu: invalid GeluMode");
    }
    std::int64_t n = 1;
    for (int i = 0; i < 4; ++i) {
        if (x.ne[i] < 0) { throw std::invalid_argument("gelu: negative dimension"); }
        if (x.ne[i] == 0) { return; }
        if (n > std::numeric_limits<std::int64_t>::max() / x.ne[i]) {
            throw std::overflow_error("gelu: tensor size overflows int64");
        }
        n *= x.ne[i];
    }
    if (x.device != execution.device()) {
        throw std::invalid_argument("gelu: operand belongs to another device");
    }
    if (!x.is_contiguous()) { throw std::invalid_argument("gelu: x must be contiguous"); }
    if (x.data == nullptr) { throw std::invalid_argument("gelu: x data must be non-null"); }

    auto& q = sycl_detail::queue_from(execution);
    if (mode == GeluMode::Tanh) {
        launch_gelu_impl<true>(x, n, q);
    } else {
        launch_gelu_impl<false>(x, n, q);
    }
}

void gelu_mul(const Tensor& gate, const Tensor& up, GeluMode mode, Tensor& out,
              CudaExecutionView execution) {
    if (gate.dtype != DType::BF16 || up.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument("gelu_mul: gate/up/out must be BF16");
    }
    if (mode != GeluMode::Exact && mode != GeluMode::Tanh) {
        throw std::invalid_argument("gelu_mul: invalid GeluMode");
    }
    for (int d = 0; d < 4; ++d) {
        if (gate.ne[d] < 0 || up.ne[d] < 0 || out.ne[d] < 0) {
            throw std::invalid_argument("gelu_mul: negative dimension");
        }
        if (gate.ne[d] != up.ne[d] || gate.ne[d] != out.ne[d]) {
            throw std::invalid_argument("gelu_mul: gate/up/out shapes must match");
        }
    }
    const std::int64_t n = common::operand::numel(out, "gelu_mul");
    if (!out.is_contiguous()) { throw std::invalid_argument("gelu_mul: out must be contiguous"); }
    if (n == 0) { return; }

    common::operand::device(gate.device, execution.device(), "gelu_mul", "gate");
    common::operand::device(up.device, execution.device(), "gelu_mul", "up");
    common::operand::device(out.device, execution.device(), "gelu_mul", "out");
    if (gate.data == nullptr || up.data == nullptr || out.data == nullptr) {
        throw std::invalid_argument("gelu_mul: gate/up/out data must be non-null");
    }
    if (!common::operand::aligned(gate.data, 2) || !common::operand::aligned(up.data, 2) ||
        !common::operand::aligned(out.data, 2)) {
        throw std::invalid_argument("gelu_mul: operands must be BF16-aligned");
    }
    require_gelu_mul_strides(gate, "gate");
    require_gelu_mul_strides(up, "up");

    const auto out_r = common::operand::range(out, "gelu_mul");
    const auto up_r  = common::operand::strided_range(up, "gelu_mul");
    common::operand::disjoint(out_r, up_r, "gelu_mul");

    const bool exact_gate_alias = gate.is_contiguous() && gate.data == out.data;
    if (!exact_gate_alias) {
        const auto gate_r = common::operand::strided_range(gate, "gelu_mul");
        common::operand::disjoint(out_r, gate_r, "gelu_mul");
    }

    auto& q = sycl_detail::queue_from(execution);
    if (mode == GeluMode::Tanh) {
        dispatch_gelu_mul_impl<true>(gate, up, out, n, q);
    } else {
        dispatch_gelu_mul_impl<false>(gate, up, out, n, q);
    }
}

} // namespace ninfer::ops
