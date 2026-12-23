#include "ninfer/ops/packed_swiglu.h"

#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/math.h"
#include "ops/elementwise/arc_b70/bf16_vec.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

namespace elem = arc_b70::elementwise;

inline std::uint16_t eval_swiglu_bf16(std::uint16_t gate_bits, std::uint16_t up_bits) noexcept {
    constexpr float kNegLog2E     = -1.44269504088896340736f;
    const float x                 = elem::bf16_bits_to_f32(gate_bits);
    // Contract: round SiLU(gate) to BF16 before multiplying by up.
    // Exhaustively verified 0/65536 bit diff vs sycl::exp and ESIMD exp2+inv on BMG-G31.
    const float e                 = sycl::native::exp2(x * kNegLog2E);
    const std::uint16_t gate_bf16 = elem::f32_to_bf16_rn_bits(x * sycl::native::recip(1.0f + e));
    return elem::f32_to_bf16_rn_bits(elem::bf16_bits_to_f32(gate_bf16) *
                                     elem::bf16_bits_to_f32(up_bits));
}

inline sycl::uint4 eval_swiglu_u4(const sycl::uint4& g_raw, const sycl::uint4& u_raw) noexcept {
    const auto pair = [](std::uint32_t g2, std::uint32_t u2) noexcept {
        const std::uint16_t lo = eval_swiglu_bf16(static_cast<std::uint16_t>(g2 & 0xffffu),
                                                  static_cast<std::uint16_t>(u2 & 0xffffu));
        const std::uint16_t hi = eval_swiglu_bf16(static_cast<std::uint16_t>(g2 >> 16),
                                                  static_cast<std::uint16_t>(u2 >> 16));
        return static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16);
    };
    return sycl::uint4(pair(g_raw.x(), u_raw.x()), pair(g_raw.y(), u_raw.y()),
                       pair(g_raw.z(), u_raw.z()), pair(g_raw.w(), u_raw.w()));
}

} // namespace

void packed_swiglu(const Tensor& gate_up, Tensor& out, CudaExecutionView execution) {
    namespace op        = common::operand;
    constexpr auto name = "packed_swiglu";
    const int width = out.ne[0], columns = out.ne[1];
    if (width <= 0 || (width % 2) != 0 || width > INT32_MAX / 2 || columns < 0) {
        throw std::invalid_argument("packed_swiglu: invalid extents");
    }
    if (columns == 0) { return; }
    op::tensor(gate_up, DType::BF16, {2 * width, columns}, 2, name, "gate_up", execution.device());
    op::tensor(out, DType::BF16, {width, columns}, 2, name, "output", execution.device());
    op::disjoint(op::range(gate_up, name), op::range(out, name), name);

    auto& q = sycl_detail::queue_from(execution);
    constexpr std::size_t kWg         = 256;
    constexpr std::int64_t kMaxGroups = 16384;

    const bool aligned16 = (width % 8) == 0 && op::aligned(gate_up.data, 16) &&
                           op::aligned(out.data, 16);
    if (aligned16) {
        const std::int32_t row_packs = width / 8;
        const std::int64_t full_t    = common::div_up(static_cast<std::int64_t>(row_packs),
                                                      static_cast<std::int64_t>(kWg));
        const std::size_t tiles      = static_cast<std::size_t>(
            (static_cast<std::int64_t>(columns) * full_t <= 2048)
                ? full_t
                : std::min<std::int64_t>(full_t, 4));
        const auto* in_ptr = static_cast<const sycl::uint4*>(gate_up.data);
        auto* out_ptr      = static_cast<sycl::uint4*>(out.data);
        q.parallel_for(
            sycl::nd_range<2>({static_cast<std::size_t>(columns), tiles * kWg}, {1, kWg}),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int64_t col    = static_cast<std::int64_t>(item.get_group(0));
                const std::int64_t in_b   = col * (2 * static_cast<std::int64_t>(row_packs));
                const std::int64_t out_b  = col * row_packs;
                const std::int32_t start  = static_cast<std::int32_t>(item.get_global_id(1));
                const std::int32_t stride = static_cast<std::int32_t>(item.get_global_range(1));
                for (std::int32_t p = start; p < row_packs; p += stride) {
                    out_ptr[out_b + p] =
                        eval_swiglu_u4(in_ptr[in_b + p], in_ptr[in_b + row_packs + p]);
                }
            });
        return;
    }

    const std::int64_t total = static_cast<std::int64_t>(width) * columns;
    const std::size_t groups = static_cast<std::size_t>(std::min<std::int64_t>(
        kMaxGroups, std::max<std::int64_t>(1, common::div_up(total, static_cast<std::int64_t>(kWg)))));
    const auto* in_ptr = static_cast<const std::uint16_t*>(gate_up.data);
    auto* out_ptr      = static_cast<std::uint16_t*>(out.data);
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
            const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
            for (std::int64_t i = start; i < total; i += stride) {
                const std::int64_t col = i / width;
                const std::int64_t j   = i + col * width;
                out_ptr[i]             = eval_swiglu_bf16(in_ptr[j], in_ptr[j + width]);
            }
        });
}

} // namespace ninfer::ops
