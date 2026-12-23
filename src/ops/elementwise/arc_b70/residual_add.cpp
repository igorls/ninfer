#include "ninfer/ops/residual_add.h"

#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/math.h"
#include "ops/elementwise/arc_b70/bf16_vec.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

namespace elem = arc_b70::elementwise;

std::int64_t numel_allow_zero(const Tensor& t) {
    std::int64_t total = 1;
    for (int d = 0; d < 4; ++d) {
        if (t.ne[d] < 0) {
            throw std::invalid_argument("residual_add: y/x dimensions must be nonnegative");
        }
        if (t.ne[d] == 0) { return 0; }
        if (total > std::numeric_limits<std::int64_t>::max() / t.ne[d]) {
            throw std::overflow_error("residual_add: tensor size overflows int64");
        }
        total *= t.ne[d];
    }
    return total;
}

} // namespace

void residual_add(const Tensor& y, Tensor& x, CudaExecutionView execution) {
    if (y.dtype != DType::BF16 || x.dtype != DType::BF16) {
        throw std::invalid_argument("residual_add: y/x must be BF16");
    }
    for (int d = 0; d < 4; ++d) {
        if (y.ne[d] != x.ne[d]) {
            throw std::invalid_argument("residual_add: y/x shapes must match");
        }
    }
    const std::int64_t n = numel_allow_zero(x);
    if (n == 0) { return; }
    if (y.device != execution.device() || x.device != execution.device()) {
        throw std::invalid_argument("residual_add: operands must belong to the execution device");
    }
    if (!y.is_contiguous() || !x.is_contiguous()) {
        throw std::invalid_argument("residual_add: y/x must be contiguous");
    }
    if (y.data == nullptr || x.data == nullptr) {
        throw std::invalid_argument("residual_add: y/x data must be non-null");
    }
    common::operand::disjoint(common::operand::range(y, "residual_add"),
                              common::operand::range(x, "residual_add"), "residual_add");

    auto& q = sycl_detail::queue_from(execution);
    constexpr std::size_t kWg = 256;
    constexpr std::int64_t kMaxGroups = 16384;

    const bool aligned16 =
        common::operand::aligned(y.data, 16) && common::operand::aligned(x.data, 16);
    if (aligned16 && (n % 8) == 0) {
        const std::int64_t packs = n / 8;
        const std::size_t groups = static_cast<std::size_t>(std::min<std::int64_t>(
            kMaxGroups, std::max<std::int64_t>(1, common::div_up(packs, static_cast<std::int64_t>(kWg)))));
        const auto* y_ptr = static_cast<const sycl::uint4*>(y.data);
        auto* x_ptr       = static_cast<sycl::uint4*>(x.data);
        q.parallel_for(
            sycl::nd_range<1>(groups * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
                const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
                for (std::int64_t i = start; i < packs; i += stride) {
                    x_ptr[i] = elem::add_bf16x8_bits(x_ptr[i], y_ptr[i]);
                }
            });
        return;
    }

    const std::size_t groups = static_cast<std::size_t>(std::min<std::int64_t>(
        kMaxGroups, std::max<std::int64_t>(1, common::div_up(n, static_cast<std::int64_t>(kWg)))));
    const auto* y_ptr = static_cast<const std::uint16_t*>(y.data);
    auto* x_ptr       = static_cast<std::uint16_t*>(x.data);
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
            const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
            for (std::int64_t i = start; i < n; i += stride) {
                const float r = elem::bf16_bits_to_f32(x_ptr[i]) + elem::bf16_bits_to_f32(y_ptr[i]);
                x_ptr[i]      = elem::f32_to_bf16_rn_bits(r);
            }
        });
}

} // namespace ninfer::ops
