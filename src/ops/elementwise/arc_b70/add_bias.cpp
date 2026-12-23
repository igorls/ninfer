#include "ninfer/ops/add_bias.h"

#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/math.h"
#include "ops/elementwise/arc_b70/bf16_vec.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

namespace elem = arc_b70::elementwise;

} // namespace

void add_bias(const Tensor& bias, Tensor& x, CudaExecutionView execution) {
    if (bias.dtype != DType::BF16 || x.dtype != DType::BF16) {
        throw std::invalid_argument("add_bias: bias/x must be BF16");
    }
    const std::int64_t n = common::operand::numel(x, "add_bias");
    (void)common::operand::numel(bias, "add_bias");
    if (bias.ne[0] != x.ne[0] || bias.ne[1] != 1 || bias.ne[2] != 1 || bias.ne[3] != 1) {
        throw std::invalid_argument("add_bias: bias must have shape [x.ne[0]]");
    }
    if (n == 0) { return; }
    if (bias.device != execution.device() || x.device != execution.device()) {
        throw std::invalid_argument("add_bias: operands must belong to the execution device");
    }
    if (!bias.is_contiguous() || !x.is_contiguous()) {
        throw std::invalid_argument("add_bias: bias/x must be contiguous");
    }
    if (bias.data == nullptr || x.data == nullptr) {
        throw std::invalid_argument("add_bias: bias/x data must be non-null");
    }
    common::operand::disjoint(common::operand::range(bias, "add_bias"),
                              common::operand::range(x, "add_bias"), "add_bias");

    auto& q = sycl_detail::queue_from(execution);
    const std::int32_t d    = x.ne[0];
    const std::int64_t rows = n / d;
    constexpr std::size_t kWg = 256;
    constexpr std::int64_t kMaxGroups = 16384;

    if ((d % 8) == 0 && common::operand::aligned(bias.data, 16) &&
        common::operand::aligned(x.data, 16)) {
        const std::int32_t packs = d / 8;
        const auto* b_ptr        = static_cast<const sycl::uint4*>(bias.data);
        auto* x_ptr              = static_cast<sycl::uint4*>(x.data);
        if (rows >= 16) {
            constexpr std::int64_t kRowsPerGroup = 4;
            const std::size_t gx = static_cast<std::size_t>(
                common::div_up(static_cast<std::int64_t>(packs), static_cast<std::int64_t>(kWg)));
            const std::size_t gy = static_cast<std::size_t>(
                std::min<std::int64_t>(4096, common::div_up(rows, kRowsPerGroup)));
            q.parallel_for(
                sycl::nd_range<2>({gy, gx * kWg}, {1, kWg}),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::int32_t pack = static_cast<std::int32_t>(item.get_global_id(1));
                    if (pack >= packs) { return; }
                    const sycl::uint4 bv = b_ptr[pack];
                    const std::int64_t row_start  = static_cast<std::int64_t>(item.get_group(0)) * kRowsPerGroup;
                    const std::int64_t row_stride = static_cast<std::int64_t>(item.get_group_range(0)) * kRowsPerGroup;
                    for (std::int64_t base = row_start; base < rows; base += row_stride) {
#pragma unroll
                        for (std::int64_t r = 0; r < kRowsPerGroup; ++r) {
                            const std::int64_t row = base + r;
                            if (row >= rows) { break; }
                            const std::int64_t idx = row * packs + pack;
                            x_ptr[idx] = elem::add_bf16x8_bits(x_ptr[idx], bv);
                        }
                    }
                });
            return;
        }

        const std::int64_t total_packs = rows * packs;
        const std::size_t groups = static_cast<std::size_t>(std::min<std::int64_t>(
            kMaxGroups, std::max<std::int64_t>(1, common::div_up(total_packs, static_cast<std::int64_t>(kWg)))));
        q.parallel_for(
            sycl::nd_range<1>(groups * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
                const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
                for (std::int64_t idx = start; idx < total_packs; idx += stride) {
                    const std::int32_t p = static_cast<std::int32_t>(idx % packs);
                    x_ptr[idx] = elem::add_bf16x8_bits(x_ptr[idx], b_ptr[p]);
                }
            });
        return;
    }

    const std::size_t groups = static_cast<std::size_t>(std::min<std::int64_t>(
        kMaxGroups, std::max<std::int64_t>(1, common::div_up(n, static_cast<std::int64_t>(kWg)))));
    const auto* b_ptr = static_cast<const std::uint16_t*>(bias.data);
    auto* x_ptr       = static_cast<std::uint16_t*>(x.data);
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
            const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
            for (std::int64_t i = start; i < n; i += stride) {
                const float v = elem::bf16_bits_to_f32(x_ptr[i]) + elem::bf16_bits_to_f32(b_ptr[i % d]);
                x_ptr[i]      = elem::f32_to_bf16_rn_bits(v);
            }
        });
}

} // namespace ninfer::ops
