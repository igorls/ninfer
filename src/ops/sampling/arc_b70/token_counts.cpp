#include "core/sycl_interop.h"
#include "ninfer/ops/sampling.h"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/math.h"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {

void increment_token_counts(const Tensor& token_ids, Tensor& token_counts,
                            CudaExecutionView execution) {
    if (token_ids.device != execution.device() || token_counts.device != execution.device()) {
        throw std::invalid_argument(
            "increment_token_counts: operands must belong to the execution device");
    }
    if (token_ids.dtype != DType::I32 || token_ids.ne[0] <= 0 || token_ids.ne[1] != 1 ||
        token_ids.ne[2] != 1 || token_ids.ne[3] != 1 || !token_ids.is_contiguous() ||
        token_ids.data == nullptr) {
        throw std::invalid_argument(
            "increment_token_counts: token_ids must be a contiguous non-empty I32 vector");
    }
    if (token_counts.dtype != DType::I32 || token_counts.ne[0] <= 0 || token_counts.ne[1] != 1 ||
        token_counts.ne[2] != 1 || token_counts.ne[3] != 1 || !token_counts.is_contiguous() ||
        token_counts.data == nullptr) {
        throw std::invalid_argument(
            "increment_token_counts: token_counts must be a contiguous non-empty I32 vector");
    }

    constexpr int kBlock = 256;
    const int count      = token_ids.ne[0];
    const auto* ids_ptr  = static_cast<const std::int32_t*>(token_ids.data);
    auto* counts_ptr     = static_cast<std::int32_t*>(token_counts.data);
    const auto global    = static_cast<std::size_t>(common::div_up(count, kBlock)) * kBlock;

    sycl::queue& q = sycl_detail::queue_from(execution);
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kBlock)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int idx = static_cast<int>(item.get_global_linear_id());
            if (idx < count) {
                sycl::atomic_ref<std::int32_t, sycl::memory_order::relaxed,
                                 sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(
                    counts_ptr[ids_ptr[idx]])
                    .fetch_add(1);
            }
        });
}

void increment_token_counts_batch(const Tensor& token_ids, const Tensor& valid_columns,
                                  const Tensor& slots, Tensor& token_counts,
                                  CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "increment_token_counts_batch";
    const int t = token_ids.ne[0], b = token_ids.ne[1], v = token_counts.ne[0],
              s = token_counts.ne[1];
    if (t <= 0 || b < 1 || v <= 0 || s <= 0) {
        throw std::invalid_argument("increment_token_counts_batch: invalid shape");
    }
    operand::tensor(token_ids, DType::I32, {t, b}, 4, op, "IDs", execution.device());
    operand::tensor(valid_columns, DType::I32, {b}, 4, op, "valid columns", execution.device());
    operand::tensor(slots, DType::I32, {b}, 4, op, "slots", execution.device());
    operand::slotted_tensor(token_counts, DType::I32, {v, s}, 1, 4, op, "counts",
                            execution.device());
    for (const auto* input : {&token_ids, &valid_columns, &slots}) {
        if (operand::overlaps(operand::blocks(token_counts, op), operand::range(*input, op))) {
            throw std::invalid_argument("increment_token_counts_batch: input/output alias");
        }
    }

    constexpr int kBlock        = 128;
    const auto* ids_ptr         = static_cast<const std::int32_t*>(token_ids.data);
    const auto* lengths_ptr     = static_cast<const std::int32_t*>(valid_columns.data);
    const auto* slots_ptr       = static_cast<const std::int32_t*>(slots.data);
    auto* counts_ptr            = static_cast<std::int32_t*>(token_counts.data);
    const std::int64_t s_stride = token_counts.nb[1] / 4;

    sycl::queue& q = sycl_detail::queue_from(execution);
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(b) * kBlock),
                          sycl::range<1>(kBlock)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int row = static_cast<int>(item.get_group_linear_id());
            const int tid = static_cast<int>(item.get_local_linear_id());
            const int n   = lengths_ptr[row];
            if (n <= 0) return;
            auto* dst = counts_ptr + static_cast<std::int64_t>(slots_ptr[row]) * s_stride;
            for (int col = tid; col < n; col += kBlock) {
                const int token = ids_ptr[static_cast<std::int64_t>(row) * t + col];
                sycl::atomic_ref<std::int32_t, sycl::memory_order::relaxed,
                                 sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(dst[token])
                    .fetch_add(1);
            }
        });
}

} // namespace ninfer::ops
