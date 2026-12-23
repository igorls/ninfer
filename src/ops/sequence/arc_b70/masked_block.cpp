#include "core/sycl_interop.h"
#include "ninfer/ops/sequence.h"
#include "ops/common/host/operands.h"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {

void prepare_masked_block(const Tensor& anchors, const Tensor& lengths, const Tensor& valid_columns,
                          std::int32_t mask_id, Tensor& ids, Tensor& positions,
                          CudaExecutionView execution) {
    const std::int32_t block_size = ids.ne[0];
    const std::int32_t batch_size = ids.ne[1];
    if (block_size < 1 || block_size > 16) {
        throw std::invalid_argument("prepare_masked_block: W must be 1..16");
    }
    if (batch_size < 1) {
        throw std::invalid_argument("prepare_masked_block: B must be positive");
    }
    if (mask_id < 0) {
        throw std::invalid_argument("prepare_masked_block: mask_id must be nonnegative");
    }
    common::operand::tensor(anchors, DType::I32, {batch_size}, 1, "prepare_masked_block", "anchors",
                            execution.device());
    common::operand::tensor(lengths, DType::I32, {batch_size}, 1, "prepare_masked_block", "lengths",
                            execution.device());
    common::operand::tensor(valid_columns, DType::I32, {batch_size}, 1, "prepare_masked_block",
                            "valid_columns", execution.device());
    common::operand::tensor(ids, DType::I32, {block_size, batch_size}, 1, "prepare_masked_block",
                            "ids", execution.device());
    common::operand::tensor(positions, DType::I32, {block_size, batch_size}, 1,
                            "prepare_masked_block", "positions", execution.device());
    const auto output          = common::operand::range(ids, "prepare_masked_block");
    const auto position_output = common::operand::range(positions, "prepare_masked_block");
    common::operand::disjoint(output, position_output, "prepare_masked_block");
    for (const auto* input : {&anchors, &lengths, &valid_columns}) {
        const auto range = common::operand::range(*input, "prepare_masked_block");
        common::operand::disjoint(output, range, "prepare_masked_block");
        common::operand::disjoint(position_output, range, "prepare_masked_block");
    }

    const auto* anchors_ptr = static_cast<const std::int32_t*>(anchors.data);
    const auto* lengths_ptr = static_cast<const std::int32_t*>(lengths.data);
    const auto* valid_ptr   = static_cast<const std::int32_t*>(valid_columns.data);
    auto* ids_ptr           = static_cast<std::int32_t*>(ids.data);
    auto* pos_ptr           = static_cast<std::int32_t*>(positions.data);

    constexpr int kBlock = 16; // W <= 16 maps 1-to-1 to a single Xe2 SG16
    sycl::queue& q       = sycl_detail::queue_from(execution);
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(batch_size) * kBlock),
                          sycl::range<1>(kBlock)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int i = static_cast<int>(item.get_local_linear_id());
            const int b = static_cast<int>(item.get_group_linear_id());
            if (i >= block_size) return;
            const auto offset = i + static_cast<std::int64_t>(block_size) * b;
            const int valid   = valid_ptr[b];
            if (valid == 0) {
                ids_ptr[offset] = 0;
                pos_ptr[offset] = 0;
                return;
            }
            ids_ptr[offset] = i == 0 ? anchors_ptr[b] : mask_id;
            const int tail  = i < (valid - 1) ? i : (valid - 1);
            pos_ptr[offset] = lengths_ptr[b] + tail;
        });
}

} // namespace ninfer::ops
