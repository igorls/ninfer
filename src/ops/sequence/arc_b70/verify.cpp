#include "core/sycl_interop.h"
#include "ninfer/ops/sequence.h"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/math.h"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

void prepare_verify(const Tensor& anchors, const Tensor& drafts, const Tensor& current_extents,
                    Tensor& verify_ids, const Tensor* base_positions, Tensor* positions,
                    CudaExecutionView execution) {
    const char* op    = positions ? "prepare_verify_inputs" : "prepare_verify_ids";
    const int width   = verify_ids.ne[0];
    const int batch   = verify_ids.ne[1];
    const int steps   = drafts.ne[0];
    const auto device = execution.device();
    if (width < 2 || steps < 1 || batch < 1) {
        throw std::invalid_argument(std::string(op) + ": invalid verification geometry");
    }
    common::operand::tensor(anchors, DType::I32, {batch}, 4, op, "anchors", device);
    common::operand::strided_tensor(drafts, DType::I32, {steps, batch}, 4, op, "drafts", device);
    common::operand::tensor(current_extents, DType::I32, {batch}, 4, op, "current_extents", device);
    common::operand::tensor(verify_ids, DType::I32, {width, batch}, 4, op, "verify_ids", device);
    if (positions) {
        common::operand::tensor(*base_positions, DType::I32, {batch}, 4, op, "base_positions",
                                device);
        common::operand::tensor(*positions, DType::I32, {width, batch}, 4, op, "positions", device);
    }

    const auto* anchors_ptr = static_cast<const std::int32_t*>(anchors.data);
    const auto* drafts_ptr  = static_cast<const std::int32_t*>(drafts.data);
    const auto* base_ptr    = base_positions ? static_cast<const std::int32_t*>(base_positions->data)
                                             : nullptr;
    const auto* ext_ptr     = static_cast<const std::int32_t*>(current_extents.data);
    auto* ids_ptr           = static_cast<std::int32_t*>(verify_ids.data);
    auto* pos_ptr           = positions ? static_cast<std::int32_t*>(positions->data) : nullptr;
    const int max_extent    = std::min(width - 1, steps);
    const std::int64_t d_col = drafts.nb[0] / 4;
    const std::int64_t d_row = drafts.nb[1] / 4;

    constexpr int kBlock        = 16;
    const int blocks_per_row    = common::div_up(width, kBlock);
    const std::size_t num_groups = static_cast<std::size_t>(batch) * blocks_per_row;

    sycl::queue& q = sycl_detail::queue_from(execution);
    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_groups * kBlock), sycl::range<1>(kBlock)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int gid   = static_cast<int>(item.get_group_linear_id());
            const int row   = gid / blocks_per_row;
            const int tile  = gid - row * blocks_per_row;
            const int j     = tile * kBlock + static_cast<int>(item.get_local_linear_id());
            if (j >= width) return;
            const int raw_ext = ext_ptr[row];
            const int clamped = raw_ext < 0 ? 0 : (raw_ext > max_extent ? max_extent : raw_ext);
            const auto index  = static_cast<std::int64_t>(row) * width + j;
            ids_ptr[index] =
                (j > 0 && j <= clamped)
                    ? drafts_ptr[static_cast<std::int64_t>(row) * d_row + (j - 1) * d_col]
                    : anchors_ptr[row];
            if (pos_ptr) {
                pos_ptr[index] = base_ptr[row] + (j < clamped ? j : clamped);
            }
        });
}

} // namespace

void prepare_verify_inputs(const Tensor& anchors, const Tensor& drafts,
                           const Tensor& base_positions, const Tensor& current_extents,
                           Tensor& verify_ids, Tensor& positions, CudaExecutionView execution) {
    prepare_verify(anchors, drafts, current_extents, verify_ids, &base_positions, &positions,
                   execution);
}

void prepare_verify_ids(const Tensor& anchors, const Tensor& drafts, const Tensor& current_extents,
                        Tensor& verify_ids, CudaExecutionView execution) {
    prepare_verify(anchors, drafts, current_extents, verify_ids, nullptr, nullptr, execution);
}

} // namespace ninfer::ops
