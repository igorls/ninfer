#pragma once

#include "core/weight.h"
#include "core/tensor.h"
#include "ops/linear/topk/linear_topk_workspace.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void linear_topk_q8_launch(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                           const LinearTopKWorkspace& workspace, cudaStream_t stream);
void linear_topk_q8_m64_launch(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                               const LinearTopKWorkspace& workspace, cudaStream_t stream);
void linear_topk_fp8_launch(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                            const LinearTopKWorkspace& workspace, cudaStream_t stream,
                            std::int32_t grid_groups = -1);
void linear_topk_fp8_m64_launch(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                                const LinearTopKWorkspace& workspace, cudaStream_t stream,
                                std::int32_t grid_groups = -1);
void linear_topk_fp8_shortlist_tail_launch(const Tensor& hidden, const Weight& head,
                                           std::int32_t prefix_rows, const Tensor& tail_ids,
                                           std::int32_t valid_rows, std::int32_t steps_per_row,
                                           std::int32_t prefix_groups,
                                           const LinearTopKWorkspace& workspace,
                                           cudaStream_t stream);
void linear_topk_bf16_launch(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                             const LinearTopKWorkspace& workspace, cudaStream_t stream);
void linear_topk_q4_launch(const Tensor& hidden, const Weight& head,
                           const Tensor& row_to_global_ids, const LinearTopKWorkspace& workspace,
                           cudaStream_t stream);
void linear_topk_q4_m64_launch(const Tensor& hidden, const Weight& head,
                               const Tensor& row_to_global_ids,
                               const LinearTopKWorkspace& workspace, cudaStream_t stream);
void linear_topk_merge_launch(const LinearTopKWorkspace& workspace, Tensor& candidate_ids,
                              Tensor& candidate_scores, cudaStream_t stream);
// Writes zeros with a kernel (no memset node), keeping graph sections switchable.
void linear_topk_zero_keys_launch(Tensor& keys, cudaStream_t stream);

} // namespace ninfer::ops::detail
