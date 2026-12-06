#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * Returns the caller-owned transient capacity required by linear_indexed_gather.
 * Registered profiles are contiguous BF16 and row-scaled FP8 (`FP8_E4M3FN_ROW_BF16`,
 * `FP8_E4M3FN_ROW_FP32`) `[N,2048]` and need no transient storage.
 */
[[nodiscard]] std::size_t linear_indexed_gather_workspace_capacity_bytes(QType qtype,
                                                                         std::int32_t head_rows,
                                                                         std::int32_t input_rows,
                                                                         std::int32_t candidates,
                                                                         std::int32_t tokens);

/**
 * @brief Gathers candidate rows of a BF16 or row-scaled FP8 head and dots each with every hidden column.
 *
 * @details `hidden` is contiguous BF16 `[2048,T]`. `head` is contiguous BF16 or row-scaled FP8 `[N,2048]`.
 * `candidate_ids` is contiguous I32, either `[C]` shared by every column or `[C,T]` with one
 * row list per column. `logits` is contiguous FP32 `[C,T]`. Dimension zero is stored fastest.
 * For candidate `c`, column `t`, and in-range id `v`, the ideal logit is
 *
 * @f[
 *   y_{c,t}=\sum_{k=0}^{2047}\mathrm{FP32}(head_{v,k})\,\mathrm{FP32}(hidden_{k,t}).
 * @f]
 *
 * An id outside `[0,N)` writes zero and does not read the weight. Inputs and the weight are
 * preserved. Logits are overwritten. The operands and the weight must not overlap the output.
 * The Op allocates nothing and is graph-capturable.
 */
void linear_indexed_gather(const Tensor& hidden, const Weight& head, const Tensor& candidate_ids,
                           Tensor& logits, MemoryArena& workspace, CudaExecutionView execution);

/**
 * Returns the caller-owned transient capacity for reducing gathered logits to a stable top 16.
 * `tokens` must be in `[1,65535]`.
 */
[[nodiscard]] std::size_t
linear_indexed_gather_topk_workspace_capacity_bytes(std::int32_t candidates, std::int32_t tokens);

/**
 * @brief Reduces gathered logits to a stable top 16 per column.
 *
 * @details `logits` is contiguous FP32 `[C,T]` and `candidate_ids` is contiguous I32, either `[C]`
 * or `[C,T]`. `top_ids` is contiguous I32 `[16,T]` and `top_scores` is contiguous FP32 `[16,T]`.
 * Rank is descending score, and exact ties keep the lower id. A negative id is dropped. Rows past
 * `C` are empty keys and decode as id `INT_MAX`. The reduction reuses the linear_topk merge, so
 * the launch allocates nothing of its own and is graph-capturable.
 */
void linear_indexed_gather_topk(const Tensor& logits, const Tensor& candidate_ids,
                                Tensor& top_ids, Tensor& top_scores, MemoryArena& workspace,
                                CudaExecutionView execution);

/**
 * Writes the winning gathered id and its probability over the finite shortlist rows.
 * `valid` is optional contiguous I32 `[T]`; a zero lane writes id 0 and confidence 0.
 * Negative candidate ids are padding and are excluded from the sum. Graph-capturable.
 */
void linear_indexed_gather_confidence(const Tensor& logits, const Tensor& candidate_ids,
                                      const Tensor& top_ids, const Tensor& top_scores,
                                      const Tensor* valid, Tensor& draft_ids, Tensor& confidences,
                                      CudaExecutionView execution);

/**
 * Fused single-pass greedy top-1 and shortlist probability reduction.
 * Computes the winning candidate id (highest logit, ties prefer lower id) and its softmax
 * probability over all non-negative candidate ids without workspace or top-16 sorting.
 * `valid` is optional contiguous I32 `[T]`; a zero lane writes id 0 and confidence 0.
 * Graph-capturable and allocates nothing.
 */
void linear_indexed_gather_greedy(const Tensor& logits, const Tensor& candidate_ids,
                                  const Tensor* valid, Tensor& draft_ids, Tensor& confidences,
                                  CudaExecutionView execution);

} // namespace ninfer::ops
