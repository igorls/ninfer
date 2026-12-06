#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void linear_indexed_gather_bf16_launch(const void* hidden, const void* weight, const void* ids,
                                       void* logits, std::int32_t head_rows, std::int32_t k,
                                       std::int32_t candidates, std::int32_t tokens,
                                       std::int32_t id_token_stride, cudaStream_t stream);

void linear_indexed_gather_fp8_launch(const void* hidden, const void* weight_codes,
                                      const void* row_scales, bool fp32_scales, const void* ids,
                                      void* logits, std::int32_t head_rows, std::int32_t k,
                                      std::int32_t candidates, std::int32_t tokens,
                                      std::int32_t id_token_stride, cudaStream_t stream);

// One sorted 16-key group per 16 candidate rows. Missing rows are key zero, which sorts below
// every finite score. The existing linear_topk merge reduces those groups.
void linear_indexed_gather_partial_keys_launch(const float* logits, const std::int32_t* ids,
                                               std::uint64_t* partial_keys,
                                               std::int32_t candidates, std::int32_t tokens,
                                               std::int32_t id_token_stride,
                                               std::int32_t groups, cudaStream_t stream);

// Writes the top-1 id and its shortlist probability. `valid` may be null.
void linear_indexed_gather_confidence_launch(const float* logits, const std::int32_t* ids,
                                             const std::int32_t* top_ids, const float* top_scores,
                                             const std::int32_t* valid, std::int32_t* draft_ids,
                                             float* confidences, std::int32_t candidates,
                                             std::int32_t tokens, std::int32_t id_token_stride,
                                             cudaStream_t stream);

// Single-pass fused top-1 argmax (exact lower-id tie-break) + online-LSE confidence.
void linear_indexed_gather_greedy_launch(const float* logits, const std::int32_t* ids,
                                         const std::int32_t* valid, std::int32_t* draft_ids,
                                         float* confidences, std::int32_t candidates,
                                         std::int32_t tokens, std::int32_t id_token_stride,
                                         cudaStream_t stream);

} // namespace ninfer::ops::detail
