#pragma once

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/device.h"
#include "core/tensor.h"
#include "ninfer/ops/attention_geometry.h"
#include "ninfer/ops/context_bucket.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::dflash2 {

/**
 * Returns the CUDA-graph-capturable execution profile for causal (or symmetric)
 * sliding-window GQA. Equal profiles permit graph replay with updated Device
 * positions, valid_columns, and cyclic state record offsets.
 */
[[nodiscard]] OpGraphProfile causal_sliding_window_attention_graph_profile(
    AttentionHeadGeometry geometry, std::uint32_t window, ContextBucket bucket,
    std::int32_t batch_size, std::int32_t tokens, bool causal = true,
    std::int32_t multiprocessor_count = 188);

/**
 * Transient workspace capacity covering the inclusive bucket and token-width
 * envelope at the exact batch size.
 */
[[nodiscard]] std::size_t causal_sliding_window_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, std::uint32_t window, ContextBucketRange buckets,
    std::int32_t batch_size, std::int32_t min_tokens, std::int32_t max_tokens,
    bool causal = true, std::int32_t multiprocessor_count = 188);

/**
 * PRO 6000-tuned Blackwell FlashAttention-2 Split-K sliding-window GQA for DFlash2.
 *
 * Primary Qwen4-35B-A3B-Dflash2 geometry: D = 128, Hq = 16, Hkv = 2 (G = 8),
 * window = 2048, scale = 1 / sqrt(128), W in [1, 16] (default W = 8), B >= 1 (tested B = 1..32),
 * cyclic KV cache with BF16 K and FP16 V (capacity >= window). Also supports other
 * D = 128 GQA ratios G in {1, 2, 4, 8}.
 *
 * Mask semantics for live query column i in [0, valid_columns[b]) at p_i = positions[i, b]
 * with context frontier L = positions[0, b]:
 *   - Context key at p_j in [max(0, L - window), L) (physical slot p_j % context.capacity):
 *     visible iff (p_i - p_j) < window (and p_j <= p_i).
 *   - Temporary query key at j in [0, valid_columns[b]):
 *     if causal: visible iff j <= i and (p_i - p_j) < window;
 *     if !causal (symmetric): visible iff |p_i - p_j| < window.
 *   - Inactive columns i >= valid_columns[b] write exact 0.0 BF16 without reading context KV.
 *
 * Layouts (contiguous, 16-byte aligned, on execution.device()):
 *   q, out        : BF16 [D, Hq, W, B]
 *   query_k, _v   : BF16 [D, Hkv, W, B]
 *   positions     : Device I32 [W, B]
 *   valid_columns : Device I32 [B]  (each entry in [0, W])
 */
void causal_sliding_window_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                                     const Tensor& positions, const Tensor& valid_columns,
                                     AttentionHeadGeometry geometry, std::uint32_t window,
                                     float scale, const ConstCyclicKVCacheLayerView& context,
                                     ContextBucket bucket, MemoryArena& workspace, Tensor& out,
                                     CudaExecutionView execution, bool causal = true);

} // namespace ninfer::ops::dflash2
