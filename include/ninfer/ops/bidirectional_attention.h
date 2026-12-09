#pragma once

#include "ninfer/ops/attention_geometry.h"
#include "ninfer/ops/ragged.h"

#include "core/device.h"
#include "core/memory.h"
#include "core/tensor.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// Sentinel half_window requesting unmasked bidirectional attention within each segment.
inline constexpr std::int32_t kBidirectionalFullWindow = -1;

/**
 * Opaque on-device tile schedule prepared once per (geometry, max_tokens, max_segments) and
 * reused across all layers sharing that geometry within one forward pass or CUDA Graph.
 *
 * `storage` is a caller-owned, 16-byte-aligned device span with byte size at least
 * bidirectional_attention_plan_bytes(geometry, max_tokens, max_segments).
 */
struct BidirectionalAttentionPlan {
    AttentionHeadGeometry geometry;
    std::int32_t max_tokens   = 0;
    std::int32_t max_segments = 0;
    MemorySpan storage;
};

/**
 * Exact byte capacity required for BidirectionalAttentionPlan::storage for a fixed
 * (geometry, max_tokens, max_segments) envelope.
 *
 * Registered profiles:
 *   - D = 256, Hq = 4, Hkv = 2 (SWA)
 *   - D = 512, Hq = 4, Hkv = 1 (Full)
 *
 * Invalid geometry or non-positive capacities (or max_segments > max_tokens) throw.
 */
[[nodiscard]] std::size_t
bidirectional_attention_plan_bytes(AttentionHeadGeometry geometry, std::int32_t max_tokens,
                                   std::int32_t max_segments);

/**
 * Populate an opaque on-device tile schedule from DeviceRaggedBatch metadata.
 *
 * Reads batch.cu_seqlens, batch.num_seqs (*S_real), and batch.total_tokens (*T_real) on
 * execution.stream() with zero host readback. Safe to capture once at CUDA Graph entry for each
 * distinct attention geometry (e.g. once for D=256 SWA and once for D=512 Full) and reuse across
 * all layers of that geometry.
 *
 * Writes only plan.storage; preserves all batch tensors. `plan.storage` must belong to
 * execution.device(), be 16-byte aligned, have sufficient capacity, and not overlap batch tensors.
 * Requires batch.max_segments() == plan.max_segments(). No workspace or persistent state.
 */
void prepare_bidirectional_attention_plan(const DeviceRaggedBatch& batch,
                                          BidirectionalAttentionPlan& plan,
                                          CudaExecutionView execution);

/**
 * Bidirectional (non-causal) varlen grouped-query softmax attention with optional symmetric
 * sliding window.
 *
 * For each live query column q in segment s = [seg_begin, seg_end) (0 <= s < S_real) and
 * query head h in [0, Hq), with KV head kvh = floor(h / (Hq / Hkv)):
 *
 *   Visible key set J(q):
 *     - half_window < 0 (kBidirectionalFullWindow): k in [seg_begin, seg_end)
 *     - half_window >= 0 (symmetric SWA):           k in [seg_begin, seg_end) with
 *                                                   |q - k| <= half_window
 *                                                   (inclusive: up to 2*half_window + 1 keys;
 *                                                    half_window=512 => 1,025 keys total)
 *   score[k]    = scale * dot(Q[:, h, q], K[:, kvh, k])
 *   out[:,h,q]  = RN_BF16(sum_{k in J(q)} softmax(score)[k] * V[:, kvh, k]).
 *
 * No logit softcap is applied. Softmax and dot products accumulate in FP32; the only public
 * rounding boundary is the final BF16 store of `out`.
 *
 * Registered profiles:
 *   - D = 256, Hq = 4, Hkv = 2: symmetric SWA (half_window >= 0, e.g. 512) or full (-1)
 *   - D = 512, Hq = 4, Hkv = 1: full bidirectional (half_window = -1) or symmetric SWA (>= 0)
 *
 * Operands:
 *   - q, out: contiguous, 16-byte-aligned Device BF16 [D, Hq, T_cap]
 *   - k, v:   contiguous, 16-byte-aligned Device BF16 [D, Hkv, T_cap]
 *   - plan:   populated by prepare_bidirectional_attention_plan() on the same stream for
 *             matching (geometry, max_tokens == T_cap).
 *   - scale:  positive, finite float (GemmaEmbedding2 supplies 1.0f, NOT 1/sqrt(D)).
 *   - half_window: kBidirectionalFullWindow (-1) or nonnegative integer.
 *
 * Write domain & aliasing:
 *   - Live columns q in [0, T_real) (covered by cu_seqlens[0..S_real]) are completely written.
 *   - Inert tail columns q in [T_real, T_cap) are never read as queries or keys and remain
 *     untouched in `out` (bit-exact preserved).
 *   - `out` must not overlap q, k, v, or plan.storage. Read-only inputs are preserved.
 *   - Uses no transient workspace or hidden device allocation beyond plan.storage.
 *   - Fully CUDA Graph capturable with zero host readbacks or graph parameter updates.
 */
void bidirectional_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                             const BidirectionalAttentionPlan& plan, float scale,
                             std::int32_t half_window, Tensor& out, CudaExecutionView execution);

} // namespace ninfer::ops
