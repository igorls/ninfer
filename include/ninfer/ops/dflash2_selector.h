#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/sampling.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::dflash2 {

inline constexpr std::int32_t kSelectorRank = 256;
inline constexpr std::int32_t kSelectorTopK = 16;
inline constexpr std::int32_t kMinDraftSteps = 1;
inline constexpr std::int32_t kMaxDraftSteps = 15;

[[nodiscard]] std::size_t candidate_selector_workspace_capacity_bytes(
    std::int32_t min_steps, std::int32_t max_steps, std::int32_t min_batch,
    std::int32_t max_batch);

/**
 * PRO 6000-tuned Blackwell rank-256 / top-16 conditional candidate path selector for DFlash2.
 *
 * Supports BOTH BF16 Contiguous AND Q8_G32_FP16 RowSplit Weight codebooks of shape [V, 256].
 *
 * Starting from predecessor = anchors[b], for step i in [0, K):
 *
 *   edge[c] = unary_scores[c, i, b]
 *           + sum_{r=0..255} W_pred[predecessor, r] * projected_hidden[r, i, b]
 *                          * W_succ[candidate_ids[c, i, b], r]
 *
 *   - Greedy (configs[b].temperature <= 0): lowest candidate rank attaining max(edge),
 *     exact one-hot proposal_q, confidence = 1 / sum_c exp(edge[c] - max).
 *   - Stochastic (configs[b].temperature > 0): FP32 softmax of edge / temperature,
 *     confidence = 1 / sum_c exp((edge[c] - max) / temperature), draw via counter-based RNG
 *     (configs[b].seed, base_positions[b] + i, kSamplePurposeDFlash2Proposal).
 *   - drafts[i, b] = candidate_ids[selected, i, b]; predecessor = drafts[i, b].
 *   - Inactive rows (live_rows non-empty and live_rows[b] == 0): read no operands/configs
 *     and write exact 0 to drafts, proposal_q, and confidence.
 *
 * Layouts (contiguous, on execution.device()):
 *   candidate_ids    : I32 [16, K, B]
 *   unary_scores     : FP32 [16, K, B]
 *   projected_hidden : BF16 [256, K, B]
 *   anchors          : I32 [B]
 *   base_positions   : I32 [B]
 *   configs          : Device SamplingConfig[B]
 *   drafts           : I32 [K, B]
 *   proposal_q       : FP32 [16, K, B]
 *   confidence       : optional (empty or FP32 [K, B])
 *   live_rows        : optional (empty or I32 [B] with 0/1)
 */
void candidate_selector(const Tensor& candidate_ids, const Tensor& unary_scores,
                        const Tensor& projected_hidden, const Tensor& anchors,
                        const Weight& predecessor_codebook, const Weight& successor_codebook,
                        std::int32_t token_domain, const Tensor& base_positions,
                        const SamplingConfig* configs, Tensor& drafts, Tensor& proposal_q,
                        Tensor& confidence, const Tensor& live_rows, MemoryArena& workspace,
                        CudaExecutionView execution);

// Convenience overload for BF16 Tensor codebooks [256, V] (same math contract as Weight form).
void candidate_selector(const Tensor& candidate_ids, const Tensor& unary_scores,
                        const Tensor& projected_hidden, const Tensor& anchors,
                        const Tensor& predecessor_codebook, const Tensor& successor_codebook,
                        std::int32_t token_domain, const Tensor& base_positions,
                        const SamplingConfig* configs, Tensor& drafts, Tensor& proposal_q,
                        Tensor& confidence, const Tensor& live_rows, MemoryArena& workspace,
                        CudaExecutionView execution);

/**
 * Policy for CUDA-graph-capturable hybrid assist combining DFlash2 proposals with
 * deterministic prompt-copy (--lookup-draft) matches.
 */
enum class LookupAssistMode : std::uint8_t {
    Disabled                 = 0,
    FallbackWhenLowConfidence = 1, // Replace suffix from first step with confidence < threshold
    PreferLookupWhenMatched   = 2, // Use lookup prefix [0..lookup_len) whenever lookup_len > 0
};

/**
 * Zero-host-sync GPU splice of prompt-copy (--lookup-draft) tokens into DFlash2 proposal buffers.
 *
 * When a row b receives a lookup token at step i (according to mode, lookup_lengths[b], and
 * confidence_threshold):
 *   - drafts[i, b]           = lookup_ids[i, b]
 *   - candidate_ids[0, i, b] = lookup_ids[i, b]
 *   - proposal_q[0, i, b]    = 1.0f; proposal_q[1..15, i, b] = 0.0f  (exact point mass!)
 *   - confidence[i, b]       = 1.0f  (if confidence tensor is non-empty)
 *
 * Because proposal_q is updated to the exact one-hot distribution on lookup_ids[i, b],
 * downstream target speculative acceptance remains 100% mathematically lossless for both
 * greedy and positive-temperature sampling.
 */
void merge_lookup_proposals(const Tensor& lookup_ids, const Tensor& lookup_lengths,
                            const Tensor& live_rows, LookupAssistMode mode,
                            float confidence_threshold, Tensor& candidate_ids, Tensor& drafts,
                            Tensor& proposal_q, Tensor& confidence, CudaExecutionView execution);

} // namespace ninfer::ops::dflash2
