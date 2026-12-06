#pragma once

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/context_kv_materialize.h"
#include "ninfer/ops/ragged.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::dflash2 {

inline constexpr std::size_t kContextLayers = 5;

struct ContextMaterializeProfile {
    std::int32_t hidden_size = 2048;
    std::int32_t head_dim    = 128;
    std::int32_t kv_heads    = 2;
    std::uint32_t capacity   = 2048;
    QType weight_type        = QType::Q8_G32_FP16;
    float epsilon            = 1e-6f;
    float theta              = 1e7f;
};

struct ContextLayerView {
    Weight key_weight;
    Weight value_weight;
    Tensor key_norm_weight;
    CyclicKVCacheLayerView cache;
};

[[nodiscard]] std::size_t context_kv_materialize_workspace_capacity_bytes(
    const ContextMaterializeProfile& profile, std::int32_t batch_size, std::int32_t min_width,
    std::int32_t max_width);

[[nodiscard]] std::size_t context_kv_materialize_workspace_capacity_bytes(
    const ContextMaterializeProfile& profile, std::int32_t min_tokens, std::int32_t max_tokens,
    std::int32_t min_segments, std::int32_t max_segments);

/**
 * Fused 5-layer DFlash2 context KV materializer (batched decode commit form).
 *
 * Supports Q8_G32_FP16 RowSplit, FP8_E4M3FN_ROW_BF16, FP8_E4M3FN_ROW_FP32, and BF16 Contiguous
 * key/value weights. For each layer l, row b, and column i < counts[b]:
 *   k_raw = W_k^l @ context[:, i, b]    (FP32 accumulation, no BF16 boundary before RMSNorm)
 *   k_norm = plain_head_rmsnorm(k_raw, key_norm^l, eps)
 *   K_ctx[slot] = BF16(rope_1d_split_half(k_norm, positions[i, b], theta))
 *   v_raw = W_v^l @ context[:, i, b]
 *   V_ctx[slot] = FP16_RNE(BF16_RNE(v_raw))
 * where slot = positions[i, b] % capacity.
 */
void context_kv_materialize(
    const Tensor& context, const Tensor& positions, const Tensor& counts,
    const std::array<ContextLayerView, kContextLayers>& layers,
    const ContextMaterializeProfile& profile, ops::ContextKVMaterializeExecutionEnvelope envelope,
    MemoryArena& workspace, CudaExecutionView execution);

/**
 * Fused 5-layer DFlash2 context KV materializer (packed ragged prefill form).
 */
void context_kv_materialize(
    const Tensor& context, const ops::RaggedSequenceView& ragged, const Tensor& positions,
    const std::array<ContextLayerView, kContextLayers>& layers,
    const ContextMaterializeProfile& profile, MemoryArena& workspace, CudaExecutionView execution);

/**
 * Fused feature projection + plain RMSNorm (c_t = plain_rmsnorm(W_fc @ s_t, context_norm, eps)).
 *
 * features     : BF16 [num_taps * H, M]  (e.g. [10240, M])
 * fc_weight    : Weight [H, num_taps * H] (Q8_G32_FP16, FP8_E4M3FN_ROW_*, or BF16)
 * context_norm : BF16 [H]
 * output       : BF16 [H, M]
 */
void project_and_norm_features(const Tensor& features, const Weight& fc_weight,
                               const Tensor& context_norm, float eps, Tensor& output,
                               MemoryArena& workspace, CudaExecutionView execution);

/**
 * Copies a single target layer's [H, M] BF16 hidden state into slot `slot_index` of
 * concatenated feature buffer [num_slots * H, M] with PDL chaining.
 */
void capture_target_feature_slot(const Tensor& layer_hidden, std::int32_t slot_index,
                                 Tensor& feature_buffer, CudaExecutionView execution);

/**
 * Computes the 4-stream Hyper-Connection mean (0.25 * sum_{s=0..3} residual[h, s, m]) into
 * output [H, M] (contiguous or strided slice of a concatenated feature buffer).
 */
void hc_stream_mean(const Tensor& residual, Tensor& output, CudaExecutionView execution);

} // namespace ninfer::ops::dflash2
