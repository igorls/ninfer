#pragma once

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "models/qwen4_exp/dflash2/config.h"
#include "ninfer/ops/context_bucket.h"
#include "ninfer/ops/context_kv_materialize.h"
#include "ninfer/ops/dflash2.h"
#include "ninfer/ops/ragged.h"
#include "ninfer/ops/sampling.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace ninfer::models::qwen4_exp::dflash2 {

struct DrafterConvWeights {
    Tensor base_kernel;       // BF16 [H, 2, 2]
    Weight kernel_projection; // [4 * (H/16), H] (BF16, FP8, or Q8)
};

struct DrafterLayerWeights {
    Tensor input_norm;          // BF16 [H]
    Tensor post_attention_norm; // BF16 [H]
    Tensor query_norm;          // BF16 [D]
    Tensor key_norm;            // BF16 [D]

    Weight qkv_weight;          // [(Hq + 2*Hkv)*D, H] (Q8, FP8, or BF16)
    Weight context_key;         // [Hkv*D, H] (shares physical storage with qkv k slice or standalone)
    Weight context_value;       // [Hkv*D, H] (shares physical storage with qkv v slice or standalone)
    Weight output_weight;       // [H, Hq*D]
    Weight gate_up_weight;      // [2*I, H]
    Weight down_weight;         // [H, I]

    DrafterConvWeights attention_conv;
    DrafterConvWeights mlp_conv;
};

struct DrafterWeights {
    Weight embedding;                  // Shared with Main text/token_embedding [V, H]
    Weight feature_projection;         // [H, num_taps * H] (e.g. [2048, 10240])
    Tensor context_norm;               // BF16 [H]
    Tensor final_norm;                 // BF16 [H]
    Weight output_head;                // Shared with Main text/output_head [V, H] or proposal/head
    Weight selector_hidden_projection; // [256, H]
    Weight predecessor_codebook;       // [V, 256] (Q8_G32_FP16 or BF16)
    Weight successor_codebook;         // [V, 256] (Q8_G32_FP16 or BF16)
    std::vector<DrafterLayerWeights> layers;
    std::uint32_t public_tokens = 248320;
};

struct DrafterProfile {
    DrafterConfig config;
    QType context_weight_qtype = QType::Q8_G32_FP16;
    QType head_qtype           = QType::BF16;
    std::int32_t head_rows     = 248320;
    std::int32_t head_cols     = 2048;
};

/**
 * Per-step inputs for a single CUDA-graph-capturable 1-pass DFlash2 proposal step.
 * All tensors live on the execution device; anchors/frontiers/valid_columns/live_rows/offsets
 * are read on device during CUDA graph replay.
 */
struct DraftStepInputs {
    Tensor anchors;       // Device I32 [B]
    Tensor frontiers;     // Device I32 [B] (committed target token frontier F)
    Tensor valid_columns; // Device I32 [B] (W for live rows, 0 for inactive rows)
    Tensor live_rows;     // Device I32 [B] (1 for live rows, 0 for inactive rows)
    const ops::SamplingConfig* sampling = nullptr; // Device SamplingConfig[B]
    ops::ContextBucket bucket           = ops::ContextBucket::K2;
    std::array<ConstCyclicKVCacheLayerView, ops::dflash2::kContextLayers> context_layers;
};

/**
 * Pre-allocated device outputs written by Qwen4DFlash2Drafter::propose().
 */
struct DraftStepOutputs {
    Tensor ids;           // Device I32 [W, B]       (anchor + K mask tokens)
    Tensor positions;     // Device I32 [W, B]       ([F, F+1, ..., F+K])
    Tensor drafts;        // Device I32 [K, B]       (proposed K tokens)
    Tensor candidate_ids; // Device I32 [16, K, B]   (top-16 candidate IDs per step)
    Tensor proposal_q;    // Device FP32 [16, K, B]  (conditional proposal distribution q)
    Tensor confidences;   // Device FP32 [K, B]      (optional: empty or [K, B])
};

/**
 * Optional zero-host-sync hybrid hook connecting NInfer's existing --lookup-draft
 * prompt-copy path to the DFlash2 drafter inside the same CUDA Graph!
 */
struct LookupAssistInputs {
    Tensor lookup_ids;     // Device I32 [K, B]
    Tensor lookup_lengths; // Device I32 [B]
    ops::dflash2::LookupAssistMode mode = ops::dflash2::LookupAssistMode::Disabled;
    float confidence_threshold          = 0.5f;
};

/**
 * Optional head top-16 override (e.g., to plug in an FP8 full head, Q4 optimized head,
 * or 32K shortlist head). When empty, Qwen4DFlash2Drafter invokes ops::linear_topk directly.
 */
using HeadTopKCallback = std::function<void(const Tensor& tail_hidden, std::int32_t public_tokens,
                                            Tensor& candidate_ids, Tensor& unary_scores,
                                            MemoryArena& workspace, CudaExecutionView cuda)>;

/**
 * Self-contained, zero-allocation, CUDA-graph-capturable Causal DFlash2 (K=7) Drafter
 * for Qwen4-35B-A3B on RTX PRO 6000 Blackwell (96 GB, 188 SMs, Resident Device PLE)
 * and RTX 5090 (170 SMs).
 *
 * Scales cleanly from B=1..8 through C=32 with zero host synchronization inside the draft graph.
 */
class Qwen4DFlash2Drafter {
public:
    Qwen4DFlash2Drafter(DrafterProfile profile, DrafterWeights weights);

    [[nodiscard]] const DrafterProfile& profile() const noexcept { return profile_; }
    [[nodiscard]] const DrafterConfig& config() const noexcept { return profile_.config; }
    [[nodiscard]] const DrafterWeights& weights() const noexcept { return weights_; }

    // Peak transient workspace required by propose() for all batch sizes in [1, max_batch].
    [[nodiscard]] static std::size_t workspace_capacity_bytes(
        const DrafterProfile& profile, int width, int max_batch, std::uint32_t max_context,
        int multiprocessor_count = 188, bool use_external_head = false);

    // Peak transient workspace required by append_context() (batched decode + ragged prefill).
    [[nodiscard]] static std::size_t context_workspace_capacity_bytes(
        const DrafterProfile& profile, int max_batch, int prefill_chunk, int draft_tokens);

    // Cyclic KV ring bytes per request state image (10 MiB for Qwen4-35B-A3B-Dflash2).
    [[nodiscard]] static std::size_t state_image_bytes(const DrafterConfig& config) noexcept {
        return config.cyclic_kv_state_bytes();
    }

    // CUDA Graph replay compatibility profile for the 5 sliding-window attention layers.
    [[nodiscard]] ops::OpGraphProfile attention_graph_profile(
        ops::ContextBucket bucket, int batch, int width, int multiprocessor_count = 188) const;

    // Captures a target layer's attention_hc mixed hidden state [H, M] into the DFlash2
    // concatenated feature buffer [num_taps * H, M] if target_layer_idx is a capture boundary.
    void capture_feature(std::uint32_t target_layer_idx, const Tensor& attention_hc_input,
                         Tensor& feature_buffer, CudaExecutionView cuda) const;

    // Materializes committed target features [num_taps * H, C, B] into all 5 cyclic KV rings
    // (batched decode commit path; CUDA-graph-capturable!).
    void append_context(const Tensor& features, const Tensor& positions, const Tensor& counts,
                        const std::array<CyclicKVCacheLayerView, ops::dflash2::kContextLayers>& dst,
                        ops::ContextKVMaterializeExecutionEnvelope envelope, MemoryArena& workspace,
                        CudaExecutionView cuda) const;

    // Materializes packed ragged prefill target features [num_taps * H, N] into all 5 cyclic KV rings.
    void append_context(const Tensor& features, const ops::RaggedSequenceView& ragged,
                        const Tensor& positions,
                        const std::array<CyclicKVCacheLayerView, ops::dflash2::kContextLayers>& dst,
                        MemoryArena& workspace, CudaExecutionView cuda) const;

    // Executes a complete 1-pass parallel 5-layer Causal DFlash2 proposal step (W = K + 1,
    // default K = 7) with optional lookup-draft hybrid assist and optional head callback.
    // Zero host sync, zero device allocations, 100% CUDA-graph-capturable!
    void propose(const DraftStepInputs& inputs, DraftStepOutputs& outputs,
                 const LookupAssistInputs* lookup_assist, MemoryArena& workspace,
                 CudaExecutionView cuda, const HeadTopKCallback& head_override = {}) const;

private:
    DrafterProfile profile_;
    DrafterWeights weights_;
};

} // namespace ninfer::models::qwen4_exp::dflash2
