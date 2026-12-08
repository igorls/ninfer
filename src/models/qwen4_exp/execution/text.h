#pragma once

#include "models/qwen4_exp/execution/qsa.h"

#include "models/qwen4_exp/execution/batch.h"
#include "models/qwen4_exp/execution/workspace.h"
#include "models/qwen4_exp/execution/parameters.h"
#include "models/qwen4_exp/overlays.h"
#include "models/qwen4_exp/state/state_image.h"
#include "models/qwen4_exp/state/kv_cache.h"
#include "models/common/moe/schedule.h"
#include "models/qwen4_exp/execution/route_trace.h"
#include "models/common/parallel_execution.h"
#include "core/memory.h"
#include "ninfer/ops/overlay.h"
#include "ninfer/types.h"

#include <span>

namespace ninfer::models::qwen4_exp::execution {

// One residual-stream readout of a sequence window: the stream before block 0
// (kHiddenStateTapEmbedding) or after block `layer`. The Host destination holds the BF16
// [hidden, streams, tokens] stream of the whole window.
struct HiddenTap {
    std::int32_t layer = 0;
    MemorySpan destination;
};

struct TextExecution {
    MemoryArena& workspace;
    const StateViews& states;
    const QsaCache& cache;
    moe::Schedule* experts = nullptr;
    Tensor qsa_raw_records, qsa_coordinate_records, ple_records;
    const RouteTrace* route_trace = nullptr;
    ParallelExecution* parallel = nullptr;
    // A preceding producer may use the same communicator on its own stream.
    const CudaCompletionEvent* first_collective_ready = nullptr;
    // Borrowed for the run; only an unpartitioned single-sequence window may carry taps.
    std::span<const HiddenTap> hidden_taps = {};
    HiddenStateTapPoint hidden_tap_point   = HiddenStateTapPoint::PostLayer;
    // Optional DFlash2 concatenated target-feature buffer [num_taps * hidden, tokens * batch].
    Tensor dflash2_features = {};
    // Optional runtime subspace_v1 overlay hooks (fixed device slot table + active mask table).
    const ops::SubspaceOverlayDeviceSlot* subspace_slots = nullptr;
    Tensor overlay_expert_masks                          = {};
    bool any_subspace_overlay                            = false;
    SubspaceLayerPlan subspace_plan                      = {};
    // Optional runtime lora_v1 overlay hooks (fixed device slot table + active layer plan).
    const ops::LoraOverlayDeviceSlot* lora_slots         = nullptr;
    bool any_lora_overlay                                = false;
    LoraLayerPlan lora_plan                              = {};
};

// Activations stay live across the Host PLE handoff. All borrowed views follow the Program's
// compute stream; canonical publication belongs to Program.
class TextRun {
public:
    TextRun(const Parameters&, TextExecution, BatchView, StateUpdate, CudaExecutionView);
    void consume_ple(const Tensor& embedding);

    // GPU bodies share the same activation frame in eager execution and graph capture.
    void stem(std::optional<models::vision::EmbeddingView> = {});
    [[nodiscard]] bool advance_layer(std::uint32_t layer);
    void mixer(std::uint32_t layer, const QsaSubmit& = {});
    [[nodiscard]] QsaRun local_qsa(std::uint32_t layer);
    void resident_moe(std::uint32_t layer);
    void gpu_moe(const moe::GpuCall&);
    void combine(std::uint32_t layer);
    void finish(TextOutputs, Tensor logits = {});
    [[nodiscard]] Tensor block_output() const { return roots_.output; }

private:
    void mix(const HcParameters&);
    void combine_and_mix(const Tensor& output, const HcParameters& next);
    void tap_tensor(HiddenStateTapPoint point, std::int32_t layer, const Tensor& tensor);
    [[nodiscard]] Tensor reduce_output();
    const Parameters& parameters_;
    TextExecution execution_;
    BatchView batch_;
    StateUpdate update_;
    CudaExecutionView cuda_;
    TokenPartition partition_;
    MemoryArena::Scope scope_;
    workspace::Roots roots_;
    std::uint32_t layer_ = 0;
    std::optional<moe::Schedule::Activity> expert_activity_;
    bool waiting_moe_     = false;
    bool partitioned_     = false;
    bool attention_mixed_ = false;
    Tensor pending_final_output_;
};

void project_head(const Tensor& sample, const LinearParameters&, Tensor& logits, MemoryArena&,
                  CudaExecutionView);

// Exact 3-pass split MoE for subspace_v1 overlays (with optional Phase 3b lora_v1 composition):
//   Pass A: SharedMlp (w_shared_mlp + optional shared_mlp_row_norm_scale)
//   Pass B: MaskOnes routed experts (w_routed_mlp)
//   Pass C: MaskZeros routed experts (w_routed_mlp for unmasked rows; raw pass-through for masked)
void execute_subspace_moe_step(const Parameters& parameters, std::uint32_t layer,
                               const Tensor& input, Tensor& output, const BatchView& batch,
                               bool is_packed_prefill, const std::int32_t* token_to_row,
                               const ops::SubspaceOverlayDeviceSlot* subspace_slots,
                               const Tensor& overlay_expert_masks, MemoryArena& workspace,
                               CudaExecutionView cuda, Tensor* selected_ids = nullptr,
                               const ops::MoeLoraOverlayHook* lora_hook = nullptr);

} // namespace ninfer::models::qwen4_exp::execution
