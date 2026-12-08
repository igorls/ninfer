#include "models/qwen4_exp/execution/text.h"
#include "models/qwen4_exp/execution/gdn.h"
#include "models/qwen4_exp/execution/qsa.h"
#include "models/qwen4_exp/execution/ple.h"
#include "core/transfer.h"
#include "core/nvtx.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/indexing.h"

namespace ninfer::models::qwen4_exp::execution {

TextRun::TextRun(const Parameters& p, TextExecution execution, BatchView batch, StateUpdate update,
                 CudaExecutionView cuda)
    : parameters_(p), execution_(execution), batch_(batch), update_(update), cuda_(cuda),
      partition_(sequence_update(update) ? sequence_parallel_policy(p.profile->local.size)
                                               .partition(batch.tokens, p.profile->local.rank)
                                         : TokenPartition(batch.tokens * batch.batch)),
      scope_(execution.workspace.scope()),
      roots_(workspace::roots(execution.workspace, p.profile->config.text,
                              batch.tokens * batch.batch, partition_.padded)),
      expert_activity_(execution.experts ? execution.experts->begin(batch.tokens * batch.batch,
                                                                    batch.active_tokens)
                                         : std::nullopt) {
    if (batch.tokens <= 0 || batch.batch < 1 || (sequence_update(update) && batch.batch != 1) ||
        (std::holds_alternative<StepUpdate>(update) && batch.tokens != 1) ||
        (std::holds_alternative<VerifyRecords>(update) && batch.tokens < 2))
        throw std::invalid_argument("invalid Qwen4Exp sequence/step window");
    if (partition_.split() && !execution_.parallel)
        throw std::invalid_argument("Qwen4Exp sequence partition requires its parallel group");
    if (!execution_.hidden_taps.empty() &&
        (!std::holds_alternative<SequenceState>(update) || partition_.split()))
        throw std::invalid_argument("Qwen4Exp hidden taps require one unpartitioned sequence");
    partition_.clear_padding(roots_.exchange_input, 1, cuda_);
    partition_.clear_padding(roots_.exchange_output, 1, cuda_);
}

void TextRun::tap_tensor(HiddenStateTapPoint point, std::int32_t layer, const Tensor& tensor) {
    if (execution_.hidden_taps.empty() || execution_.hidden_tap_point != point) return;
    for (const auto& tap : execution_.hidden_taps) {
        if (tap.layer != layer) continue;
        // The next block/hook overwrites the buffer and the destination is pageable request
        // storage, so this readout waits for its copy.
        copy_bytes(tap.destination, {tensor.data, tensor.bytes(), cuda_.device()}, cuda_);
    }
}

void TextRun::mix(const HcParameters& p) {
    auto input = partitioned_ ? partition_.local(roots_.exchange_input, 1) : roots_.input;
    std::visit(
        [&](const auto& weights) {
            ops::hc_mix(roots_.normalized, weights, execution_.workspace, input, roots_.injection,
                        cuda_);
        },
        p.mix);
    if (partitioned_) {
        const auto local = partition_.exchange(roots_.exchange_input, 1);
        execution_.parallel->gather(local, roots_.exchange_input, cuda_);
    }
}

void TextRun::combine_and_mix(const Tensor& output, const HcParameters& next) {
    const auto eps = parameters_.profile->config.text.norm_epsilon;
    if (const auto* fp8 = std::get_if<ops::HcFp8MixWeights>(&next.mix)) {
        auto input = partitioned_ ? partition_.local(roots_.exchange_input, 1) : roots_.input;
        ops::hc_combine_norm_mix(roots_.residual, output, roots_.injection, next.norm, eps, *fp8,
                                 execution_.workspace, roots_.residual, input,
                                 roots_.next_injection, cuda_);
        std::swap(roots_.injection, roots_.next_injection);
        if (partitioned_) {
            const auto local = partition_.exchange(roots_.exchange_input, 1);
            execution_.parallel->gather(local, roots_.exchange_input, cuda_);
        }
        return;
    }
    ops::hc_combine_norm(roots_.residual, output, roots_.injection, next.norm, eps, roots_.residual,
                         roots_.normalized, cuda_);
    mix(next);
}

Tensor TextRun::reduce_output() {
    if (partitioned_) {
        auto local = partition_.exchange(roots_.exchange_output, 1);
        execution_.parallel->sum_scatter(roots_.exchange_output, local, cuda_);
        return partition_.local(roots_.exchange_output, 1);
    }
    if (execution_.parallel) execution_.parallel->sum(roots_.output, cuda_);
    return roots_.output;
}

void TextRun::stem(std::optional<models::vision::EmbeddingView> visual) {
    attention_mixed_      = false;
    pending_final_output_ = {};
    const auto& p = parameters_.text;
    ops::embedding(batch_.ids.view({batch_.tokens * batch_.batch}), p.embedding, roots_.input,
                   cuda_);
    if (visual)
        for (const auto& slice : visual->slices)
            ops::scatter(slice.features, slice.columns, roots_.input, cuda_);
    ops::hc_expand_norm(roots_.input, p.layers.front().attention_hc.norm,
                        parameters_.profile->config.text.norm_epsilon, roots_.residual,
                        roots_.normalized, cuda_);
    tap_tensor(HiddenStateTapPoint::PostLayer, kHiddenStateTapEmbedding, roots_.residual);
    if (execution_.any_subspace_overlay && execution_.subspace_slots && batch_.row_overlays.data &&
        execution_.overlay_expert_masks.data &&
        (!execution_.subspace_plan.any_loaded || execution_.subspace_plan.any_split3 ||
         execution_.any_lora_overlay)) {
        const auto& cfg    = parameters_.profile->config.text;
        const auto* packed = std::get_if<PackedPrefillState>(&update_);
        const std::int32_t num_rows = packed ? packed->ragged.num_seqs() : batch_.batch;
        ops::prepare_active_expert_masks(
            execution_.subspace_slots,
            static_cast<const ops::RowOverlayBinding*>(batch_.row_overlays.data), num_rows,
            static_cast<std::uint32_t>(cfg.layers.size()), cfg.moe.experts,
            static_cast<std::int32_t*>(execution_.overlay_expert_masks.data), cuda_);
    }
}

bool TextRun::advance_layer(std::uint32_t i) {
    const nvtx::ScopedRange range(nvtx::Name::TextLayer, nvtx::Category::Runtime, i);
    const auto& p = parameters_.text.layers[i];
    if (waiting_moe_) {
        if (!execution_.experts->poll()) return false;
        waiting_moe_ = false;
    } else {
        if (execution_.experts && !execution_.experts->try_before_layer(p.moe.bank)) return false;
        mixer(i);
        tap_tensor(HiddenStateTapPoint::MlpInput, static_cast<std::int32_t>(i), roots_.input);
        if (execution_.experts) {
            auto selected = execution_.route_trace
                ? execution_.route_trace->slice(i, batch_.tokens * batch_.batch) : Tensor{};
            const auto valid = std::holds_alternative<PackedPrefillState>(update_)
                                   ? Tensor{}
                                   : batch_.valid_columns;
            if (!execution_.experts->start(p.moe.bank, roots_.input, roots_.output,
                                           {valid, batch_.tokens}, execution_.workspace, {},
                                           execution_.route_trace ? &selected : nullptr)) {
                waiting_moe_ = true;
                return false;
            }
        } else
            resident_moe(i);
    }
    combine(i);
    return true;
}

QsaRun TextRun::local_qsa(std::uint32_t i) {
    const auto& state = parameters_.profile->config.text.layers[i];
    const auto& p     = parameters_.text.layers[i];
    auto& arena       = execution_.workspace;
    ops::QsaRawRecordWriteView records;
    if (!sequence_update(update_)) {
        records = {
            execution_.qsa_raw_records.slice(3, state.state_index, 1).slice(2, 0, batch_.batch),
            execution_.qsa_coordinate_records.slice(3, state.state_index, 1)
                .slice(2, 0, batch_.batch),
            batch_.record_offsets};
    }
    const auto after = std::holds_alternative<VerifyRecords>(update_)
                           ? std::nullopt
                           : std::optional{execution_.states.main_tail(state.state_index,
                                                                       batch_.destination_offsets)};
    const auto* packed = std::get_if<PackedPrefillState>(&update_);
    LoraAttnOutHook lora_attn_out{};
    const bool layer_lora_attn_out =
        !execution_.lora_plan.any_loaded ||
        (i < ops::kMaxSubspaceLayers && execution_.lora_plan.has_attn_out[i]);
    if (execution_.any_lora_overlay && layer_lora_attn_out && execution_.lora_slots &&
        batch_.row_overlays.data) {
        lora_attn_out.device_slots = execution_.lora_slots;
        lora_attn_out.row_bindings =
            static_cast<const ops::RowOverlayBinding*>(batch_.row_overlays.data);
        lora_attn_out.token_to_row =
            packed ? static_cast<const std::int32_t*>(packed->ragged.token_to_seq.data) : nullptr;
        lora_attn_out.tokens_per_row = packed ? 1 : batch_.tokens;
        lora_attn_out.layer          = i;
    }
    return QsaRun(roots_.input, parameters_.profile->local.qsa, std::get<QsaParameters>(p.mixer),
                  batch_, execution_.states.main_tail(state.state_index, batch_.source_offsets),
                  after, execution_.cache.layer(state.state_index), records, roots_.output, arena,
                  cuda_, packed, lora_attn_out);
}

void TextRun::mixer(std::uint32_t i, const QsaSubmit& submit) {
    layer_ = i;
    const auto& config = parameters_.profile->config.text;
    const auto& p      = parameters_.text.layers[i];
    const auto& state  = config.layers[i];
    if (!attention_mixed_)
        mix(p.attention_hc);
    else
        attention_mixed_ = false;
    tap_tensor(HiddenStateTapPoint::AttnInput, static_cast<std::int32_t>(i), roots_.input);
    if (execution_.dflash2_features.data && parameters_.dflash2_drafter) {
        parameters_.dflash2_drafter->capture_feature(i, roots_.input, execution_.dflash2_features,
                                                     cuda_);
    }
    if (const auto* g = std::get_if<GdnParameters>(&p.mixer)) {
        const auto* packed = std::get_if<PackedPrefillState>(&update_);
        LoraAttnOutHook lora_attn_out{};
        const bool layer_lora_attn_out =
            !execution_.lora_plan.any_loaded ||
            (i < ops::kMaxSubspaceLayers && execution_.lora_plan.has_attn_out[i]);
        const bool use_lora_attn_out = execution_.any_lora_overlay && layer_lora_attn_out &&
                                       execution_.lora_slots && batch_.row_overlays.data;
        if (use_lora_attn_out) {
            lora_attn_out.device_slots = execution_.lora_slots;
            lora_attn_out.row_bindings =
                static_cast<const ops::RowOverlayBinding*>(batch_.row_overlays.data);
            lora_attn_out.token_to_row =
                packed ? static_cast<const std::int32_t*>(packed->ragged.token_to_seq.data)
                       : nullptr;
            lora_attn_out.tokens_per_row = packed ? 1 : batch_.tokens;
            lora_attn_out.layer          = i;
        }
        gdn(roots_.input, parameters_.profile->local.gdn, *g, batch_, execution_.states.gdn(),
            state.state_index, update_, config.norm_epsilon, roots_.output, execution_.workspace,
            cuda_, use_lora_attn_out ? &lora_attn_out : nullptr);
    } else {
        local_qsa(i).execute(submit);
    }
    if (i == 0 && execution_.first_collective_ready)
        execution_.first_collective_ready->wait(cuda_.stream());
    auto output = reduce_output();
    const bool layer_attn =
        !execution_.subspace_plan.any_loaded ||
        (i < ops::kMaxSubspaceLayers && execution_.subspace_plan.has_attn[i]);
    if (execution_.any_subspace_overlay && layer_attn && execution_.subspace_slots &&
        batch_.row_overlays.data) {
        const auto* row_bindings =
            static_cast<const ops::RowOverlayBinding*>(batch_.row_overlays.data);
        const auto* packed = std::get_if<PackedPrefillState>(&update_);
        const std::int32_t* token_to_row =
            packed ? static_cast<const std::int32_t*>(packed->ragged.token_to_seq.data) : nullptr;
        const std::int32_t tokens_per_row = packed ? 1 : batch_.tokens;
        ops::subspace_project(output, nullptr, ops::SubspaceTarget::AttnOut, i,
                              execution_.subspace_slots, row_bindings, tokens_per_row,
                              token_to_row, cuda_);
    }
    const bool layer_lora_attn =
        !execution_.lora_plan.any_loaded ||
        (i < ops::kMaxSubspaceLayers && execution_.lora_plan.has_attn_in_out[i]);
    if (execution_.any_lora_overlay && layer_lora_attn && execution_.lora_slots &&
        batch_.row_overlays.data) {
        const auto* row_bindings =
            static_cast<const ops::RowOverlayBinding*>(batch_.row_overlays.data);
        const auto* packed = std::get_if<PackedPrefillState>(&update_);
        const std::int32_t* token_to_row =
            packed ? static_cast<const std::int32_t*>(packed->ragged.token_to_seq.data) : nullptr;
        const std::int32_t tokens_per_row = packed ? 1 : batch_.tokens;
        const Tensor lora_input =
            partitioned_ ? partition_.local(roots_.exchange_input, 1) : roots_.input;
        ops::lora_residual_add(lora_input, output, ops::LoraTarget::AttnInOut, i,
                               execution_.lora_slots, row_bindings, tokens_per_row, token_to_row,
                               cuda_);
    }
    tap_tensor(HiddenStateTapPoint::AttnOutput, static_cast<std::int32_t>(i), output);
    combine_and_mix(output, p.moe_hc);
}

void TextRun::resident_moe(std::uint32_t i) {
    const auto& p = parameters_.text.layers[i].moe;
    auto selected = execution_.route_trace
        ? execution_.route_trace->slice(i, batch_.tokens * batch_.batch) : Tensor{};
    const auto* packed = std::get_if<PackedPrefillState>(&update_);
    const std::int32_t* token_to_row =
        packed ? static_cast<const std::int32_t*>(packed->ragged.token_to_seq.data) : nullptr;
    const std::int32_t tokens_per_row = packed ? 1 : batch_.tokens;
    const auto moe_mode =
        (execution_.subspace_plan.any_loaded && i < ops::kMaxSubspaceLayers)
            ? execution_.subspace_plan.moe_mode[i]
            : SubspaceLayerMoEMode::Split3;
    const bool need_subspace = execution_.any_subspace_overlay &&
                               moe_mode != SubspaceLayerMoEMode::Untouched &&
                               execution_.subspace_slots && batch_.row_overlays.data &&
                               p.subset.kind == ops::ExpertSubsetKind::All;
    const bool layer_lora_moe =
        !execution_.lora_plan.any_loaded ||
        (i < ops::kMaxSubspaceLayers && execution_.lora_plan.has_moe_down[i]);
    const bool layer_lora_shared_norm =
        !execution_.lora_plan.any_loaded ||
        (i < ops::kMaxSubspaceLayers && execution_.lora_plan.has_shared_row_norm[i]);
    const bool need_lora_moe = execution_.any_lora_overlay && layer_lora_moe &&
                               execution_.lora_slots && batch_.row_overlays.data &&
                               p.subset.kind == ops::ExpertSubsetKind::All;

    ops::MoeLoraOverlayHook lora_hook{};
    if (need_lora_moe) {
        lora_hook.device_slots   = execution_.lora_slots;
        lora_hook.row_bindings   = static_cast<const ops::RowOverlayBinding*>(batch_.row_overlays.data);
        lora_hook.token_to_row   = token_to_row;
        lora_hook.tokens_per_row = tokens_per_row;
        lora_hook.layer          = i;
    }

    if (need_subspace) {
        if (moe_mode == SubspaceLayerMoEMode::FusedOnePass &&
            (!need_lora_moe || !layer_lora_shared_norm)) {
            if (need_lora_moe) {
                const ops::MoeWeights moe_weights{
                    p.control, {p.resident, p.activation_calibration}, p.shared};
                ops::topk_softmax_swiglu_moe_lora_down(
                    roots_.input, p.profile, moe_weights, roots_.output, lora_hook, Tensor{},
                    Tensor{}, {packed ? Tensor{} : batch_.valid_columns, batch_.tokens},
                    execution_.workspace, cuda_, execution_.route_trace ? &selected : nullptr);
            } else {
                moe::execute(roots_.input, p, p.resident, ops::MoeEpilogue::Write, roots_.output,
                             {packed ? Tensor{} : batch_.valid_columns, batch_.tokens},
                             execution_.workspace, cuda_, {},
                             execution_.route_trace ? &selected : nullptr);
            }
            ops::subspace_project(
                roots_.output, nullptr, ops::SubspaceTarget::RoutedMlp, i,
                execution_.subspace_slots,
                static_cast<const ops::RowOverlayBinding*>(batch_.row_overlays.data),
                tokens_per_row, token_to_row, cuda_);
            return;
        }
        if (execution_.overlay_expert_masks.data) {
            execute_subspace_moe_step(parameters_, i, roots_.input, roots_.output, batch_,
                                      packed != nullptr, token_to_row, execution_.subspace_slots,
                                      execution_.overlay_expert_masks, execution_.workspace, cuda_,
                                      execution_.route_trace ? &selected : nullptr,
                                      need_lora_moe ? &lora_hook : nullptr);
            return;
        }
    }

    if (need_lora_moe) {
        auto scope           = execution_.workspace.scope();
        const std::int32_t H = roots_.input.ne[0];
        const std::int32_t M = roots_.input.ne[1];
        Tensor shared_buf    = layer_lora_shared_norm ? execution_.workspace.alloc(DType::BF16, {H, M})
                                                      : Tensor{};
        Tensor routed_buf    = layer_lora_shared_norm ? execution_.workspace.alloc(DType::BF16, {H, M})
                                                      : Tensor{};
        const ops::MoeWeights moe_weights{
            p.control, {p.resident, p.activation_calibration}, p.shared};
        ops::topk_softmax_swiglu_moe_lora_down(
            roots_.input, p.profile, moe_weights, roots_.output, lora_hook, shared_buf, routed_buf,
            {packed ? Tensor{} : batch_.valid_columns, batch_.tokens}, execution_.workspace, cuda_,
            execution_.route_trace ? &selected : nullptr);
        return;
    }

    moe::execute(roots_.input, p, p.resident, ops::MoeEpilogue::Write, roots_.output,
                 {packed ? Tensor{} : batch_.valid_columns, batch_.tokens}, execution_.workspace,
                 cuda_, {}, execution_.route_trace ? &selected : nullptr);
}

void TextRun::gpu_moe(const moe::GpuCall& call) {
    auto scratch = execution_.workspace.scope();
    auto selected = execution_.route_trace
        ? execution_.route_trace->slice(layer_, batch_.tokens * batch_.batch) : Tensor{};
    call(roots_.input, roots_.output, {batch_.valid_columns, batch_.tokens}, execution_.workspace,
         {}, execution_.route_trace ? &selected : nullptr);
}

void TextRun::combine(std::uint32_t i) {
    auto output        = reduce_output();
    const auto& config = parameters_.profile->config.text;
    const auto moe_mode =
        (execution_.subspace_plan.any_loaded && i < ops::kMaxSubspaceLayers)
            ? execution_.subspace_plan.moe_mode[i]
            : SubspaceLayerMoEMode::Split3;
    if (execution_.any_subspace_overlay && moe_mode != SubspaceLayerMoEMode::Untouched &&
        execution_.subspace_slots && batch_.row_overlays.data &&
        (execution_.experts ||
         parameters_.text.layers[i].moe.subset.kind != ops::ExpertSubsetKind::All)) {
        const auto* packed = std::get_if<PackedPrefillState>(&update_);
        const std::int32_t* token_to_row =
            packed ? static_cast<const std::int32_t*>(packed->ragged.token_to_seq.data) : nullptr;
        const std::int32_t tokens_per_row = packed ? 1 : batch_.tokens;
        ops::subspace_project(
            output, nullptr, ops::SubspaceTarget::RoutedMlp, i, execution_.subspace_slots,
            static_cast<const ops::RowOverlayBinding*>(batch_.row_overlays.data), tokens_per_row,
            token_to_row, cuda_);
    }
    const bool layer_lora_mlp =
        !execution_.lora_plan.any_loaded ||
        (i < ops::kMaxSubspaceLayers && execution_.lora_plan.has_mlp_in_out[i]);
    if (execution_.any_lora_overlay && layer_lora_mlp && execution_.lora_slots &&
        batch_.row_overlays.data) {
        const auto* packed = std::get_if<PackedPrefillState>(&update_);
        const std::int32_t* token_to_row =
            packed ? static_cast<const std::int32_t*>(packed->ragged.token_to_seq.data) : nullptr;
        const std::int32_t tokens_per_row = packed ? 1 : batch_.tokens;
        const Tensor lora_input =
            partitioned_ ? partition_.local(roots_.exchange_input, 1) : roots_.input;
        ops::lora_residual_add(
            lora_input, output, ops::LoraTarget::MlpInOut, i, execution_.lora_slots,
            static_cast<const ops::RowOverlayBinding*>(batch_.row_overlays.data), tokens_per_row,
            token_to_row, cuda_);
    }
    tap_tensor(HiddenStateTapPoint::MlpOutput, static_cast<std::int32_t>(i), output);
    if (i + 1 == config.ple.layer) {
        ops::hc_combine(roots_.residual, output, roots_.injection, roots_.residual, cuda_);
        attention_mixed_ = false;
    } else if (i + 1 < config.layers.size()) {
        const auto& next = parameters_.text.layers[i + 1].attention_hc;
        if (std::holds_alternative<ops::HcFp8MixWeights>(next.mix)) {
            combine_and_mix(output, next);
            attention_mixed_ = true;
        } else {
            ops::hc_combine_norm(roots_.residual, output, roots_.injection, next.norm,
                                 config.norm_epsilon, roots_.residual, roots_.normalized, cuda_);
            attention_mixed_ = false;
        }
    } else {
        if (std::holds_alternative<ops::HcFp8FinalMixWeights>(parameters_.text.final_hc.mix) &&
            execution_.hidden_taps.empty()) {
            pending_final_output_ = output;
        } else {
            ops::hc_combine_norm(roots_.residual, output, roots_.injection,
                                 parameters_.text.final_hc.norm, config.norm_epsilon,
                                 roots_.residual, roots_.normalized, cuda_);
        }
        attention_mixed_ = false;
    }
    // The PLE layer adds its embedding when it starts, so this is the block's own output.
    tap_tensor(HiddenStateTapPoint::PostLayer, static_cast<std::int32_t>(i), roots_.residual);
}

void TextRun::consume_ple(const Tensor& embedding) {
    attention_mixed_ = false;
    const auto& p    = parameters_.text;
    const auto start = parameters_.profile->config.text.ple.layer;
    ops::PleConvRecordWindowView records;
    if (!sequence_update(update_))
        records = {execution_.ple_records.slice(2, 0, batch_.batch), batch_.record_offsets};
    const auto after = std::holds_alternative<VerifyRecords>(update_)
                           ? std::nullopt
                           : std::optional{execution_.states.ple(batch_.destination_offsets)};
    ple(embedding, parameters_.profile->config.text, p.ple, batch_,
        execution_.states.ple(batch_.source_offsets), after, records, p.layers[start].attention_hc,
        roots_.residual, roots_.normalized, execution_.workspace, cuda_,
        std::get_if<PackedPrefillState>(&update_));
    if (partition_.split()) {
        roots_.residual       = partition_.local(roots_.residual, 2);
        roots_.normalized     = partition_.local(roots_.normalized, 2);
        roots_.injection      = partition_.local(roots_.injection, 1);
        roots_.next_injection = partition_.local(roots_.next_injection, 1);
        partitioned_          = true;
    }
}

void TextRun::finish(TextOutputs output, Tensor logits) {
    const auto& p = parameters_.text;
    auto sample =
        output.sample.view({dimension(parameters_.profile->config.text.hidden), partition_.padded});
    auto local = partitioned_ ? partition_.local(sample, 1) : sample;
    if (pending_final_output_.data) {
        ops::hc_combine_norm_mix(roots_.residual, pending_final_output_, roots_.injection,
                                 p.final_hc.norm, parameters_.profile->config.text.norm_epsilon,
                                 std::get<ops::HcFp8FinalMixWeights>(p.final_hc.mix),
                                 execution_.workspace, roots_.residual, local, cuda_);
        pending_final_output_ = {};
        if (output.conditioning.data)
            copy_bytes_async(
                {output.conditioning.data, output.conditioning.bytes(), cuda_.device()},
                {roots_.residual.data, roots_.residual.bytes(), cuda_.device()}, cuda_);
    } else {
        if (output.conditioning.data)
            copy_bytes_async(
                {output.conditioning.data, output.conditioning.bytes(), cuda_.device()},
                {roots_.residual.data, roots_.residual.bytes(), cuda_.device()}, cuda_);
        std::visit(
            [&](const auto& weights) {
                ops::hc_mix(roots_.normalized, weights, execution_.workspace, local, cuda_);
            },
            p.final_hc.mix);
    }
    if (partitioned_) {
        partition_.clear_padding(sample, 1, cuda_);
        execution_.parallel->gather(partition_.exchange(sample, 1), sample, cuda_);
    }
    sample = sample.slice(1, 0, partition_.columns);
    if (logits.data) {
        logits = logits.view({logits.ne[0], batch_.tokens * batch_.batch});
        project_head(sample, p.head, logits, execution_.workspace, cuda_);
    }
}

void execute_subspace_moe_step(const Parameters& parameters, std::uint32_t layer,
                               const Tensor& input, Tensor& output, const BatchView& batch,
                               bool is_packed_prefill, const std::int32_t* token_to_row,
                               const ops::SubspaceOverlayDeviceSlot* subspace_slots,
                               const Tensor& overlay_expert_masks, MemoryArena& workspace,
                               CudaExecutionView cuda, Tensor* selected_ids,
                               const ops::MoeLoraOverlayHook* lora_hook) {
    auto scope           = workspace.scope();
    const auto& p        = parameters.text.layers[layer].moe;
    const std::int32_t H = input.ne[0];
    const std::int32_t M = input.ne[1];
    const std::int32_t K = p.profile.routed.top_k;
    const std::int32_t E = p.profile.routed.experts;

    const auto* row_bindings =
        static_cast<const ops::RowOverlayBinding*>(batch.row_overlays.data);
    const std::int32_t tokens_per_row = is_packed_prefill ? 1 : batch.tokens;
    const ops::MoeTokenValidity validity{is_packed_prefill ? Tensor{} : batch.valid_columns,
                                         batch.tokens};
    const Tensor layer_mask =
        overlay_expert_masks.slice(1, static_cast<std::int32_t>(layer), 1).view({E});

    // Fast path: single-weight-read split-3 MoE (nvfp4_h2048) + fused L2-resident combine.
    if (ops::topk_softmax_swiglu_moe_supports_split3(p.profile)) {
        Tensor shared_buf = workspace.alloc(DType::BF16, {H, M});
        Tensor ones_buf   = workspace.alloc(DType::BF16, {H, M});
        Tensor zeros_buf  = workspace.alloc(DType::BF16, {H, M});
        const ops::MoeWeights moe_weights{
            p.control, {p.resident, p.activation_calibration}, p.shared};
        ops::topk_softmax_swiglu_moe_split3(input, p.profile, moe_weights, layer_mask,
                                            {shared_buf, ones_buf, zeros_buf}, validity, workspace,
                                            cuda, selected_ids, lora_hook);
        ops::subspace_project_moe_combine(shared_buf, ones_buf, zeros_buf, output, layer,
                                          subspace_slots, row_bindings, tokens_per_row,
                                          token_to_row, cuda);
        return;
    }
    if (lora_hook) {
        throw std::invalid_argument(
            "Phase 3b MoE lora_v1 requires the nvfp4_h2048 native backend");
    }

    ops::ExpertRoutes routes{
        workspace.alloc(DType::I32, {K, M}),
        workspace.alloc(DType::FP32, {K, M}),
    };
    Tensor shared_coeff = workspace.alloc(DType::FP32, {M});
    const ops::RouteProfile route_profile{H, E, K};
    ops::topk_softmax_route(input, route_profile, p.control, routes, shared_coeff, validity,
                            workspace, cuda);
    if (selected_ids && selected_ids->data) {
        copy_bytes_async({selected_ids->data, selected_ids->bytes(), cuda.device()},
                         {routes.ids.data, routes.ids.bytes(), cuda.device()}, cuda);
    }

    const ops::CudaSwiGLUExperts experts{p.resident, p.activation_calibration};
    const ops::ScaledSwiGLUTerm shared_term{p.shared, shared_coeff};

    // Pass A: Shared MLP -> output, then SharedMlp subspace projection (w_shared + row_norm_scale).
    ops::routed_swiglu(input, p.profile.routed, experts, routes,
                       {ops::ExpertSubsetKind::None, {}}, shared_term, ops::MoeEpilogue::Write,
                       output, workspace, cuda);
    ops::subspace_project(output, nullptr, ops::SubspaceTarget::SharedMlp, layer, subspace_slots,
                          row_bindings, tokens_per_row, token_to_row, cuda);

    // Scratch for routed passes.
    Tensor routed_tmp = workspace.alloc(DType::BF16, {H, M});

    // Pass B: MaskOnes routed experts -> routed_tmp, project RoutedMlp, accumulate into output.
    ops::routed_swiglu(input, p.profile.routed, experts, routes,
                       {ops::ExpertSubsetKind::MaskOnes, layer_mask}, ops::MoeEpilogue::Write,
                       routed_tmp, workspace, cuda);
    ops::subspace_project(routed_tmp, &output, ops::SubspaceTarget::RoutedMlp, layer,
                          subspace_slots, row_bindings, tokens_per_row, token_to_row, cuda);

    // Pass C: MaskZeros routed experts -> routed_tmp, project RoutedMlpUnmasked (projects unmasked
    // rows, leaves masked rows' 0-bit experts untouched), accumulate into output.
    ops::routed_swiglu(input, p.profile.routed, experts, routes,
                       {ops::ExpertSubsetKind::MaskZeros, layer_mask}, ops::MoeEpilogue::Write,
                       routed_tmp, workspace, cuda);
    ops::subspace_project(routed_tmp, &output, ops::SubspaceTarget::RoutedMlpUnmasked, layer,
                          subspace_slots, row_bindings, tokens_per_row, token_to_row, cuda);
}

void project_head(const Tensor& sample, const LinearParameters& head, Tensor& logits,
                  MemoryArena& arena, CudaExecutionView cuda) {
    auto scope = arena.scope();
    ops::linear(sample, head.weight, logits, head.policy, arena, cuda);
}

} // namespace ninfer::models::qwen4_exp::execution
