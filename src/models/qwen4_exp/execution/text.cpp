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

void TextRun::tap_residual(std::int32_t layer) {
    for (const auto& tap : execution_.hidden_taps) {
        if (tap.layer != layer) continue;
        // The next block overwrites the stream and the destination is pageable request
        // storage, so this readout waits for its copy.
        copy_bytes(tap.destination,
                   {roots_.residual.data, roots_.residual.bytes(), cuda_.device()}, cuda_);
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
    tap_residual(kHiddenStateTapEmbedding);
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
    return QsaRun(roots_.input, parameters_.profile->local.qsa, std::get<QsaParameters>(p.mixer),
                  batch_, execution_.states.main_tail(state.state_index, batch_.source_offsets),
                  after, execution_.cache.layer(state.state_index), records, roots_.output, arena,
                  cuda_, std::get_if<PackedPrefillState>(&update_));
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
    if (execution_.dflash2_features.data && parameters_.dflash2_drafter) {
        parameters_.dflash2_drafter->capture_feature(i, roots_.input, execution_.dflash2_features,
                                                     cuda_);
    }
    if (const auto* g = std::get_if<GdnParameters>(&p.mixer)) {
        gdn(roots_.input, parameters_.profile->local.gdn, *g, batch_, execution_.states.gdn(),
            state.state_index, update_, config.norm_epsilon, roots_.output, execution_.workspace,
            cuda_);
    } else {
        local_qsa(i).execute(submit);
    }
    if (i == 0 && execution_.first_collective_ready)
        execution_.first_collective_ready->wait(cuda_.stream());
    const auto output = reduce_output();
    combine_and_mix(output, p.moe_hc);
}

void TextRun::resident_moe(std::uint32_t i) {
    const auto& p = parameters_.text.layers[i].moe;
    auto selected = execution_.route_trace
        ? execution_.route_trace->slice(i, batch_.tokens * batch_.batch) : Tensor{};
    moe::execute(roots_.input, p, p.resident, ops::MoeEpilogue::Write, roots_.output,
                 {batch_.valid_columns, batch_.tokens}, execution_.workspace, cuda_, {},
                 execution_.route_trace ? &selected : nullptr);
}

void TextRun::gpu_moe(const moe::GpuCall& call) {
    auto scratch = execution_.workspace.scope();
    auto selected = execution_.route_trace
        ? execution_.route_trace->slice(layer_, batch_.tokens * batch_.batch) : Tensor{};
    call(roots_.input, roots_.output, {batch_.valid_columns, batch_.tokens}, execution_.workspace,
         {}, execution_.route_trace ? &selected : nullptr);
}

void TextRun::combine(std::uint32_t i) {
    const auto output  = reduce_output();
    const auto& config = parameters_.profile->config.text;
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
    tap_residual(static_cast<std::int32_t>(i));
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

void project_head(const Tensor& sample, const LinearParameters& head, Tensor& logits,
                  MemoryArena& arena, CudaExecutionView cuda) {
    auto scope = arena.scope();
    ops::linear(sample, head.weight, logits, head.policy, arena, cuda);
}

} // namespace ninfer::models::qwen4_exp::execution
