#include "models/qwen4_exp/program/internal.h"
#include "core/transfer.h"

#include <algorithm>
#include <iterator>

namespace ninfer::models::qwen4_exp::detail {

void RankProgramImpl::enqueue_round_readout() {
    auto& f = *compute;
    if (!resources.readout) return;
    const auto& buffers = resources.plan.persistent.buffers;
    if (f.packed) {
        const auto sampled_count = static_cast<int>(f.packed->sampled_members.size());
        if (sampled_count == 0) return;
        auto logits = packed_tensor(
            *buffers.logits,
            {dimension(parameters.profile->config.text.vocabulary), sampled_count});
        auto tokens = packed_tensor(*buffers.sampled_ids, {sampled_count});
        for (int slot = 0; slot < sampled_count; ++slot) {
            const int member = static_cast<int>(f.packed->sampled_members[slot]);
            const auto& row  = f.rows[member];
            if (!row.logprobs.enabled) continue;
            auto columns = logits.slice(1, slot, 1).view({logits.ne[0], 1});
            auto sampled = tokens.slice(0, slot, 1).view({1});
            std::optional<Tensor> allowed;
            if (row.constrained && slot < static_cast<int>(f.row_mask_modes.size()) &&
                f.row_mask_modes[slot] != models::GrammarMaskMode::Unconstrained) {
                auto masks = device_tensor(*buffers.grammar_masks);
                allowed    = masks.slice(2, slot, 1).slice(1, 0, 1).view({masks.ne[0], 1});
            }
            resources.readout->enqueue_round(member, columns, sampled,
                                             allowed ? &*allowed : nullptr,
                                             parameters.profile->public_tokens, row.logprobs, cuda);
        }
        return;
    }
    const auto width = static_cast<int>(f.verify ? f.verify->width : 1);
    const auto batch = static_cast<int>(f.rows.size());
    auto logits = packed_tensor(*buffers.logits,
        {dimension(parameters.profile->config.text.vocabulary), width, batch});
    auto tokens = packed_tensor(*buffers.sampled_ids, {width, batch});
    for (int b = 0; b < batch; ++b) {
        const auto& row = f.rows[b];
        if (!row.logprobs.enabled) continue;
        const auto count = static_cast<int>(f.verify ? f.verify->extents[b] + 1 : 1);
        auto columns = logits.slice(2, b, 1).slice(1, 0, count)
                           .view({logits.ne[0], count});
        auto sampled = tokens.slice(1, b, 1).slice(0, 0, count).view({count});
        std::optional<Tensor> allowed;
        if (row.constrained && b < static_cast<int>(f.row_mask_modes.size()) &&
            f.row_mask_modes[b] != models::GrammarMaskMode::Unconstrained) {
            auto masks = device_tensor(*buffers.grammar_masks);
            const int mask_cols =
                f.row_mask_modes[b] == models::GrammarMaskMode::Broadcast ? 1 : count;
            allowed = masks.slice(2, b, 1).slice(1, 0, mask_cols).view({masks.ne[0], mask_cols});
        }
        resources.readout->enqueue_round(b, columns, sampled, allowed ? &*allowed : nullptr,
            parameters.profile->public_tokens, row.logprobs, cuda);
    }
}

void RankProgramImpl::bind_hidden_taps() {
    auto& f = *compute;
    f.hidden_capture.clear();
    f.hidden_taps.clear();
    const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
    if (!forward || !forward->readout || forward->readout->hidden_layers.empty()) return;
    if (forward->kind != ForwardKind::Prefill || f.packed || f.rows.size() != 1)
        throw std::logic_error("Qwen4Exp hidden taps require one unpacked prefill window");
    const auto& layers   = forward->readout->hidden_layers;
    const auto tap_point = forward->readout->hidden_tap_point;
    const auto& text     = parameters.profile->config.text;
    const bool final     = (tap_point == HiddenStateTapPoint::PostLayer) && final_hidden_tap(layers);
    const std::size_t width =
        (tap_point == HiddenStateTapPoint::PostLayer && !final) ? text.residual_width() : text.hidden;
    const auto window = std::size_t(f.tokens) * width;
    f.hidden_capture.resize(layers.size() * window);
    if (final) return;
    for (std::size_t k = 0; k < layers.size(); ++k)
        f.hidden_taps.push_back({layers[k], MemorySpan{f.hidden_capture.data() + k * window,
                                                       window * sizeof(std::uint16_t),
                                                       Device::cpu()}});
}

void RankProgramImpl::enqueue_prompt_readout() {
    auto& f = *compute;
    f.prompt_indices.clear();
    f.feature_pending = false;
    const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
    if (!forward || forward->kind != ForwardKind::Prefill || !forward->readout || !f.tokens)
        return;
    const auto& requested = *forward->readout;
    const auto begin = f.rows.front().main_frontier;
    const auto end = begin + f.tokens;
    const auto hidden = dimension(parameters.profile->config.text.hidden);
    if (requested.feature_position && *requested.feature_position >= begin &&
        *requested.feature_position < end) {
        resources.readout->enqueue_feature(
            f.sample.slice(1, static_cast<int>(*requested.feature_position - begin), 1)
                .view({hidden}), cuda);
        f.feature_pending = true;
    }
    if (requested.hidden_tap_point == HiddenStateTapPoint::PostLayer &&
        final_hidden_tap(requested.hidden_layers)) {
        // Residual taps were read as each block finished; the normalized output exists now.
        const auto rows = f.sample.slice(1, 0, static_cast<int>(f.tokens));
        copy_bytes({f.hidden_capture.data(), rows.bytes(), Device::cpu()},
                   {rows.data, rows.bytes(), cuda.device()}, cuda);
    }
    for (std::size_t i = 0; i < requested.options.prompt_positions.size(); ++i) {
        const auto position = requested.options.prompt_positions[i];
        if (position < begin || position >= end) continue;
        auto scratch = resources.workspace.scope();
        auto sample = f.sample.slice(1, static_cast<int>(position - begin), 1).view({hidden, 1});
        auto logits = packed_tensor(*resources.plan.persistent.buffers.logits,
            {dimension(parameters.profile->config.text.vocabulary), 1});
        execution::project_head(sample, parameters.text.head, logits, resources.workspace, cuda);
        resources.readout->enqueue_prompt(i, logits, parameters.profile->public_tokens,
            requested.options, cuda);
        f.prompt_indices.push_back(i);
    }
}

void RankProgramImpl::collect_readout(std::size_t b, RowResult& output) {
    const auto& f = *compute;
    const auto& row = f.rows[b];
    if (!output.tokens.empty() && row.logprobs.enabled)
        output.logprobs = resources.readout->collect_round(static_cast<int>(b),
            f.verify ? f.verify->extents[b] + 1 : 1, output.tokens, row.logprobs);
    if (b != 0) return;
    const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
    if (!forward || !forward->readout) return;
    const auto& requested = *forward->readout;
    for (const auto index : f.prompt_indices)
        output.prompt_logprobs.push_back(resources.readout->collect_prompt(index,
            requested.next_ids.at(index), requested.options));
    if (f.feature_pending) output.reasoning_features = resources.readout->collect_feature();
    if (const auto layers = requested.hidden_layers.size(); layers && f.tokens) {
        const auto width          = f.hidden_capture.size() / (layers * f.tokens);
        output.prompt_hidden_size = static_cast<std::uint32_t>(width);
        if (layers == 1) {
            output.prompt_hidden_rows = std::move(compute->hidden_capture);
        } else {
            output.prompt_hidden_rows.resize(f.hidden_capture.size());
            for (std::size_t k = 0; k < layers; ++k)
                for (std::size_t t = 0; t < f.tokens; ++t)
                    std::copy_n(f.hidden_capture.data() + (k * f.tokens + t) * width, width,
                                output.prompt_hidden_rows.data() + (t * layers + k) * width);
        }
    }
}

void RankProgramImpl::collect_trace() {
    auto& f = *compute;
    if (!route_trace || !f.tokens) return;
    std::vector<execution::RouteTraceColumn> columns;
    if (f.verify && !f.target_replay.proposal.lookup) {
        const auto steps = *std::max_element(f.verify->extents.begin(), f.verify->extents.end());
        for (std::uint32_t step = 0; step < steps; ++step) {
            columns.clear();
            for (std::size_t b = 0; b < f.rows.size(); ++b)
                if (step < f.verify->extents[b])
                    columns.push_back({f.rows[b].member.residency.lane.value,
                        f.rows[b].main_frontier - 1 + step, static_cast<std::uint32_t>(b)});
            route_trace->record_proposal(step, columns);
        }
        columns.clear();
    }
    if (f.packed) {
        std::uint32_t column = 0;
        for (std::size_t b = 0; b < f.rows.size(); ++b) {
            const auto count = static_cast<std::uint32_t>(f.rows[b].ids.size());
            for (std::uint32_t j = 0; j < count; ++j)
                columns.push_back({f.rows[b].member.residency.lane.value,
                                   f.rows[b].main_frontier + j, column++});
        }
    } else {
        for (std::size_t b = 0; b < f.rows.size(); ++b) {
            const auto count = f.verify ? f.verify->extents[b] + 1 : f.tokens;
            for (std::uint32_t j = 0; j < count; ++j)
                columns.push_back({f.rows[b].member.residency.lane.value,
                                   f.rows[b].main_frontier + j,
                                   static_cast<std::uint32_t>(b * f.tokens + j)});
        }
    }
    route_trace->record_text(f.verify ? ExpertRouteKind::MtpVerify :
        f.sequence ? ExpertRouteKind::Prefill : ExpertRouteKind::Decode, columns);
    auto records = route_trace->take();
    f.result.routes.insert(f.result.routes.end(), std::make_move_iterator(records.begin()),
        std::make_move_iterator(records.end()));
}

} // namespace ninfer::models::qwen4_exp::detail
