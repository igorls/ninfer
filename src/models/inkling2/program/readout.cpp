#include "models/inkling2/program/internal.h"

#include <algorithm>
#include <iterator>
#include <optional>
#include <stdexcept>

// Fork: token distribution readouts. Each readout reads the BF16 logits the sampler or the
// DSpark acceptance consumed (head projection followed by the final logit softcap, in place),
// over the public vocabulary, with the row's grammar mask when the row is constrained.

namespace ninfer::models::inkling2::detail {

void RankProgramImpl::install_readouts() {
    const auto& work    = compute->request.work;
    const auto rows     = work_rows(work);
    const auto* forward = std::get_if<ForwardWork>(&work.operation);
    const bool prompt   = forward && forward->readout;
    if (!prompt &&
        std::ranges::none_of(rows, [](const WorkRow& row) { return row.logprobs.enabled; }))
        return;
    if (!resources.readout) throw std::logic_error("Inkling2 distribution readout was not planned");
    for (std::size_t b = 0; b < rows.size(); ++b)
        if (rows[b].logprobs.enabled) resources.readout->install(extent(b), rows[b].logprobs, cuda);
    if (prompt) {
        resources.readout->install(0, forward->readout->options, cuda);
        resources.readout->install_prompt(forward->readout->next_ids, cuda);
    }
}

// Sampled slot i of every route owns logits column i ({V,1,i} for one sampled token, {V,j,i}
// for DSpark verify column j), sampled-id slot i and grammar-mask slot i; the readout row is
// the logical Work row.
void RankProgramImpl::enqueue_round_readout() {
    auto& f = *compute;
    if (!resources.readout) return;
    const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
    const auto* spec    = std::get_if<SpeculativeWork>(&f.request.work.operation);
    if (!spec && (!forward || forward->sample == SampleKind::None)) return;
    const auto rows    = work_rows(f.request.work);
    const auto members = f.sampling_members();
    if (std::ranges::none_of(members, [&](auto m) { return rows[m].logprobs.enabled; })) return;
    const int width       = spec ? f.batch.tokens : 1;
    const int slots       = f.packed ? extent(members.size()) : f.batch.rows;
    const auto vocabulary = dimension(parameters.profile->local.vocabulary.size);
    auto logits           = resources.packed(*frame.logits, {vocabulary, width, slots});
    auto ids              = resources.packed(*frame.sampled_ids, {width, slots});
    const auto masks      = resources.tensor(*frame.grammar_masks);
    for (std::size_t slot = 0; slot < members.size(); ++slot) {
        const auto logical = members[slot];
        const auto& row    = rows[logical];
        if (!row.logprobs.enabled) continue;
        const int b     = extent(slot);
        const int count = spec ? dimension(spec->draft_extents[logical] + 1ULL) : 1;
        auto columns = logits.slice(2, b, 1).slice(1, 0, count).view({vocabulary, count});
        auto sampled = ids.slice(1, b, 1).slice(0, 0, count).view({count});
        std::optional<Tensor> allowed;
        if (row.constrained && slot < f.row_mask_modes.size() &&
            f.row_mask_modes[slot] != models::GrammarMaskMode::Unconstrained) {
            const int mask_cols =
                f.row_mask_modes[slot] == models::GrammarMaskMode::Broadcast ? 1 : count;
            allowed = masks.slice(2, b, 1).slice(1, 0, mask_cols).view({masks.ne[0], mask_cols});
        }
        resources.readout->enqueue_round(extent(logical), columns, sampled,
                                         allowed ? &*allowed : nullptr,
                                         extent(parameters.profile->public_tokens), row.logprobs,
                                         cuda);
    }
}

// Projects each requested prompt position of the exclusive window through the head and the
// softcap. Runs before the window's own sampling head, which reuses the logits buffer.
void RankProgramImpl::enqueue_prompt_readout() {
    auto& f = *compute;
    f.prompt_indices.clear();
    const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
    if (!forward || !forward->readout || !f.tokens) return;
    if (forward->rows.size() != 1)
        throw std::logic_error("Inkling2 prompt readout window is not exclusive");
    const auto& requested = *forward->readout;
    const auto begin      = forward->rows.front().main_frontier;
    const auto vocabulary = dimension(parameters.profile->local.vocabulary.size);
    for (std::size_t i = 0; i < requested.options.prompt_positions.size(); ++i) {
        const auto position = requested.options.prompt_positions[i];
        if (position < begin || position - begin >= f.tokens) continue;
        auto scope = resources.workspace.scope();
        project_head(f.hidden.slice(1, extent(position - begin), 1));
        resources.readout->enqueue_prompt(i, resources.packed(*frame.logits, {vocabulary, 1}),
                                          extent(parameters.profile->public_tokens),
                                          requested.options, cuda);
        f.prompt_indices.push_back(i);
    }
}

void RankProgramImpl::collect_readout(std::size_t b, RowResult& output) {
    const auto& f    = *compute;
    const auto& work = f.request.work;
    const auto& row  = work_rows(work)[b];
    if (!output.tokens.empty() && row.logprobs.enabled) {
        const auto* spec = std::get_if<SpeculativeWork>(&work.operation);
        output.logprobs  = resources.readout->collect_round(
            extent(b), spec ? spec->draft_extents[b] + 1U : 1U, output.tokens, row.logprobs);
    }
    const auto* forward = std::get_if<ForwardWork>(&work.operation);
    if (b != 0 || !forward || !forward->readout) return;
    for (const auto index : f.prompt_indices)
        output.prompt_logprobs.push_back(resources.readout->collect_prompt(
            index, forward->readout->next_ids.at(index), forward->readout->options));
}

// Fork routed-expert observation. Called right after a target forward was enqueued (eager or
// Graph): names its valid token columns and mirrors the trace before the host synchronization.
// Column layouts: packed prefill concatenates segments in batch-member order; the sequence route
// holds one row; decode slot i owns column i; DSpark verify slot i owns columns [i*W, i*W+W).
void RankProgramImpl::trace_forward() {
    if (!route_trace) return;
    auto& f          = *compute;
    const auto& work = f.request.work;
    const auto rows  = work_rows(work);
    const auto* spec = std::get_if<SpeculativeWork>(&work.operation);
    auto& columns    = f.trace_columns;
    columns.clear();
    std::uint32_t traced = 0;
    if (f.packed) {
        f.trace_kind = ExpertRouteKind::Prefill;
        for (const auto member : f.physical.members) {
            const auto& r = rows[member];
            for (std::uint32_t j = 0; j < r.ids.size(); ++j)
                columns.push_back({r.member.residency.lane.value, r.main_frontier + j, traced++});
        }
    } else if (f.sequence) {
        f.trace_kind  = ExpertRouteKind::Prefill;
        const auto& r = f.window ? *f.window : rows.front();
        for (std::uint32_t j = 0; j < f.tokens; ++j)
            columns.push_back({r.member.residency.lane.value, r.main_frontier + j, j});
        traced = f.tokens;
    } else {
        f.trace_kind = spec ? ExpertRouteKind::MtpVerify : ExpertRouteKind::Decode;
        const auto width = static_cast<std::uint32_t>(f.batch.tokens);
        for (std::size_t slot = 0; slot < f.physical.members.size(); ++slot) {
            const auto logical = f.physical.members[slot];
            const auto& r      = rows[logical];
            const auto count   = spec ? spec->draft_extents[logical] + 1U : 1U;
            for (std::uint32_t j = 0; j < count; ++j)
                columns.push_back({r.member.residency.lane.value, r.main_frontier + j,
                                   static_cast<std::uint32_t>(slot) * width + j});
        }
        traced = width * static_cast<std::uint32_t>(f.batch.rows);
    }
    if (columns.empty()) return;
    route_trace->download(extent(traced), cuda.stream());
}

void RankProgramImpl::collect_trace() {
    auto& f = *compute;
    if (!route_trace || f.trace_columns.empty()) return;
    route_trace->record(f.trace_kind, f.trace_columns);
    f.trace_columns.clear();
    auto records = route_trace->take();
    f.result.routes.insert(f.result.routes.end(), std::make_move_iterator(records.begin()),
                           std::make_move_iterator(records.end()));
}

} // namespace ninfer::models::inkling2::detail
