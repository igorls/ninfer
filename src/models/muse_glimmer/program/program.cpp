#include "models/muse_glimmer/program/internal.h"

#include "core/transfer.h"
#include "models/muse_glimmer/program/graph_inputs.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::muse_glimmer::detail {
namespace {

bool same_member(const runtime::ExecutionMember& a, const runtime::ExecutionMember& b) {
    return a.sequence == b.sequence && a.residency == b.residency;
}

} // namespace

RankProgramImpl::RankProgramImpl(const execution::Parameters& p, std::unique_ptr<Resources> r,
                                 DeviceContext& d)
    : parameters(p), device(d), cuda(d.execution_view()), owner(std::move(r)), resources(*owner),
      shape(resources.plan.shape), frame(resources.plan.frame),
      sampling_config_staging(frame.sampling ? frame.sampling->region.bytes : 0),
      timer(d, shape.gpu_timing), compute_done(d), context_done(d), drafts_done(d) {
    bindings.resize(shape.max_concurrency);
    if (frame.grammar_masks) {
        mask_cache.reset(shape.max_concurrency,
                         static_cast<std::size_t>(frame.grammar_masks->shape[1]));
    }
    if (p.profile != resources.plan.profile)
        throw std::invalid_argument("MuseGlimmer resources have another profile");
    if (shape.gpu_timing) prefill_timer.emplace(d);
}

RankProgramImpl::~RankProgramImpl() {
    try {
        drain();
    } catch (const std::logic_error&) { std::terminate(); } catch (...) {
    }
    overlay_graphs.reset();
    overlay_graph_plan.reset();
    graphs.reset();
    graph_inputs.reset();
}

WorkContract RankProgramImpl::contract() const {
    return {shape,
            resources.plan.batches,
            parameters.profile->config.text.vocabulary,
            parameters.profile->public_tokens,
            parameters.profile->local.size,
            resources.vision ? resources.vision->capacity().max_features : 0,
            parameters.profile->control_token_limit,
            resources.plan.decode_routes};
}

void RankProgramImpl::validate_work(const Work& work, runtime::FrameKind kind) const {
    contract().validate(work, kind);
    const auto rank   = parameters.profile->local.rank;
    const auto active = [&](const runtime::ExecutionMember& m) {
        const auto& binding = bindings.at(m.residency.lane.value);
        if (!binding || !same_member(*binding, m))
            throw std::logic_error("MuseGlimmer stale residency");
    };
    for (const auto& row : work_rows(work)) {
        active(row.member);
        const auto offsets = row.states.at(rank);
        (void)resources.states.image().image(offsets.source);
        (void)resources.states.image().image(offsets.destination);
        if (row.main_table.index >= std::uint32_t(resources.main.tables().matrix().ne[1]))
            throw std::invalid_argument("MuseGlimmer table row exceeds rank storage");
    }
    if (const auto* c = std::get_if<ContextWork>(&work.operation)) {
        std::vector<std::uint8_t> released(bindings.size());
        for (auto r : c->releases) {
            if (!bindings[r.lane.value] || bindings[r.lane.value]->residency != r)
                throw std::logic_error("MuseGlimmer stale residency release");
            if (compute)
                for (const auto& row : work_rows(compute->request.work))
                    if (row.member.residency == r)
                        throw std::logic_error("MuseGlimmer residency has live compute");
            released[r.lane.value] = true;
        }
        for (const auto& b : c->bindings) {
            const auto lane = b.member.residency.lane.value;
            if (bindings[lane] &&
                (!released[lane] || bindings[lane]->residency == b.member.residency))
                throw std::logic_error("MuseGlimmer residency already installed");
            for (std::size_t i = 0; i < bindings.size(); ++i)
                if (bindings[i] && !released[i] && bindings[i]->sequence == b.member.sequence)
                    throw std::logic_error("MuseGlimmer sequence already bound");
        }
    }
    const auto& migration =
        kind == runtime::FrameKind::Compute ? resources.compute_actions : resources.context_actions;
    migration->validate(local_actions(work.actions, rank));
}

void RankProgramImpl::start(runtime::ExecutionRequest<ExecutionTypes>&& request) {
    if (drained) throw std::logic_error("MuseGlimmer Program is drained");
    const auto rank = parameters.profile->local.rank;
    if (request.ticket.frame.kind == runtime::FrameKind::Context) {
        if (context) throw std::logic_error("MuseGlimmer context frame is occupied");
        context          = std::make_unique<ContextFrame>();
        context->request = std::move(request);
        resources.context_actions->submit(local_actions(context->request.work.actions, rank));
        advance_context();
    } else {
        if (compute) throw std::logic_error("MuseGlimmer compute frame is occupied");
        compute             = std::make_unique<ComputeFrame>();
        compute->request    = std::move(request);
        compute->retirement = compute->request.command;
        compute->result.rows.resize(work_rows(compute->request.work).size());
        resources.compute_actions->submit(local_actions(compute->request.work.actions, rank));
        install_readouts();
        timer.begin();
        request_decision();
        advance_compute();
    }
}

void RankProgramImpl::validate_decision(runtime::ExecutionTicket ticket,
                                        const runtime::DecisionInput& in) const {
    if (!compute || compute->request.ticket != ticket || !compute->requested || compute->decision ||
        compute->phase == ComputePhase::Retiring || compute->phase == ComputePhase::PendingCommit)
        throw std::logic_error("MuseGlimmer decision has no pending request");
    contract().validate(compute->request.work, *compute->requested, in);
}

void RankProgramImpl::supply(runtime::ExecutionTicket ticket, runtime::CommandSequence command,
                             runtime::DecisionInput&& in) {
    validate_decision(ticket, in);
    compute->decision   = std::move(in);
    compute->retirement = command;
}

void RankProgramImpl::prepare_commit(runtime::ExecutionTicket ticket, const Commit& commit) const {
    if (!compute || compute->request.ticket != ticket ||
        compute->phase != ComputePhase::PendingCommit)
        throw std::logic_error("MuseGlimmer commit has no pending result");
    contract().validate_commit(compute->request.work, compute->result.rows, commit);
    resources.compute_actions->validate(
        local_actions(commit.actions, parameters.profile->local.rank));
}

bool RankProgramImpl::can_discard(runtime::ExecutionTicket ticket) const {
    return compute && compute->request.ticket == ticket && compute->phase != ComputePhase::Retiring;
}

void RankProgramImpl::discard(runtime::ExecutionTicket ticket, runtime::CommandSequence command) {
    if (!can_discard(ticket)) throw std::logic_error("MuseGlimmer discard has no active execution");
    std::erase_if(events, [&](const auto& e) {
        return std::visit([&](const auto& v) { return v.ticket == ticket; }, e);
    });
    timer.resolve();
    timer.record_retirement();
    compute_done.record(cuda.stream());
    compute->release_vision = true;
    compute->phase          = ComputePhase::Retiring;
    compute->retirement     = command;
}

void RankProgramImpl::drain() {
    if (drained) return;
    std::exception_ptr error;
    try {
        resources.synchronize();
    } catch (...) { error = std::current_exception(); }
    if (resources.vision)
        if (const auto* active = resources.vision->current()) resources.vision->release(active->id);
    compute.reset();
    context.reset();
    events.clear();
    for (auto& b : bindings) b.reset();
    drained = true;
    if (error) std::rethrow_exception(error);
}

std::optional<runtime::ExecutionEvent<ExecutionTypes>> RankProgramImpl::poll() {
    advance_context();
    advance_compute();
    if (events.empty()) return {};
    auto out = std::move(events.front());
    events.pop_front();
    return out;
}

// Sleeps on the active stream (or the draft-readback event while waiting to request
// constrained grammar masks, so mask evaluation overlaps the in-flight target forward).
void RankProgramImpl::wait_for_device() const {
    if (compute) {
        if (compute->phase == ComputePhase::Decision && !compute->requested && !compute->decision &&
            std::holds_alternative<SpeculativeWork>(compute->request.work.operation))
            drafts_done.synchronize();
        else
            device.synchronize();
    } else if (context) {
        device.synchronize_transfer();
    }
}

void RankProgramImpl::advance_context() {
    if (!context) return;
    auto& f          = *context;
    const auto& work = std::get<ContextWork>(f.request.work.operation);
    if (!f.submitted) {
        const auto transfer   = device.transfer_view();
        const auto vocabulary = parameters.profile->public_tokens;
        for (auto r : work.releases) {
            retire_vision(r);
            bindings[r.lane.value].reset();
        }
        for (std::size_t index = 0; index < work.bindings.size(); ++index) {
            const auto& b   = work.bindings[index];
            const auto lane = b.member.residency.lane.value;
            bindings[lane]  = b.member;
            if (!frame.token_counts) continue;
            auto counts = resources.tensor(*frame.token_counts).slice(1, lane, 1);
            if (b.counts.empty()) {
                fill_bytes_async({counts.data, counts.bytes(), transfer.device()}, 0, transfer);
            } else {
                auto* host_buf = static_cast<std::int32_t*>(resources.context_counts().data);
                b.counts.restore({host_buf, vocabulary});
                copy_bytes_async({counts.data, counts.bytes(), transfer.device()},
                                 {host_buf, counts.bytes(), Device::cpu(), true}, transfer);
            }
            // Fork: repetition penalty reads an immutable prompt-membership bitset per lane,
            // staged through this binding's own pinned words after the counts.
            if (!b.prompt_tokens.empty() && frame.prompt_presence) {
                auto bits  = resources.tensor(*frame.prompt_presence).slice(1, lane, 1);
                auto* host = static_cast<std::int32_t*>(resources.context_counts().data) +
                             std::size_t(vocabulary) + index * std::size_t(bits.ne[0]);
                std::fill_n(host, bits.ne[0], 0);
                for (const auto token : b.prompt_tokens) {
                    if (token < 0 || static_cast<std::uint32_t>(token) >= vocabulary) continue;
                    host[token / 32] = static_cast<std::int32_t>(
                        static_cast<std::uint32_t>(host[token / 32]) | (1U << (token % 32)));
                }
                copy_bytes_async({bits.data, bits.bytes(), transfer.device()},
                                 {host, bits.bytes(), Device::cpu(), true}, transfer);
            }
        }
        context_done.record(transfer.stream());
        f.submitted = true;
    }
    if (!context_done.ready()) return;
    const auto transfers = resources.context_actions->observations();
    ContextResult result{{transfers.begin(), transfers.end()}};
    resources.context_actions->finish();
    const auto ticket  = f.request.ticket;
    const auto command = f.request.command;
    context.reset();
    events.emplace_back(runtime::ResultReady<ExecutionTypes>{ticket, Result(std::move(result))});
    events.emplace_back(runtime::DeviceRetired{ticket, command, observation()});
}

RankExecutionObservation RankProgramImpl::observation() const {
    RankExecutionObservation out;
    const auto peak            = std::max({resources.workspace.peak_used(),
                                resources.vision ? resources.vision->workspace_peak_bytes() : 0,
                                graphs ? graphs->workspace_peak() : 0,
                                overlay_graphs ? overlay_graphs->workspace_peak() : 0});
    out.workspace_peak_bytes   = std::max(lifetime_peak, peak);
    out.measurement_peak_bytes = peak;
    return out;
}

RankMemoryUsage RankProgramImpl::memory() const {
    auto out                             = resources.observe();
    out.allocations.device_weights_bytes = parameters.device_weight_bytes;
    out.allocations.host_weights_bytes   = parameters.host_weight_bytes;
    const auto execution                 = observation();
    out.workspace.required_peak_bytes    = execution.workspace_peak_bytes;
    out.workspace.measurement_peak_bytes = execution.measurement_peak_bytes;
    return out;
}

RankMemoryBudget RankProgramImpl::budget() const {
    const auto& c = resources.plan.capacity;
    RankMemoryBudget out{.runtime_reservation_bytes         = c.runtime_reservation_bytes,
                         .minimum_runtime_reservation_bytes = c.minimum_runtime_reservation_bytes,
                         .context_capacity_bytes            = c.device_bytes,
                         .minimum_context_capacity_bytes    = c.minimum_device_bytes,
                         .context_control_budget_bytes      = c.control_reservation_bytes};
    if (graphs) out.graphs = graph_memory;
    return out;
}

void RankProgramImpl::reset_peaks() {
    lifetime_peak = observation().workspace_peak_bytes;
    resources.workspace.reset_peak();
    if (resources.vision) resources.vision->reset_peaks();
    if (graphs) graphs->reset_workspace_peak();
    if (overlay_graphs) overlay_graphs->reset_workspace_peak();
}

} // namespace ninfer::models::muse_glimmer::detail

namespace ninfer::models::muse_glimmer {

RankProgram::RankProgram(const execution::Parameters& p, std::unique_ptr<Resources> r,
                         DeviceContext& d)
    : impl_(std::make_unique<detail::RankProgramImpl>(p, std::move(r), d)) {}

RankProgram::~RankProgram() = default;

void RankProgram::validate_work(const Work& w, runtime::FrameKind k) const {
    impl_->validate_work(w, k);
}

void RankProgram::start(runtime::ExecutionRequest<ExecutionTypes>&& r) {
    impl_->start(std::move(r));
}

void RankProgram::validate_decision(runtime::ExecutionTicket t,
                                    const runtime::DecisionInput& d) const {
    impl_->validate_decision(t, d);
}

void RankProgram::supply(runtime::ExecutionTicket t, runtime::CommandSequence c,
                         runtime::DecisionInput&& d) {
    impl_->supply(t, c, std::move(d));
}

void RankProgram::prepare_commit(runtime::ExecutionTicket t, Commit& c) const {
    impl_->prepare_commit(t, c);
}

void RankProgram::commit(runtime::ExecutionTicket t, runtime::CommandSequence s, Commit&& c) {
    impl_->commit(t, s, std::move(c));
}

void RankProgram::discard(runtime::ExecutionTicket t, runtime::CommandSequence c) {
    impl_->discard(t, c);
}

bool RankProgram::can_discard(runtime::ExecutionTicket t) const { return impl_->can_discard(t); }

std::optional<runtime::ExecutionEvent<ExecutionTypes>> RankProgram::poll() { return impl_->poll(); }

void RankProgram::drain() { impl_->drain(); }

void RankProgram::wait_for_device() const { impl_->wait_for_device(); }

const ExecutionPlan& RankProgram::plan() const { return impl_->resources.plan; }

MemorySpan RankProgram::input_storage() {
    return impl_->resources.vision ? impl_->resources.vision->staging() : MemorySpan{};
}

RankMemoryUsage RankProgram::observe_resources() const { return impl_->memory(); }

RankMemoryBudget RankProgram::resource_budget() const { return impl_->budget(); }

GraphPreparationSample RankProgram::prepare_execution(GraphPreparationMode mode) {
    return impl_->prepare_graphs(mode);
}

void RankProgram::release_execution() { impl_->release_graphs(); }

bool RankProgram::needs_overlay_graph_refresh() const {
    return impl_->needs_overlay_graph_refresh();
}

void RankProgram::prepare_overlay_graphs() { impl_->prepare_overlay_graphs(); }

void RankProgram::release_overlay_graphs_if_unused() {
    impl_->release_overlay_graphs_if_unused();
}

void RankProgram::reset_measurement_peaks() noexcept { impl_->reset_peaks(); }

} // namespace ninfer::models::muse_glimmer
