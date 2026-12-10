#include "models/qwen4_exp/program/internal.h"
#include "core/device_memory.h"
#include "core/platform.h"
#include "core/startup.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <string_view>
#include <type_traits>

namespace ninfer::models::qwen4_exp::detail {
namespace {
bool same_member(const runtime::ExecutionMember& a, const runtime::ExecutionMember& b) {
    return a.sequence == b.sequence && a.residency == b.residency;
}

void check_selectors(context::StateSelectors offsets, const StateImageStorage& storage) {
    (void)storage.image(offsets.source);
    (void)storage.image(offsets.destination);
}

void check_table(context::TableRow row, std::uint32_t pool, const QsaCache& cache) {
    if (!row.valid() || row.pool_id != pool ||
        row.index >= static_cast<std::uint32_t>(cache.tables().row_count()))
        throw std::invalid_argument("Qwen4Exp table row exceeds its local pool");
}
} // namespace

RankProgramImpl::RankProgramImpl(const execution::Parameters& p, ExecutionPlan plan,
                                 DeviceContext& d, const StartupObserver& observer,
                                 ParallelBinding binding)
    : parameters(p), device(d), cuda(d.execution_view()),
      resources(p, std::move(plan), d, observer), ple_inputs(d), ple_ready(d), draft_copied(d),
      draft_output(resources.plan.pinned_draft_bytes), shape(resources.plan.shape),
      prefill_timer(d), gpu_timer(d, shape.gpu_timing), compute_done(d), context_done(d),
      bindings(shape.max_concurrency), input_rows(shape.max_concurrency),
      mtp_rows(shape.max_concurrency), valid_rows(shape.max_concurrency),
      lane_shortlist(shape.max_concurrency) {
    if (const char* env = std::getenv("NINFER_L2_PERSIST");
        env != nullptr && std::string_view(env) == "1")
        l2_persistence_enabled = true;
    if (binding.group) parallel.emplace(binding);
    if (parameters.profile->local.size != (parallel ? parallel->size() : 1))
        throw std::logic_error("Qwen4Exp Program communication differs from its weight partition");
    if (resources.ple_prepare) host_ple = std::make_unique<PlePipeline>(resources, d);
    if (const auto& trace = resources.plan.persistent.buffers.route_trace) {
        route_host.emplace(resources.plan.pinned_trace_bytes);
        route_trace.emplace(resources.tensor(*trace), static_cast<std::int32_t*>(route_host->data()),
                            static_cast<std::uint32_t>(p.text.layers.size()), p.mtp.has_value(),
                            shape.draft_tokens, shape.max_concurrency,
                            static_cast<std::int32_t>(p.profile->config.text.moe.top_k),
                            static_cast<std::int32_t>(p.profile->config.text.moe.experts));
    }
    if (resources.plan.persistent.buffers.grammar_masks) {
        mask_cache.reset(shape.max_concurrency,
                         static_cast<std::size_t>(
                             resources.plan.persistent.buffers.grammar_masks->shape[1]));
    }
    initialize_shortlist();
}

RankProgramImpl::~RankProgramImpl() {
    try {
        drain();
    } catch (const std::logic_error&) { std::terminate(); } catch (...) {
    }
    overlay_graphs.reset();
    prefill_graphs.reset();
    graphs.reset();
    for (auto& resident : bindings)
        if (resident) retire_vision(*resident);
}

ResidentBinding& RankProgramImpl::binding(runtime::ResidencyId residency) {
    if (residency.lane.value >= shape.max_concurrency)
        throw std::logic_error("Qwen4Exp residency lane is not available");
    auto& resident = bindings[residency.lane.value];
    if (!resident || resident->member.residency != residency)
        throw std::logic_error("stale Qwen4Exp residency");
    return *resident;
}

void RankProgramImpl::validate_work(const Work& work, runtime::FrameKind kind) const {
    WorkContract{shape,
                 parameters.profile->config.text.vocabulary,
                 parameters.profile->public_tokens,
                 bool(parameters.mtp),
                 bool(parameters.vision),
                 parameters.profile->control_token_limit,
                 resources.plan.batches,
                 resources.plan.decode_routes}
        .validate(work, kind);
    const auto check_resident = [&](const runtime::ExecutionMember& member) {
        const auto& resident = bindings[member.residency.lane.value];
        if (!resident || !same_member(resident->member, member))
            throw std::logic_error("Qwen4Exp work refers to a stale resident");
    };
    for (const auto& row : work_rows(work)) {
        check_resident(row.member);
        check_selectors(row.states.at(parameters.profile->local.rank), resources.states->storage());
        check_table(row.main_table, 0, *resources.main);
        if (parameters.mtp) check_table(row.mtp_table, 1, *resources.mtp);
    }
    if (const auto* forward = std::get_if<ForwardWork>(&work.operation);
        forward && forward->prefetch)
        check_resident(forward->prefetch->member);
    if (const auto* context = std::get_if<ContextWork>(&work.operation)) {
        std::vector<std::uint32_t> released;
        released.reserve(context->releases.size());
        for (const auto residency : context->releases) {
            const auto lane = residency.lane.value;
            if (!bindings[lane] || bindings[lane]->member.residency != residency)
                throw std::logic_error("Qwen4Exp release refers to a stale resident");
            released.push_back(lane);
            if (compute)
                for (const auto& row : work_rows(compute->request.work))
                    if (row.member.residency == residency)
                        throw std::logic_error("Qwen4Exp resident still has live compute");
        }
        std::sort(released.begin(), released.end());
        const auto is_released = [&](std::uint32_t lane) {
            return std::binary_search(released.begin(), released.end(), lane);
        };
        for (const auto& resident : context->bindings) {
            const auto lane = resident.member.residency.lane.value;
            if ((bindings[lane] && !is_released(lane)) ||
                (bindings[lane] && bindings[lane]->member.residency == resident.member.residency))
                throw std::logic_error("Qwen4Exp residency is already installed");
            for (std::size_t i = 0; i < bindings.size(); ++i)
                if (bindings[i] && !is_released(i) &&
                    bindings[i]->member.sequence == resident.member.sequence)
                    throw std::logic_error("Qwen4Exp sequence is already resident");
        }
    }
    const auto& actions =
        kind == runtime::FrameKind::Context ? resources.context_actions : resources.compute_actions;
    actions->validate(local_actions(work.actions, parameters.profile->local.rank));
}

void RankProgramImpl::validate_decision(runtime::ExecutionTicket ticket,
                                        const runtime::DecisionInput& input) const {
    if (!compute || compute->request.ticket != ticket || !compute->decision_requested ||
        compute->decision || input.stage != 0 || compute->phase == ComputePhase::PendingCommit ||
        compute->phase == ComputePhase::Retiring)
        throw std::logic_error("Qwen4Exp decision does not match the active execution");
    const auto& frame = *compute;
    std::vector<std::uint32_t> positions(frame.rows.size());
    for (std::size_t b = 0; b < frame.rows.size(); ++b)
        if (frame.rows[b].constrained)
            positions[b] = frame.verify ? frame.verify->extents[b] + 1 : 1;
    validate_decision_rows(input, 0, parameters.profile->public_tokens,
                           {positions.data(), frame.rows.size()});
}

void RankProgramImpl::supply(runtime::ExecutionTicket ticket, runtime::CommandSequence command,
                             runtime::DecisionInput&& input) {
    if (!compute || compute->request.ticket != ticket)
        throw std::logic_error("Qwen4Exp decision refers to an inactive execution");
    compute->decision   = std::move(input);
    compute->retirement = command;
}

void RankProgramImpl::prepare_commit(runtime::ExecutionTicket ticket, const Commit& commit) const {
    if (!compute || compute->request.ticket != ticket ||
        compute->phase != ComputePhase::PendingCommit)
        throw std::logic_error("Qwen4Exp commit does not match the pending execution");
    const auto& frame = *compute;
    WorkContract{shape,
                 parameters.profile->config.text.vocabulary,
                 parameters.profile->public_tokens,
                 bool(parameters.mtp),
                 bool(parameters.vision),
                 parameters.profile->control_token_limit,
                 resources.plan.batches,
                 resources.plan.decode_routes}
        .validate_commit(frame.request.work, frame.result.rows, commit);
    for (const auto& row : commit.rows)
        check_selectors(row.states.at(parameters.profile->local.rank), resources.states->storage());
    resources.compute_actions->validate(
        local_actions(commit.actions, parameters.profile->local.rank));
}

bool RankProgramImpl::can_discard(runtime::ExecutionTicket ticket) const {
    if (!compute || compute->request.ticket != ticket) return false;
    return compute->phase == ComputePhase::PendingCommit ||
           compute->phase == ComputePhase::AwaitResult ||
           (compute->phase == ComputePhase::Decision && !compute->decision);
}

PleResidencyStatus RankProgramImpl::ple_residency_status() const {
    PleResidencyStatus out;
    const auto& ple_params = parameters.model.definition().ple_parameters();
    const auto& table      = parameters.model.ple_table();
    if (std::holds_alternative<DevicePleTable>(table)) {
        out.current    = PlePlacement::Device;
        out.released   = false;
        out.held_bytes = parameters.model.device_ple_bytes();
        out.max_bytes  = out.held_bytes;
    } else if (std::holds_alternative<std::shared_ptr<const ple::host::Table>>(table)) {
        out.current    = PlePlacement::Host;
        out.released   = true;
        out.host_bytes = parameters.model.host_ple_bytes();
        try {
            out.max_bytes = ple::host::Table::device_backing_bytes(ple_params);
        } catch (const std::exception&) {
            out.supported = false;
            out.reason    = "PLE shard layout cannot be promoted to Device PLE";
            return out;
        }
    } else {
        out.current   = PlePlacement::Disk;
        out.released  = true;
        out.supported = false;
        out.reason    = "Disk PLE does not support live Host/Device PLE transitions";
        return out;
    }
    if constexpr (NINFER_SHARED_PHYSICAL_MEMORY != 0) {
        out.supported = false;
        out.reason    = "live PLE eviction is unsupported on unified-memory devices";
        return out;
    }
    if (parallel) {
        out.supported = false;
        out.reason    = "live PLE eviction requires single-rank execution";
        return out;
    }
    if (parameters.dflash2_drafter) {
        out.supported = false;
        out.reason    = "DFlash2 requires Resident Device PLE";
        return out;
    }
    if (shape.lookup_min_match != 0) {
        out.supported = false;
        out.reason    = "lookup drafts require Resident Device PLE";
        return out;
    }
    if (!resources.buffers().ple_embedding) {
        out.supported = false;
        out.reason    = "execution plan did not reserve dual-mode PLE staging";
        return out;
    }
    if (const auto* ov = parameters.model.overlays()) {
        for (const auto& slot : ov->list_overlays()) {
            if (slot.kind == OverlayKind::PleEngramV1) {
                out.supported = false;
                out.reason    = "cannot evict PLE while a ple_engram_v1 overlay is mounted (" +
                             slot.id + ")";
                return out;
            }
        }
    }
    out.supported = true;
    return out;
}

PleResidencyTransition RankProgramImpl::set_ple_residency(ModelShard& model, PlePlacement target,
                                                          std::size_t desktop_reserve_bytes,
                                                          std::size_t headroom_bytes) {
    if (target != PlePlacement::Host && target != PlePlacement::Device)
        throw std::invalid_argument("live PLE residency target must be 'host' or 'device'");
    if (compute || context)
        throw std::logic_error("live PLE residency transition requires an idle program");
    const auto status = ple_residency_status();
    if (!status.supported) throw std::invalid_argument(status.reason);
    if (target == status.current) {
        return {.changed    = false,
                .previous   = status.current,
                .current    = status.current,
                .held_bytes = status.held_bytes,
                .host_bytes = status.host_bytes,
                .elapsed_ms = 0.0};
    }

    const auto& ple_params = model.definition().ple_parameters();
    const auto snapshot    = device_memory_snapshot(device.device());
    if (target == PlePlacement::Host) {
        if (const auto* ov = model.overlays()) {
            for (const auto& slot : ov->list_overlays()) {
                if (slot.kind == OverlayKind::PleEngramV1)
                    throw std::runtime_error(
                        "cannot evict PLE to Host while a ple_engram_v1 overlay is mounted (" +
                        slot.id + ")");
            }
        }
        const auto needed_host =
            ple::host::Table::memory_bytes(ple_params) + ple::host::kHostReserveBytes;
        if (snapshot.system_available_bytes < needed_host)
            throw std::runtime_error("insufficient Host RAM to evict PLE while preserving the "
                                     "8 GiB OS reserve");
    } else {
        const auto needed_vram =
            ple::host::Table::device_backing_bytes(ple_params) + desktop_reserve_bytes +
            headroom_bytes;
        if (snapshot.free_bytes < needed_vram)
            throw std::runtime_error("insufficient free GPU VRAM to reclaim PLE onto the device "
                                     "while preserving desktop reserve and headroom");
    }

    const auto t0 = std::chrono::steady_clock::now();
    resources.synchronize();
    release_graphs();

    const auto install_host_pipeline = [&] {
        const auto& host_table =
            *std::get<std::shared_ptr<const ple::host::Table>>(model.ple_table());
        resources.ple_upload = std::make_unique<ple::UploadSlots>(
            device, resources.plan.ple.max_positions, 2,
            parameters.profile->config.text.ple.embedding);
        resources.ple_prepare = std::make_unique<ple::disk::PrepareService>(
            host_table, parameters.profile->config.text.ple.eos, resources.plan.ple,
            resources.ple_upload->host_slots());
        resources.active_ple_upload        = resources.ple_upload->memory();
        resources.active_ple_prepare_bytes = resources.ple_prepare->memory_bytes();
        host_ple                           = std::make_unique<PlePipeline>(resources, device);
    };
    const auto teardown_host_pipeline = [&] {
        if (host_ple) {
            host_ple->drain();
            host_ple.reset();
        }
        resources.ple_prepare.reset();
        resources.synchronize();
        resources.ple_upload.reset();
        resources.active_ple_upload        = {};
        resources.active_ple_prepare_bytes = 0;
    };
    const auto rebuild_graphs = [&] {
        if (!shape.cuda_graph) return;
        (void)initialize_graphs(GraphPreparationMode::Capture);
        prepare_overlay_graphs();
    };

    if (target == PlePlacement::Host) {
        try {
            model.evict_ple_to_host(device.transfer_view());
            install_host_pipeline();
            rebuild_graphs();
        } catch (...) {
            if (std::holds_alternative<DevicePleTable>(model.ple_table())) {
                try {
                    teardown_host_pipeline();
                    rebuild_graphs();
                } catch (...) {}
            }
            throw;
        }
    } else {
        teardown_host_pipeline();
        try {
            model.reclaim_ple_to_device(device);
            rebuild_graphs();
        } catch (...) {
            if (std::holds_alternative<std::shared_ptr<const ple::host::Table>>(model.ple_table())) {
                try {
                    install_host_pipeline();
                    rebuild_graphs();
                } catch (...) {}
            }
            throw;
        }
    }
    resources.synchronize();
    const auto elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const auto after = ple_residency_status();
    return {.changed    = true,
            .previous   = status.current,
            .current    = after.current,
            .held_bytes = after.held_bytes,
            .host_bytes = after.host_bytes,
            .elapsed_ms = elapsed_ms};
}

} // namespace ninfer::models::qwen4_exp::detail

namespace ninfer::models::qwen4_exp {
RankProgram::RankProgram(const execution::Parameters& parameters, ExecutionPlan plan,
                         DeviceContext& device, const StartupObserver& observer,
                         ParallelBinding binding)
    : impl_(std::make_unique<detail::RankProgramImpl>(parameters, std::move(plan), device, observer,
                                                      binding)) {}

GraphPreparationSample RankProgram::prepare_execution(GraphPreparationMode mode) {
    return impl_->initialize_graphs(mode);
}

void RankProgram::release_execution() { impl_->release_graphs(); }

bool RankProgram::needs_overlay_graph_refresh() const {
    return impl_->needs_overlay_graph_refresh();
}

void RankProgram::prepare_overlay_graphs() { impl_->prepare_overlay_graphs(); }

void RankProgram::release_overlay_graphs_if_unused() { impl_->release_overlay_graphs_if_unused(); }

PleResidencyStatus RankProgram::ple_residency_status() const {
    return impl_->ple_residency_status();
}

PleResidencyTransition RankProgram::set_ple_residency(ModelShard& model, PlePlacement target,
                                                      std::size_t desktop_reserve_bytes,
                                                      std::size_t headroom_bytes) {
    return impl_->set_ple_residency(model, target, desktop_reserve_bytes, headroom_bytes);
}

RankProgram::~RankProgram() = default;

SessionPlan RankProgram::session_plan() const {
    auto plan = plan_session(impl_->resources.plan);
    return plan;
}

void RankProgram::validate_work(const Work& work, runtime::FrameKind kind) const {
    impl_->validate_work(work, kind);
}

void RankProgram::start(runtime::ExecutionRequest<ExecutionTypes>&& request) {
    impl_->start(std::move(request));
}

void RankProgram::validate_decision(runtime::ExecutionTicket ticket,
                                    const runtime::DecisionInput& input) const {
    impl_->validate_decision(ticket, input);
}

void RankProgram::supply(runtime::ExecutionTicket ticket, runtime::CommandSequence command,
                         runtime::DecisionInput&& input) {
    impl_->supply(ticket, command, std::move(input));
}

void RankProgram::prepare_commit(runtime::ExecutionTicket ticket, Commit& commit) const {
    impl_->prepare_commit(ticket, commit);
}

void RankProgram::commit(runtime::ExecutionTicket ticket, runtime::CommandSequence command,
                         Commit&& commit) {
    impl_->commit(ticket, command, std::move(commit));
}

bool RankProgram::can_discard(runtime::ExecutionTicket ticket) const {
    return impl_->can_discard(ticket);
}

void RankProgram::discard(runtime::ExecutionTicket ticket, runtime::CommandSequence command) {
    impl_->discard(ticket, command);
}

std::optional<runtime::ExecutionEvent<ExecutionTypes>> RankProgram::poll() { return impl_->poll(); }

void RankProgram::drain() { impl_->drain(); }

void RankProgram::wait_for_device() const { impl_->wait_for_device(); }

std::optional<GraphMemorySummary> RankProgram::graph_memory_observation() const {
    return impl_->graph_memory;
}

RankMemoryBudget RankProgram::resource_budget() const {
    RankMemoryBudget result;
    const auto& plan                         = impl_->resources.plan;
    result.runtime_reservation_bytes         = plan.device_reservation_bytes();
    result.minimum_runtime_reservation_bytes = plan.capacity.minimum_runtime_reservation_bytes;
    result.context_capacity_bytes            = plan.capacity.device_bytes;
    result.minimum_context_capacity_bytes    = plan.capacity.minimum_device_bytes;
    result.context_control_budget_bytes      = plan.capacity.metadata_budget_bytes;
    result.graphs                            = impl_->graph_memory;
    return result;
}

RankMemoryUsage RankProgram::observe_resources() const { return impl_->observe_resources(); }

MemorySpan RankProgram::input_storage() {
    return impl_->resources.vision ? impl_->resources.vision->staging() : MemorySpan{};
}

void RankProgram::reset_measurement_peaks() noexcept { impl_->reset_measurement_peaks(); }

} // namespace ninfer::models::qwen4_exp
