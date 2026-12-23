#pragma once
#include "models/common/graph_preparation.h"
#include "runtime/executor/contract.h"

namespace ninfer::runtime {
[[nodiscard]] SessionEpoch next_session_epoch() noexcept;
}

#include "runtime/engine/startup.inl"

namespace ninfer::runtime::detail {

struct LocalPreparedDeviceRuntime {
    using DeviceHandle = std::unique_ptr<DeviceContext>;

    static DeviceHandle create_device(int device_id) {
        return std::make_unique<DeviceContext>(device_id);
    }

    static DeviceMemorySnapshot snapshot(const DeviceHandle& device) {
        return device_memory_snapshot(device->device());
    }

    static void synchronize(DeviceHandle& device) { device->synchronize(); }

    template <class Setup>
    static BuiltModel<typename Setup::Types>
    finish_instance(Setup& setup, DeviceHandle device,
                    std::unique_ptr<RankModelInstance<typename Setup::Types>> instance,
                    typename Setup::Types::Frontend frontend,
                    typename Setup::Types::PreparedSession session, StartupMemorySummary memory,
                    LoadSummary load, ContextMachineCostModel cost_model,
                    std::uint32_t max_concurrency) {
        using Types   = typename Setup::Types;
        auto worker   = std::make_unique<RankWorker<Types>>(std::move(device), std::move(instance));
        auto executor = std::make_unique<LocalExecutor<Types>>(
            std::move(worker), next_session_epoch(), max_concurrency);
        auto inference = std::make_unique<InferenceInstance<Types>>(
            setup.definition(), std::move(frontend), std::move(executor), std::move(session),
            std::move(memory));
        return {std::move(inference), std::move(load), std::move(cost_model)};
    }
};

// Native preparation owns weights, calibration and execution resources through activation.
// The same preparation contract serves local and distributed rank ownership.
template <class Setup, class DeviceRuntime = LocalPreparedDeviceRuntime,
          class Reader = artifact::Reader>
auto build_prepared_local_model(const Reader& reader, EngineOptions& options,
                                std::chrono::steady_clock::time_point start) {
    using Types = typename Setup::Types;
    std::unique_ptr<Reader> rank_reader;
    if (options.deployment && options.deployment->ranks.size() == 1) {
        const auto& node = options.deployment->nodes.front();
        for (const auto& [key, value] : node.environment) {
#if defined(_WIN32)
            const auto error = ::_putenv_s(key.c_str(), value.c_str());
#else
            const auto error = ::setenv(key.c_str(), value.c_str(), 1) ? errno : 0;
#endif
            if (error)
                throw std::system_error(error, std::generic_category(),
                                        "set local rank environment");
        }
        rank_reader = std::make_unique<Reader>(node.artifact);
    }
    const auto& local_reader = rank_reader ? *rank_reader : reader;
    StartupPhaseScope binding(options.startup_observer, StartupPhase::TargetPlan);
    Setup setup(reader, local_reader, options, Device::gpu(options.device));
    auto device = [&] {
        StartupPhaseScope phase(options.startup_observer, StartupPhase::CudaInitialize);
        auto value = DeviceRuntime::create_device(options.device);
        phase.complete();
        return value;
    }();
    auto preparation       = setup.preparation(local_reader, options, *device);
    const auto requirement = preparation->memory();
    const auto initial     = DeviceRuntime::snapshot(device);
    set_runtime_desktop_reserve_floor(0);
    if (initial.available_bytes() <= options.desktop_reserve_bytes)
        throw std::invalid_argument("Device memory cannot leave the requested desktop reserve");
    const auto limit = device_budget(initial.available_bytes() - options.desktop_reserve_bytes);
    StartupMemoryBudget budget(initial, limit, options.memory_headroom_bytes,
                               requirement.host_reservation_bytes);
    const auto available = budget.planning_available(initial);
    if (requirement.weight_bytes > available ||
        (initial.shared_physical_memory &&
         requirement.host_weight_bytes > available - requirement.weight_bytes) ||
        requirement.host_weight_bytes > budget.available_host(initial))
        throw DeviceAllocationError("model weights exceed local resource budget",
                                    requirement.weight_bytes);
    binding.complete();
    auto frontend = [&] {
        StartupPhaseScope phase(options.startup_observer, StartupPhase::FrontendInitialize);
        auto value = setup.frontend(options);
        phase.complete();
        return value;
    }();
    preparation->materialize();
    DeviceRuntime::synchronize(device);
    const auto after_weights = DeviceRuntime::snapshot(device);
    const auto calibrate = [&] {
        StartupPhaseScope phase(options.startup_observer, StartupPhase::CudaGraphCalibration);
        preparation->prepare_probe();
        preparation->calibrate();
        preparation->prepare_rebuild_probe();
        preparation->calibrate_rebuild();
        phase.complete();
    };
    bool narrow = setup.narrow_targets(options);
    std::optional<GraphMemorySummary> baseline_graphs;
    const auto select_baseline = [&] {
        narrow = false;
        preparation->release_resources();
        preparation->select_narrow_targets(false, baseline_graphs.value_or(GraphMemorySummary{}));
        DeviceRuntime::synchronize(device);
        if (!baseline_graphs) calibrate();
    };
    if (preparation->report(budget.planning_available(after_weights)).preparation_required) {
        if (narrow) {
            preparation->select_narrow_targets(true);
            try {
                calibrate();
            } catch (const DeviceAllocationError&) { select_baseline(); }
        } else {
            calibrate();
        }
    }
    std::optional<typename Types::PreparedSession> session;
    ContextCapacityResolution capacity;
    std::size_t maximum_runtime = SIZE_MAX;
    const auto resolve = [&](const DeviceMemorySnapshot& snapshot, bool no_graphs = false) {
        const auto room = budget.planning_available(snapshot);
        const auto report = preparation->report(room);
        const auto offered = std::min(no_graphs ? room : report.capacity.available_bytes,
                                      maximum_runtime);
        return resolve_context_capacity(options.context_capacity, report.capacity.plan, offered,
                                        budget.available_host(snapshot), snapshot.shared_physical_memory);
    };
    const auto gated_capacity = [&](const DeviceMemorySnapshot& before) {
        auto value = resolve(before);
        if (!narrow || options.context_capacity.mode == ContextCapacityMode::Explicit ||
            preserves_context_capacity(value, resolve(before, true)))
            return value;

        const auto narrow_graphs = preparation->graph_memory();
        narrow = false;
        preparation->select_narrow_targets(false, baseline_graphs.value_or(GraphMemorySummary{}));
        if (!baseline_graphs) {
            calibrate();
            baseline_graphs = preparation->graph_memory();
        }
        const auto snapshot = DeviceRuntime::snapshot(device);
        const auto baseline = resolve(snapshot);
        preparation->select_narrow_targets(true, narrow_graphs);
        narrow = true;
        try {
            value = resolve(snapshot);
            if (preserves_context_capacity(value, baseline)) return value;
        } catch (const ContextBudgetError&) {}
        select_baseline();
        return baseline;
    };
    const auto prepare_description = [&] {
        StartupPhaseScope phase(options.startup_observer, StartupPhase::ProgramInitialize);
        for (unsigned attempt = 0; attempt < 2; ++attempt) {
            capacity = gated_capacity(DeviceRuntime::snapshot(device));
            const auto before = DeviceRuntime::snapshot(device);
            std::optional<DeviceMemorySnapshot> ready;
            std::exception_ptr allocation_error;
            try {
                preparation->prepare({capacity.device_bytes}, budget.allocation_available(before),
                                                budget.available_host(before));
                preparation->prepare_execution();
                auto described = preparation->describe();
                session.emplace(
                    setup.session(described, options.context_cache.checkpoint_interval));
                DeviceRuntime::synchronize(device);
                ready = DeviceRuntime::snapshot(device);
                if (budget.fits(*ready)) {
                    described.budget.limit_bytes            = budget.limit();
                    described.budget.headroom_bytes         = budget.headroom();
                    described.budget.host_reservation_bytes = budget.host_reservation();
                    described.budget.available_after_weights_bytes =
                        after_weights.available_bytes();
                    described.budget.available_after_startup_bytes = ready->available_bytes();
                    described.budget.retained_bytes =
                        budget.retained(before, requirement.weight_bytes);
                    described.budget.planned_slack_bytes   = capacity.planned_slack_bytes;
                    described.budget.desktop_reserve_bytes = options.desktop_reserve_bytes;
                    described.budget.requested_concurrency = options.max_concurrency;
                    described.budget.effective_concurrency = options.max_concurrency;
                    capacity.available_after_weights_bytes = after_weights.available_bytes();
                    capacity.available_after_startup_bytes = ready->available_bytes();
                    phase.complete();
                    return described;
                }
            } catch (const DeviceAllocationError&) { allocation_error = std::current_exception(); }
            std::string failure;
            if (ready) {
                const auto cost =
                    capacity.runtime_reservation_bytes +
                    (before.shared_physical_memory ? capacity.control_reservation_bytes : 0);
                maximum_runtime = budget.corrected_runtime_limit(*ready, cost);
                failure         = "prepared runtime exceeds startup budget by " +
                          std::to_string(budget.shortfall(*ready)) + " bytes";
            }
            session.reset();
            preparation->release_resources();
            DeviceRuntime::synchronize(device);
            if (allocation_error) std::rethrow_exception(allocation_error);
            if (attempt == 1 || options.context_capacity.mode == ContextCapacityMode::Explicit)
                throw ContextBudgetError(failure);
        }
        throw DeviceAllocationError("prepared runtime exceeds local resource budget");
    };
    auto description = [&] {
        try {
            return prepare_description();
        } catch (const DeviceAllocationError&) {
            if (!narrow) throw;
        } catch (const ContextBudgetError&) {
            if (!narrow) throw;
        }
        select_baseline();
        maximum_runtime = SIZE_MAX;
        return prepare_description();
    }();
    options.prefill_chunk                     = description.shape.prefill_chunk;
    options.context_cache.host_capacity_bytes = 0;
    auto instance                             = std::move(*preparation).finish();
    auto cost                                 = resolve_context_machine_cost(
        {context_cost_hardware_class(device->properties().name, device->properties().major,
                                                                     device->properties().minor),
                                         setup.prefill_signature(options.prefill_chunk)},
        options.context_cost.preset_path);
    const auto& weights    = instance->model->storage_stats();
    const auto& definition = setup.definition()->resource_stats();
    LoadSummary load;
    load.architecture           = models::architecture_name(setup.architecture());
    load.model_name             = setup.definition()->info().name;
    load.prefill_signature      = setup.prefill_signature(options.prefill_chunk);
    load.artifact_bytes_read    = weights.read_bytes + definition.read_bytes;
    load.host_to_device_bytes   = weights.h2d_bytes;
    load.upload_seconds         = weights.upload_seconds;
    load.max_rank_staging_bytes = weights.peak_staging_bytes;
    load.device_object_count    = weights.device_object_count;
    load.host_object_count      = weights.host_object_count + definition.host_object_count;
    load.cuda_sync_mode         = device->sync_mode();
    load.context_cost           = std::move(cost.summary);
    std::set<std::string> formats;
    for (const auto& weight : setup.definition()->weight_data())
        for (const auto& part : weight.view.parts)
            formats.emplace(artifact::format_name(part.parent->geometry.format));
    load.weight_formats.assign(formats.begin(), formats.end());
    load.load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    StartupMemorySummary memory;
    memory.context_capacities     = {capacity};
    memory.device_budget_bytes    = budget.limit();
    memory.startup_retained_bytes = description.budget.retained_bytes;
    memory.rank_budgets           = {description.budget};
    auto built = DeviceRuntime::finish_instance(
        setup, std::move(device), std::move(instance), std::move(frontend), std::move(*session),
        std::move(memory), std::move(load), std::move(cost.model), options.max_concurrency);
    set_runtime_desktop_reserve_floor(options.desktop_reserve_bytes);
    return built;
}

} // namespace ninfer::runtime::detail
