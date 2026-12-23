#include "runtime/engine/prepared_startup.inl"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::runtime;

constexpr std::size_t kMiB = 1ULL << 20;
constexpr std::size_t kGiB = 1ULL << 30;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct EnvGuard {
    std::string name;
    std::optional<std::string> previous;

    EnvGuard(std::string key, std::optional<std::string> value) : name(std::move(key)) {
#if defined(_WIN32)
        char* current = nullptr;
        std::size_t len = 0;
        if (::_dupenv_s(&current, &len, name.c_str()) == 0 && current != nullptr) {
            previous.emplace(current);
            std::free(current);
        }
#else
        if (const char* current = std::getenv(name.c_str())) previous = current;
#endif
        apply(value);
    }

    ~EnvGuard() { apply(previous); }

    EnvGuard(const EnvGuard&)            = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;

private:
    void apply(const std::optional<std::string>& value) const {
#if defined(_WIN32)
        ::_putenv_s(name.c_str(), value ? value->c_str() : "");
#else
        if (value)
            ::setenv(name.c_str(), value->c_str(), 1);
        else
            ::unsetenv(name.c_str());
#endif
    }
};

struct FakeReader {
    FakeReader() = default;
    explicit FakeReader(const std::filesystem::path&) {}
};

struct FakeStorageStats {
    std::uint64_t read_bytes         = 128 * kMiB;
    std::uint64_t h2d_bytes          = 128 * kMiB;
    std::uint64_t peak_staging_bytes = 64 * kMiB;
    double upload_seconds            = 0.1;
    std::size_t device_object_count  = 4;
    std::size_t host_object_count    = 2;
};

struct FakeModel {
    FakeStorageStats stats;
    [[nodiscard]] const FakeStorageStats& storage_stats() const noexcept { return stats; }
};

struct FakeInstance {
    std::unique_ptr<FakeModel> model = std::make_unique<FakeModel>();
};

struct FakeResourceStats {
    std::uint64_t read_bytes      = 16 * kMiB;
    std::size_t host_object_count = 1;
};

struct FakeModelInfo {
    std::string name = "fake-muse-glimmer";
};

struct FakeGeometry {
    QType format = QType::Q4_G64_FP16;
};

struct FakeParent {
    FakeGeometry geometry;
};

struct FakePart {
    const FakeParent* parent = nullptr;
};

struct FakeView {
    std::vector<FakePart> parts;
};

struct FakeWeight {
    FakeView view;
};

struct FakeDefinition {
    FakeResourceStats stats;
    FakeModelInfo model_info;
    FakeParent parent;
    std::vector<FakeWeight> weights;

    FakeDefinition() {
        FakeWeight weight;
        weight.view.parts.push_back(FakePart{&parent});
        weights.push_back(std::move(weight));
    }

    [[nodiscard]] const FakeResourceStats& resource_stats() const noexcept { return stats; }
    [[nodiscard]] const FakeModelInfo& info() const noexcept { return model_info; }
    [[nodiscard]] const std::vector<FakeWeight>& weight_data() const noexcept { return weights; }
};

struct FakeShape {
    std::uint32_t prefill_chunk = 1024;
};

struct FakeDescription {
    FakeShape shape;
    RankMemoryBudget budget;
};

struct FakeTypes {
    struct Frontend {};
    struct PreparedSession {};
};

struct Scenario {
    std::size_t total_device_bytes        = 32 * kGiB;
    std::size_t initial_free_bytes        = 30 * kGiB + 460 * kMiB;
    std::size_t system_available_bytes    = 64 * kGiB;
    bool shared_physical_memory           = false;
    std::size_t weight_bytes              = 21 * kGiB + 190 * kMiB;
    std::size_t host_weight_bytes         = 0;
    std::size_t host_reservation_bytes    = 0;
    std::size_t fixed_device_bytes        = 1 * kGiB + 130 * kMiB;
    std::size_t block_bytes               = 64 * kMiB;
    std::size_t min_blocks                = 4;
    std::size_t retained_driver_bytes     = 0;
    std::size_t extra_first_prepare_bytes = 0;
    std::size_t extra_all_prepare_bytes   = 0;
    bool throw_on_materialize             = false;
    bool throw_on_finish_instance         = false;
    models::Architecture architecture     = models::Architecture::MuseGlimmer;

    std::size_t current_free_bytes         = 0;
    std::size_t allocated_prepare_bytes    = 0;
    unsigned prepare_calls                 = 0;
    unsigned release_calls                 = 0;
    std::size_t floor_during_materialize   = SIZE_MAX;
    std::size_t floor_during_prepare       = SIZE_MAX;
    std::size_t last_prepare_device_bytes  = 0;
    std::size_t last_prepare_available     = 0;
    bool materialized                      = false;
};

Scenario* g_scenario = nullptr;

struct FakeDevice {
    DeviceProperties props{};

    FakeDevice() {
        const char* name = "Fake Arc Pro B70";
        for (std::size_t i = 0; name[i] != '\0'; ++i) props.name[i] = name[i];
        props.totalGlobalMem = g_scenario->total_device_bytes;
    }

    [[nodiscard]] const DeviceProperties& properties() const noexcept { return props; }
    [[nodiscard]] const char* sync_mode() const noexcept { return "fake"; }
};

struct FakeBuiltModel {
    StartupMemorySummary memory;
    LoadSummary load;
    ContextMachineCostModel context_cost;
};

struct FakeDeviceRuntime {
    using DeviceHandle = std::unique_ptr<FakeDevice>;

    static DeviceHandle create_device(int) {
        g_scenario->current_free_bytes = g_scenario->initial_free_bytes;
        return std::make_unique<FakeDevice>();
    }

    static DeviceMemorySnapshot snapshot(const DeviceHandle&) {
        DeviceMemorySnapshot snap;
        snap.free_bytes             = g_scenario->current_free_bytes;
        snap.total_bytes            = g_scenario->total_device_bytes;
        snap.used_bytes             = snap.total_bytes > snap.free_bytes
                                          ? snap.total_bytes - snap.free_bytes
                                          : 0;
        snap.system_available_bytes = g_scenario->shared_physical_memory
                                          ? g_scenario->current_free_bytes
                                          : g_scenario->system_available_bytes;
        snap.shared_physical_memory = g_scenario->shared_physical_memory;
        return snap;
    }

    static void synchronize(DeviceHandle&) {}

    template <class Setup>
    static FakeBuiltModel
    finish_instance(Setup&, DeviceHandle, std::unique_ptr<FakeInstance>, FakeTypes::Frontend,
                    FakeTypes::PreparedSession, StartupMemorySummary memory, LoadSummary load,
                    ContextMachineCostModel cost_model, std::uint32_t) {
        if (g_scenario->throw_on_finish_instance)
            throw std::runtime_error("injected finish_instance failure");
        return {std::move(memory), std::move(load), std::move(cost_model)};
    }
};

class FakePreparation {
public:
    FakePreparation(const EngineOptions& options) : options_(options) {
        plan_.records.push_back({g_scenario->block_bytes, 256});
        plan_.working_sets.push_back(
            {"minimum context", {{{0}, static_cast<std::uint32_t>(g_scenario->min_blocks)}}});
        plan_.fixed_device_bytes = g_scenario->fixed_device_bytes;
        plan_.metadata           = {64, 8, {16}};
        plan_.reference          = {1024, 1, g_scenario->min_blocks * g_scenario->block_bytes};
    }

    [[nodiscard]] PreparationMemory memory() const {
        return {g_scenario->weight_bytes, g_scenario->host_weight_bytes,
                g_scenario->host_reservation_bytes};
    }

    void materialize() {
        g_scenario->floor_during_materialize = runtime_desktop_reserve_floor();
        if (g_scenario->throw_on_materialize)
            throw DeviceAllocationError("injected materialize failure", g_scenario->weight_bytes);
        const std::size_t drop = g_scenario->weight_bytes + g_scenario->retained_driver_bytes;
        g_scenario->current_free_bytes =
            g_scenario->current_free_bytes > drop ? g_scenario->current_free_bytes - drop : 0;
        g_scenario->materialized = true;
    }

    [[nodiscard]] RankPreparationReport report(std::size_t available) const {
        return {.capacity             = {plan_, available},
                .weight_bytes         = g_scenario->weight_bytes,
                .host_weight_bytes    = g_scenario->host_weight_bytes,
                .preparation_required = false,
                .control_owner        = true};
    }

    void prepare_probe() {}
    void calibrate() {}
    void prepare_rebuild_probe() {}
    void calibrate_rebuild() {}
    void prepare_execution() {}

    void prepare(ContextCapacity capacity, std::size_t available_bytes, std::size_t available_host) {
        g_scenario->floor_during_prepare = runtime_desktop_reserve_floor();
        ++g_scenario->prepare_calls;
        g_scenario->last_prepare_device_bytes = capacity.device_bytes;
        g_scenario->last_prepare_available    = available_bytes;
        resolved_ = resolve_context_capacity(
            ContextCapacityPolicy::explicit_capacity(capacity.device_bytes), plan_, available_bytes,
            available_host, g_scenario->shared_physical_memory, true);
        std::size_t extra = g_scenario->extra_all_prepare_bytes;
        if (g_scenario->prepare_calls == 1) extra += g_scenario->extra_first_prepare_bytes;
        const std::size_t charge = resolved_.runtime_reservation_bytes + extra;
        g_scenario->allocated_prepare_bytes = charge;
        g_scenario->current_free_bytes =
            g_scenario->current_free_bytes > charge ? g_scenario->current_free_bytes - charge : 0;
    }

    void release_resources() {
        ++g_scenario->release_calls;
        g_scenario->current_free_bytes += g_scenario->allocated_prepare_bytes;
        g_scenario->allocated_prepare_bytes = 0;
    }

    void select_narrow_targets(bool, GraphMemorySummary = {}) {}
    [[nodiscard]] GraphMemorySummary graph_memory() const noexcept { return {}; }

    [[nodiscard]] FakeDescription describe() const {
        FakeDescription out;
        out.shape.prefill_chunk = options_.prefill_chunk ? options_.prefill_chunk : 1024;
        out.budget              = {
                         .runtime_reservation_bytes         = resolved_.runtime_reservation_bytes,
                         .minimum_runtime_reservation_bytes = resolved_.minimum_runtime_reservation_bytes,
                         .context_capacity_bytes            = resolved_.device_bytes,
                         .minimum_context_capacity_bytes    = resolved_.minimum_device_bytes,
                         .context_control_budget_bytes      = resolved_.control_reservation_bytes,
                         .planned_slack_bytes               = resolved_.planned_slack_bytes,
        };
        return out;
    }

    [[nodiscard]] std::unique_ptr<FakeInstance> finish() && {
        return std::make_unique<FakeInstance>();
    }

private:
    EngineOptions options_;
    ContextCapacityPlan plan_;
    ContextCapacityResolution resolved_;
};

class FakeSetup {
public:
    using Types = FakeTypes;

    FakeSetup(const FakeReader&, const FakeReader&, const EngineOptions&, Device)
        : definition_(std::make_shared<FakeDefinition>()) {}

    [[nodiscard]] const std::shared_ptr<const FakeDefinition>& definition() const noexcept {
        return definition_;
    }

    [[nodiscard]] FakeTypes::Frontend frontend(const EngineOptions&) const { return {}; }

    [[nodiscard]] std::unique_ptr<FakePreparation>
    preparation(const FakeReader&, const EngineOptions& options, FakeDevice&) const {
        return std::make_unique<FakePreparation>(options);
    }

    [[nodiscard]] bool narrow_targets(const EngineOptions&) const noexcept { return false; }

    [[nodiscard]] FakeTypes::PreparedSession session(const FakeDescription&, std::uint32_t) const {
        return {};
    }

    [[nodiscard]] models::Architecture architecture() const noexcept {
        return g_scenario->architecture;
    }

    [[nodiscard]] std::string prefill_signature(std::uint32_t chunk) const {
        return "fake:chunk=" + std::to_string(chunk);
    }

private:
    std::shared_ptr<const FakeDefinition> definition_;
};

FakeBuiltModel run_scenario(Scenario& scenario, EngineOptions& options) {
    g_scenario = &scenario;
    FakeReader reader;
    return detail::build_prepared_local_model<FakeSetup, FakeDeviceRuntime, FakeReader>(
        reader, options, std::chrono::steady_clock::now());
}

void test_desktop_reserve_budget_and_telemetry() {
    EnvGuard clear_env("NINFER_VRAM_BUDGET_MIB", std::nullopt);
    Scenario scenario;
    scenario.retained_driver_bytes  = 64 * kMiB;
    scenario.host_reservation_bytes = 512 * kMiB;
    EngineOptions options;
    options.desktop_reserve_bytes = 4 * kGiB;
    options.memory_headroom_bytes = 1 * kGiB;
    options.max_concurrency       = 2;
    options.context_capacity      = ContextCapacityPolicy::automatic();

    // A stale floor from an earlier engine must be cleared before startup allocations run.
    set_runtime_desktop_reserve_floor(12 * kGiB);
    const auto built = run_scenario(scenario, options);

    const std::size_t expected_limit = scenario.initial_free_bytes - options.desktop_reserve_bytes;
    require(scenario.floor_during_materialize == 0,
            "stale desktop reserve floor was not cleared before weight materialization");
    require(scenario.floor_during_prepare == 0,
            "desktop reserve floor was armed prematurely before runtime preparation completed");
    require(runtime_desktop_reserve_floor() == options.desktop_reserve_bytes,
            "runtime desktop reserve floor was not armed after prepared startup succeeded");

    require(built.memory.device_budget_bytes == expected_limit,
            "StartupMemorySummary::device_budget_bytes did not subtract desktop reserve");
    require(built.memory.rank_budgets.size() == 1, "expected exactly one rank budget");
    const auto& rb = built.memory.rank_budgets.front();
    require(rb.limit_bytes == expected_limit,
            "RankMemoryBudget::limit_bytes did not subtract desktop reserve");
    require(rb.headroom_bytes == options.memory_headroom_bytes,
            "RankMemoryBudget::headroom_bytes mismatch");
    require(rb.host_reservation_bytes == scenario.host_reservation_bytes,
            "RankMemoryBudget::host_reservation_bytes mismatch");
    require(rb.desktop_reserve_bytes == options.desktop_reserve_bytes,
            "RankMemoryBudget::desktop_reserve_bytes was not populated");
    require(rb.requested_concurrency == 2,
            "RankMemoryBudget::requested_concurrency was not populated");
    require(rb.effective_concurrency == 2,
            "RankMemoryBudget::effective_concurrency was not populated");
    require(rb.retained_bytes == static_cast<std::int64_t>(scenario.retained_driver_bytes),
            "RankMemoryBudget::retained_bytes mismatch");
    require(rb.available_after_startup_bytes >=
                options.desktop_reserve_bytes + options.memory_headroom_bytes,
            "automatic context sizing failed to preserve desktop reserve + headroom");
}

void test_zero_desktop_reserve_and_inkling2_arch() {
    EnvGuard clear_env("NINFER_VRAM_BUDGET_MIB", std::nullopt);
    Scenario scenario;
    scenario.architecture = models::Architecture::Inkling2;
    EngineOptions options;
    options.desktop_reserve_bytes = 0;
    options.memory_headroom_bytes = 1 * kGiB;
    options.max_concurrency       = 4;

    set_runtime_desktop_reserve_floor(6 * kGiB);
    const auto built = run_scenario(scenario, options);

    require(runtime_desktop_reserve_floor() == 0,
            "zero desktop reserve left a stale runtime floor armed");
    require(built.memory.device_budget_bytes == scenario.initial_free_bytes,
            "zero desktop reserve should allow full initial free VRAM budget");
    const auto& rb = built.memory.rank_budgets.front();
    require(rb.desktop_reserve_bytes == 0 && rb.requested_concurrency == 4 &&
                rb.effective_concurrency == 4,
            "RankMemoryBudget telemetry mismatch for zero reserve Inkling2 startup");
}

void test_vram_budget_env_clamping_with_desktop_reserve() {
    // 1. Env budget smaller than (initial - reserve): env budget wins as the stricter cap.
    {
        EnvGuard env("NINFER_VRAM_BUDGET_MIB", "25600"); // 25 GiB < 30.45 - 4 = 26.45 GiB
        Scenario scenario;
        EngineOptions options;
        options.desktop_reserve_bytes = 4 * kGiB;
        options.memory_headroom_bytes = 1 * kGiB;
        options.max_concurrency       = 2;
        const auto built = run_scenario(scenario, options);
        require(built.memory.device_budget_bytes == 25600ULL * kMiB,
                "NINFER_VRAM_BUDGET_MIB did not clamp below (available - desktop_reserve)");
        require(built.memory.rank_budgets.front().desktop_reserve_bytes == 4 * kGiB,
                "desktop_reserve_bytes telemetry lost under NINFER_VRAM_BUDGET_MIB cap");
        require(runtime_desktop_reserve_floor() == 4 * kGiB,
                "runtime floor was not armed under NINFER_VRAM_BUDGET_MIB cap");
    }
    // 2. Env budget larger than (initial - reserve): desktop reserve still caps the limit.
    {
        EnvGuard env("NINFER_VRAM_BUDGET_MIB", "29696"); // 29 GiB > 26.45 GiB
        Scenario scenario;
        EngineOptions options;
        options.desktop_reserve_bytes = 4 * kGiB;
        options.memory_headroom_bytes = 1 * kGiB;
        const auto built = run_scenario(scenario, options);
        require(built.memory.device_budget_bytes ==
                    scenario.initial_free_bytes - options.desktop_reserve_bytes,
                "NINFER_VRAM_BUDGET_MIB bypassed desktop reserve subtraction");
    }
}

void test_insufficient_vram_for_desktop_reserve() {
    EnvGuard clear_env("NINFER_VRAM_BUDGET_MIB", std::nullopt);
    for (const std::size_t initial_free : {4 * kGiB, 3 * kGiB}) {
        Scenario scenario;
        scenario.initial_free_bytes = initial_free;
        EngineOptions options;
        options.desktop_reserve_bytes = 4 * kGiB;
        options.memory_headroom_bytes = 1 * kGiB;

        set_runtime_desktop_reserve_floor(8 * kGiB);
        bool caught = false;
        try {
            (void)run_scenario(scenario, options);
        } catch (const std::invalid_argument& err) {
            caught = std::string(err.what()) ==
                     "Device memory cannot leave the requested desktop reserve";
        }
        require(caught, "available <= desktop_reserve_bytes did not throw expected invalid_argument");
        require(runtime_desktop_reserve_floor() == 0,
                "insufficient VRAM error left stale desktop reserve floor armed");
    }

    // Remaining budget after subtracting reserve is <= headroom -> StartupMemoryBudget rejects.
    {
        Scenario scenario;
        scenario.initial_free_bytes = 5 * kGiB;
        EngineOptions options;
        options.desktop_reserve_bytes = 4 * kGiB;
        options.memory_headroom_bytes = 1 * kGiB;

        set_runtime_desktop_reserve_floor(4 * kGiB);
        bool caught = false;
        try {
            (void)run_scenario(scenario, options);
        } catch (const std::invalid_argument&) { caught = true; }
        require(caught, "budget <= headroom after desktop reserve subtraction was accepted");
        require(runtime_desktop_reserve_floor() == 0,
                "headroom rejection left stale desktop reserve floor armed");
    }
}

void test_shared_physical_memory_uses_available_bytes() {
    EnvGuard clear_env("NINFER_VRAM_BUDGET_MIB", std::nullopt);
    Scenario scenario;
    scenario.shared_physical_memory = true;
    scenario.total_device_bytes     = 32 * kGiB;
    scenario.initial_free_bytes     = 4 * kGiB; // system_available_bytes also equals 4 GiB

    EngineOptions options;
    options.desktop_reserve_bytes = 4 * kGiB;
    options.memory_headroom_bytes = 512 * kMiB;

    set_runtime_desktop_reserve_floor(2 * kGiB);
    bool caught = false;
    try {
        (void)run_scenario(scenario, options);
    } catch (const std::invalid_argument& err) {
        caught = std::string(err.what()) ==
                 "Device memory cannot leave the requested desktop reserve";
    }
    require(caught, "shared memory startup did not reject available_bytes() <= reserve");
    require(runtime_desktop_reserve_floor() == 0,
            "shared memory reserve rejection left stale floor armed");
}

void test_exception_paths_leave_floor_unarmed() {
    EnvGuard clear_env("NINFER_VRAM_BUDGET_MIB", std::nullopt);

    // 1. Weights fit in raw VRAM (28 GiB < 30.45 GiB), but exceed budget once 4 GiB reserve
    //    and 1 GiB headroom are subtracted (28 GiB > 25.45 GiB).
    {
        Scenario scenario;
        scenario.weight_bytes = 28 * kGiB;
        EngineOptions options;
        options.desktop_reserve_bytes = 4 * kGiB;
        options.memory_headroom_bytes = 1 * kGiB;

        set_runtime_desktop_reserve_floor(4 * kGiB);
        bool caught = false;
        try {
            (void)run_scenario(scenario, options);
        } catch (const DeviceAllocationError&) { caught = true; }
        require(caught, "weights exceeding post-reserve budget were not rejected");
        require(!scenario.materialized, "materialize ran despite weights exceeding reserve budget");
        require(runtime_desktop_reserve_floor() == 0,
                "weight budget rejection left stale floor armed");
    }

    // 2. Materialization failure leaves floor unarmed.
    {
        Scenario scenario;
        scenario.throw_on_materialize = true;
        EngineOptions options;
        options.desktop_reserve_bytes = 4 * kGiB;
        options.memory_headroom_bytes = 1 * kGiB;

        set_runtime_desktop_reserve_floor(4 * kGiB);
        bool caught = false;
        try {
            (void)run_scenario(scenario, options);
        } catch (const DeviceAllocationError&) { caught = true; }
        require(caught, "materialize failure did not propagate");
        require(runtime_desktop_reserve_floor() == 0,
                "materialize failure left desktop reserve floor armed");
    }

    // 3. Persistent over-budget prepare failure (breaching desktop reserve on both attempts)
    //    throws ContextBudgetError and leaves floor unarmed.
    {
        Scenario scenario;
        scenario.extra_all_prepare_bytes = 4 * kGiB;
        EngineOptions options;
        options.desktop_reserve_bytes = 4 * kGiB;
        options.memory_headroom_bytes = 1 * kGiB;

        set_runtime_desktop_reserve_floor(4 * kGiB);
        bool caught = false;
        try {
            (void)run_scenario(scenario, options);
        } catch (const ContextBudgetError&) { caught = true; }
        require(caught, "over-reserve runtime preparation was not rejected");
        require(runtime_desktop_reserve_floor() == 0,
                "ContextBudgetError left desktop reserve floor armed");
    }

    // 4. Final instance construction failure leaves floor unarmed.
    {
        Scenario scenario;
        scenario.throw_on_finish_instance = true;
        EngineOptions options;
        options.desktop_reserve_bytes = 4 * kGiB;
        options.memory_headroom_bytes = 1 * kGiB;

        set_runtime_desktop_reserve_floor(4 * kGiB);
        bool caught = false;
        try {
            (void)run_scenario(scenario, options);
        } catch (const std::runtime_error&) { caught = true; }
        require(caught, "finish_instance failure did not propagate");
        require(runtime_desktop_reserve_floor() == 0,
                "finish_instance failure left desktop reserve floor armed");
    }
}

void test_retry_reclaims_context_capacity_to_preserve_desktop_reserve() {
    EnvGuard clear_env("NINFER_VRAM_BUDGET_MIB", std::nullopt);
    Scenario scenario;
    // Headroom is 512 MiB; first prepare consumes an extra 768 MiB (256 MiB past limit),
    // dipping into the 4 GiB desktop reserve so budget.fits(*ready) is false and attempt 2
    // must tighten maximum_runtime to leave >= 4 GiB free.
    scenario.extra_first_prepare_bytes = 768 * kMiB;
    EngineOptions options;
    options.desktop_reserve_bytes = 4 * kGiB;
    options.memory_headroom_bytes = 512 * kMiB;
    options.max_concurrency       = 2;

    set_runtime_desktop_reserve_floor(10 * kGiB);
    const auto built = run_scenario(scenario, options);

    require(scenario.prepare_calls == 2 && scenario.release_calls == 1,
            "over-reserve attempt 0 did not trigger release and corrected retry");
    const auto& rb = built.memory.rank_budgets.front();
    require(rb.available_after_startup_bytes >= options.desktop_reserve_bytes,
            "corrected retry still breached desktop reserve");
    require(rb.desktop_reserve_bytes == options.desktop_reserve_bytes &&
                rb.requested_concurrency == 2 && rb.effective_concurrency == 2,
            "corrected retry lost RankMemoryBudget desktop reserve or concurrency telemetry");
    require(runtime_desktop_reserve_floor() == options.desktop_reserve_bytes,
            "corrected retry did not arm runtime desktop reserve floor");
}

} // namespace

int main() {
    try {
        test_desktop_reserve_budget_and_telemetry();
        test_zero_desktop_reserve_and_inkling2_arch();
        test_vram_budget_env_clamping_with_desktop_reserve();
        test_insufficient_vram_for_desktop_reserve();
        test_shared_physical_memory_uses_available_bytes();
        test_exception_paths_leave_floor_unarmed();
        test_retry_reclaims_context_capacity_to_preserve_desktop_reserve();
        set_runtime_desktop_reserve_floor(0);
        std::cout << "ok\n";
    } catch (const std::exception& error) {
        set_runtime_desktop_reserve_floor(0);
        std::cerr << error.what() << '\n';
        return 1;
    }
}
