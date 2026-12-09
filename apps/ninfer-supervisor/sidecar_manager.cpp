#include "sidecar_manager.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#endif

#include <httplib.h>

#include <chrono>
#include <utility>

namespace ninfer::supervisor {
namespace {

const char* sidecar_state_name(EngineState s) {
    switch (s) {
    case EngineState::Stopped: return "Stopped";
    case EngineState::Starting: return "Starting";
    case EngineState::Running: return "Running";
    case EngineState::Stopping: return "Stopping";
    case EngineState::BackingOff: return "BackingOff";
    case EngineState::Halted: return "Halted";
    }
    return "Stopped";
}

std::int64_t sidecar_now_unix_s() {
    using namespace std::chrono;
    return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

} // namespace

SidecarManager::SidecarManager(const SupervisorConfig& cfg) : monitor_only_(cfg.monitor_only) {
    entries_.reserve(cfg.sidecars.size());
    for (const SidecarSpec& spec : cfg.sidecars) {
        auto entry              = std::make_unique<Entry>();
        entry->spec             = spec;
        SupervisorConfig subcfg = make_sidecar_supervisor_config(cfg, spec);
        const bool auto_start   = spec.enabled && spec.auto_start && !cfg.monitor_only;
        entry->child            = std::make_unique<EngineChild>(
            std::move(subcfg), "sidecar-" + spec.id + ".log", auto_start);
        entries_.push_back(std::move(entry));
    }
}

SidecarManager::~SidecarManager() { stop_all(); }

void SidecarManager::start_all() {
    if (entries_.empty() || started_.exchange(true)) { return; }
    stop_health_ = false;
    for (auto& entry : entries_) {
        EngineChild* child = entry->child.get();
        entry->loop_thread = std::thread([child] { child->run_loop(); });
    }
    health_thread_ = std::thread([this] { health_loop(); });
}

void SidecarManager::stop_all() {
    stop_health_ = true;
    for (auto& entry : entries_) {
        entry->child->request_quit();
        entry->child->stop();
    }
    if (health_thread_.joinable()) { health_thread_.join(); }
    for (auto& entry : entries_) {
        if (entry->loop_thread.joinable()) { entry->loop_thread.join(); }
    }
    started_ = false;
}

void SidecarManager::health_loop() {
    while (!stop_health_.load()) {
        for (auto& entry : entries_) {
            if (stop_health_.load()) { break; }
            if (!entry->spec.enabled) {
                entry->last_health_status.store(0, std::memory_order_relaxed);
                continue;
            }
            const EngineStatus st = entry->child->status();
            if (!monitor_only_ && st.state != EngineState::Running &&
                st.state != EngineState::Starting) {
                entry->last_health_status.store(0, std::memory_order_relaxed);
                continue;
            }
            httplib::Client client(sidecar_connect_host(entry->spec), entry->spec.engine_port);
            client.set_connection_timeout(1, 0);
            client.set_read_timeout(1, 0);
            int status = 0;
            if (auto res = client.Get("/health")) { status = res->status; }
            entry->last_health_status.store(status, std::memory_order_relaxed);
            entry->child->observe_health(status);
        }
        for (int i = 0; i < 10 && !stop_health_.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
}

SidecarControlResult SidecarManager::control(std::string_view id, std::string_view action) {
    if (action != "start" && action != "stop" && action != "restart") {
        return {400, "unsupported sidecar action"};
    }
    Entry* target = nullptr;
    for (auto& entry : entries_) {
        if (entry->spec.id == id) {
            target = entry.get();
            break;
        }
    }
    if (target == nullptr) {
        return {404, "unknown sidecar '" + std::string(id) + "'"};
    }
    if (monitor_only_) {
        return {409, "sidecars are unmanaged in monitor-only mode"};
    }
    if (!target->spec.enabled) {
        return {409, "sidecar '" + target->spec.id + "' is disabled in config"};
    }
    if (action == "start") {
        target->child->start();
    } else if (action == "stop") {
        target->child->stop();
    } else {
        target->child->restart();
    }
    return {200, {}};
}

nlohmann::json SidecarManager::status_json() const {
    nlohmann::json out = nlohmann::json::array();
    const std::int64_t now_s = sidecar_now_unix_s();
    for (const auto& entry : entries_) {
        const EngineStatus st = entry->child->status();
        const int health_code = entry->last_health_status.load(std::memory_order_relaxed);
        const std::int64_t uptime =
            st.started_unix_ms == 0 || st.state != EngineState::Running
                ? 0
                : std::max<std::int64_t>(0, now_s - st.started_unix_ms / 1000);
        out.push_back({
            {"id", entry->spec.id},
            {"name", entry->spec.name.empty() ? entry->spec.id : entry->spec.name},
            {"enabled", entry->spec.enabled},
            {"auto_start", entry->spec.auto_start},
            {"host", entry->spec.engine_host},
            {"port", entry->spec.engine_port},
            {"state", entry->spec.enabled ? sidecar_state_name(st.state) : "Disabled"},
            {"ready", st.ready},
            {"health", st.health.empty() ? (health_code == 200 ? "ok" : "unreachable") : st.health},
            {"health_status", health_code},
            {"pid", st.pid},
            {"uptime_s", uptime},
            {"restart_count", st.restart_count},
            {"last_exit_code", st.last_exit_code},
            {"crash_loop_halted", st.crash_loop_halted},
            {"last_event", st.last_event},
            {"last_error_line", st.last_error_line},
        });
    }
    return out;
}

std::vector<SidecarSummary> SidecarManager::summaries() const {
    std::vector<SidecarSummary> out;
    out.reserve(entries_.size());
    for (const auto& entry : entries_) {
        const EngineStatus st = entry->child->status();
        out.push_back(SidecarSummary{
            .id            = entry->spec.id,
            .name          = entry->spec.name.empty() ? entry->spec.id : entry->spec.name,
            .host          = entry->spec.engine_host,
            .port          = entry->spec.engine_port,
            .enabled       = entry->spec.enabled,
            .auto_start    = entry->spec.auto_start,
            .state         = st.state,
            .ready         = st.ready,
            .health        = st.health,
            .health_status = entry->last_health_status.load(std::memory_order_relaxed),
            .pid           = st.pid,
        });
    }
    return out;
}

} // namespace ninfer::supervisor
