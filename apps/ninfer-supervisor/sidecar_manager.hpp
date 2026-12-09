#pragma once

#include "config.hpp"
#include "engine_child.hpp"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace ninfer::supervisor {

struct SidecarSummary {
    std::string id;
    std::string name;
    std::string host;
    int port          = 0;
    bool enabled      = true;
    bool auto_start   = true;
    EngineState state = EngineState::Stopped;
    bool ready        = false;
    std::string health;
    int health_status = 0;
    std::uint64_t pid = 0;
};

struct SidecarControlResult {
    int status = 200;
    std::string error;
};

// Manages co-resident sidecar child processes (e.g. a dedicated embedding server alongside the
// main LLM) by reusing EngineChild for Job Object isolation, log rotation, crash-loop protection,
// and health-driven restarts.
class SidecarManager {
public:
    explicit SidecarManager(const SupervisorConfig& cfg);
    ~SidecarManager();

    SidecarManager(const SidecarManager&)            = delete;
    SidecarManager& operator=(const SidecarManager&) = delete;

    void start_all();
    void stop_all();

    [[nodiscard]] SidecarControlResult control(std::string_view id, std::string_view action);
    [[nodiscard]] nlohmann::json status_json() const;
    [[nodiscard]] std::vector<SidecarSummary> summaries() const;
    [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }

private:
    struct Entry {
        SidecarSpec spec;
        std::unique_ptr<EngineChild> child;
        std::thread loop_thread;
        std::atomic<int> last_health_status{0};
    };

    void health_loop();

    bool monitor_only_ = false;
    std::vector<std::unique_ptr<Entry>> entries_;
    std::atomic<bool> started_{false};
    std::atomic<bool> stop_health_{false};
    std::thread health_thread_;
};

} // namespace ninfer::supervisor
