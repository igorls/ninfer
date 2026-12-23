#pragma once

#include "config.hpp"
#include "client_activity.hpp"
#ifdef _WIN32
#include "dxgi_query.hpp"
#include "gpu_processes.hpp"
#endif
#include "insights.hpp"
#include "level_zero_memory.hpp"
#include "nvml_memory.hpp"
#include "request_log_tail.hpp"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cstdint>
#include <deque>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace ninfer::supervisor {

struct RequestMix {
    std::uint64_t done                 = 0;
    double ttft_ms_mean                = 0;
    // Per response: how fast one answer feels. The mean of each request's own rate.
    double decode_tok_s_mean           = 0;
    // Across everything at once: what the card is actually producing. Concurrent
    // requests add up here and do not in the mean above.
    double decode_tok_s_total          = 0;
    double prefill_tok_s_total         = 0;
    // The interval the two totals above cover: the engine's last throughput report.
    double throughput_window_s         = 0;
    int running_requests               = 0;
    std::uint64_t reuse_full_reset     = 0;
    std::uint64_t reuse_append         = 0;
    std::uint64_t reuse_seed           = 0;
    std::uint64_t reuse_other          = 0;
    std::string last_reuse;
    bool log_available                 = false;
    std::string log_error;
    std::string mtp_backend;
    int mtp_draft_window               = 0;
    std::uint64_t mtp_drafted          = 0;
    std::uint64_t mtp_accepted         = 0;
    std::uint64_t mtp_fallback_steps   = 0;
    std::uint64_t mtp_rounds           = 0;
    std::vector<std::uint64_t> mtp_accepted_per_position;
    double mtp_last_accept_rate        = 0;
    // Rounds and drafts that came from the token-history lookup: a subset of the totals above.
    std::uint64_t lookup_rounds        = 0;
    std::uint64_t lookup_drafted       = 0;
    std::uint64_t lookup_accepted      = 0;
    // Who is actually on the engine, busiest first, over a rolling window.
    nlohmann::json clients = nlohmann::json::array();
    std::uint64_t client_engine_starts = 0;
    bool client_window_limited = false;
    int clients_window_minutes         = 0;
};

struct Collected {
#ifdef _WIN32
    DxgiSnapshot dxgi;
#endif
    nlohmann::json host_memory;
    NvidiaMemory nvidia;
    nlohmann::json gpu_processes = {{"ok", false}, {"apps", nlohmann::json::array()}};
    nlohmann::json admin_vram = nullptr;
    std::string admin_vram_note;
    RequestMix requests;
    std::string health_body;
    std::string engine_capacity_line;
    nlohmann::json engine_start = nullptr; // context_plan_from_server_start of the latest start
    int health_status = 0;
};

class Collector {
public:
    explicit Collector(EngineSpec spec, std::string logs_dir = {});
    ~Collector() { stop_series(); }

    Collector(const Collector&)            = delete;
    Collector& operator=(const Collector&) = delete;

    void start_series();
    void stop_series();
    Collected snapshot();
    nlohmann::json series_json();
    nlohmann::json throughput_series_json();
    nlohmann::json vram_control_json();
    nlohmann::json auto_ple_status_json();
    void set_auto_ple_policy(VramAutoPlePolicy policy);
    [[nodiscard]] VramAutoPlePolicy auto_ple_policy();
    void refresh_admin_vram_now();
    nlohmann::json insights_report();
    void note_engine_state(const std::string& state, const std::string& last_event);

    // Observation must not depend on somebody having a browser open. Health and
    // engine-state were previously fed from DashboardServer::state_json(), so
    // with no dashboard the tray never turned green, health-driven restarts
    // never fired, and only one of two crash-loop halts reached series.jsonl.
    // Both must be set BEFORE start_series(); they are read by the 1 Hz thread.
    using HealthObserver      = std::function<void(int http_status)>;
    using EngineStateProvider = std::function<std::pair<std::string, std::string>()>;
    void set_health_observer(HealthObserver obs) { health_observer_ = std::move(obs); }
    void set_engine_state_provider(EngineStateProvider p) { engine_state_provider_ = std::move(p); }

    // The cached device-wide memory reading, so the tray menu never queries on the UI thread.
    [[nodiscard]] NvidiaMemory last_nvidia();

private:
    struct RequestLogSink;

    void poll_health(Collected& out);
    void poll_admin(Collected& out);
    void poll_device_memory(Collected& out);
    void poll_request_log(Collected& out);
    void series_loop();
    // The request log's only reader. It catches up on an existing log in the background and
    // then follows what the engine appends; HTTP handlers read only what it has folded.
    void request_log_loop();
    // One bounded read of the request log. Returns true while unread history remains and the
    // read made progress, so the loop can go straight on to the next one.
    bool poll_request_log_file();
    // The insights report for the request log alone, cached between appended records.
    nlohmann::json request_log_report();
    // Folds one line appended after the supervisor first saw the log into the throughput ring
    // and the client window. Caller holds mu_.
    void fold_live_line_locked(std::string_view line);
    // Drops clients that left the rolling window. Caller holds mu_.
    void age_client_window_locked();
    // Forgets everything derived from the request log, for a file that was replaced or removed.
    // Caller holds log_mu_.
    void reset_request_log_locked();
    // Caller holds mu_.
    void reset_live_request_log_locked();
    void observe_loop();
    void maybe_step_auto_ple(const Collected& snap);
    void record_transitions(const Collected& snap);
    void persist_sample(const VramSample& s);
    void persist_event(const VramSeriesEvent& e);
    void load_persisted_series();
    void rotate_series_file_locked();
    static std::int64_t now_ms();

    EngineSpec spec_;
    std::string logs_dir_;
    std::string series_path_;
    std::ofstream series_file_;
    std::int64_t series_bytes_since_check_ = 0;
    std::mutex mu_;
    VramSeriesRing series_;
    // Throughput comes from the engine's own reports in the request log, folded as
    // they are appended (see fold_live_line_locked).
    ThroughputRing throughput_;
    ClientActivityLog clients_;
    std::atomic<bool> series_run_{false};
    std::thread series_thread_;
    std::thread observe_thread_;

    // Request log. The file reaches gigabytes, so it is read once, incrementally, by
    // request_log_thread_; nothing on a request path touches it.
    std::filesystem::path request_log_path_;
    std::thread request_log_thread_;
    // Set once the thread has been started; snapshot() reads the log itself only before that.
    std::atomic<bool> request_log_threaded_{false};
    std::mutex tail_mu_;  // one poll at a time
    RequestLogTail tail_;
    // Guarded by log_mu_, which is never held together with mu_.
    std::mutex log_mu_;
    RequestLogPoll log_poll_;
    // The history reader has reached the end of the file once. Until then the insights describe
    // a prefix of the log, so they are not reported.
    bool log_history_ready_ = false;
    RequestLogInsights log_insights_;
    std::uint64_t log_folded_ = 0;
    nlohmann::json log_report_cache_;
    std::uint64_t log_report_folded_ = ~std::uint64_t{0};
    // The newest request_done lines and server_start. "recent" holds those from the tail window
    // onwards, so they are right as soon as the log is opened; "older" holds those the history
    // reader found before the window and fills in only for a window with fewer than 32.
    std::deque<std::string> recent_dones_;
    std::string recent_server_start_;
    std::deque<std::string> older_dones_;
    std::string older_server_start_;
    std::uint64_t recent_version_ = 0;
    RequestMix recent_mix_cache_;
    std::string recent_capacity_cache_;
    nlohmann::json recent_start_cache_ = nullptr;
    std::uint64_t recent_cache_version_ = ~std::uint64_t{0};
    std::int64_t detector_last_ran_ms_ = 0;
    int last_health_status_          = -1;
    std::string last_health_body_;
    AdminVramCursor admin_cursor_;
    std::int64_t last_release_ms_    = 0;
    std::string last_engine_state_;
    nlohmann::json last_admin_vram_  = nullptr;
    std::string last_admin_note_;
#ifdef _WIN32
    DxgiSnapshot last_dxgi_;
    GpuAdapterMemorySource adapter_memory_;
    std::mutex nvidia_smi_mu_;
    bool nvidia_smi_failed_ = false;
    std::chrono::steady_clock::time_point nvidia_smi_failed_at_{};
    std::string nvidia_smi_failure_;
#endif
    nlohmann::json last_host_memory_;
    NvidiaMemory last_nvidia_;
    NvmlMemory nvml_;
    LevelZeroMemory level_zero_;
    nlohmann::json last_gpu_processes_ = {{"ok", false}, {"apps", nlohmann::json::array()}};
    HealthObserver health_observer_;
    EngineStateProvider engine_state_provider_;
    AutoPleEvictionController auto_ple_;
};

} // namespace ninfer::supervisor
