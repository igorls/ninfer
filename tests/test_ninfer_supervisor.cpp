#include "logic.hpp"
#include "client_activity.hpp"
#include "config.hpp"
#include "engine_proxy.hpp"
#include "embeddings_proxy.hpp"
#include "frontend_server.hpp"
#include "sidecar_manager.hpp"
#include "insights.hpp"
#include "request_log_tail.hpp"
#include "tray_prefs.hpp"
#include "reserve_budget.hpp"

#include <httplib.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <thread>
#include <filesystem>
#include <fstream>
#include <cmath>
#include <iostream>
#include <string>

namespace {

int fail(const std::string& m) {
    std::cerr << "FAIL: " << m << '\n';
    return 1;
}

int check(bool c, const std::string& m) { return c ? 0 : fail(m); }

nlohmann::json context_pool(std::string domain, std::int64_t live) {
    return {{"rank", 0}, {"domain", std::move(domain)}, {"live_bytes", live},
            {"reserved_bytes", 0}, {"pending_retirement_bytes", 0},
            {"padding_bytes", 0}, {"tail_bytes", 0}};
}

int test_loopback() {
    using namespace ninfer::supervisor;
    int f = 0;
    f += check(is_loopback_host("127.0.0.1") && is_loopback_host("localhost") &&
                   is_loopback_host("::1"),
               "loopback hosts");
    f += check(!is_loopback_host("0.0.0.0") && !is_loopback_host("192.168.1.2"),
               "non-loopback hosts");
    f += check(is_loopback_peer("127.0.0.1") && is_loopback_peer("::ffff:127.0.0.1"),
               "loopback peers");
    f += check(!is_loopback_peer("10.0.0.8") && !is_loopback_peer(""), "off-box peers");
    return f;
}

int test_model_reserve_budget() {
    using namespace ninfer::supervisor;
    constexpr std::uint64_t gib = 1073741824ULL;
    nlohmann::json report{{"plan",
                           {{"runtime_reservation_bytes", 16 * gib},
                            {"minimum_runtime_reservation_bytes", 9 * gib},
                            {"available_after_weights_bytes", 25 * gib},
                            {"cuda_graph_rebuild_estimate_bytes", gib},
                            {"context_capacity_automatic", false}, {"headroom_bytes", gib}}},
                          {"resources", {{"allocations", {{"device_weights_bytes", 70 * gib}}}}},
                          {"desktop_reserve", {{"configured_bytes", 4 * gib}}},
                          {"device", {{"free_bytes", 8 * gib}}}};
    int f = 0;
    f += check(model_reserve_budget(report)["max_gib"] == 6,
               "explicit pool retains the runtime reservation");
    report["plan"]["context_capacity_automatic"] = true;
    report["plan"]["headroom_bytes"] = gib;
    f += check(model_reserve_budget(report)["max_gib"] == 13,
               "automatic pool keeps the Engine's resolved slack");
    report["plan"]["headroom_bytes"] = 4 * gib;
    f += check(model_reserve_budget(report)["max_gib"] == 10,
               "file/argv-independent Engine slack is honored");
    report["plan"]["headroom_bytes"] = gib;
    report["device"]["free_bytes"] = 4 * gib;
    f += check(model_reserve_budget(report)["max_gib"] == 9,
               "live app pressure reduces automatic sizing room");
    report["plan"]["context_capacity_automatic"] = false;
    f += check(model_reserve_budget(report)["max_gib"] == 2,
               "explicit pool keeps capacity under app pressure");
    report["device"]["free_bytes"] = 0;
    f += check(model_reserve_budget(report)["max_gib"] == 0, "no room leaves no reserve choice");
    f += check(!model_reserve_budget(nullptr)["ok"].get<bool>(), "missing telemetry is unavailable");
    f += check(without_reserve_args({"model.ninfer", "--desktop-reserve", "3GiB",
                                   "--context-capacity", "8GiB"}) ==
                   std::vector<std::string>{"model.ninfer", "--context-capacity", "8GiB"},
               "reserve comparison preserves other child arguments");
    // Non-CUDA engines (e.g. Intel SYCL/Level Zero) may omit cuda_graph_rebuild_estimate_bytes
    // or report graph_rebuild_estimate_bytes instead.
    nlohmann::json intel_report{{"plan",
                                 {{"runtime_reservation_bytes", 6 * gib},
                                  {"minimum_runtime_reservation_bytes", 4 * gib},
                                  {"available_after_weights_bytes", 14 * gib},
                                  {"context_capacity_automatic", false},
                                  {"headroom_bytes", gib}}},
                                {"resources", {{"allocations", {{"device_weights_bytes", 16 * gib}}}}},
                                {"desktop_reserve", {{"configured_bytes", 4 * gib}}},
                                {"device", {{"free_bytes", 10 * gib}}}};
    const auto intel_no_graphs = model_reserve_budget(intel_report);
    f += check(intel_no_graphs["ok"].get<bool>() && intel_no_graphs["max_gib"] == 7,
               "reserve budget succeeds when cuda_graph_rebuild_estimate_bytes is omitted");
    intel_report["plan"]["graph_rebuild_estimate_bytes"] = gib;
    const auto intel_generic_graphs = model_reserve_budget(intel_report);
    f += check(intel_generic_graphs["ok"].get<bool>() && intel_generic_graphs["max_gib"] == 6,
               "reserve budget honors generic graph_rebuild_estimate_bytes");
    return f;
}

// A reserve saved together with a new Context capacity is judged against that capacity: shrinking
// the pool is what makes room for a larger reserve, so the running pool must not decide the limit.
int test_reserve_budget_with_planned_capacity() {
    using namespace ninfer::supervisor;
    constexpr double gib = 1073741824.0;
    nlohmann::json report{{"plan",
                           {{"runtime_reservation_bytes", 22 * gib},
                            {"minimum_runtime_reservation_bytes", 12 * gib},
                            {"context_capacity_bytes", 20 * gib},
                            {"available_after_weights_bytes", 36 * gib},
                            {"cuda_graph_rebuild_estimate_bytes", 0.0},
                            {"context_capacity_automatic", false}, {"headroom_bytes", gib}}},
                          {"resources", {{"allocations", {{"device_weights_bytes", 23 * gib}}}}},
                          {"desktop_reserve", {{"configured_bytes", 6 * gib}}},
                          {"device", {{"free_bytes", 18 * gib}}}};
    int f = 0;
    f += check(model_reserve_budget(report)["max_gib"] == 13, "running pool sets the limit");
    f += check(model_reserve_budget(report, PlannedContext{false, 12 * gib})["max_gib"] == 21,
               "a smaller planned pool frees its difference for the reserve");
    f += check(model_reserve_budget(report, PlannedContext{false, 30 * gib})["max_gib"] == 3,
               "a larger planned pool takes its difference from the reserve");
    f += check(model_reserve_budget(report, PlannedContext{false, 40 * gib})["max_gib"] == 0,
               "a pool beyond the budget leaves no reserve");
    f += check(model_reserve_budget(report, PlannedContext{true, 0})["max_gib"] == 23,
               "a planned auto pool keeps only the minimum runtime");
    return f;
}

// The Settings page's token figures come from the Engine's own estimate at its last start.
int test_context_plan_from_server_start() {
    using namespace ninfer::supervisor;
    const nlohmann::json start{
        {"event", "server_start"},
        {"engine",
         {{"max_context", 262144}, {"max_concurrency", 8}, {"prefill_chunk", 2048},
          {"kv_cache", "fp8"}, {"speculative_backend", "dflash2"}, {"speculative_draft_window", 7},
          {"proposal_head", "optimized"}, {"vision", true}, {"prefix_reuse", true},
          {"context_token_capacity_estimate", 607950},
          {"context_pools",
           {{{"domain", "device"}, {"rank", 0}, {"capacity_bytes", 21474836480ULL}, {"block_bytes", 195897344}},
            {{"domain", "host"}, {"rank", 0}, {"capacity_bytes", 10157113344ULL}, {"block_bytes", 195897344}}}}}}};
    const auto plan = context_plan_from_server_start(start.dump());
    int f = 0;
    f += check(plan.is_object() && plan["token_estimate"] == 607950, "estimate is carried");
    f += check(plan["device_capacity_bytes"] == 21474836480ULL, "only the device pool is counted");
    f += check(plan["block_bytes"] == 195897344 && plan["max_context"] == 262144 &&
                   plan["max_concurrency"] == 8 && plan["draft_tokens"] == 7 &&
                   plan["speculative_backend"] == "dflash2" && plan["kv_cache"] == "fp8",
               "the plan's shape is carried for comparison with a draft");
    f += check(context_plan_from_server_start("").is_null(), "no start record, no plan");
    f += check(context_plan_from_server_start("{\"event\":\"server_start\",\"engine\":{}}").is_null(),
               "a start record without the estimate is not a plan");
    f += check(context_plan_from_server_start("not json").is_null(), "a torn line is not a plan");
    return f;
}

// Every flag the Settings page can write must be one the engine accepts; a stale flag name in the
// table produces a configuration that never starts.
int test_settings_flags_are_engine_flags() {
    using namespace ninfer::supervisor;
    int f = 0;
    for (const auto& spec : engine_param_specs()) {
        std::vector<std::string> args{"model.ninfer"};
        if (spec.key == "draft_model") {
            args.emplace_back("--spec");
            args.emplace_back("dflash2");
        }
        args.emplace_back(spec.flag);
        switch (spec.kind) {
        case ParamKind::Flag: args.pop_back(); args.emplace_back(spec.flag); break;
        case ParamKind::Int: args.push_back(std::to_string(spec.min_value)); break;
        case ParamKind::Text: args.emplace_back("served-name"); break;
        case ParamKind::Decimal: args.emplace_back("0.5"); break;
        case ParamKind::Enum: args.emplace_back(spec.choices[0]); break;
        case ParamKind::CapacityOrAuto: args.emplace_back("auto"); break;
        case ParamKind::Capacity: args.emplace_back("1GiB"); break;
        case ParamKind::Duration: args.emplace_back("1s"); break;
        case ParamKind::IntOrNone: args.emplace_back("none"); break;
        }
        bool parsed = true;
        try { (void)child_startup_options(args); } catch (const std::exception&) { parsed = false; }
        f += check(parsed, (std::string(spec.flag) + " is accepted by the engine").c_str());
    }
    return f;
}

int test_engine_probe_destination() {
    using namespace ninfer::supervisor;
    EngineSpec spec;
    int f            = 0;
    spec.engine_host = "0.0.0.0";
    f += check(engine_connect_host(spec) == "127.0.0.1" && spec.engine_host == "0.0.0.0",
               "probe wildcard IPv4 engine locally without changing its listener");
    spec.engine_host = "::";
    f += check(engine_connect_host(spec) == "::1" && spec.engine_host == "::",
               "probe wildcard IPv6 engine on IPv6 loopback");
    spec.engine_host = "192.168.1.8";
    f += check(engine_connect_host(spec) == "192.168.1.8",
               "preserve a specifically configured engine destination");
    return f;
}

int test_crash_loop() {
    using clock = std::chrono::steady_clock;
    ninfer::supervisor::RestartPolicy p;
    p.crash_loop_max      = 3;
    p.crash_loop_window_s = 60;
    ninfer::supervisor::RestartGate g(p);
    const auto t0 = clock::now();
    int f         = 0;
    f += check(g.note_exit(t0) && g.note_exit(t0 + std::chrono::seconds(1)), "first exits allowed");
    f += check(!g.note_exit(t0 + std::chrono::seconds(2)) && g.halted(),
               "third exit in window must halt");
    g.reset_halt();
    f += check(!g.halted() && g.note_exit(t0 + std::chrono::seconds(120)), "reset allows restart");
    return f;
}

int test_backoff() {
    ninfer::supervisor::RestartGate g;
    int f = 0;
    f += check(g.backoff_seconds() == 1, "initial backoff 1s");
    g.advance_backoff();
    f += check(g.backoff_seconds() == 2, "backoff 2s");
    g.advance_backoff();
    g.advance_backoff();
    g.advance_backoff();
    g.advance_backoff();
    g.advance_backoff();
    f += check(g.backoff_seconds() == 60, "backoff caps at 60s");
    g.note_healthy();
    f += check(g.backoff_seconds() == 1, "healthy resets backoff");
    return f;
}

int test_config_bind() {
    int f = 0;
    {
        auto c = ninfer::supervisor::load_config_json(
            R"({"engine":{"executable":"x"},"models":[{"id":"interactive","name":"27B Interactive","description":"DFlash2, seven drafts","artifact":"model.ninfer","args":["--spec","dflash2","--draft-tokens","7","--proposal-head","optimized"]}]})");
        const auto restored =
            ninfer::supervisor::load_config_json(ninfer::supervisor::config_to_json(c).dump());
        f += check(restored.models.size() == 1 && restored.models[0].name == "27B Interactive" &&
                       restored.models[0].description == "DFlash2, seven drafts" &&
                       restored.models[0].args == c.models[0].args,
                   "preset names, descriptions and launch flags survive configuration saves");
    }
    const char* ok =
        R"({"engine":{"executable":"C:/ninfer-serve.exe"},"supervisor":{"host":"127.0.0.1"}})";
    try {
        const auto c = ninfer::supervisor::load_config_json(ok);
        f += check(c.host == "127.0.0.1" && !c.bind_any, "loopback config");
    } catch (...) { f += fail("loopback config threw"); }
    bool rejected = false;
    try {
        (void)ninfer::supervisor::load_config_json(
            R"({"engine":{"executable":"x"},"supervisor":{"host":"0.0.0.0"}})");
    } catch (const std::invalid_argument&) { rejected = true; }
    f += check(rejected, "0.0.0.0 without bind_any must be rejected");
    bool any_ok = false;
    try {
        const auto c = ninfer::supervisor::load_config_json(
            R"({"engine":{"executable":"x"},"supervisor":{"host":"0.0.0.0","bind_any":true}})");
        any_ok = c.bind_any;
    } catch (...) {}
    f += check(any_ok, "bind_any allows 0.0.0.0");
    return f;
}

int test_host_header() {
    using namespace ninfer::supervisor;
    int f = 0;
    f += check(host_header_allowed("127.0.0.1:8099", 8099, "127.0.0.1", false),
               "loopback ipv4 host");
    f += check(host_header_allowed("localhost:8099", 8099, "127.0.0.1", false), "localhost host");
    f += check(host_header_allowed("[::1]:8099", 8099, "127.0.0.1", false), "ipv6 loopback host");
    f += check(host_header_allowed("127.0.0.1", 8099, "127.0.0.1", false),
               "loopback host without port");
    f += check(!host_header_allowed("attacker.example", 8099, "127.0.0.1", false),
               "rebinding host rejected");
    f += check(!host_header_allowed("attacker.example:8099", 8099, "127.0.0.1", false),
               "rebinding host:port rejected");
    f += check(!host_header_allowed("127.0.0.1:8080", 8099, "127.0.0.1", false),
               "wrong port rejected");
    f += check(!host_header_allowed("", 8099, "127.0.0.1", false), "empty host rejected");
    f += check(!host_header_allowed("192.168.1.5:8099", 8099, "0.0.0.0", true),
               "bind-any 0.0.0.0 does not open Host allowlist");
    f += check(host_header_allowed("192.168.1.5:8099", 8099, "192.168.1.5", true),
               "bind-any named host is allowed");
    f += check(!host_header_allowed("192.168.1.5:8099", 8099, "192.168.1.5", false),
               "named host without bind_any rejected");
    // Suffix/prefix traps. These pass a naive substring or starts_with check and
    // are the classic way a rebinding defense gets reintroduced as a bug: an
    // attacker controls the whole label, so "localhost.evil.com" is evil.com.
    f += check(!host_header_allowed("localhost.evil.com:8099", 8099, "127.0.0.1", false),
               "localhost-prefixed attacker domain rejected");
    f += check(!host_header_allowed("127.0.0.1.evil.com:8099", 8099, "127.0.0.1", false),
               "ip-prefixed attacker domain rejected");
    f += check(!host_header_allowed("evil-localhost:8099", 8099, "127.0.0.1", false),
               "localhost-suffixed attacker domain rejected");
    f += check(!host_header_allowed("192.168.1.5.evil.com:8099", 8099, "192.168.1.5", true),
               "bind-any named host is matched exactly, not as a prefix");
    f += check(supervisor_control_header_ok("1") && !supervisor_control_header_ok("") &&
                   !supervisor_control_header_ok("true"),
               "control header is exactly 1");
    return f;
}

int test_nvidia_csv() {
    using namespace ninfer::supervisor;
    int f        = 0;
    const auto a = parse_nvidia_smi_memory_csv("0, 24576, 32607\n1, 10, 20\n", 0);
    f += check(a.ok && a.used_mib == 24576 && a.total_mib == 32607 && a.source == "nvidia-smi",
               "device 0 csv");
    const auto b = parse_nvidia_smi_memory_csv("0, 1, 2\n1, 99, 100\n", 1);
    f += check(b.ok && b.used_mib == 99 && b.total_mib == 100, "device 1 csv");
    const auto c = parse_nvidia_smi_memory_csv("0, 1, 2\n", 3);
    f += check(!c.ok && !c.error.empty(), "missing device");
    const auto d = parse_nvidia_smi_memory_csv("", 0);
    f += check(!d.ok, "empty csv");
    f += check(mib_to_bytes(1) == 1048576, "mib_to_bytes");
    return f;
}

int test_context_line() {
    using namespace ninfer::supervisor;
    int f           = 0;
    const char* log = "[info] ninfer-serve: model loaded in 1.2 s\n"
                      "[info] ninfer-serve: Context capacity auto resolved=8192 tokens pages=1/2 "
                      "runtime=1 prefix-cache=2 free-after-weights=3 free-after-startup=4 "
                      "headroom=5 slack=6 graphs=7/8\n"
                      "later line\n";
    const auto line = extract_context_capacity_line(log);
    f += check(line.find("Context capacity auto resolved=8192") != std::string::npos,
               "extracts last Context capacity line");
    f += check(extract_context_capacity_line("no capacity here").empty(), "missing line");
    return f;
}

int test_monitor_only_config() {
    int f = 0;
    try {
        const auto c = ninfer::supervisor::load_config_json(
            R"({"engine":{"unmanaged":true,"engine_port":8010},"supervisor":{"host":"127.0.0.1"}})");
        f += check(!ninfer::supervisor::manages_engine_process(c) && c.engine.unmanaged,
                   "unmanaged does not require executable");
    } catch (...) { f += fail("unmanaged config threw"); }
    try {
        const auto c = ninfer::supervisor::load_config_json(
            R"({"engine":{"engine_port":8010},"supervisor":{"host":"127.0.0.1"}})", true);
        f += check(c.monitor_only && !ninfer::supervisor::manages_engine_process(c),
                   "CLI monitor_only does not require executable");
    } catch (...) { f += fail("monitor_only cli config threw"); }
    bool rejected = false;
    try {
        (void)ninfer::supervisor::load_config_json(
            R"({"engine":{},"supervisor":{"host":"127.0.0.1"}})");
    } catch (const std::invalid_argument&) { rejected = true; }
    f += check(rejected, "managed config still requires executable");
    return f;
}

int test_insights_honesty() {
    using namespace ninfer::supervisor;
    int f              = 0;
    const auto missing = request_log_unconfigured_report();
    f += check(missing.at("source").at("request_log") == "unconfigured", "unconfigured source");
    f += check(missing.at("insights").size() >= 1 &&
                   missing.at("insights").at(0).at("availability") == "unavailable",
               "missing log is unavailable, not a zero");
    f += check(missing.at("insights")
                       .at(0)
                       .at("statement")
                       .get<std::string>()
                       .find("no request_done records") != std::string::npos,
               "unavailable statement");
    // While an existing log is being read the dashboard shows progress, not a partial verdict.
    const auto reading = request_log_reading_report("log.jsonl", 3u << 20, 12u << 20);
    f += check(reading.at("source").at("request_log") == "reading" &&
                   reading.at("source").at("bytes_read") == (3u << 20) &&
                   reading.at("source").at("bytes_total") == (12u << 20) &&
                   reading.at("insights").size() == 1 &&
                   reading.at("insights").at(0).at("availability") == "unavailable" &&
                   reading.at("insights").at(0).at("statement").get<std::string>().find("(25%)") !=
                       std::string::npos,
               "reading report carries progress and no findings");

    const auto typed = analyze_request_log_jsonl(R"({"type":"request_done","timestamp_unix_ms":1})"
                                                 "\n",
                                                 "mem");
    f += check(typed.at("insights").at(0).at("availability") == "unavailable",
               "type-key records do not count as request_done");

    const auto malformed_done = analyze_request_log_jsonl(
        R"({"event":"request_done","timestamp_unix_ms":1,"request":{"request_id":1},"result":{"prompt_tokens":"12"}})"
        "\n",
        "mem");
    f += check(malformed_done.at("insights").at(0).at("id") == "source.request_log" &&
                   malformed_done.at("insights").at(0).at("availability") == "unavailable",
               "wrong-typed request_done numeric fields are skipped before aggregation");

    const char* jsonl =
        R"({"event":"request_start","server_instance_id":"a","timestamp_unix_ms":1000,"request":{"request_id":1,"enable_thinking":true,"tool_count":0,"requested_output_tokens":8}})"
        "\n"
        R"({"event":"request_done","server_instance_id":"a","timestamp_unix_ms":1600,"request":{"request_id":1,"enable_thinking":true,"tool_count":0,"requested_output_tokens":8},"result":{"finish_reason":"output_limit","completion_tokens":8},"timings_seconds":{"prepare":0.01,"prefill":0.02,"decode":0.02,"ttft":0.53,"total":0.6},"engine_timing":{"queue_wait_seconds":0.5}})"
        "\n"
        R"({"event":"request_start","server_instance_id":"b","timestamp_unix_ms":2000,"request":{"request_id":1,"enable_thinking":false,"tool_count":0,"requested_output_tokens":16}})"
        "\n"
        R"({"event":"throughput","server_instance_id":"a","timestamp_unix_ms":1601,"scheduler":{"waiting":2,"running":1,"prefilling":0}})"
        "\n";
    const auto r = analyze_request_log_jsonl(jsonl, "mem");
    bool saw_sat = false, saw_limit = false, saw_content = false, saw_ttft = false;
    for (const auto& it : r.at("insights")) {
        const auto id = it.at("id").get<std::string>();
        if (id.find("latency.") == 0 && id.find("ttft") == std::string::npos) {
            saw_sat = true;
            f += check(it.at("availability") == "available" && it.at("confidence") == "measured",
                       "saturation is measured");
            f += check(it.at("measured_over").at("requests") == 1, "measured_over.requests is 1");
            f += check(it.at("evidence").at("queued") == 1, "0.5s queue wait classifies queued");
        }
        if (id.find("ttft") != std::string::npos) {
            saw_ttft = true;
            f += check(it.at("availability") == "available", "ttft split is measured");
            f += check(it.at("evidence").contains("mean_prepare_s") &&
                           it.at("evidence").contains("mean_prefill_s"),
                       "ttft evidence has the split");
        }
        if (id == "client.output_limit_while_thinking") {
            saw_limit = true;
            f += check(it.at("evidence").at("output_limit_thinking") == 1, "output_limit counted");
            f +=
                check(it.at("evidence").at("sample_request_ids").at(0) == 1, "request_id evidence");
        }
        if (id == "client.content_fields") {
            saw_content = true;
            f += check(it.at("availability") == "unavailable",
                       "content fields unavailable, not fabricated");
            f += check(it.at("measured_over").at("requests") == 1,
                       "unavailable measured_over is examined count, not 0");
            f += check(!it.contains("recommendation"), "empty recommendation is omitted");
        }
    }
    f += check(saw_sat && saw_limit && saw_content && saw_ttft, "required insight ids present");
    return f;
}

int test_admin_vram_markers() {
    using namespace ninfer::supervisor;
    AdminVramCursor c;
    std::string kind;
    int f = 0;
    f += check(!c.observe("", "", kind), "first poll is baseline, does not fire");
    f += check(c.observe("release", "seed store released", kind) && kind == "vram_release",
               "empty -> release fires vram_release");
    f += check(c.observe("reclaim", "seed store reclaimed", kind) && kind == "vram_reclaim",
               "release -> reclaim fires vram_reclaim");
    f += check(!c.observe("reclaim", "seed store reclaimed", kind), "unchanged does not fire");
    return f;
}

int test_insights_pinned_tier() {
    using namespace ninfer::supervisor;
    nlohmann::json report = {{"insights", nlohmann::json::array()}};
    nlohmann::json admin  = {{"last_transition", ""},
                             {"last_reason", ""},
                             {"tiers", nlohmann::json::array({{{"name", "seed"},
                                                               {"min_bytes", 4294967296ull},
                                                               {"max_bytes", 4294967296ull},
                                                               {"reclaimable_bytes", 0},
                                                               {"released", false}}})}};
    append_admin_vram_insights(report, admin, "");
    int f    = 0;
    bool saw = false;
    for (const auto& it : report.at("insights")) {
        if (it.at("id") == "vram.tier_pinned_unreleasable") {
            saw = true;
            f += check(it.at("severity") == "warning", "pinned tier is warning");
            f += check(it.at("availability") == "available", "config trap is measured");
        }
    }
    f += check(saw, "pinned min==max insight present");

    nlohmann::json elastic_report = {{"insights", nlohmann::json::array()}};
    nlohmann::json elastic        = {
        {"last_transition", ""},
        {"last_reason", ""},
        {"tiers", nlohmann::json::array({{{"name", "seed"},
                                                 {"min_bytes", 0},
                                                 {"max_bytes", 4294967296ull},
                                                 {"reclaimable_bytes", 4294967296ull},
                                                 {"released", false}}})}};
    append_admin_vram_insights(elastic_report, elastic, "");
    bool elastic_fired = false;
    for (const auto& it : elastic_report.at("insights")) {
        if (it.at("id") == "vram.tier_pinned_unreleasable") { elastic_fired = true; }
    }
    f += check(!elastic_fired, "elastic min!=max does not fire pinned insight");
    return f;
}

int test_insights_prefix() {
    using namespace ninfer::supervisor;
    const char* jsonl =
        R"({"event":"request_start","server_instance_id":"a","timestamp_unix_ms":1,"request":{"request_id":1,"message_count":1}})"
        "\n"
        R"({"event":"request_done","server_instance_id":"a","timestamp_unix_ms":2,"request":{"request_id":1,"message_count":1},"result":{"prefix_reuse_path":"root","prompt_tokens":100,"prefix_cache_hit_tokens":0},"timings_seconds":{"total":0.05,"prepare":0.01,"prefill":0.02,"decode":0.02,"ttft":0.03,"vision":0}})"
        "\n"
        R"({"event":"request_start","server_instance_id":"a","timestamp_unix_ms":3,"request":{"request_id":2,"message_count":5}})"
        "\n"
        R"({"event":"request_done","server_instance_id":"a","timestamp_unix_ms":4,"request":{"request_id":2,"message_count":5},"result":{"prefix_reuse_path":"root","prompt_tokens":7749,"prefix_cache_hit_tokens":0},"timings_seconds":{"total":0.05,"prepare":0.01,"prefill":0.02,"decode":0.02,"ttft":0.03,"vision":0}})"
        "\n";
    const auto r = analyze_request_log_jsonl(jsonl, "mem");
    int f        = 0;
    bool mix = false, miss = false;
    for (const auto& it : r.at("insights")) {
        const auto id = it.at("id").get<std::string>();
        if (id == "prefix.reuse_mix") {
            mix = true;
            f += check(it.at("evidence").at("root_single_turn") == 1, "single-turn reset");
            f += check(it.at("evidence").at("root_multi_turn") == 1, "multi-turn reset");
            f += check(it.at("availability") == "available", "mix is measured");
        }
        if (id == "prefix.multiturn_root") {
            miss = true;
            f += check(it.at("severity") == "warning", "multi-turn reset is a warning");
            f += check(it.at("evidence").at("samples").at(0).at("prompt_tokens") == 7749,
                       "live-shaped sample");
            f += check(it.at("measured_over").at("requests") == 2, "examined both dones");
        }
    }
    f += check(mix && miss, "prefix insights present");
    return f;
}

int test_insights_speculative() {
    using namespace ninfer::supervisor;
    int f     = 0;
    auto find = [](const nlohmann::json& report) -> const nlohmann::json* {
        for (const auto& it : report.at("insights")) {
            if (it.at("id") == "speculative.draft_acceptance") { return &it; }
        }
        return nullptr;
    };
    auto done = [](int id, const char* speculative, int completion = 64) {
        return std::string(
                   R"({"event":"request_done","server_instance_id":"a","timestamp_unix_ms":)") +
               std::to_string(1000 + id) + R"(,"request":{"request_id":)" + std::to_string(id) +
               R"(,"message_count":1},"result":{"finish_reason":"stop","completion_tokens":)" +
               std::to_string(completion) +
               R"(,"prompt_tokens":100},"timings_seconds":{"total":0.5,"prepare":0.01,"prefill":0.1,"decode":0.39,"ttft":0.11,"vision":0},"speculative":)" +
               speculative + "}\n";
    };

    // Strong early acceptance, weak late positions: the measured curve decays and the window
    // advice is inferred from it. 100 draft rounds of window 5 per request, no fallback.
    const std::string decaying =
        done(
            1,
            R"({"backend":"mtp","draft_window":5,"rounds":100,"drafted_tokens":500,"accepted_tokens":210,"fallback_steps":0,"accepted_per_position":[90,70,40,8,2]})") +
        done(
            2,
            R"({"backend":"mtp","draft_window":5,"rounds":100,"drafted_tokens":500,"accepted_tokens":210,"fallback_steps":0,"accepted_per_position":[90,70,40,8,2]})");
    const auto decaying_report = analyze_request_log_jsonl(decaying, "mem");
    const auto* decay          = find(decaying_report);
    f += check(decay != nullptr, "speculative insight present when telemetry exists");
    if (decay != nullptr) {
        const auto& e = decay->at("evidence");
        f +=
            check(decay->at("availability") == "available" && decay->at("confidence") == "measured",
                  "acceptance counters are measured");
        f += check(decay->at("severity") == "info", "no fallback pressure is info, not warning");
        f += check(e.at("backend") == "mtp" && e.at("draft_window") == 5,
                   "backend and window carried");
        f += check(e.at("drafted_tokens") == 1000 && e.at("accepted_tokens") == 420 &&
                       e.at("draft_rounds") == 200,
                   "counters summed over the window");
        f += check(std::fabs(e.at("acceptance_ratio").get<double>() - 0.42) < 1e-9,
                   "acceptance ratio");
        f += check(e.at("accepted_per_position") == nlohmann::json({180, 140, 80, 16, 4}),
                   "per-position acceptance summed");
        const auto& rate = e.at("per_position_rate");
        f += check(rate.size() == 5 && std::fabs(rate.at(0).get<double>() - 0.9) < 1e-9 &&
                       std::fabs(rate.at(2).get<double>() - 0.4) < 1e-9 &&
                       std::fabs(rate.at(4).get<double>() - 0.02) < 1e-9,
                   "per-position rate is accepted / draft rounds covering that position");
        f += check(e.at("effective_draft_window") == 3 && e.at("inferred_draft_window") == 3,
                   "positions 4..5 below 20% -> effective window 3");
        f += check(decay->contains("recommendation") &&
                       decay->at("recommendation").get<std::string>().find("Inferred") !=
                           std::string::npos &&
                       decay->at("recommendation").get<std::string>().find("--draft-tokens 3") !=
                           std::string::npos,
                   "window advice is marked inferred and names the window");
        f += check(e.at("fallback_steps") == 0 && e.at("fallback_share") == 0.0,
                   "no fallback measured");
        f += check(e.at("sample_request_ids") == nlohmann::json({1, 2}),
                   "representative request ids");
        f += check(decay->at("measured_over").at("requests") == 2 &&
                       decay->at("measured_over").at("examined_requests") == 2,
                   "measured_over counts requests with drafts and examined");
    }

    // A healthy curve gives counters but no window advice.
    const std::string healthy = done(
        3,
        R"({"backend":"mtp","draft_window":4,"rounds":100,"drafted_tokens":400,"accepted_tokens":300,"fallback_steps":0,"accepted_per_position":[95,85,70,50]})");
    const auto healthy_report = analyze_request_log_jsonl(healthy, "mem");
    const auto* fine          = find(healthy_report);
    f += check(fine != nullptr && fine->at("evidence").at("inferred_draft_window").is_null() &&
                   !fine->contains("recommendation"),
               "healthy curve carries no inferred window");

    // Too few draft rounds for advice even when the curve decays.
    const std::string few = done(
        4,
        R"({"backend":"mtp","draft_window":5,"rounds":10,"drafted_tokens":50,"accepted_tokens":21,"fallback_steps":0,"accepted_per_position":[9,7,4,1,0]})");
    const auto few_report    = analyze_request_log_jsonl(few, "mem");
    const auto* short_window = find(few_report);
    f += check(short_window != nullptr &&
                   short_window->at("evidence").at("effective_draft_window") == 3 &&
                   short_window->at("evidence").at("inferred_draft_window").is_null(),
               "under 50 draft rounds measures the curve but does not advise");

    // Fallback pressure: half the decode steps ran without a draft -> warning, measured share.
    const std::string fallback = done(
        5,
        R"({"backend":"mtp","draft_window":4,"rounds":100,"drafted_tokens":200,"accepted_tokens":150,"fallback_steps":50,"accepted_per_position":[48,42,35,25]})");
    const auto fallback_report = analyze_request_log_jsonl(fallback, "mem");
    const auto* pressure       = find(fallback_report);
    f += check(pressure != nullptr && pressure->at("severity") == "warning",
               "high fallback share warns");
    if (pressure != nullptr) {
        f += check(std::fabs(pressure->at("evidence").at("fallback_share").get<double>() - 0.5) <
                       1e-9,
                   "fallback share = fallback / (draft rounds + fallback)");
        f += check(pressure->at("recommendation").get<std::string>().find("Measured") == 0,
                   "fallback statement leads with what was measured");
        const auto& samples = pressure->at("evidence").at("high_fallback_samples");
        f += check(samples.size() == 1 && samples.at(0).at("request_id") == 5 &&
                       samples.at(0).at("fallback_steps") == 50 &&
                       samples.at(0).at("draft_rounds") == 50,
                   "fallback-heavy requests are sampled with their request fields");
    }

    // Rising fallback across the window: quiet first half, fallback-heavy second half.
    const std::string rising =
        done(
            6,
            R"({"backend":"mtp","draft_window":4,"rounds":100,"drafted_tokens":400,"accepted_tokens":300,"fallback_steps":0,"accepted_per_position":[95,85,70,50]})") +
        done(
            7,
            R"({"backend":"mtp","draft_window":4,"rounds":100,"drafted_tokens":400,"accepted_tokens":300,"fallback_steps":0,"accepted_per_position":[95,85,70,50]})") +
        done(
            8,
            R"({"backend":"mtp","draft_window":4,"rounds":115,"drafted_tokens":400,"accepted_tokens":300,"fallback_steps":15,"accepted_per_position":[95,85,70,50]})") +
        done(
            9,
            R"({"backend":"mtp","draft_window":4,"rounds":115,"drafted_tokens":400,"accepted_tokens":300,"fallback_steps":15,"accepted_per_position":[95,85,70,50]})");
    const auto rising_report = analyze_request_log_jsonl(rising, "mem");
    const auto* rise         = find(rising_report);
    f += check(rise != nullptr && rise->at("severity") == "warning" &&
                   rise->at("evidence").at("fallback_share_first_half") == 0.0 &&
                   std::fabs(rise->at("evidence").at("fallback_share_second_half").get<double>() -
                             30.0 / 230.0) < 1e-9,
               "fallback rising across the window warns with both halves measured");

    // Missing telemetry: backend none, or no speculative object at all -> unavailable, not 0%.
    const std::string off =
        done(
            10,
            R"({"backend":"none","draft_window":0,"rounds":0,"drafted_tokens":0,"accepted_tokens":0,"fallback_steps":0,"accepted_per_position":[]})") +
        R"({"event":"request_done","server_instance_id":"a","timestamp_unix_ms":2011,"request":{"request_id":11,"message_count":1},"result":{"finish_reason":"stop","completion_tokens":3},"timings_seconds":{}})"
        "\n";
    const auto off_report = analyze_request_log_jsonl(off, "mem");
    const auto* none      = find(off_report);
    f += check(none != nullptr && none->at("availability") == "unavailable",
               "no telemetry is unavailable");
    if (none != nullptr) {
        f += check(none->at("evidence").at("requests_backend_none") == 1 &&
                       none->at("measured_over").at("requests") == 0 &&
                       none->at("measured_over").at("examined_requests") == 2,
                   "unavailable still reports what was examined");
        f += check(!none->at("evidence").contains("acceptance_ratio"),
                   "unavailable carries no ratio");
    }

    // A round near the output limit drafts fewer tokens than the window; rounds still counts it.
    const std::string partial = done(
        13,
        R"({"backend":"mtp","draft_window":4,"rounds":3,"drafted_tokens":10,"accepted_tokens":6,"fallback_steps":0,"accepted_per_position":[3,2,1,0]})");
    const auto partial_report = analyze_request_log_jsonl(partial, "mem");
    const auto* partial_ins   = find(partial_report);
    f += check(
        partial_ins != nullptr && partial_ins->at("evidence").at("draft_rounds") == 3 &&
            std::fabs(partial_ins->at("evidence").at("per_position_rate").at(0).get<double>() -
                      1.0) < 1e-9,
        "partial last window does not inflate per-position rates");

    // Only the latest server instance is measured: an older launch with window 5 must not blend
    // into the current window-4 curve, and the older requests are reported as out of scope.
    const std::string relaunched =
        std::string(
            R"({"event":"server_start","server_instance_id":"old","timestamp_unix_ms":10,"engine":{}})") +
        "\n" +
        R"({"event":"request_done","server_instance_id":"old","timestamp_unix_ms":1001,"request":{"request_id":1,"message_count":1},"result":{"finish_reason":"stop","completion_tokens":64},"timings_seconds":{},"speculative":{"backend":"mtp","draft_window":5,"rounds":100,"drafted_tokens":500,"accepted_tokens":210,"fallback_steps":0,"accepted_per_position":[90,70,40,8,2]}})"
        "\n" +
        R"({"event":"server_start","server_instance_id":"new","timestamp_unix_ms":5000,"engine":{}})"
        "\n" +
        R"({"event":"request_done","server_instance_id":"new","timestamp_unix_ms":6001,"request":{"request_id":1,"message_count":1},"result":{"finish_reason":"stop","completion_tokens":64},"timings_seconds":{},"speculative":{"backend":"mtp","draft_window":4,"rounds":100,"drafted_tokens":400,"accepted_tokens":300,"fallback_steps":0,"accepted_per_position":[95,85,70,50]}})"
        "\n";
    const auto relaunched_report = analyze_request_log_jsonl(relaunched, "mem");
    const auto* scoped           = find(relaunched_report);
    f += check(scoped != nullptr && scoped->at("availability") == "available",
               "latest instance measured");
    if (scoped != nullptr) {
        const auto& e = scoped->at("evidence");
        f += check(e.at("server_instance_id") == "new" && e.at("draft_window") == 4 &&
                       e.at("draft_windows_seen") == nlohmann::json({{"4", 1}}) &&
                       e.at("drafted_tokens") == 400,
                   "older launch does not blend into the current curve");
        f += check(scoped->at("measured_over").at("requests") == 1 &&
                       scoped->at("measured_over").at("examined_requests") == 1 &&
                       scoped->at("measured_over").at("other_instance_requests") == 1,
                   "out-of-scope requests are counted, not silently dropped");
        f += check(e.at("inferred_draft_window").is_null(), "healthy current curve has no advice");
    }

    // Configured backend that has not drafted: unavailable with the configuration named.
    const std::string idle = done(
        12,
        R"({"backend":"mtp","draft_window":4,"rounds":0,"drafted_tokens":0,"accepted_tokens":0,"fallback_steps":0,"accepted_per_position":[0,0,0,0]})",
        0);
    const auto idle_report = analyze_request_log_jsonl(idle, "mem");
    const auto* no_drafts  = find(idle_report);
    f += check(no_drafts != nullptr && no_drafts->at("availability") == "unavailable" &&
                   no_drafts->at("evidence").at("backend") == "mtp" &&
                   no_drafts->at("evidence").at("drafted_tokens") == 0,
               "zero drafts is unavailable, not a 0% acceptance");
    return f;
}

int test_insights_capacity() {
    using namespace ninfer::supervisor;
    int f     = 0;
    auto find = [](const nlohmann::json& report) -> const nlohmann::json* {
        for (const auto& it : report.at("insights")) {
            if (it.at("id") == "capacity.context_pressure") { return &it; }
        }
        return nullptr;
    };
    const std::string start =
        R"({"event":"server_start","server_instance_id":"s","timestamp_unix_ms":10,"engine":{"max_context":8192,"max_concurrency":4,"prefix_reuse":true,"context_pools":[{"rank":0,"domain":"device","capacity_bytes":64,"block_bytes":1}]}})"
        "\n";
    auto done = [](int id, int prompt, int completion) {
        return std::string(
                   R"({"event":"request_done","server_instance_id":"s","timestamp_unix_ms":)") +
               std::to_string(1000 + id) + R"(,"request":{"request_id":)" + std::to_string(id) +
               R"(,"message_count":1},"result":{"finish_reason":"stop_token","completion_tokens":)" +
               std::to_string(completion) + R"(,"prompt_tokens":)" + std::to_string(prompt) +
               R"(},"timings_seconds":{}})"
               "\n";
    };
    auto sample = [](int t, int bytes, int running, int waiting, int spilled) {
        return nlohmann::json{{"event", "throughput"}, {"server_instance_id", "s"},
            {"timestamp_unix_ms", t}, {"scheduler", {{"running", running}, {"waiting", waiting}}},
            {"context_cache", {{"occupancy", {{"pools", {context_pool("device", bytes)}}}},
                               {"pressure", {{"spill_pages", spilled}}}}}}.dump() + "\n";
    };

    // Comfortable: small prompts, half the pool, one request at a time.
    const auto comfy_report =
        analyze_request_log_jsonl(start + done(1, 900, 100) + done(2, 1500, 200) +
                                      sample(2000, 20, 1, 0, 0) + sample(7000, 32, 1, 0, 0),
                                  "mem");
    const auto* comfy = find(comfy_report);
    f += check(comfy != nullptr && comfy->at("availability") == "available" &&
                   comfy->at("severity") == "info" &&
                   comfy->at("evidence").at("kind") == "comfortable",
               "comfortable workload is info");
    if (comfy != nullptr) {
        const auto& e = comfy->at("evidence");
        f += check(e.at("config").at("max_context") == 8192 &&
                       e.at("config").at("context_capacity_bytes") == 64,
                   "configured capacity carried");
        f += check(e.at("requests").at("count") == 2 &&
                       e.at("requests").at("prompt_tokens").at("max") == 1500 &&
                       e.at("requests").at("largest_total_tokens") == 1700,
                   "prompt distribution measured");
        f +=
            check(e.at("context").at("high_water_bytes") == 32 && e.at("context").at("occupied_bytes") == 32 &&
                      std::fabs(e.at("context").at("utilization_high_water").get<double>() - 0.5) < 1e-9,
                  "KV high-water measured against page-group capacity");
        f += check(!comfy->contains("recommendation"), "comfortable carries no recommendation");
    }

    // Near max context: one request at 7900 of 8192 tokens.
    const auto big_report = analyze_request_log_jsonl(
        start + done(1, 900, 100) + done(2, 7500, 400) + sample(2000, 40, 1, 0, 0), "mem");
    const auto* big = find(big_report);
    f += check(big != nullptr && big->at("severity") == "warning" &&
                   big->at("evidence").at("kind") == "large_prompt",
               "near-max-context request warns as large_prompt");
    if (big != nullptr) {
        const auto& e = big->at("evidence");
        f += check(e.at("requests").at("near_limit_count") == 1 &&
                       e.at("largest_requests").at(0).at("request_id") == 2 &&
                       e.at("largest_requests").at(0).at("total_tokens") == 7900,
                   "largest request is the representative sample");
        f += check(big->at("recommendation").get<std::string>().find("Inferred") !=
                       std::string::npos,
                   "capacity advice is marked inferred");
    }

    // Concurrency-driven KV pressure: small prompts, pool at 97% with three of four lanes
    // running, requests waiting and one expiring before admission.
    const std::string expired =
        R"({"event":"request_error","server_instance_id":"s","timestamp_unix_ms":7500,"request":{"request_id":9},"error":{"message":"inference request expired while waiting for admission"}})"
        "\n";
    const auto conc_report = analyze_request_log_jsonl(
        start + done(1, 1200, 300) + done(2, 1100, 300) + done(3, 1300, 300) + done(4, 1000, 300) +
            sample(2000, 30, 2, 0, 0) + sample(7000, 62, 3, 2, 3) + expired +
            sample(12000, 40, 1, 0, 0),
        "mem");
    const auto* conc = find(conc_report);
    f += check(conc != nullptr && conc->at("severity") == "warning" &&
                   conc->at("evidence").at("kind") == "kv_admission",
               "queueing with free lanes and a full pool warns as kv_admission");
    if (conc != nullptr) {
        const auto& e = conc->at("evidence");
        f += check(e.at("scheduler").at("peak_running") == 3 &&
                       e.at("scheduler").at("peak_waiting") == 2 &&
                       e.at("scheduler").at("admission_expired") == 1 &&
                       e.at("scheduler").at("admission_expired_request_ids").at(0) == 9 &&
                       e.at("pressure").at("spill_pages") == 3 && e.at("context").at("occupied_bytes") == 40,
                   "scheduler peaks, admission expiries, summed pressure deltas and current "
                   "occupancy measured");
    }

    // Queueing with every lane busy is the concurrency cap, not the pool.
    const auto lanes_report =
        analyze_request_log_jsonl(start + done(1, 1200, 300) + sample(2000, 30, 4, 2, 0), "mem");
    const auto* lanes = find(lanes_report);
    f += check(lanes != nullptr && lanes->at("severity") == "notice" &&
                   lanes->at("evidence").at("kind") == "lanes_full",
               "queueing with all lanes busy is lanes_full");

    // Full pool, evictions, nobody waiting: retained state churned, nothing failed.
    const auto churn_report =
        analyze_request_log_jsonl(start + done(1, 1200, 300) + sample(2000, 62, 2, 0, 5), "mem");
    const auto* churn = find(churn_report);
    f += check(churn != nullptr && churn->at("severity") == "notice" &&
                   churn->at("evidence").at("kind") == "cache_churn" &&
                   churn->at("recommendation").get<std::string>().find("does not") !=
                       std::string::npos,
               "evictions without queueing are cache churn, and concurrency advice is withheld");

    // Full pool with no evictions and no queue is retained cache, not pressure.
    const auto cache_report =
        analyze_request_log_jsonl(start + done(1, 1200, 300) + sample(2000, 63, 1, 0, 0), "mem");
    const auto* cache = find(cache_report);
    f += check(cache != nullptr && cache->at("severity") == "info" &&
                   cache->at("evidence").at("kind") == "retained_cache",
               "full pool without pressure events is info");

    auto paused_sample                         = nlohmann::json::parse(sample(2000, 60, 2, 0, 0));
    paused_sample["scheduling"]["preemptions"] = 2;
    const auto paused_report =
        analyze_request_log_jsonl(start + done(1, 1200, 300) + paused_sample.dump() + "\n", "mem");
    const auto* paused = find(paused_report);
    f += check(paused != nullptr && paused->at("evidence").at("kind") == "preempted" &&
                   paused->at("evidence").at("pressure").at("preemptions") == 2,
               "upstream preemption counters reach the capacity report");

    // Missing telemetry: no server_start at all, or a start with no occupancy samples yet.
    const auto nostart_report =
        analyze_request_log_jsonl(done(1, 900, 100) + sample(2000, 20, 1, 0, 0), "mem");
    const auto* nostart = find(nostart_report);
    f += check(nostart != nullptr && nostart->at("availability") == "unavailable" &&
                   nostart->at("evidence").at("requests").at("count") == 1,
               "no capacity configuration is unavailable, with the prompt sizes still reported");
    const auto nosample_report = analyze_request_log_jsonl(start + done(1, 900, 100), "mem");
    const auto* nosample       = find(nosample_report);
    f += check(nosample != nullptr && nosample->at("availability") == "unavailable" &&
                   !nosample->at("evidence").contains("context"),
               "no occupancy sample is unavailable, not zero utilization");

    // An earlier instance's traffic and limits do not leak into the latest one.
    const std::string old_instance =
        R"({"event":"server_start","server_instance_id":"old","timestamp_unix_ms":1,"engine":{"max_context":2048,"max_concurrency":1,"prefix_reuse":false,"context_pools":[{"rank":0,"domain":"device","capacity_bytes":8,"block_bytes":1}]}})"
        "\n"
        R"({"event":"request_done","server_instance_id":"old","timestamp_unix_ms":5,"request":{"request_id":7},"result":{"finish_reason":"stop_token","completion_tokens":100,"prompt_tokens":1900},"timings_seconds":{}})"
        "\n"
        R"({"event":"throughput","server_instance_id":"old","timestamp_unix_ms":6,"scheduler":{"running":1,"waiting":0},"context_cache":{"occupancy":{"pools":[{"rank":0,"domain":"device","live_bytes":8,"reserved_bytes":0,"pending_retirement_bytes":0,"padding_bytes":0,"tail_bytes":0}]},"pressure":{"spill_pages":9}}})"
        "\n";
    const auto scoped_report = analyze_request_log_jsonl(
        old_instance + start + done(1, 900, 100) + sample(2000, 20, 1, 0, 0), "mem");
    const auto* scoped = find(scoped_report);
    f += check(scoped != nullptr && scoped->at("evidence").at("kind") == "comfortable" &&
                   scoped->at("evidence").at("requests").at("count") == 1 &&
                   scoped->at("evidence").at("pressure").at("spill_pages") == 0,
               "older instance does not leak into the latest verdict");
    return f;
}

int test_insights_prefix_collapse() {
    using namespace ninfer::supervisor;
    std::string jsonl =
        R"({"event":"server_start","server_instance_id":"leaking","timestamp_unix_ms":1,"engine":{"context_cache":{"host_capacity_bytes":2},"context_pools":[{"rank":0,"domain":"host","capacity_bytes":2,"block_bytes":1}]}})"
        "\n";
    for (int sample = 0; sample < 3; ++sample) {
        jsonl += nlohmann::json{{"event", "throughput"}, {"server_instance_id", "leaking"},
            {"timestamp_unix_ms", 1000 + sample * 35000},
            {"context_cache", {{"occupancy", {{"pools", {context_pool("host", 2)}}}}}}}.dump() + "\n";
    }
    for (int request = 0; request < 3; ++request) {
        jsonl += "{\"event\":\"request_done\",\"server_instance_id\":\"leaking\","
                 "\"timestamp_unix_ms\":" +
                 std::to_string(72000 + request) +
                 ",\"request\":{\"request_id\":" + std::to_string(request + 1) +
                 ",\"message_count\":4},\"result\":{\"prefix_reuse_path\":\"root\","
                 "\"prefix_cache_hit_tokens\":0,\"computed_prefill_tokens\":1000},"
                 "\"timings_seconds\":{}}\n";
    }

    const auto report              = analyze_request_log_jsonl(jsonl, "mem");
    int f                          = 0;
    const nlohmann::json* collapse = nullptr;
    for (const auto& insight : report.at("insights")) {
        if (insight.at("id") == "prefix.reuse_collapsed") { collapse = &insight; }
    }
    f += check(collapse != nullptr, "saturated Host context plus Root streak is detected");
    if (collapse != nullptr) {
        f += check(collapse->at("severity") == "warning", "collapse is a warning");
        f += check(collapse->at("evidence").at("host_capacity_bytes") == 2,
                   "collapse carries measured Host context budget");
        f += check(collapse->at("evidence").at("consecutive_multiturn_root_misses") == 3,
                   "collapse carries the Root miss streak");
        f += check(collapse->at("evidence").at("recomputed_prefill_tokens") == 3000,
                   "collapse carries avoidable prefill work");
    }

    std::istringstream reserved_lines(jsonl);
    std::string reserved_log, line;
    while (std::getline(reserved_lines, line)) {
        auto record = nlohmann::json::parse(line);
        if (record.value("event", "") == "throughput") {
            record["context_cache"]["occupancy"]["pools"][0]["live_bytes"] = 0;
            record["context_cache"]["occupancy"]["pools"][0]["reserved_bytes"] = 1;
        }
        reserved_log += record.dump() + "\n";
    }
    const auto reserved_report = analyze_request_log_jsonl(reserved_log, "mem");
    for (const auto& insight : reserved_report.at("insights")) {
        f += check(insight.at("id") != "prefix.reuse_collapsed",
                   "a partially reserved Host backing is not saturated");
    }

    const std::string recovered =
        jsonl +
        R"({"event":"request_done","server_instance_id":"leaking","timestamp_unix_ms":73000,"request":{"request_id":4,"message_count":4},"result":{"prefix_reuse_path":"checkpoint","prefix_cache_hit_tokens":995,"computed_prefill_tokens":5},"timings_seconds":{}})"
        "\n";
    const auto recovered_report = analyze_request_log_jsonl(recovered, "mem");
    bool false_alarm            = false;
    for (const auto& insight : recovered_report.at("insights")) {
        false_alarm = false_alarm || insight.at("id") == "prefix.reuse_collapsed";
    }
    f += check(!false_alarm, "a later cache hit clears the collapse alarm");

    const std::string restarted =
        jsonl +
        R"({"event":"server_start","server_instance_id":"fresh","timestamp_unix_ms":80000,"engine":{"context_cache":{"host_capacity_bytes":2},"context_pools":[{"rank":0,"domain":"host","capacity_bytes":2,"block_bytes":1}]}})"
        "\n"
        R"({"event":"throughput","server_instance_id":"fresh","timestamp_unix_ms":81000,"context_cache":{"occupancy":{"pools":[{"rank":0,"domain":"host","live_bytes":0,"reserved_bytes":0,"pending_retirement_bytes":0,"padding_bytes":0,"tail_bytes":0}]}}})"
        "\n";
    const auto restarted_report = analyze_request_log_jsonl(restarted, "mem");
    false_alarm                 = false;
    for (const auto& insight : restarted_report.at("insights")) {
        false_alarm = false_alarm || insight.at("id") == "prefix.reuse_collapsed";
    }
    f += check(!false_alarm, "a restarted server does not inherit the previous instance alarm");
    return f;
}

// The streak counts multi-turn requests stamped at or after the saturation run's first sample,
// whatever their place in the file, and nothing stamped before it.
int test_insights_prefix_collapse_run_boundary() {
    using namespace ninfer::supervisor;
    auto done = [](int id, std::int64_t ts, bool miss) {
        return "{\"event\":\"request_done\",\"server_instance_id\":\"s\",\"timestamp_unix_ms\":" +
               std::to_string(ts) + ",\"request\":{\"request_id\":" + std::to_string(id) +
               ",\"message_count\":3},\"result\":{\"prefix_reuse_path\":\"" +
               (miss ? "root" : "checkpoint") +
               "\",\"prefix_cache_hit_tokens\":" + (miss ? "0" : "900") +
               ",\"computed_prefill_tokens\":100},\"timings_seconds\":{}}\n";
    };
    auto sample = [](std::int64_t ts, int bytes) {
        return nlohmann::json{{"event", "throughput"}, {"server_instance_id", "s"},
            {"timestamp_unix_ms", ts}, {"context_cache", {{"occupancy",
                {{"pools", {context_pool("host", bytes)}}}}}}}.dump() + "\n";
    };
    std::string jsonl =
        R"({"event":"server_start","server_instance_id":"s","timestamp_unix_ms":1,"engine":{"context_cache":{"host_capacity_bytes":2},"context_pools":[{"rank":0,"domain":"host","capacity_bytes":2,"block_bytes":1}]}})"
        "\n";
    jsonl += sample(100, 1);
    jsonl += done(1, 200, true);  // before the run: never counted
    jsonl += done(2, 300, false); // a hit before the run does not break the streak inside it
    jsonl += done(3, 400, true);
    jsonl += done(4, 1000, true); // written before the run's first sample, stamped on it: counts
    jsonl += sample(1000, 2);
    jsonl += done(5, 1001, true);
    jsonl += sample(36000, 2);
    jsonl += done(6, 36001, true);
    jsonl += sample(71000, 2);
    jsonl += done(7, 71001, true);

    const auto report              = analyze_request_log_jsonl(jsonl, "mem");
    const nlohmann::json* collapse = nullptr;
    for (const auto& insight : report.at("insights")) {
        if (insight.at("id") == "prefix.reuse_collapsed") { collapse = &insight; }
    }
    int f = check(collapse != nullptr, "a run with misses inside it is detected");
    if (collapse != nullptr) {
        const auto& e = collapse->at("evidence");
        f += check(e.at("consecutive_multiturn_root_misses") == 4,
                   "only misses inside the run count");
        f += check(e.at("recomputed_prefill_tokens") == 400, "refill of the counted misses");
        f += check(e.at("sample_request_ids") == nlohmann::json::array({7, 6, 5, 4}),
                   "samples newest first");
        f += check(e.at("saturated_since_unix_ms") == 1000 &&
                       e.at("saturated_until_unix_ms") == 71000,
                   "the run spans its saturated samples");
    }
    // A sample below capacity ends the run; the next run starts over.
    const auto broken = analyze_request_log_jsonl(
        jsonl + sample(72000, 1) + sample(73000, 2) + done(8, 73001, true), "mem");
    bool fired = false;
    for (const auto& insight : broken.at("insights")) {
        fired = fired || insight.at("id") == "prefix.reuse_collapsed";
    }
    f += check(!fired, "a broken run does not carry its streak into the next one");
    return f;
}

// ---- Request log tail -------------------------------------------------------------------

struct RecordingSink {
    std::vector<ninfer::supervisor::RequestLogGeneration> begins;
    std::vector<std::string> seeds;
    std::vector<std::string> lives;
    std::vector<std::string> histories;
    std::vector<std::uint64_t> history_begins;
    int gones = 0;

    void begin(const ninfer::supervisor::RequestLogGeneration& g) { begins.push_back(g); }

    void seed(std::string_view line) { seeds.emplace_back(line); }

    void live(std::string_view line) { lives.emplace_back(line); }

    void history(std::string_view line, std::uint64_t begin) {
        histories.emplace_back(line);
        history_begins.push_back(begin);
    }

    void gone() { ++gones; }

    void clear_lines() {
        seeds.clear();
        lives.clear();
        histories.clear();
        history_begins.clear();
    }
};

void write_bytes(const std::filesystem::path& path, const std::string& bytes, bool append) {
    std::ofstream out(path, std::ios::binary | (append ? std::ios::app : std::ios::trunc));
    out << bytes;
}

using Lines = std::vector<std::string>;

int test_request_log_tail() {
    using namespace ninfer::supervisor;
    namespace fs       = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "ninfer_request_log_tail_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    const fs::path log = dir / "requests.jsonl";
    int f              = 0;

    RequestLogTail tail;
    RecordingSink sink;
    auto p = tail.poll(log, 1u << 20, sink);
    f += check(p.status == RequestLogStatus::Missing && sink.begins.empty() && sink.gones == 0,
               "a log that does not exist yet is missing, not an error");

    // An unfinished last line is a record still being written: not handed over yet.
    write_bytes(log, "a\nb\r\nc", false);
    p = tail.poll(log, 1u << 20, sink);
    f += check(p.status == RequestLogStatus::Ok && sink.begins.size() == 1 &&
                   sink.begins[0].number == 1 && sink.begins[0].seed_begin == 0 &&
                   sink.begins[0].seed_end == 5,
               "first sight of the log starts generation 1 with its tail window");
    f += check(sink.seeds == Lines{"a", "b"} && sink.histories == Lines{"a", "b"} &&
                   sink.history_begins == std::vector<std::uint64_t>{0, 2} && sink.lives.empty(),
               "complete lines only, CRLF stripped, nothing live yet");
    f += check(p.history_at_end && p.history_offset == 5 && p.size == 6,
               "history stops before the unfinished line");

    sink.clear_lines();
    write_bytes(log, "x\nd\n", true);
    p = tail.poll(log, 1u << 20, sink);
    f += check(sink.lives == Lines{"cx", "d"} && sink.histories == Lines{"cx", "d"} &&
                   sink.history_begins == std::vector<std::uint64_t>{5, 8} &&
                   sink.begins.size() == 1,
               "the finished line and the next one reach both readers once");
    sink.clear_lines();
    p = tail.poll(log, 1u << 20, sink);
    f += check(sink.lives.empty() && sink.histories.empty() && p.history_offset == 10,
               "nothing appended, nothing handed over");

    // Truncated below what was read: a new file, read from its start.
    write_bytes(log, "e\n", false);
    p = tail.poll(log, 1u << 20, sink);
    f += check(sink.begins.size() == 2 && sink.begins[1].number == 2 && sink.seeds == Lines{"e"} &&
                   sink.histories == Lines{"e"} && sink.lives.empty(),
               "truncation starts a new generation");

    // Replaced by a longer file: the size alone would not show it.
    sink.clear_lines();
    const fs::path next = dir / "next.jsonl";
    write_bytes(next, "f\ng\nhhhhhhhhhh\n", false);
#ifdef _WIN32
    f += check(
        MoveFileExW(next.wstring().c_str(), log.wstring().c_str(), MOVEFILE_REPLACE_EXISTING) != 0,
        "replace the log");
#else
    f += check(::rename(next.c_str(), log.c_str()) == 0, "replace the log");
#endif
    p = tail.poll(log, 1u << 20, sink);
    f += check(sink.begins.size() == 3 && sink.histories == Lines{"f", "g", "hhhhhhhhhh"},
               "a replaced file is a new generation even when it is longer");

    // Removed, then created again.
    fs::remove(log, ec);
    p = tail.poll(log, 1u << 20, sink);
    f +=
        check(p.status == RequestLogStatus::Missing && sink.gones == 1, "removal is reported once");
    p = tail.poll(log, 1u << 20, sink);
    f +=
        check(p.status == RequestLogStatus::Missing && sink.gones == 1, "still missing, no repeat");
    sink.clear_lines();
    write_bytes(log, "i\n", false);
    p = tail.poll(log, 1u << 20, sink);
    f += check(sink.begins.size() == 4 && sink.histories == Lines{"i"}, "a recreated log is read");

    fs::remove_all(dir, ec);
    return f;
}

int test_request_log_tail_window_and_budget() {
    using namespace ninfer::supervisor;
    namespace fs       = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "ninfer_request_log_window_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    const fs::path log = dir / "requests.jsonl";
    int f              = 0;

    // Ten 10-byte lines; a 35-byte window starts inside line 6 and holds lines 7..9.
    std::string body;
    for (int i = 0; i < 10; ++i) { body += "line" + std::to_string(i) + "....\n"; }
    write_bytes(log, body, false);
    RequestLogTail tail(35, 1024, 3); // 3-byte blocks: every line crosses a block boundary
    RecordingSink sink;
    auto p = tail.poll(log, 1, sink); // one line of history per poll
    f += check(sink.begins.size() == 1 && sink.begins[0].seed_begin == 70 &&
                   sink.begins[0].seed_end == 100 &&
                   sink.seeds == Lines{"line7....", "line8....", "line9...."},
               "the tail window holds the newest whole lines");
    f += check(sink.histories == Lines{"line0...."} && !p.history_at_end && p.history_offset == 10,
               "history advances a bounded amount per poll");
    int polls = 1;
    while (!p.history_at_end && polls < 100) {
        p = tail.poll(log, 1, sink);
        ++polls;
    }
    f += check(sink.histories.size() == 10 && sink.histories[9] == "line9...." && polls == 10,
               "history reaches the end one line at a time");
    f += check(sink.history_begins[6] == 60 && sink.history_begins[7] == 70,
               "line offsets let a sink tell history from the window");

    // A line over the length limit is skipped, and the next line is intact.
    RequestLogTail strict(1 << 20, 8, 4);
    RecordingSink strict_sink;
    write_bytes(log, "short\n" + std::string(20, 'x') + "\nafter\n", false);
    strict.poll(log, 1u << 20, strict_sink);
    f += check(strict_sink.histories == Lines{"short", "after"} && strict.oversized_lines() == 1,
               "an oversized line is skipped without buffering it");

    fs::remove_all(dir, ec);
    return f;
}

// Following a log as it grows gives the report a whole-file pass gives, however the reads fall.
int test_request_log_fold_follows_growth() {
    using namespace ninfer::supervisor;
    namespace fs = std::filesystem;
    std::string jsonl;
    auto add   = [&](const std::string& line) { jsonl += line + "\r\n"; };
    auto start = [&](const char* inst, std::int64_t ts, int id, int messages) {
        add("{\"event\":\"request_start\",\"server_instance_id\":\"" + std::string(inst) +
            "\",\"timestamp_unix_ms\":" + std::to_string(ts) + ",\"request\":{\"request_id\":" +
            std::to_string(id) + ",\"message_count\":" + std::to_string(messages) + "}}");
    };
    auto done = [&](const char* inst, std::int64_t ts, int id, int messages, int prompt,
                    const char* reuse, const char* finish, int drafted, int accepted,
                    int fallback) {
        add("{\"event\":\"request_done\",\"server_instance_id\":\"" + std::string(inst) +
            "\",\"timestamp_unix_ms\":" + std::to_string(ts) + ",\"request\":{\"request_id\":" +
            std::to_string(id) + ",\"message_count\":" + std::to_string(messages) +
            ",\"enable_thinking\":true,\"tool_count\":1,\"requested_output_tokens\":64},"
            "\"result\":{\"prompt_tokens\":" +
            std::to_string(prompt) +
            ",\"completion_tokens\":64,\"prefix_cache_hit_tokens\":0,\"computed_prefill_tokens\":" +
            std::to_string(prompt) + ",\"prefix_reuse_path\":\"" + reuse +
            "\",\"finish_reason\":\"" + finish +
            "\"},\"speculative\":{\"backend\":\"mtp\",\"draft_window\":4,\"rounds\":20,"
            "\"drafted_tokens\":" +
            std::to_string(drafted) + ",\"accepted_tokens\":" + std::to_string(accepted) +
            ",\"fallback_steps\":" + std::to_string(fallback) + ",\"accepted_per_position\":[" +
            std::to_string(accepted / 2) + "," + std::to_string(accepted / 4) +
            ",1,0]},\"timings_seconds\":{\"prepare\":0.01,"
            "\"prefill\":0.2,\"decode\":0.5,\"ttft\":0.25,\"total\":0.75}}");
    };
    auto throughput = [&](const char* inst, std::int64_t ts, int waiting, int bytes, int host_bytes) {
        add(nlohmann::json{{"event", "throughput"}, {"server_instance_id", inst}, {"timestamp_unix_ms", ts},
            {"scheduler", {{"waiting", waiting}, {"running", 2}, {"prefilling", 1}}},
            {"context_cache", {{"occupancy", {{"pools", {context_pool("device", bytes), context_pool("host", host_bytes)}}}},
                               {"pressure", {{"spill_pages", 1}}}}}}.dump());
    };
    auto server = [&](const char* inst, std::int64_t ts) {
        add(nlohmann::json{{"event", "server_start"}, {"server_instance_id", inst}, {"timestamp_unix_ms", ts},
            {"engine", {{"max_context", 1000}, {"max_concurrency", 2}, {"prefix_reuse", true},
                        {"context_pools", {{{"rank", 0}, {"domain", "device"}, {"capacity_bytes", 64}},
                                           {{"rank", 0}, {"domain", "host"}, {"capacity_bytes", 2}}}}}}}.dump());
    };
    server("old", 1);
    for (int i = 1; i <= 6; ++i) {
        start("old", i * 100, i, i % 3);
        done("old", i * 100 + 50, i, i % 3, 300 * i, i % 2 ? "root" : "checkpoint", "stop", 40, 30,
             1);
    }
    throughput("old", 900, 1, 60, 1);
    server("new", 1000);
    for (int i = 1; i <= 40; ++i) {
        const std::int64_t t = 1000 + i * 3000;
        start("new", t, i, 2 + i % 2);
        throughput("new", t + 10, i % 5 == 0 ? 1 : 0, 10 + i, 2);
        done("new", t + 900, i, 2 + i % 2, 37 * i % 950, "root",
             i % 4 == 0 ? "output_limit" : "stop", 4 * (i % 7), i % 7, i % 9 == 0 ? 12 : 1);
    }
    add(R"({"event":"request_error","server_instance_id":"new","timestamp_unix_ms":200000,"request":{"request_id":99},"error":{"message":"expired waiting for admission"}})");
    add("not json");
    add("");

    const auto whole = analyze_request_log_jsonl(jsonl, "mem");
    int ids          = 0;
    for (const auto& it : whole.at("insights")) {
        const auto id = it.at("id").get<std::string>();
        ids += id == "prefix.reuse_collapsed" || id == "speculative.draft_acceptance" ||
               id == "capacity.context_pressure" || id == "client.output_limit_while_thinking" ||
               id == "prefix.multiturn_root";
    }
    int f = check(ids == 5, "the fixture exercises the scoped and sampled insights");

    const fs::path dir = fs::temp_directory_path() / "ninfer_request_log_fold_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    const fs::path log = dir / "requests.jsonl";
    RequestLogInsights folded;

    struct FoldSink {
        RequestLogInsights& insights;

        void begin(const RequestLogGeneration&) { insights = RequestLogInsights{}; }

        void seed(std::string_view) {}

        void live(std::string_view) {}

        void history(std::string_view line, std::uint64_t) { insights.fold_line(line); }

        void gone() { insights = RequestLogInsights{}; }
    } sink{folded};

    RequestLogTail tail(64, 1u << 20, 7);
    // Appended in uneven pieces that split lines, polled with a small history budget.
    std::size_t written = 0;
    for (std::size_t piece = 1; written < jsonl.size(); piece = piece * 3 + 5) {
        const std::size_t n = std::min(piece, jsonl.size() - written);
        write_bytes(log, jsonl.substr(written, n), written != 0);
        written += n;
        tail.poll(log, 97, sink);
    }
    for (int i = 0; i < 1000 && !tail.poll(log, 97, sink).history_at_end; ++i) {}
    f += check(folded.report("mem") == whole,
               "the followed log reports what the whole file reports");
    fs::remove_all(dir, ec);
    return f;
}

int test_jsonl_event_key() {
    using namespace ninfer::supervisor;
    int f = 0;
    f += check(jsonl_event_is(R"({"event":"request_done","result":{}})", "request_done"),
               "compact event key");
    f += check(jsonl_event_is(R"({"event":"request_done"})", "request_done"), "spaced event key");
    f += check(!jsonl_event_is(R"({"type":"request_done"})", "request_done"),
               "type key is not the event key");
    f += check(!jsonl_event_is(R"({"event":"server_start"})", "request_done"), "other event");
    return f;
}

int test_series_persist() {
    using namespace ninfer::supervisor;
    int f = 0;
    VramSample s{};
    f += check(
        parse_series_sample_line(R"({"t_ms":10,"budget_bytes":20,"nvidia_used_bytes":30})", s) &&
            s.t_ms == 10 && s.budget_bytes == 20 && s.nvidia_used_bytes == 30,
        "parse sample");
    VramSample nullable{};
    f += check(
        parse_series_sample_line(R"({"t_ms":12,"budget_bytes":null,"nvidia_used_bytes":null})",
                                 nullable) &&
            nullable.t_ms == 12 && !nullable.budget_bytes.has_value() &&
            !nullable.nvidia_used_bytes.has_value() &&
            format_series_sample_line(nullable) ==
                R"({"t_ms":12,"budget_bytes":null,"nvidia_used_bytes":null})",
        "parse and format sample with unavailable readings");
    VramSeriesEvent e{};
    f += check(parse_series_event_line(
                   R"({"t_ms":11,"kind":"vram_release","label":"seed store released"})", e) &&
                   e.kind == "vram_release",
               "parse event");
    VramSeriesRing r(8);
    r.load_jsonl("{\"t_ms\":1,\"budget_bytes\":2,\"nvidia_used_bytes\":3}\n"
                 "{\"t_ms\":4,\"kind\":\"engine_up\",\"label\":\"health 200\"}\n");
    f += check(r.size() == 1 && r.events().size() == 1 && r.events()[0].kind == "engine_up",
               "load_jsonl restores samples and events");
    return f;
}

int test_series_ring() {
    ninfer::supervisor::VramSeriesRing r(3);
    int f = 0;
    r.push({1, 10, 4});
    r.push({2, 20, 5});
    r.push({3, 30, 6});
    r.push({4, 40, 7});
    const auto s = r.samples();
    f += check(s.size() == 3 && s[0].t_ms == 2 && s[2].t_ms == 4 && s[2].budget_bytes == 40,
               "ring drops oldest, keeps raw values");
    r.push_event({4, "admin_vram", "release"}, 2);
    r.push_event({5, "engine_down", "health 0"}, 2);
    r.push_event({6, "engine_up", "health 200"}, 2);
    const auto e = r.events();
    f += check(e.size() == 2 && e[0].kind == "engine_down" && e[1].kind == "engine_up",
               "event ring cap");
    return f;
}

int test_throughput_ring_reset() {
    ninfer::supervisor::ThroughputRing ring(2);
    int f = 0;
    ring.push({1, 2, 3, 4});
    ring.push({2, 3, 4, 5});
    ring.clear();
    f += check(ring.size() == 0 && ring.samples().empty(), "throughput reset drops old samples");
    ring.push({3, 4, 5, 6});
    f += check(ring.size() == 1 && ring.samples().front().t_ms == 3,
               "throughput ring accepts samples after reset");
    return f;
}

int test_health_threshold() {
    ninfer::supervisor::RestartPolicy p;
    p.health_fail_threshold = 3;
    ninfer::supervisor::RestartGate g(p);
    int f = 0;
    f += check(!g.note_health_fail() && !g.note_health_fail(), "below threshold");
    f += check(g.note_health_fail(), "threshold trips restart");
    g.note_healthy();
    f += check(!g.note_health_fail(), "healthy clears fail count");
    return f;
}

int test_with_desktop_reserve() {
    using namespace ninfer::supervisor;
    int f = 0;
    const std::vector<std::string> base{"model.ninfer", "--port", "8190", "--desktop-reserve", "3GiB"};
    const auto rewritten = with_desktop_reserve(base, 6);
    f += check(rewritten.size() == 5 && rewritten[4] == "6GiB", "reserve edit preserves the child arguments");
    f += check(desktop_reserve_from_args(base) == 3, "configured reserve is resolved");
    f += check(desktop_reserve_from_args({"model.ninfer"}) == 8, "engine default reserve is resolved");
    const std::vector<std::string> fine{"model.ninfer", "--desktop-reserve", "1700MiB"};
    f += check(desktop_reserve_pinned(fine) && with_desktop_reserve(fine, 8) == fine,
               "the GiB tray preserves a finer-grained capacity");
    f += check(desktop_reserve_launch_mib(fine, 8) == 1700, "fine reserve controls launch budgeting");
    f += check(desktop_reserve_launch_mib(base, 0) == 0, "zero explicitly overrides the nonzero default");
    f += check(with_desktop_reserve({"model.ninfer"}, 0) ==
                   std::vector<std::string>{"model.ninfer", "--desktop-reserve", "0GiB"},
               "zero remains explicit when the flag was absent");
    f += check(with_desktop_reserve({"model.ninfer", "--desktop-reserve"}, 2) ==
                   std::vector<std::string>{"model.ninfer", "--desktop-reserve", "2GiB"},
               "a valueless reserve can be repaired");
    f += check(with_desktop_reserve({"model.ninfer", "--desktop-reserve=3GiB"}, 2) ==
                   std::vector<std::string>{"model.ninfer", "--desktop-reserve=2GiB"},
               "inline reserve is rewritten in place");
    f += check(desktop_reserve_pinned({"model.ninfer", "--desktop-reserve=0.5GiB"}),
               "inline fine reserve is pinned");
    const auto redacted = redact_engine_args({"model.ninfer", "--api-key=secret-value"});
    f += check(redacted[1] == "--api-key=(redacted)", "inline API key is redacted");
    return f;
}

int test_tray_command_ids() {
    using namespace ninfer::supervisor;
    int f = 0;
    for (std::size_t i = 0; i < kReserveChoicesGib.size(); ++i) {
        const auto cmd = decode_tray_command(tray_cmd_reserve(i));
        f += check(cmd.action == TrayAction::Reserve && cmd.value == kReserveChoicesGib[i],
                   "reserve index " + std::to_string(i) + " round-trips");
    }
    for (std::size_t i = 0; i < kIdleChoicesMinutes.size(); ++i) {
        const auto cmd = decode_tray_command(tray_cmd_idle(i));
        f += check(cmd.action == TrayAction::Idle && cmd.value == kIdleChoicesMinutes[i],
                   "idle index " + std::to_string(i) + " round-trips");
    }
    // The bug this replaces: "After 4 hours" encoded as 200+240=440, past the
    // next base, and was silently discarded by the dispatch guard.
    const auto four_hours = decode_tray_command(tray_cmd_idle(3));
    f += check(four_hours.action == TrayAction::Idle && four_hours.value == 240,
               "After 4 hours decodes to 240 minutes");
    f += check(decode_tray_command(0).action == TrayAction::None, "0 is not a command");
    f += check(decode_tray_command(kCmdReserveBase + 99).action == TrayAction::None,
               "out-of-range reserve index is not a command");
    f += check(decode_tray_command(kCmdIdleBase + 99).action == TrayAction::None,
               "out-of-range idle index is not a command");
    f += check(decode_tray_command(kCmdQuit).action == TrayAction::Quit, "fixed id decodes");
    f += check(decode_tray_command(kCmdCopyUrl).action == TrayAction::CopyUrl,
               "copy-url id decodes");
    return f;
}

int test_classify_engine_line() {
    using namespace ninfer::supervisor;
    int f = 0;
    // Verbatim from supervisor-logs-demo/engine.log, the crash loop of 2026-09-04.
    const auto logged = classify_engine_line(
        "[2026-09-04 23:52:12.090] [error] ninfer-serve: unknown argument: --gdn-state-dtype");
    f += check(logged.error && !logged.activity && !logged.ready, "logged arg error is an error");
    f += check(logged.message == "unknown argument: --gdn-state-dtype",
               "logged arg error carries the reason");

    // Current HEAD fails argument parsing before the logger exists.
    const auto raw = classify_engine_line("ninfer-serve: unknown argument: --x");
    f += check(raw.error && raw.message == "unknown argument: --x", "bare cerr form is an error");

    const auto tput = classify_engine_line(
        "[2026-09-04 23:52:12.090] [info] [ninfer-serve] throughput interval_ms=5000.000 tok_s=42");
    f += check(tput.activity && !tput.error, "throughput line is activity");

    const auto req = classify_engine_line(
        "[2026-09-04 23:52:12.090] [info] [ninfer-serve] request id=7 status=submitted");
    f += check(req.activity && !req.error, "request line is activity");

    const auto ready = classify_engine_line(
        "[2026-09-04 23:52:12.090] [info] [ninfer-serve] server status=ready host=\"127.0.0.1\" "
        "port=8190");
    f += check(ready.ready && !ready.error, "ready line is readiness");

    const auto fatal = classify_engine_line(
        "[2026-09-04 23:52:12.090] [critical] [ninfer-serve] server status=failed phase=serving "
        "detail=out of memory");
    f += check(fatal.fatal && fatal.error, "failed line is fatal and an error");

    const auto noise = classify_engine_line("usage: ninfer-serve MODEL [options]");
    f += check(!noise.error && !noise.activity && !noise.ready && !noise.fatal,
               "usage text signals nothing");
    f += check(!classify_engine_line("").error, "empty line signals nothing");
    return f;
}

// A per-request failure is not the engine's halt reason. Before this split, one
// internal 500 became the tray's stored "why" until the next `server
// status=ready`, and then showed up as the "Last error:" clause of an unrelated
// crash-loop balloon.
int test_process_scoped_error() {
    using namespace ninfer::supervisor;
    int f               = 0;
    const auto req_fail = classify_engine_line(
        "[2026-09-04 23:52:12.090] [error] [ninfer-serve] request id=812 status=failed "
        "protocol=\"openai\" error_type=\"internal\"");
    f += check(req_fail.error && req_fail.activity, "a failed request is an error and activity");
    f += check(!is_process_scoped_error(req_fail),
               "a failed request is not the engine's halt reason");

    const auto arg_error = classify_engine_line(
        "[2026-09-04 23:52:12.090] [error] ninfer-serve: unknown argument: --gdn-state-dtype");
    f += check(is_process_scoped_error(arg_error), "an argument error is process-scoped");

    const auto fatal = classify_engine_line(
        "[2026-09-04 23:52:12.090] [critical] [ninfer-serve] server status=failed phase=serving "
        "detail=request id=9 ran out of memory");
    f += check(is_process_scoped_error(fatal),
               "a fatal line stays process-scoped even when it names a request");

    const auto ok = classify_engine_line(
        "[2026-09-04 23:52:12.090] [info] [ninfer-serve] request id=7 status=done");
    f += check(!is_process_scoped_error(ok), "a successful request is not an error at all");
    return f;
}

int test_format_halt_notice() {
    using namespace ninfer::supervisor;
    int f        = 0;
    const auto n = format_halt_notice(5, 60, 1, "unknown argument: --gdn-state-dtype");
    f += check(n.find("5 times") != std::string::npos && n.find("60 s") != std::string::npos,
               "notice carries the count and window");
    f += check(n.find("exit code 1") != std::string::npos, "notice carries the exit code");
    f += check(n.find("unknown argument: --gdn-state-dtype") != std::string::npos,
               "notice carries the error");
    f += check(n.size() <= 255, "notice fits szInfo");
    const auto long_err = format_halt_notice(5, 60, 1, std::string(4096, 'x'));
    f += check(long_err.size() <= 255, "a long error is trimmed, not the counts");
    f += check(long_err.find("5 times") != std::string::npos, "counts survive trimming");
    const auto no_err = format_halt_notice(3, 30, 0, "");
    f += check(no_err.find("Last error") == std::string::npos, "no error text, no error clause");
    return f;
}

int test_model_label() {
    using namespace ninfer::supervisor;
    int f = 0;
    const std::vector<std::string> demo{
        "C:/models/Qwen3.8-Flash-Next/qwen3_8_flash_next_mixed.ninfer", "--host", "127.0.0.1",
        "--port", "8190"};
    f += check(model_label_from_args(demo) == "qwen3_8_flash_next_mixed",
               "demo args yield the checkpoint name");
    const std::vector<std::string> flagged{"--model", "P:\\models\\a.b\\thing.ninfer", "--port",
                                           "8190"};
    f += check(model_label_from_args(flagged) == "thing",
               "checkpoint found behind a flag, backslashes and all");
    f += check(model_label_from_args({}).empty(), "no args, no label");
    f += check(model_label_from_args({"--port", "8190"}).empty(), "flags only, no label");
    return f;
}

int test_single_instance_name() {
    using namespace ninfer::supervisor;
    int f        = 0;
    const auto a = single_instance_name("C:/NInfer/supervisor.json");
    const auto b = single_instance_name("c:\\ninfer\\SUPERVISOR.json");
#ifdef _WIN32
    f += check(a == b, "case and separator differences are the same instance");
#else
    f += check(a != b, "POSIX config paths are case-sensitive");
#endif
    f += check(a != single_instance_name("C:/NInfer/other.json"), "different configs differ");
    f += check(a.rfind("Local\\", 0) == 0, "namespaced Local");
    f += check(a.find('\\', 6) == std::string::npos, "no backslash after the namespace prefix");
    f += check(a.size() < 200, "well under MAX_PATH");
    return f;
}

int test_run_at_login_command() {
    using namespace ninfer::supervisor;
    int f          = 0;
    const auto cmd = run_at_login_command("C:/Program Files/NInfer/ninfer-supervisor.exe",
                                          "C:/NInfer/supervisor.json");
    f += check(cmd == "\"C:/Program Files/NInfer/ninfer-supervisor.exe\" --config "
                      "\"C:/NInfer/supervisor.json\"",
               "both paths quoted, spaces survive");

    // There is one Run value name for every config, so "Start at login" is
    // answered by comparing the stored command, not by testing that some entry
    // exists -- otherwise the checkmark appears on the menu of a config the
    // entry does not name, and unchecking deletes the other config's autostart.
    const auto other = run_at_login_command("C:/Program Files/NInfer/ninfer-supervisor.exe",
                                            "C:/NInfer/other.json");
    f += check(run_at_login_command_matches(cmd, cmd), "the same command matches");
    f += check(!run_at_login_command_matches(other, cmd), "another config's entry does not match");
    f += check(run_at_login_command_matches(" " + cmd + " ", cmd),
               "a hand-edited entry with stray whitespace still matches");
    f += check(!run_at_login_command_matches("", cmd), "no entry does not match");
    f += check(!run_at_login_command_matches("", ""), "an empty expectation never matches");
    // The installer writes the entry with native backslashes; the supervisor
    // spells the same config path with forward slashes. Windows paths are also
    // case-insensitive. Both must read as the same entry, or the tray shows the
    // installer's entry as unchecked and a click replaces or removes it.
    f += check(run_at_login_command_matches(
                   "\"C:\\Program Files\\NInfer\\ninfer-supervisor.exe\" --config "
                   "\"c:\\ninfer\\Supervisor.json\"",
                   cmd),
               "an installer-written native path matches the supervisor's canonical form");
    return f;
}

int test_tray_prefs() {
    using namespace ninfer::supervisor;
    int f = 0;
    const auto valid =
        parse_tray_prefs_json(R"({"desktop_reserve_gib":4,"idle_unload_minutes":60})");
    f += check(valid.desktop_reserve_gib == 4 && valid.idle_unload_minutes == 60, "valid prefs");

    const auto corrupt = parse_tray_prefs_json("{not json");
    f += check(corrupt.desktop_reserve_gib == kReserveUnset && corrupt.idle_unload_minutes == 0,
               "corrupt JSON falls back to defaults");

    const auto wrong_type =
        parse_tray_prefs_json(R"({"desktop_reserve_gib":"4","idle_unload_minutes":60})");
    f += check(wrong_type.desktop_reserve_gib == kReserveUnset &&
                   wrong_type.idle_unload_minutes == 60,
               "a wrong type defaults that field only");

    // The engine rejects a negative reserve in parse_nonnegative_int, so a
    // hand-edited -5 would have turned into a crash loop.
    const auto negative = parse_tray_prefs_json(R"({"desktop_reserve_gib":-5})");
    f +=
        check(negative.desktop_reserve_gib == kReserveUnset, "negative reserve is normalised away");
    const auto odd = parse_tray_prefs_json(R"({"desktop_reserve_gib":7,"idle_unload_minutes":37})");
    f += check(odd.desktop_reserve_gib == 7 && odd.idle_unload_minutes == 0,
               "custom reserve is retained while invalid idle value is normalised");
    f += check(parse_tray_prefs_json(R"({"desktop_reserve_gib":65})").desktop_reserve_gib ==
                   kReserveUnset,
               "reserve above supported range is rejected");
    f += check(parse_tray_prefs_json(R"({"desktop_reserve_gib":1})").desktop_reserve_gib == 1,
               "one GiB custom reserve is retained");

    TrayPrefs p;
    p.desktop_reserve_gib = 0;
    p.idle_unload_minutes = 240;
    const auto round      = parse_tray_prefs_json(tray_prefs_to_json(p));
    f += check(round.desktop_reserve_gib == 0 && round.idle_unload_minutes == 240,
               "round-trip preserves an explicit engine-default choice");

    f += check(tray_prefs_path("x.json") == "x.tray.json", "simple extension");
    f += check(tray_prefs_path("C:/a.b/cfg") == "C:/a.b/cfg.tray.json",
               "a dot in a directory is not an extension");
    f += check(tray_prefs_path("C:\\d\\cfg.json") == "C:\\d\\cfg.tray.json",
               "backslash paths keep their directory");
    return f;
}

} // namespace

int test_engine_param_round_trip() {
    using namespace ninfer::supervisor;
    int f = 0;
    const std::vector<std::string> args{
        "model.ninfer",       "--host", "127.0.0.1",  "--port", "8190",
        "--max-context",      "262144", "--kv-dtype", "fp8",    "--vision",
        "--some-future-flag", "7"};
    const ParsedEngineArgs parsed = parse_engine_args(args);
    f += check(parsed.artifact == "model.ninfer", "first positional is the artifact");
    const std::string* ctx = find_param_value(parsed.params, "max_context");
    f += check(ctx != nullptr && *ctx == "262144", "int parameter parses");
    const std::string* vis = find_param_value(parsed.params, "vision");
    f += check(vis != nullptr && *vis == "true", "presence flag parses");
    // An unknown flag and its value must survive together, or rendering would turn
    // the value into a positional argument.
    f += check(parsed.passthrough.size() == 6 && parsed.passthrough[4] == "--some-future-flag" &&
                   parsed.passthrough[5] == "7",
               "unknown flags keep their values");

    const auto rendered        = render_engine_args(parsed);
    std::vector<std::string> a = args;
    std::vector<std::string> b = rendered;
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    f += check(a == b, "round trip loses nothing");
    return f;
}

// Catalog availability and identity read the v3 entry header and directory; a v2 artifact is
// reported as needing the upgrade, not as available.
int test_artifact_headers() {
    using namespace ninfer::supervisor;
    int f          = 0;
    const auto dir = std::filesystem::temp_directory_path() / "ninfer_supervisor_artifact_test";
    std::filesystem::create_directories(dir);
    const auto write = [&](const char* name, const char magic[8], const std::string& json) {
        const auto path = dir / name;
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(magic, 8);
        const std::uint64_t size = json.size();
        for (unsigned i = 0; i < 8; ++i) { out.put(static_cast<char>((size >> (8 * i)) & 0xff)); }
        out.write(std::string(16, '\x5a').data(), 16);
        out << json;
        return path.string();
    };
    const std::string v3 =
        write("v3.ninfer", kNinferV3Magic, R"({"metadata":{"name":"qwen3.8-27b"},"files":[]})");
    const std::string v3_unnamed = write("v3u.ninfer", kNinferV3Magic, R"({"files":[]})");
    const std::string v2 =
        write("v2.ninfer", kNinferV2Magic, R"({"identity":{"model_id":"qwen3.8-27b"}})");
    const std::string other = write("other.ninfer", "GGUF\3\0\0\0", "{}");
    ModelEntry entry;
    entry.artifact = v3;
    f += check(check_model_available(entry).available, "a v3 artifact is available");
    f += check(artifact_model_identity(v3) == "qwen3.8-27b", "v3 identity is metadata.name");
    f += check(artifact_model_identity(v3_unnamed).empty(),
               "a v3 artifact without a name has no identity");
    entry.artifact              = v2;
    const ModelAvailability old = check_model_available(entry);
    f += check(!old.available && old.reason.find("upgrade") != std::string::npos,
               "a v2 artifact is unavailable and names the upgrade");
    f += check(artifact_model_identity(v2).empty(), "a v2 artifact has no identity");
    entry.artifact = other;
    f += check(!check_model_available(entry).available, "a foreign file is unavailable");
    const std::string positioned = write(
        "positions.ninfer", kNinferV3Magic,
        R"({"metadata":{"name":"qwen3.8-27b"},"components":{"text":{"config":)"
        R"({"max_position_embeddings":262144}},"dflash2":{"config":)"
        R"({"max_position_embeddings":131072}}},"files":[]})");
    const auto limits = artifact_position_limits(positioned);
    f += check(limits.text == 262144 && limits.draft == 131072,
               "position limits come from the artifact's component configs");
    f += check(limits.architecture.empty(), "an artifact without architectures names none");
    const std::string inkling = write(
        "inkling.ninfer", kNinferV3Magic,
        R"({"components":{"text":{"config":{"architectures":["Inkling2ForCausalLM"],)"
        R"("max_position_embeddings":327680}}},"files":[]})");
    const auto inkling_limits = artifact_position_limits(inkling);
    nlohmann::json compact{{"architectures", {"Qwen3_5ForCausalLM"}}, {"hidden_size", 1024},
        {"intermediate_size", 3584}, {"num_attention_heads", 8}, {"num_key_value_heads", 2},
        {"head_dim", 256}, {"linear_num_key_heads", 16}, {"linear_key_head_dim", 128},
        {"linear_num_value_heads", 16}, {"linear_value_head_dim", 128},
        {"linear_conv_kernel_dim", 4}};
    const auto compact_limits = [&] {
        nlohmann::json directory;
        directory["components"]["text"]["config"] = compact;
        return artifact_position_limits(write("compact.ninfer", kNinferV3Magic, directory.dump()));
    };
    const auto ocr = compact_limits();
    f += check(ocr.max_concurrency == 12 && inkling_limits.max_concurrency == 8 &&
                   validate_engine_param_combination({{"max_concurrency", "12"}, {"kv_dtype", "bf16"}},
                                                     {}, ocr).empty(),
               "compact BF16 decoder allows twelve resident requests without relying on a name");
    f += check(!validate_engine_param_combination({{"max_concurrency", "9"}, {"kv_dtype", "fp8"}},
                                                      {}, ocr).empty() &&
                   !validate_engine_param_combination({{"max_concurrency", "9"}, {"spec", "mtp"}},
                                                      {}, ocr).empty(),
               "extended lanes exclude quantized KV and speculative decoding");
    compact["linear_value_head_dim"] = 64;
    f += check(compact_limits().max_concurrency == 8 &&
                   !validate_engine_param_combination({{"max_concurrency", "9"}}, "lighton-ocr-3-0.8b",
                                                      compact_limits()).empty(),
               "a model name cannot raise the eight-lane limit on a different geometry");
    f += check(!validate_engine_param_combination({{"max_concurrency", "13"}, {"kv_dtype", "bf16"}},
                                                  {}, ocr).empty(),
               "compact Qwen3.5 remains capped at twelve resident requests");
    const std::string qwen4 = write(
        "qwen4.ninfer", kNinferV3Magic,
        R"({"components":{"text":{"config":{"architectures":["Qwen4MoeForCausalLM"],)"
        R"("max_position_embeddings":262144}}},"files":[]})");
    const auto qwen4_limits = artifact_position_limits(qwen4);
    f += check(qwen4_limits.max_concurrency == 32 &&
                   validate_engine_param_combination(
                       {{"max_concurrency", "32"}, {"kv_dtype", "fp8"}, {"spec", "dflash2"},
                        {"draft_tokens", "7"}},
                       "qwen4-35b-a3b", qwen4_limits)
                       .empty(),
               "Qwen4 allows up to thirty-two resident requests with FP8 KV and DFlash2");
    f += check(!validate_engine_param_combination(
                    {{"max_concurrency", "33"}, {"kv_dtype", "fp8"}}, "qwen4-35b-a3b", qwen4_limits)
                    .empty(),
               "Qwen4 enforces its thirty-two-lane resident limit");
    f += check(inkling_limits.architecture == "Inkling2ForCausalLM" &&
                   inkling_limits.text == 327680,
               "the Text architecture is read from an unnamed artifact");
    const auto none = artifact_position_limits(v3_unnamed);
    f += check(none.text == 0 && none.draft == 0 && artifact_position_limits(v2).text == 0,
               "an artifact without declared positions has no limit");
    std::filesystem::remove_all(dir);
    return f;
}

// Inkling-2-Mini drafts only with DSpark (1..7, full head), keeps its context on the GPU and has
// no YaRN; the sliding-window KV format and DSpark belong to it alone.
int test_muse_glimmer_rules() {
    using namespace ninfer::supervisor;
    const ArtifactPositionLimits full{1048576, 1048576, "MuseGlimmerForConditionalGeneration",
                                      8, true};
    const ArtifactPositionLimits text{1048576, 0, full.architecture};
    const auto valid = [&](const ArtifactPositionLimits& artifact,
                           const std::vector<EngineParam>& params) {
        return validate_engine_params(params).empty() &&
               validate_engine_param_combination(params, "custom-name", artifact).empty();
    };
    int f = 0;
    f += check(valid(full, {{"spec", "dflash2"}, {"draft_tokens", "15"},
                            {"proposal_head", "full"}, {"kv_dtype", "bf16"},
                            {"swa_kv_dtype", "bf16"}, {"vision", "true"},
                            {"host_cache_capacity", "0"}, {"max_concurrency", "8"}}),
               "full Muse Glimmer supports Vision, DFlash2 and eight lanes together");
    f += check(valid(text, {{"spec", "none"}, {"max_context", "1048576"}}) &&
                   !valid(text, {{"spec", "dflash2"}}) && !valid(text, {{"vision", "true"}}),
               "text artifacts must not offer absent components");
    f += check(!valid(full, {{"spec", "dflash2"}, {"proposal_head", "optimized"}}) &&
                   !valid(full, {{"spec", "dflash2"}, {"draft_model", "other.ninfer"}}) &&
                   !valid(full, {{"spec", "dflash2"}, {"lookup_draft", "2"}}) &&
                   lookup_draft_backend({}, full.architecture).empty(),
               "Muse Glimmer supports only its own full-head drafter");
    for (const auto* backend : {"dspark", "mtp", "dflash"})
        f += check(!valid(full, {{"spec", backend}}), "unrelated speculative backend accepted");
    for (const auto& param : std::vector<EngineParam>{{"swa_kv_dtype", "fp8"},
                {"kv_dtype", "int8"}, {"host_cache_capacity", "8GiB"}, {"yarn_factor", "2"},
                {"max_concurrency", "9"}, {"max_context", "1048577"}})
        f += check(!valid(full, {param}), "unsupported Muse Glimmer context option accepted");
    return f;
}

int test_inkling_rules() {
    using namespace ninfer::supervisor;
    int f = 0;
    const ArtifactPositionLimits inkling{327680, 0, "Inkling2ForCausalLM"};
    const ArtifactPositionLimits dense{262144, 0, "Qwen3_5ForCausalLM"};
    const auto has = [](const std::vector<std::string>& errors, std::string_view text) {
        for (const auto& e : errors)
            if (e.find(text) != std::string::npos) return true;
        return false;
    };
    f += check(validate_engine_param_combination(
                   {{"max_context", "131072"}, {"spec", "dspark"}, {"draft_tokens", "7"},
                    {"host_cache_capacity", "0"}, {"swa_kv_dtype", "fp8"}},
                   {}, inkling)
                   .empty(),
               "the Inkling preset is accepted");
    f += check(has(validate_engine_param_combination({{"spec", "dspark"}, {"draft_tokens", "8"}},
                                                     {}, inkling),
                   "between 1 and 7"),
               "DSpark allows at most 7 drafts");
    f += check(has(validate_engine_param_combination({{"spec", "mtp"}, {"draft_tokens", "3"}}, {},
                                                     inkling),
                   "drafts only with DSpark"),
               "Inkling refuses MTP");
    f += check(has(validate_engine_param_combination(
                       {{"spec", "dspark"}, {"draft_tokens", "7"}, {"proposal_head", "optimized"}},
                       {}, inkling),
                   "full output head"),
               "DSpark needs the full head");
    f += check(has(validate_engine_param_combination({{"host_cache_capacity", "8GiB"}}, {},
                                                     inkling),
                   "Host context capacity must be 0"),
               "Inkling refuses Host context capacity");
    f += check(has(validate_engine_param_combination({{"yarn_factor", "2"}}, {}, inkling),
                   "no YaRN"),
               "Inkling refuses YaRN");
    f += check(has(validate_engine_param_combination({{"spec", "dspark"}, {"draft_tokens", "7"}},
                                                     "qwen3.8-27b", dense),
                   "DSpark drafts only for Inkling"),
               "DSpark is refused for other architectures");
    f += check(has(validate_engine_param_combination({{"swa_kv_dtype", "fp8"}}, "qwen3.8-27b",
                                                     dense),
                   "Sliding-window KV format"),
               "the sliding-window KV format does not apply to dense Qwen3.5");
    f += check(validate_engine_params({{"spec", "dspark"}, {"spec_length_policy", "adaptive"},
                                       {"swa_kv_dtype", "bf16"}})
                   .empty() &&
                   !validate_engine_params({{"spec_length_policy", "eager"}}).empty(),
               "the page offers DSpark, the length policies and the SWA formats");
    return f;
}

// The context ceiling is the model's native length, extended only by the YaRN choice; drafts and
// models without YaRN keep their own limits.
int test_context_limits() {
    using namespace ninfer::supervisor;
    int f = 0;
    const ArtifactPositionLimits dense{262144, 262144};
    f += check(model_context_limit(262144, {}) == 262144, "native limit without YaRN");
    f += check(model_context_limit(262144, {{"yarn_factor", "2"}}) == 524288 &&
                   model_context_limit(262144, {{"yarn_factor", "4"}}) == 1048576,
               "YaRN multiplies the native limit");
    f += check(model_context_limit(0, {{"yarn_factor", "4"}}) == 0,
               "an unknown artifact has no model limit");
    f += check(validate_engine_param_combination({{"max_context", "262144"}}, "qwen3.8-27b", dense)
                   .empty(),
               "the native length is accepted");
    const auto native =
        validate_engine_param_combination({{"max_context", "524288"}}, "qwen3.8-27b", dense);
    f += check(native.size() == 1 && native[0].find("YaRN") != std::string::npos,
               "beyond the native length suggests YaRN");
    f += check(validate_engine_param_combination(
                   {{"max_context", "1048576"}, {"yarn_factor", "4"}, {"spec", "mtp"},
                    {"draft_tokens", "3"}},
                   "qwen3.8-27b", dense)
                   .empty(),
               "1M tokens with YaRN 4 and MTP is accepted");
    f += check(!validate_engine_param_combination({{"max_context", "1048577"}, {"yarn_factor", "4"}},
                                                  "qwen3.8-27b", dense)
                    .empty(),
               "the YaRN limit is enforced");
    f += check(!validate_engine_param_combination(
                    {{"max_context", "524288"}, {"yarn_factor", "2"}, {"spec", "dflash2"},
                     {"draft_tokens", "7"}},
                    "qwen3.8-27b", dense)
                    .empty(),
               "DFlash2 is refused past its own positions");
    f += check(validate_engine_param_combination(
                   {{"max_context", "131072"}, {"yarn_factor", "2"}, {"spec", "dflash2"},
                    {"draft_tokens", "7"}},
                   "qwen3.8-27b", dense)
                   .empty(),
               "DFlash2 stays available within its own positions");
    f += check(!validate_engine_param_combination({{"yarn_factor", "2"}}, "qwen3.8-flash-next",
                                                  {262144, 0})
                    .empty(),
               "Flash-Next refuses YaRN");
    f += check(validate_engine_params({{"yarn_factor", "4"}}).empty() &&
                   !validate_engine_params({{"yarn_factor", "1.5"}}).empty() &&
                   !validate_engine_params({{"yarn_factor", "8"}}).empty(),
               "the page offers the documented factors only");
    const auto args = parse_engine_args({"model.ninfer", "--yarn-factor", "4"});
    f += check(args.passthrough.empty() && find_param_value(args.params, "yarn_factor") &&
                   render_engine_args(args) ==
                       std::vector<std::string>{"model.ninfer", "--yarn-factor", "4"},
               "the YaRN factor round-trips as an editable parameter");
    return f;
}

int test_engine_param_validation() {
    using namespace ninfer::supervisor;
    int f = 0;
    f += check(
        validate_engine_param_combination(
            {{"spec", "dflash2"}, {"draft_tokens", "15"}, {"proposal_head", "optimized"}}, "qwen3.8-27b")
            .empty(),
        "DFlash2 permits 15 drafts");
    f += check(validate_engine_param_combination(
                   {{"spec", "dflash2"}, {"draft_tokens", "7"}, {"proposal_head", "optimized"}},
                   "qwen3.8-27b-orcarouter")
                   .empty(),
               "OrcaRouter permits DFlash2 with its separate artifact identity");
    f += check(!validate_engine_param_combination({{"spec", "mtp"}, {"draft_tokens", "6"}},
                                                  "qwen3.8-27b-orcarouter")
                    .empty(),
               "OrcaRouter MTP rejects six drafts");
    f += check(
        !validate_engine_param_combination({{"spec", "mtp"}, {"draft_tokens", "6"}}, "qwen3.8-27b")
             .empty(),
        "MTP rejects six drafts");
    f += check(validate_engine_param_combination({{"spec", "mtp"}, {"draft_tokens", "5"}},
                                                 "qwen3.8-flash-next")
                   .empty(),
               "Flash MTP permits five drafts");
    f += check(!validate_engine_param_combination({{"spec", "mtp"}, {"draft_tokens", "6"}},
                                                  "qwen3.8-flash-next")
                    .empty(),
               "Flash MTP rejects six drafts");
    f += check(!validate_engine_param_combination({{"spec", "mtp"}, {"proposal_head", "optimized"}},
                                                  "qwen3.8-flash-next")
                    .empty(),
               "Flash MTP requires its full output head");
    f += check(
        !validate_engine_param_combination({{"spec", "dflash2"}}, "qwen3.8-flash-next").empty(),
        "Flash rejects DFlash2");
    f += check(!validate_engine_param_combination({{"proposal_head", "optimized"}}).empty(),
               "draft head requires speculation");
    for (const auto* depth : {"6", "7", "8"}) {
        const auto errors = validate_engine_param_combination({{"spec", "mtp"}, {"draft_tokens", depth}},
                                                               "qwen4-35b-a3b",
                                                               {.architecture = "Qwen4ExpForCausalLM"});
        f += check(errors.empty() == (std::string_view(depth) != "8"), "Qwen4Exp draft ceiling");
    }
    const auto head = parse_engine_args({"model.ninfer", "--spec", "dflash2", "--proposal-head", "optimized"});
    f += check(head.passthrough.empty() && find_param_value(head.params, "proposal_head"),
               "draft head is editable instead of passthrough");
    const auto lookup = parse_engine_args(
        {"model.ninfer", "--spec", "dflash2", "--draft-tokens", "10", "--lookup-draft", "3"});
    f += check(lookup.passthrough.empty() && find_param_value(lookup.params, "lookup_draft") &&
                   *find_param_value(lookup.params, "lookup_draft") == "3",
               "lookup drafts are editable instead of passthrough");
    f += check(render_engine_args(lookup) ==
                   std::vector<std::string>{"model.ninfer", "--spec", "dflash2", "--draft-tokens",
                                            "10", "--lookup-draft", "3"},
               "lookup drafts render after the other speculation settings");
    f += check(validate_engine_params({{"lookup_draft", "0"}, {"lookup_draft", "16"}}).empty() &&
                   !validate_engine_params({{"lookup_draft", "17"}}).empty(),
               "lookup drafts keep the engine's 0 to 16 range");
    f += check(validate_engine_param_combination(
                   {{"spec", "dflash2"}, {"draft_tokens", "10"}, {"lookup_draft", "3"}},
                   "qwen3.8-27b-orcarouter")
                   .empty(),
               "DFlash2 permits lookup drafts");
    f += check(!validate_engine_param_combination(
                    {{"spec", "mtp"}, {"draft_tokens", "3"}, {"lookup_draft", "3"}}, "qwen3.8-27b")
                    .empty() &&
                   !validate_engine_param_combination({{"lookup_draft", "3"}}, "qwen3.8-27b").empty(),
               "Qwen3.8-27B lookup drafts need the DFlash2 backend");
    const ArtifactPositionLimits qwen4_positions{.architecture = "Qwen4ExpForCausalLM"};
    f += check(!validate_engine_param_combination({{"yarn_factor", "2"}}, {}, qwen4_positions).empty(),
               "Qwen4 rejects YaRN when the artifact has no public model name");
    f += check(validate_engine_params({{"systemone_readout","averaged"},{"systemone_escalate_entropy","0.75"},
                                        {"rerank_weight_substitute","-0.5"},{"rerank_max_documents","3"}}).empty() &&
                   !validate_engine_params({{"systemone_escalate_entropy","1.01"}}).empty() &&
                   !validate_engine_params({{"rerank_weight_exact","nan"}}).empty(),
               "Dashboard policy and ranking settings use the server's numeric ranges");
    for (const auto* backend : {"none", "mtp", "dflash", "dflash2", "dspark"}) {
        const bool supported = std::string_view(backend) == "none" ||
                               std::string_view(backend) == "mtp" ||
                               std::string_view(backend) == "dflash2";
        f += check(validate_engine_param_combination({{"spec", backend}}, {}, qwen4_positions).empty() == supported,
                   "Qwen4 uses its artifact architecture to select native MTP, DFlash2, or ordinary decoding");
    }
    const std::vector<EngineParam> qwen4_lookup{
        {"spec", "mtp"}, {"draft_tokens", "7"}, {"proposal_head", "optimized"}, {"lookup_draft", "8"}};
    f += check(validate_engine_param_combination(qwen4_lookup, "qwen4-35b-a3b", qwen4_positions).empty(),
               "Qwen4 MTP preset accepts lookup drafts");
    const ArtifactPositionLimits qwen4_moe_positions{.architecture = "Qwen4MoeForCausalLM"};
    f += check(validate_engine_param_combination(qwen4_lookup, "qwen4-35b-a3b", qwen4_moe_positions).empty() &&
                   !validate_engine_param_combination({{"yarn_factor", "2"}}, {}, qwen4_moe_positions).empty(),
               "Qwen4MoeForCausalLM shares Qwen4 supervisor rules");
    const std::vector<EngineParam> qwen4_dflash2{{"spec", "dflash2"},
                                                 {"draft_model", "dflash2_draft.ninfer"},
                                                 {"draft_tokens", "7"},
                                                 {"lookup_draft", "8"}};
    f += check(validate_engine_param_combination(qwen4_dflash2, "qwen4-35b-a3b", qwen4_positions).empty(),
               "Qwen4 DFlash2 preset accepts companion draft model and lookup drafts");
    auto eager_dflash2 = qwen4_dflash2;
    eager_dflash2.push_back({"no_cuda_graph", "true"});
    f += check(!validate_engine_param_combination(eager_dflash2, "qwen4-35b-a3b", qwen4_positions).empty(),
               "Qwen4 DFlash2 lookup drafts require graph execution");
    f += check(!validate_engine_param_combination(
                   {{"spec", "mtp"}, {"draft_model", "dflash2_draft.ninfer"}}, "qwen4-35b-a3b",
                   qwen4_positions)
                    .empty() &&
                   !validate_engine_param_combination({{"draft_model", "dflash2_draft.ninfer"}},
                                                      "qwen4-35b-a3b", qwen4_positions)
                        .empty(),
               "Draft model artifact requires a DFlash or DFlash2 backend");
    const auto draft_parsed = parse_engine_args(
        {"model.ninfer", "--spec", "dflash2", "--draft-model", "companion.ninfer",
         "--draft-tokens", "7", "--lookup-draft", "8"});
    f += check(draft_parsed.passthrough.empty() &&
                   find_param_value(draft_parsed.params, "draft_model") &&
                   *find_param_value(draft_parsed.params, "draft_model") == "companion.ninfer" &&
                   render_engine_args(draft_parsed) ==
                       std::vector<std::string>{"model.ninfer", "--spec", "dflash2",
                                                "--draft-model", "companion.ninfer",
                                                "--draft-tokens", "7", "--lookup-draft", "8"},
               "draft_model round-trips cleanly through Supervisor arg parsing");
    auto eager_lookup = qwen4_lookup;
    eager_lookup.push_back({"no_cuda_graph", "true"});
    f += check(!validate_engine_param_combination(eager_lookup, "qwen4-35b-a3b", qwen4_positions).empty(),
               "Qwen4 lookup drafts require graph execution");
    f += check(validate_engine_param_combination(
                   {{"spec", "mtp"}, {"draft_tokens", "3"}, {"lookup_draft", "0"}}, "qwen3.8-27b")
                   .empty(),
               "zero lookup drafts is off under any backend");
    f += check(validate_engine_params({{"max_concurrency", "8"}}).empty(), "in-range value passes");
    f += check(validate_engine_params({{"max_concurrency", "12"}}).empty(),
               "compact OCR concurrency reaches model validation");
    f += check(validate_engine_params({{"max_concurrency", "32"}}).empty(),
               "Qwen4 concurrency reaches model validation");
    f += check(!validate_engine_params({{"max_concurrency", "33"}}).empty(),
               "the engine's own concurrency limit is enforced");
    f += check(!validate_engine_params({{"max_context", "not-a-number"}}).empty(),
               "non-numeric int is rejected");
    f += check(validate_engine_params({{"context_capacity", "auto"}}).empty(), "auto is accepted");
    f += check(!validate_engine_params({{"kv_dtype", "fp4"}}).empty(),
               "unsupported enum value is rejected");
    f += check(!validate_engine_params({{"rm_rf", "1"}}).empty(),
               "an unknown key is not silently written through");
    f += check(!validate_engine_params({{"model_id", std::string(1, '\n')}}).empty(),
               "a newline cannot be smuggled into the config file");
    f += check(validate_engine_params({{"context_capacity", "8GiB"}}).empty(), "explicit Context accepts byte units");
    f += check(!validate_engine_params({{"context_capacity", "0B"}}).empty(), "zero Context backing is rejected");
    f += check(!validate_engine_params({{"kv_capacity", "4096"}}).empty(), "superseded token capacity is rejected");
    f += check(validate_engine_param_combination({{"context_capacity", "8GiB"}, {"max_context", "262144"}}).empty(),
               "Supervisor leaves model-dependent byte/token feasibility to the Engine");
    return f;
}

int test_redact_engine_args() {
    using namespace ninfer::supervisor;
    int f = 0;
    const auto out =
        redact_engine_args({"model.ninfer", "--api-key", "sk-live-secret", "--port", "8190"});
    f += check(out[2] == "(redacted)", "an inline api key never leaves the process");
    f += check(out[4] == "8190", "ordinary values are untouched");
    return f;
}

int test_engine_endpoint_sync() {
    using namespace ninfer::supervisor;
    int f                = 0;
    const auto rewritten = with_engine_endpoint(
        {"model.ninfer", "--host", "127.0.0.1", "--port", "8190"}, "127.0.0.1", 8191);
    f += check(rewritten[4] == "8191", "listen port follows the polled port");
    const auto appended = with_engine_endpoint({"model.ninfer"}, "127.0.0.1", 8191);
    f += check(appended.size() == 5, "endpoint flags are added when absent");
    return f;
}

int test_with_request_log() {
    using namespace ninfer::supervisor;
    int f            = 0;
    const auto added = with_request_log({"model.ninfer"}, "C:/logs/r.jsonl");
    f += check(added.size() == 5 && added[1] == "--request-log-jsonl" &&
                   added[2] == "C:/logs/r.jsonl" && added[3] == "--request-log-max-size" &&
                   added[4] == "64MiB",
               "configured path and managed retention reach the child");
    const auto kept =
        with_request_log({"model.ninfer", "--request-log-jsonl", "explicit.jsonl"}, "other.jsonl");
    f += check(kept[2] == "explicit.jsonl", "an explicit flag wins over the config field");
    const std::vector<std::string> full_history{
        "model.ninfer", "--request-log-jsonl=bench.jsonl", "--request-log-max-size=0B"};
    f += check(with_request_log(full_history, "other.jsonl") == full_history,
               "explicit full history takes precedence over managed retention");
    f += check(with_request_log({"model.ninfer"}, "").size() == 1, "empty path adds nothing");
    return f;
}

// The tray's "Unload when idle" choice reaches the engine as its own --idle-unload limit, so the
// engine keeps listening while unloaded instead of the supervisor stopping the process.
int test_with_idle_unload() {
    using namespace ninfer::supervisor;
    int f            = 0;
    const auto added = with_idle_unload({"model.ninfer"}, 15);
    f += check(added.size() == 3 && added[1] == "--idle-unload" && added[2] == "900s",
               "the tray's minutes reach the child as an engine duration");
    const auto off = with_idle_unload({"model.ninfer"}, 0);
    f += check(off.size() == 3 && off[2] == "0s", "never is an explicit 0s, not an omission");
    const auto replaced = with_idle_unload({"model.ninfer", "--idle-unload", "30s"}, 60);
    f += check(replaced.size() == 3 && replaced[2] == "3600s",
               "the tray's choice replaces a configured limit");
    std::vector<std::string> argv_text{"ninfer-serve"};
    for (const auto& arg : with_idle_unload({"model.ninfer"}, 240)) argv_text.push_back(arg);
    std::vector<char*> argv;
    for (auto& arg : argv_text) argv.push_back(arg.data());
    const auto parsed =
        ninfer::product::parse_serve_options(static_cast<int>(argv.size()), argv.data());
    f += check(parsed.idle_unload_ms == 240u * 60u * 1000u,
               "the engine parses the duration the supervisor writes");
    return f;
}

int test_with_api_key_file() {
    using namespace ninfer::supervisor;
    int f            = 0;
    const auto added = with_api_key_file({"model.ninfer"}, "P:/models/key.txt");
    f += check(added.size() == 3 && added[1] == "--api-key-file" && added[2] == "P:/models/key.txt",
               "the configured key file reaches the engine");
    // The value must be the path, never the key: a child's command line is readable
    // by any process running as this user.
    const auto kept_inline =
        with_api_key_file({"model.ninfer", "--api-key", "hand-written"}, "P:/models/key.txt");
    f += check(kept_inline.size() == 3 && kept_inline[2] == "hand-written",
               "a hand-written --api-key wins over the config field");
    const auto kept_file =
        with_api_key_file({"model.ninfer", "--api-key-file", "explicit.txt"}, "P:/models/key.txt");
    f += check(kept_file.size() == 3 && kept_file[2] == "explicit.txt",
               "an explicit --api-key-file wins over the config field");
    f += check(with_api_key_file({"model.ninfer"}, "").size() == 1,
               "no configured key file leaves the engine unauthenticated, as before");
    return f;
}

int test_frontend_config() {
    using namespace ninfer::supervisor;
    int f                  = 0;
    const std::string base = R"({"engine":{"executable":"x.exe","engine_port":8010},
        "supervisor":{"port":8099},)";
    const auto cfg         = load_config_json(
        base + R"("frontends":[{"name":"llama.cpp web UI","dir":"C:/ui","port":8100},
                               {"name":"Arcade","dir":"C:/arcade","port":8101}]})");
    f += check(cfg.frontends.size() == 2 && cfg.frontends[0].name == "llama.cpp web UI" &&
                   cfg.frontends[0].dir == "C:/ui" && cfg.frontends[1].port == 8101,
               "frontends parse");
    const auto again = load_config_json(config_to_json(cfg).dump());
    f += check(again.frontends.size() == 2 && again.frontends[1].name == "Arcade" &&
                   again.frontends[1].dir == "C:/arcade" && again.frontends[1].port == 8101,
               "frontends survive a dashboard save");
    const auto none = load_config_json(R"({"engine":{"executable":"x.exe"}})");
    f += check(none.frontends.empty() && !config_to_json(none).contains("frontends"),
               "a config without frontends is not rewritten with an empty list");
    f += check(none.engine.auto_start, "engine auto_start defaults to true");
    const auto no_engine_start = load_config_json(
        R"({"engine":{"executable":"x.exe","auto_start":false}})");
    const auto no_engine_round = load_config_json(config_to_json(no_engine_start).dump());
    f += check(!no_engine_start.engine.auto_start && !no_engine_round.engine.auto_start,
               "engine auto_start false survives a configuration save");
    const auto rejects = [&](const std::string& frontends, const std::string& label) {
        try {
            (void)load_config_json(base + R"("frontends":)" + frontends + "}");
        } catch (const std::invalid_argument&) { return 0; }
        return fail(label);
    };
    f += rejects(R"([{"name":"a","dir":"d"}])", "frontend without a port loaded");
    f += rejects(R"([{"name":"a","dir":"d","port":0}])", "frontend port 0 loaded");
    f += rejects(R"([{"name":"a","dir":"d","port":70000}])", "frontend port above 65535 loaded");
    f += rejects(R"([{"name":"","dir":"d","port":8100}])", "frontend without a name loaded");
    f += rejects(R"([{"name":"a","dir":"","port":8100}])", "frontend without a dir loaded");
    f += rejects(R"([{"name":"a","dir":"d","port":8099}])",
                 "frontend on the supervisor port loaded");
    f += rejects(R"([{"name":"a","dir":"d","port":8010}])", "frontend on the engine port loaded");
    f += rejects(R"([{"name":"a","dir":"d","port":8100},{"name":"b","dir":"e","port":8100}])",
                 "two frontends on one port loaded");
    f += rejects(R"({"name":"a"})", "frontends that are not an array loaded");
    std::string many = "[";
    for (int i = 0; i <= static_cast<int>(kMaxFrontends); ++i) {
        many += std::string(i ? "," : "") + R"({"name":"f","dir":"d","port":)" +
                std::to_string(9000 + i) + "}";
    }
    f += rejects(many + "]", "more frontends than the tray can list loaded");
    const auto open = decode_tray_command(tray_cmd_frontend(3));
    f += check(open.action == TrayAction::OpenFrontend && open.value == 3,
               "frontend tray id round-trips");
    f += check(decode_tray_command(kCmdFrontendEnd).action == TrayAction::None,
               "frontend id past the cap is not a command");
    return f;
}

int test_frontend_routing() {
    using namespace ninfer::supervisor;
    int f = 0;
    for (const char* path : {"/v1", "/v1/models", "/v1/chat/completions", "/props", "/health",
                             "/systemone", "/admin/vram"}) {
        f += check(is_engine_api_path(path), std::string(path) + " is an engine route");
    }
    for (const char* path : {"/", "/v1x", "/props2", "/chat/abc", "/slots", "/_app/a.js"}) {
        f += check(!is_engine_api_path(path), std::string(path) + " is not an engine route");
    }
    f += check(is_page_navigation("GET", "text/html,application/xhtml+xml,*/*;q=0.8") &&
                   !is_page_navigation("GET", "*/*") && !is_page_navigation("POST", "text/html"),
               "only document loads fall back to index.html");
    f += check(!frontend_method_allowed("POST", "/admin/quiesce") &&
                   frontend_method_allowed("GET", "/admin/vram") &&
                   frontend_method_allowed("POST", "/v1/chat/completions"),
               "admin routes are read-only through a frontend");
    f += check(frontend_origin_allowed("", 8100) &&
                   frontend_origin_allowed("http://127.0.0.1:8100", 8100) &&
                   frontend_origin_allowed("http://localhost:8100", 8100) &&
                   !frontend_origin_allowed("http://127.0.0.1:8101", 8100) &&
                   !frontend_origin_allowed("https://example.com", 8100) &&
                   !frontend_origin_allowed("null", 8100),
               "only the frontend's own origin may call through it");
    f += check(!forward_request_header("Host") && !forward_request_header("COOKIE") &&
                   !forward_request_header("Origin") && forward_request_header("Content-Type") &&
                   forward_request_header("Accept"),
               "request header filter");
    f += check(frontend_replaces_credentials("authorization", true) &&
                   frontend_replaces_credentials("X-Api-Key", true) &&
                   !frontend_replaces_credentials("Authorization", false),
               "the supervisor's key replaces the page's credentials only when it has one");
    f += check(!forward_request_header("X-NInfer-Supervisor"),
               "the supervisor's control header is not forwarded to the engine");
    // The proxy's server decodes a compressed request body and its client a compressed answer,
    // so neither hop may carry the other's Content-Encoding.
    f += check(!forward_request_header("Content-Encoding") &&
                   !forward_response_header("content-encoding") &&
                   !forward_response_header("Vary") && forward_response_header("x-request-id"),
               "decoded bodies are forwarded without their original Content-Encoding");
    // The API bench forwards engine routes only, query intact, never with dot segments.
    const std::pair<const char*, const char*> bench[] = {
        {"/api/engine/v1/models", "/v1/models"},
        {"/api/engine/v1/models?x=1&y=2", "/v1/models?x=1&y=2"},
        {"/api/engine/v1/responses/resp_1/input_items?limit=5", "/v1/responses/resp_1/input_items?limit=5"},
        {"/api/engine/health", "/health"},
        {"/api/engine/metrics", "/metrics"},
        {"/api/engine/admin/quiesce", "/admin/quiesce"},
        {"/api/engine/systemone", "/systemone"},
        {"/api/engine", ""},
        {"/api/engine/", ""},
        {"/api/enginex/v1/models", ""},
        {"/api/engine/slots", ""},
        {"/api/engine/v1/../admin/quiesce", ""},
        {"/api/engine/v1/./models", ""},
        {"/api/engine/v1/%2E%2E/admin", ""},
        {"/api/engine/v1\\..\\admin", ""},
        {"/api/state", ""},
    };
    for (const auto& [target, expected] : bench) {
        f += check(engine_bench_target(target) == expected,
                   std::string("bench target for ") + target + " is \"" + expected + "\"");
    }
    return f;
}

// A stand-in engine on an ephemeral port: echoes what the proxy forwards, streams SSE in two
// parts with a gate between them, and records when a client disconnects mid-stream.
struct FakeEngine {
    httplib::Server server;
    int port = 0;
    std::thread thread;
    std::promise<void> release_second;
    std::shared_future<void> second = release_second.get_future().share();
    std::atomic<bool> stream_cancelled{false};
    std::atomic<int> chat_calls{0};
    std::atomic<bool> quiesce_called{false};
    std::atomic<bool> hang_entered{false};
    std::atomic<bool> hang_release{false};

    FakeEngine() {
        server.Get("/v1/models", [](const httplib::Request& req, httplib::Response& res) {
            res.set_header("x-request-id", "req-1");
            res.set_content(nlohmann::json{{"auth", req.get_header_value("Authorization")},
                                           {"cookie", req.has_header("Cookie")},
                                           {"origin", req.has_header("Origin")},
                                           {"control", req.has_header("X-NInfer-Supervisor")},
                                           {"target", req.target}}
                                .dump(),
                            "application/json");
        });
        server.Get("/v1/nope", [](const httplib::Request&, httplib::Response& res) {
            res.status = 404;
            res.set_content(R"({"error":{"message":"engine 404"}})", "application/json");
        });
        server.Get("/v1/delayed", [](const httplib::Request&, httplib::Response& res) {
            std::this_thread::sleep_for(std::chrono::milliseconds(600));
            res.set_content(R"({"late":true})", "application/json");
        });
        // A long answer without streaming: no headers until the test lets it finish.
        server.Get("/v1/hang", [this](const httplib::Request&, httplib::Response& res) {
            hang_entered = true;
            for (int i = 0; i < 300 && !hang_release.load(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            res.set_content("{}", "application/json");
        });
        server.Get("/v1/empty", [](const httplib::Request&, httplib::Response& res) {
            res.status = 404;
            res.set_header("Access-Control-Allow-Origin", "*");
        });
        server.Get("/admin/vram", [](const httplib::Request&, httplib::Response& res) {
            res.set_content(R"({"kv":{}})", "application/json");
        });
        server.Post("/admin/quiesce", [this](const httplib::Request&, httplib::Response& res) {
            quiesce_called = true;
            res.set_content("{}", "application/json");
        });
        server.Post(
            "/v1/chat/completions", [this](const httplib::Request& req, httplib::Response& res) {
                ++chat_calls;
                const std::string body = req.body;
                res.set_chunked_content_provider(
                    "text/event-stream",
                    [this, body, step = 0](std::size_t, httplib::DataSink& sink) mutable {
                        if (step++ == 0) {
                            const std::string first = "data: one " + body + "\n\n";
                            sink.write(first.data(), first.size());
                            return true;
                        }
                        // A proxy that buffers the response never delivers "one" to the client,
                        // so the client never opens the gate and this branch writes "timeout".
                        const bool released =
                            second.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
                        const std::string last = released ? "data: two\n\n" : "data: timeout\n\n";
                        sink.write(last.data(), last.size());
                        sink.done();
                        return true;
                    });
            });
        server.Get("/v1/slow", [this](const httplib::Request&, httplib::Response& res) {
            res.set_chunked_content_provider(
                "text/event-stream",
                [this, start = std::chrono::steady_clock::now()](std::size_t,
                                                                 httplib::DataSink& sink) {
                    if (std::chrono::steady_clock::now() - start > std::chrono::seconds(15)) {
                        sink.done();
                        return true;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    const std::string tick = "data: tick\n\n";
                    if (!sink.write(tick.data(), tick.size())) {
                        stream_cancelled = true;
                        return false;
                    }
                    return true;
                },
                [this](bool success) {
                    if (!success) { stream_cancelled = true; }
                });
        });
        port   = server.bind_to_any_port("127.0.0.1");
        thread = std::thread([this] { server.listen_after_bind(); });
    }

    ~FakeEngine() {
        server.stop();
        if (thread.joinable()) { thread.join(); }
    }
};

int test_frontend_proxy() {
    using namespace ninfer::supervisor;
    namespace fs       = std::filesystem;
    int f              = 0;
    const fs::path dir = fs::temp_directory_path() / "ninfer_frontend_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    std::ofstream(dir / "index.html", std::ios::binary) << "<html>frontend index</html>";
    std::ofstream(dir / "app.js", std::ios::binary) << "console.log(1);";
    std::ofstream(dir / "key.txt", std::ios::binary) << "test-key\n";

    FakeEngine engine;
    EngineSpec spec;
    spec.engine_host  = "127.0.0.1";
    spec.engine_port  = engine.port;
    spec.api_key_file = (dir / "key.txt").string();
    FrontendServer frontend(FrontendSpec{"test", dir.string(), 0}, [spec] { return spec; });
    if (!frontend.bind()) {
        return fail("frontend did not bind: " + frontend.status_json().dump());
    }
    std::thread serving([&] { frontend.run(); });
    const int port                = frontend.bound_port();
    const std::string self_origin = "http://127.0.0.1:" + std::to_string(port);

    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(std::chrono::seconds(20));
    const auto status_of = [](const httplib::Result& r) { return r ? r->status : -1; };
    const auto body_of   = [](const httplib::Result& r) { return r ? r->body : std::string(); };

    auto root = client.Get("/");
    f += check(status_of(root) == 200 && body_of(root) == "<html>frontend index</html>",
               "/ serves index.html");
    auto script = client.Get("/app.js");
    f += check(status_of(script) == 200 && body_of(script) == "console.log(1);" &&
                   script->get_header_value("Content-Type").find("javascript") != std::string::npos,
               "a static file is served with its MIME type");
    auto route = client.Get("/chat/abc", httplib::Headers{{"Accept", "text/html"}});
    f += check(status_of(route) == 200 && body_of(route) == "<html>frontend index</html>",
               "a client-side route falls back to index.html");
    auto missing = client.Get("/missing.js", httplib::Headers{{"Accept", "*/*"}});
    f += check(status_of(missing) == 404 &&
                   body_of(missing).find("frontend index") == std::string::npos,
               "a missing asset is not answered with index.html");
    auto nope = client.Get("/v1/nope", httplib::Headers{{"Accept", "text/html"}});
    f += check(status_of(nope) == 404 && body_of(nope).find("engine 404") != std::string::npos,
               "an unknown API path keeps the engine's JSON error");
    auto models = client.Get("/v1/models?x=1", httplib::Headers{{"Authorization", "Bearer wrong"},
                                                                {"Cookie", "a=b"},
                                                                {"Origin", self_origin}});
    const auto echoed = nlohmann::json::parse(body_of(models), nullptr, false);
    f +=
        check(status_of(models) == 200 && echoed.is_object() &&
                  echoed.value("auth", "") == "Bearer test-key" && !echoed.value("cookie", true) &&
                  !echoed.value("origin", true) && echoed.value("target", "") == "/v1/models?x=1" &&
                  models->get_header_value("x-request-id") == "req-1",
              "the proxy forwards the query, adds the key and drops page credentials: " +
                  body_of(models));
    auto delayed = client.Get("/v1/delayed");
    f += check(status_of(delayed) == 200 && body_of(delayed) == R"({"late":true})",
               "an answer whose headers take several polls still arrives");
    auto empty = client.Get("/v1/empty");
    f += check(status_of(empty) == 404 && body_of(empty).empty() &&
                   !empty->has_header("Access-Control-Allow-Origin") &&
                   !empty->has_header("Content-Type"),
               "an empty engine answer stays empty, untyped and without CORS headers");
    auto vram = client.Get("/admin/vram");
    f += check(status_of(vram) == 200, "engine admin reads are forwarded");

    // Streaming: the client opens the engine's gate only after it has received the first event.
    std::string streamed;
    bool opened = false;
    httplib::Request chat;
    chat.method           = "POST";
    chat.path             = "/v1/chat/completions";
    chat.body             = "hello";
    chat.headers          = {{"Content-Type", "application/json"}, {"Origin", self_origin}};
    chat.content_receiver = [&](const char* data, std::size_t size, std::size_t, std::size_t) {
        streamed.append(data, size);
        if (!opened && streamed.find("data: one hello") != std::string::npos) {
            opened = true;
            engine.release_second.set_value();
        }
        return true;
    };
    auto streamed_result = client.send(chat);
    f += check(status_of(streamed_result) == 200 && opened &&
                   streamed.find("data: two") != std::string::npos &&
                   streamed.find("timeout") == std::string::npos,
               "SSE reaches the browser as the engine writes it: " + streamed);
    f += check(streamed_result &&
                   streamed_result->get_header_value("Content-Type") == "text/event-stream",
               "the engine's content type is kept");

    // Cancellation: a client that leaves mid-stream ends the engine request.
    int ticks = 0;
    httplib::Request slow;
    slow.method           = "GET";
    slow.path             = "/v1/slow";
    slow.content_receiver = [&](const char*, std::size_t, std::size_t, std::size_t) {
        return ++ticks < 3;
    };
    (void)client.send(slow);
    for (int i = 0; i < 100 && !engine.stream_cancelled.load(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    f +=
        check(engine.stream_cancelled.load(), "a closed browser stream cancels the engine request");

    auto rebound = client.Get(
        "/v1/models", httplib::Headers{{"Host", "attacker.example:" + std::to_string(port)}});
    f += check(status_of(rebound) == 403, "a rebinding Host is refused");
    const int calls_before = engine.chat_calls.load();
    auto foreign =
        client.Post("/v1/chat/completions", httplib::Headers{{"Origin", "https://example.com"}},
                    "x", "application/json");
    f += check(status_of(foreign) == 403 && engine.chat_calls.load() == calls_before,
               "another site's page cannot call the engine through the frontend");
    auto quiesce = client.Post("/admin/quiesce", "", "application/json");
    f += check(status_of(quiesce) == 403 && !engine.quiesce_called.load(),
               "engine admin writes stay off the frontend port");

    // A second frontend on the same port reports it instead of sharing the port.
    FrontendServer clash(FrontendSpec{"clash", dir.string(), port}, [spec] { return spec; });
    f += check(!clash.bind() && clash.state() == FrontendState::PortInUse,
               "a taken port is reported, not shared");

    // Quitting while a request waits for the engine's answer ends it instead of waiting.
    std::thread reader([&] {
        httplib::Client late("127.0.0.1", port);
        late.set_read_timeout(std::chrono::seconds(20));
        (void)late.Get("/v1/hang");
    });
    for (int i = 0; i < 100 && !engine.hang_entered.load(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const auto stop_start = std::chrono::steady_clock::now();
    frontend.stop();
    if (serving.joinable()) { serving.join(); }
    const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - stop_start)
                             .count();
    engine.hang_release = true;
    if (reader.joinable()) { reader.join(); }
    f += check(engine.hang_entered.load() && stop_ms < 3000,
               "stop ends a request still waiting for the engine (" + std::to_string(stop_ms) +
                   " ms)");

    // The engine is down: the browser gets a JSON 502, not a hang.
    // A port that was free a moment ago: bind_to_any_port also listens, so the probe has to run
    // and stop before its socket closes.
    EngineSpec down = spec;
    {
        httplib::Server probe;
        down.engine_port = probe.bind_to_any_port("127.0.0.1");
        std::thread probe_thread([&] { probe.listen_after_bind(); });
        while (!probe.is_running()) { std::this_thread::sleep_for(std::chrono::milliseconds(10)); }
        probe.stop();
        probe_thread.join();
    }
    FrontendServer orphan(FrontendSpec{"orphan", dir.string(), 0}, [down] { return down; });
    if (orphan.bind()) {
        std::thread orphan_thread([&] { orphan.run(); });
        httplib::Client orphan_client("127.0.0.1", orphan.bound_port());
        orphan_client.set_read_timeout(std::chrono::seconds(30));
        auto unreachable = orphan_client.Get("/v1/models");
        f += check(status_of(unreachable) == 502 &&
                       body_of(unreachable).find("not reachable") != std::string::npos,
                   "an unreachable engine is a JSON 502");
        orphan.stop();
        if (orphan_thread.joinable()) { orphan_thread.join(); }
    } else {
        f += fail("orphan frontend did not bind");
    }

    FrontendServer missing_dir(FrontendSpec{"gone", (dir / "nope").string(), 0},
                               [spec] { return spec; });
    f += check(!missing_dir.bind() && missing_dir.state() == FrontendState::AssetsMissing &&
                   missing_dir.status_json().value("reason", "") == "directory not found",
               "a missing directory is reported and does not bind");
    fs::remove(dir / "index.html", ec);
    FrontendServer no_index(FrontendSpec{"bare", dir.string(), 0}, [spec] { return spec; });
    f += check(!no_index.bind() && no_index.state() == FrontendState::AssetsMissing,
               "a directory without index.html is reported");
    fs::remove_all(dir, ec);
    return f;
}

int test_frontends_request() {
    using namespace ninfer::supervisor;
    int f         = 0;
    const auto ok = parse_frontends_request(
        nlohmann::json::parse(R"({"frontends":[{"name":"UI","dir":"C:/ui","port":8100}]})"), 8099,
        8010);
    f += check(ok.error.empty() && ok.frontends.size() == 1 && ok.frontends[0].port == 8100,
               "a valid frontend list is accepted");
    const auto empty =
        parse_frontends_request(nlohmann::json::parse(R"({"frontends":[]})"), 8099, 8010);
    f += check(empty.error.empty() && empty.frontends.empty(),
               "an empty list removes every frontend");
    const auto clash = parse_frontends_request(
        nlohmann::json::parse(R"({"frontends":[{"name":"UI","dir":"d","port":8099}]})"), 8099,
        8010);
    f += check(!clash.error.empty() && clash.frontends.empty(),
               "a frontend on the dashboard port is refused");
    const auto missing =
        parse_frontends_request(nlohmann::json::parse(R"({"other":1})"), 8099, 8010);
    f += check(!missing.error.empty(), "a body without frontends is refused");
    const auto not_json = parse_frontends_request(nlohmann::json(), 8099, 8010);
    f += check(!not_json.error.empty(), "an unparsable body is refused");
    return f;
}

int test_frontend_host_apply() {
    using namespace ninfer::supervisor;
    namespace fs        = std::filesystem;
    int f               = 0;
    const fs::path root = fs::temp_directory_path() / "ninfer_frontend_host_test";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root / "a");
    fs::create_directories(root / "b");
    fs::create_directories(root / "later");
    std::ofstream(root / "a" / "index.html", std::ios::binary) << "a";
    std::ofstream(root / "b" / "index.html", std::ios::binary) << "b";

    EngineSpec engine;
    FrontendHost host([engine] { return engine; });
    const auto port_of = [&](const std::string& name) {
        for (const auto& s : host.status_json()) {
            if (s.value("name", "") == name && s.value("state", "") == "serving") {
                return s.value("port", 0);
            }
        }
        return 0;
    };
    const auto serves = [](int port) {
        if (port <= 0) { return false; }
        httplib::Client client("127.0.0.1", port);
        client.set_connection_timeout(std::chrono::seconds(2));
        auto r = client.Get("/");
        return r && r->status == 200;
    };
    const FrontendSpec a{"A", (root / "a").string(), 0};
    const FrontendSpec b{"B", (root / "b").string(), 0};

    host.apply({a});
    const int a_port = port_of("A");
    f += check(serves(a_port), "apply starts a frontend");
    host.apply({a});
    f += check(port_of("A") == a_port && serves(a_port),
               "an unchanged serving frontend keeps running");
    host.apply({a, b});
    const int b_port = port_of("B");
    f += check(port_of("A") == a_port && serves(b_port) && host.links().size() == 2 &&
                   host.links()[1].name == "B",
               "adding a frontend leaves the others untouched");
    host.apply({a, FrontendSpec{"B renamed", b.dir, 0}});
    f += check(port_of("A") == a_port && !serves(b_port) && serves(port_of("B renamed")),
               "a changed frontend is restarted");

    const FrontendSpec later{"Later", (root / "later").string(), 0};
    host.apply({later});
    f += check(!serves(a_port) && host.links().size() == 1 &&
                   host.links()[0].state == FrontendState::AssetsMissing,
               "removed frontends stop and a folder without index.html is reported");
    std::ofstream(root / "later" / "index.html", std::ios::binary) << "later";
    host.apply({later});
    f += check(serves(port_of("Later")), "saving the same entry again retries it");

    host.apply({});
    f +=
        check(host.links().empty() && host.status_json().empty(), "an empty list stops everything");
    host.stop();
    fs::remove_all(root, ec);
    return f;
}

int test_client_activity_causes() {
    using namespace ninfer::supervisor;
    ClientActivityLog log;
    int f = 0;
    log.fold(R"({"event":"server_start","server_instance_id":"a","timestamp_unix_ms":1,"engine":{"prefix_reuse":true}})");
    log.fold(R"({"event":"request_start","server_instance_id":"a","timestamp_unix_ms":2,"request":{"request_id":1,"client":"Finder","tool_count":0}})");
    log.fold(R"({"event":"request_start","server_instance_id":"b","timestamp_unix_ms":3,"request":{"request_id":1,"client":"Copilot","tool_count":65}})");
    log.fold(R"({"event":"request_done","server_instance_id":"a","timestamp_unix_ms":4,"request":{"request_id":1},"result":{"prompt_tokens":100,"prefix_cache_hit_tokens":99,"computed_prefill_tokens":150,"prefix_reuse_path":"shared_stable_prefix"},"timings_seconds":{"ttft":20.1,"prefill":0.1},"engine_timing":{"queue_wait_seconds":20}})");
    log.fold(R"({"event":"request_error","server_instance_id":"b","timestamp_unix_ms":5,"request":{"request_id":1},"error":{"message":"inference request expired while waiting for admission"}})");
    auto rows = log.summary().at("clients");
    auto by_name = [&](std::string_view name) { for (const auto& r : rows) if (r.at("name").get<std::string>() == name) return r; return nlohmann::json(); };
    const auto finder = by_name("Finder");
    f += check(finder.at("reuse_percent") == 99.0 && finder.at("computed_tokens") == 150,
               "cache hits are measured directly, independently of recomputation and replay");
    f += check(finder.at("queue_ms").at("mean") == 20000.0 && finder.at("prefill_ms").at("mean") == 100.0,
               "queue pressure is visible beside prefill even on a near-total cache hit");
    const auto insight = analyze_request_log_jsonl(R"({"event":"request_done","server_instance_id":"a","timestamp_unix_ms":4,"request":{"request_id":1},"result":{},"timings_seconds":{"ttft":20.1,"prefill":0.1,"decode":1,"total":21.1},"first_output_timing":{"engine":{"queue_wait_seconds":20}}})" "\n", "mem");
    bool observed_queue = false;
    for (const auto& row : insight.at("insights")) {
        if (row.at("id") == "latency.queued_behind_concurrency") observed_queue = row.at("evidence").at("mean_queue_wait_s") == 20.0;
    }
    f += check(observed_queue, "Troubleshooting uses recorded admission wait, not total subtracted from wall time");
    const auto copilot = by_name("Copilot");
    f += check(copilot.at("failed") == 1 && copilot.at("admission_timeouts") == 1 && copilot.at("active") == 0,
               "colliding IDs from engine runs retain the correct client and terminal failures");
    f += check(copilot.at("reuse_percent").is_null() && copilot.at("ttft_ms").at("mean").is_null(),
               "unavailable cache and timing observations are null, not zero");
    log.fold(R"({"event":"request_done","server_instance_id":"a","timestamp_unix_ms":6,"request":{"request_id":2,"client":"Finder"},"result":{"prompt_tokens":100,"prefix_cache_hit_tokens":0,"computed_prefill_tokens":100,"prefix_reuse_path":"root"},"timings_seconds":{}})");
    rows = log.summary().at("clients");
    f += check(by_name("Finder").at("unexplained_full_prefills") == 1,
               "a root prefill without an admission reason remains unexplained");
    log.fold(R"({"event":"request_done","server_instance_id":"b","timestamp_unix_ms":7,"request":{"request_id":2,"client":"Copilot"},"result":{"prefix_reuse_path":"root"},"generation":{"admission":{"fallback_reason":"capacity_limit"}}})");
    rows = log.summary().at("clients");
    f += check(by_name("Copilot").at("fallbacks").at("capacity_limit") == 1 && by_name("Copilot").at("unexplained_full_prefills") == 0,
               "explicit capacity fallback is reported without claiming that history changed");
    log.expire(7);
    rows = log.summary().at("clients");
    f += check(rows.size() == 1 && rows[0].at("name") == "Copilot", "expired observations leave the rolling window");
    log.fold(R"({"event":"request_start","server_instance_id":"b","timestamp_unix_ms":8,"request":{"request_id":3,"client":"Copilot"}})");
    log.fold(R"({"event":"server_start","server_instance_id":"c","timestamp_unix_ms":9,"engine":{"prefix_reuse":true}})");
    rows = log.summary().at("clients");
    f += check(by_name("Copilot").at("interrupted") == 1 && by_name("Copilot").at("active") == 0,
               "unfinished requests from an ended engine are not reported as in flight");
    // A queue-full refusal has no start record; the engine names the client on the rejection
    // itself, so Calling apps counts it against that app, never as an unidentified caller.
    log.fold(R"({"event":"request_rejected","server_instance_id":"c","timestamp_unix_ms":10,"phase":"prepare","request":{"request_id":1,"client":"Copilot","tool_count":65},"error":{"code":"server_overloaded","status":429,"message":"inference request queue is full"}})");
    rows = log.summary().at("clients");
    bool unidentified = false;
    for (const auto& r : rows) unidentified = unidentified || r.at("name").get<std::string>().empty();
    f += check(by_name("Copilot").at("failed") == 1 && !unidentified,
               "a rejected request counts against the app that sent it");

    // System One multi-branch telemetry: deduplicated warm + cold requests stay within
    // hit <= prompt so Calling apps retains them in cache_samples with honest reuse_percent, and
    // cancelled System One requests count as cancelled rather than failed.
    log.fold(R"({"event":"request_start","server_instance_id":"c","timestamp_unix_ms":11,"request":{"request_id":2,"protocol":"typesafe_systemone","client":"BentoKit","message_count":2,"tool_count":0}})");
    log.fold(R"({"event":"request_done","server_instance_id":"c","timestamp_unix_ms":12,"request":{"request_id":2,"protocol":"typesafe_systemone","client":"BentoKit","message_count":2},"result":{"finish_reason":"output_limit","prompt_tokens":2553,"prefix_cache_hit_tokens":2489,"computed_prefill_tokens":64,"prefix_reuse_path":"checkpoint"},"timings_seconds":{"ttft":0.02,"prefill":0.01,"total":0.03}})");
    log.fold(R"({"event":"request_start","server_instance_id":"c","timestamp_unix_ms":13,"request":{"request_id":3,"protocol":"typesafe_systemone","client":"BentoKit","message_count":2,"tool_count":0}})");
    log.fold(R"({"event":"request_done","server_instance_id":"c","timestamp_unix_ms":14,"request":{"request_id":3,"protocol":"typesafe_systemone","client":"BentoKit","message_count":2},"result":{"finish_reason":"output_limit","prompt_tokens":1253,"prefix_cache_hit_tokens":0,"computed_prefill_tokens":1253,"prefix_reuse_path":"root"},"timings_seconds":{"ttft":0.05,"prefill":0.04,"total":0.06}})");
    log.fold(R"({"event":"request_start","server_instance_id":"c","timestamp_unix_ms":15,"request":{"request_id":4,"protocol":"typesafe_systemone","client":"BentoKit","message_count":2,"tool_count":0}})");
    log.fold(R"({"event":"request_done","server_instance_id":"c","timestamp_unix_ms":16,"request":{"request_id":4,"protocol":"typesafe_systemone","client":"BentoKit","message_count":2},"result":{"finish_reason":"cancelled","prompt_tokens":1250,"prefix_cache_hit_tokens":0,"computed_prefill_tokens":256,"prefix_reuse_path":"root"},"timings_seconds":{"ttft":null,"prefill":0.02,"total":0.02}})");
    rows = log.summary().at("clients");
    const auto bento = by_name("BentoKit");
    const double expected_reuse = 100.0 * 2489.0 / (2553.0 + 1253.0 + 1250.0);
    f += check(bento.at("completed") == 2 && bento.at("cancelled") == 1 && bento.at("failed") == 0 &&
                   bento.at("cache_samples") == 3 && bento.at("hit_tokens") == 2489 &&
                   bento.at("prompt_tokens") == 5056 && bento.at("computed_tokens") == 1573 &&
                   std::abs(bento.at("reuse_percent").get<double>() - expected_reuse) < 1e-6 &&
                   bento.at("reuse_percent").get<double>() <= 100.0,
               "System One warm/cold/cancelled records produce honest supervisor reuse and cancellation counts");
    return f;
}

// The dashboard's API bench in front of the fake engine: local callers with the control header
// reach engine routes with the supervisor's key, streams arrive as written, admin writes pass.
int test_embeddings_playground() {
    using namespace ninfer::supervisor;
    using json = nlohmann::json;
    int f = 0;
    const auto request = embeddings::batch(R"({"input":["query","a","b"],"dimensions":256})");
    f += check(request && json::parse(*request) == json{{"model", "embeddinggemma-2"},
                       {"encoding_format", "float"}, {"input", {"query", "a", "b"}}, {"dimensions", 256}},
               "embeddings preserves text order and fixes the model and encoding");
    const auto full = embeddings::batch(R"({"input":["q","text"]})");
    f += check(full && !json::parse(*full).contains("dimensions"), "native size is model-defined");
    for (const auto& invalid : {"{", "null", R"({"input":["q"]})", R"({"input":["q","  "]})",
             R"({"input":["q",[42]]})", R"({"input":["q","b"],"model":"other"})",
             R"({"input":["q","b"],"dimensions":256.5})", R"({"input":["q","b"],"dimensions":0})"}) {
        f += check(!embeddings::batch(invalid), "embeddings rejects invalid or extra fields");
    }
    json batch{{"input", std::vector<std::string>(33, "line")}};
    f += check(embeddings::batch(batch.dump()).has_value(), "query and 32 passages fit");
    batch["input"].push_back("one too many");
    f += check(!embeddings::batch(batch.dump()), "33 passages exceed the playground limit");

    // Multimodal content-parts batches (image, video, audio data URIs + input_audio + mixed text).
    const json mm_req = {
        {"input",
         json::array(
             {json::array({{{"type", "text"}, {"text", "Find the matching clip"}},
                           {{"type", "image_url"},
                            {"image_url", {{"url", "data:image/png;base64,iVBORw0="}}}}}),
              "plain text passage",
              json::array({{{"type", "video_url"},
                            {"video_url",
                             {{"url", "data:video/mp4;base64,AAAA"}, {"fps", 1.0}, {"max_frames", 8}}}}}),
              json::array({{{"type", "audio_url"},
                            {"audio_url", {{"url", "data:audio/wav;base64,UklGRg=="}}}}}),
              json::array({{{"type", "input_audio"},
                            {"input_audio", {{"data", "UklGRg=="}, {"format", "wav"}}}}})})},
        {"dimensions", 512},
    };
    const auto mm_out = embeddings::batch(mm_req.dump());
    f += check(mm_out.has_value() && json::parse(*mm_out).at("model") == "embeddinggemma-2" &&
                   json::parse(*mm_out).at("encoding_format") == "float" &&
                   json::parse(*mm_out).at("input").size() == 5u,
               "embeddings accepts multimodal inline-data content-parts batches");

    // Playground proxy rejects remote URLs, file:// URIs, wrong MIME families, and malformed parts.
    for (const auto& bad_mm : {
             R"({"input":[[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}],"b"]})",
             R"({"input":[[{"type":"image_url","image_url":{"url":"file:///C:/secret.png"}}],"b"]})",
             R"({"input":[[{"type":"audio_url","audio_url":{"url":"data:text/html;base64,AAAA"}}],"b"]})",
             R"({"input":[[{"type":"image_url","image_url":{"url":"data:audio/wav;base64,AAAA"}}],"b"]})",
             R"({"input":[[{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AA==","fps":999}}],"b"]})",
             R"({"input":[[{"type":"input_audio","input_audio":{"data":""}}],"b"]})",
             R"({"input":[[{"type":"input_audio","input_audio":{"data":"UklGRg==","format":"exe"}}],"b"]})",
             R"({"input":[[{"type":"input_audio","input_audio":{"data":"AAAA","url":"file:///C:/Windows/win.ini"}}],"b"]})",
             R"({"input":[[{"type":"input_audio","input_audio":{"data":"data:image/png;base64,AAAA"}}],"b"]})",
             R"({"input":[[{"type":"input_audio","input_audio":{"data":"http://127.0.0.1/a.wav"}}],"b"]})",
             R"({"input":[[{"type":"text","text":"   "}],"b"]})",
             R"({"input":[[],"b"]})",
         }) {
        f += check(!embeddings::batch(bad_mm), "embeddings rejects unsafe or invalid multimodal parts");
    }

    SupervisorConfig cfg;
    auto& sc = cfg.sidecars.emplace_back();
    sc.id = embeddings::kSidecar;
    sc.engine_host = "0.0.0.0";
    sc.engine_port = 18231;
    const auto local = playground::local_engine(cfg, embeddings::kSidecar);
    f += check(local && local->engine_port == sc.engine_port &&
                   engine_connect_host(*local) == "127.0.0.1", "wildcard maps to loopback");
    sc.enabled = false;
    f += check(!playground::local_engine(cfg, embeddings::kSidecar), "reject disabled sidecars");
    sc.enabled = true;
    sc.engine_host = "192.0.2.1";
    f += check(!playground::local_engine(cfg, embeddings::kSidecar), "reject non-local sidecars");
    return f;
}

int test_engine_bench() {
    using namespace ninfer::supervisor;
    namespace fs       = std::filesystem;
    int f              = 0;
    const fs::path dir = fs::temp_directory_path() / "ninfer_bench_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    std::ofstream(dir / "key.txt", std::ios::binary) << "bench-key\n";

    FakeEngine engine;
    EngineSpec spec;
    spec.engine_host  = "127.0.0.1";
    spec.engine_port  = engine.port;
    spec.api_key_file = (dir / "key.txt").string();
    std::atomic<bool> stopping{false};
    std::atomic<bool> local{true};
    httplib::Server bench;
    add_engine_bench_routes(bench, [spec] { return spec; }, stopping,
                            [&local](const std::string&) { return local.load(); });
    const int port = bench.bind_to_any_port("127.0.0.1");
    std::thread serving([&] { bench.listen_after_bind(); });
    while (!bench.is_running()) { std::this_thread::sleep_for(std::chrono::milliseconds(10)); }

    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(std::chrono::seconds(20));
    const auto status_of = [](const httplib::Result& r) { return r ? r->status : -1; };
    const auto body_of   = [](const httplib::Result& r) { return r ? r->body : std::string(); };
    const httplib::Headers control{{"X-NInfer-Supervisor", "1"}};

    auto bare = client.Get("/api/engine/v1/models");
    f += check(status_of(bare) == 403, "the bench needs the supervisor control header");
    auto models = client.Get("/api/engine/v1/models?x=1",
                             httplib::Headers{{"X-NInfer-Supervisor", "1"},
                                              {"Authorization", "Bearer page-key"},
                                              {"Cookie", "a=b"}});
    const auto echoed = nlohmann::json::parse(body_of(models), nullptr, false);
    f += check(status_of(models) == 200 && echoed.is_object() &&
                   echoed.value("auth", "") == "Bearer bench-key" && !echoed.value("cookie", true) &&
                   !echoed.value("control", true) && echoed.value("target", "") == "/v1/models?x=1" &&
                   models->get_header_value("x-request-id") == "req-1",
               "the bench forwards with the supervisor's key and the query intact: " + body_of(models));
    auto outside = client.Get("/api/engine/slots", control);
    f += check(status_of(outside) == 404 && body_of(outside).find("engine routes only") != std::string::npos,
               "the bench refuses paths that are not engine routes");
    auto dotted = client.Get("/api/engine/v1/../admin/vram", control);
    f += check(status_of(dotted) == 404, "the bench refuses dot segments");
    auto quiesce = client.Post("/api/engine/admin/quiesce", control, "{}", "application/json");
    f += check(status_of(quiesce) == 200 && engine.quiesce_called.load(),
               "the bench may call engine admin writes");

    std::string streamed;
    bool opened = false;
    httplib::Request chat;
    chat.method           = "POST";
    chat.path             = "/api/engine/v1/chat/completions";
    chat.body             = "hello";
    chat.headers          = {{"Content-Type", "application/json"}, {"X-NInfer-Supervisor", "1"}};
    chat.content_receiver = [&](const char* data, std::size_t size, std::size_t, std::size_t) {
        streamed.append(data, size);
        if (!opened && streamed.find("data: one hello") != std::string::npos) {
            opened = true;
            engine.release_second.set_value();
        }
        return true;
    };
    auto streamed_result = client.send(chat);
    f += check(status_of(streamed_result) == 200 && opened &&
                   streamed.find("data: two") != std::string::npos &&
                   streamed.find("timeout") == std::string::npos,
               "bench SSE arrives as the engine writes it: " + streamed);

    local = false;
    auto remote = client.Get("/api/engine/v1/models", control);
    f += check(status_of(remote) == 403, "the bench is loopback-only");

    stopping = true;
    bench.stop();
    if (serving.joinable()) { serving.join(); }
    fs::remove_all(dir, ec);
    return f;
}

int test_retired_flag_migration() {
    using namespace ninfer::supervisor;
    namespace fs        = std::filesystem;
    int f               = 0;
    const auto contains = [](const std::vector<std::string>& args, const std::string& token) {
        return std::find(args.begin(), args.end(), token) != args.end();
    };

    // The Flash profile the previous stable launcher wrote at first run.
    std::vector<std::string> stable{"model.ninfer",
                                    "--host",
                                    "127.0.0.1",
                                    "--port",
                                    "8010",
                                    "--model-id",
                                    "flash",
                                    "--max-context",
                                    "16384",
                                    "--kv-capacity",
                                    "32768",
                                    "--max-concurrency",
                                    "2",
                                    "--prefill-chunk",
                                    "2048",
                                    "--desktop-reserve-gib",
                                    "3",
                                    "--kv-dtype",
                                    "fp8",
                                    "--spec",
                                    "mtp",
                                    "--draft-tokens",
                                    "3",
                                    "--request-log-jsonl",
                                    "requests.jsonl",
                                    "--gdn-state-dtype",
                                    "bf16"};
    f += check(!desktop_reserve_launch_mib(stable, -1).has_value(),
               "a line the engine rejects has no launch reserve and does not throw");
    f += check(!desktop_reserve_launch_mib(stable, 4).has_value(),
               "a saved tray reserve does not rescue a rejected line");
    const auto changes = migrate_retired_engine_flags(stable);
    f += check(changes.size() == 3, "each retired flag in the profile is reported");
    f += check(!contains(stable, "--kv-capacity") && !contains(stable, "32768") &&
                   !contains(stable, "--desktop-reserve-gib") &&
                   !contains(stable, "--gdn-state-dtype") && !contains(stable, "bf16"),
               "retired flags leave together with their values");
    f += check(contains(stable, "--context-capacity") && contains(stable, "auto"),
               "token capacity becomes automatic Context capacity");
    f += check(desktop_reserve_launch_mib(stable, -1) == 3072, "the configured reserve survives");
    f += check(stable.front() == "model.ninfer" && contains(stable, "--spec") &&
                   contains(stable, "mtp"),
               "current flags and the artifact are untouched");
    const auto unchanged = stable;
    f += check(migrate_retired_engine_flags(stable).empty() && stable == unchanged,
               "migration is idempotent");

    std::vector<std::string> explicit_capacity{"model.ninfer", "--context-capacity", "8GiB",
                                               "--kv-capacity", "auto"};
    migrate_retired_engine_flags(explicit_capacity);
    f += check(explicit_capacity ==
                   std::vector<std::string>{"model.ninfer", "--context-capacity", "8GiB"},
               "a current capacity wins over the retired one");
    std::vector<std::string> inline_reserve{"model.ninfer", "--desktop-reserve=2GiB",
                                            "--desktop-reserve-gib", "3"};
    migrate_retired_engine_flags(inline_reserve);
    f += check(inline_reserve == std::vector<std::string>{"model.ninfer", "--desktop-reserve=2GiB"},
               "an inline current value also wins");
    std::vector<std::string> both_units{"model.ninfer", "--desktop-reserve-gib", "2",
                                        "--desktop-reserve-mib", "1700"};
    migrate_retired_engine_flags(both_units);
    f += check(both_units == std::vector<std::string>{"model.ninfer", "--desktop-reserve", "2GiB"},
               "two retired spellings of one setting do not duplicate it");
    std::vector<std::string> head{"model.ninfer",    "--spec", "dflash2", "--draft-tokens", "7",
                                  "--lm-head-draft", "--cors"};
    migrate_retired_engine_flags(head);
    f += check(head == std::vector<std::string>{"model.ninfer", "--spec", "dflash2",
                                                "--draft-tokens", "7", "--proposal-head",
                                                "optimized", "--cors"},
               "a retired switch does not consume the next flag");
    // An older 27B preset carried the pre-unified context counts and a Host KV budget in MiB.
    std::vector<std::string> context_counts{"model.ninfer", "--max-private-continuations", "8",
                                            "--max-shared-prefixes", "16", "--host-state-slots",
                                            "8", "--host-kv-mib", "4096", "--cors"};
    f += check(migrate_retired_engine_flags(context_counts).size() == 4,
               "each retired context count is reported");
    f += check(context_counts == std::vector<std::string>{"model.ninfer", "--host-cache-capacity",
                                                          "4096MiB", "--cors"},
               "context counts leave with their values and Host KV becomes Host cache capacity");
    std::vector<std::string> unknown{"model.ninfer", "--not-a-flag", "value"};
    f += check(migrate_retired_engine_flags(unknown).empty() && unknown.size() == 3,
               "unrecognised flags stay for the engine to report");

    for (const auto& entry : kRetiredEngineFlags) {
        std::vector<std::string> args{"model.ninfer",   "--spec", "mtp",
                                      "--draft-tokens", "3",      std::string(entry.flag)};
        if (entry.takes_value) args.emplace_back("64");
        f += check(!desktop_reserve_launch_mib(args, -1).has_value(),
                   "still rejected by the engine parser: " + std::string(entry.flag));
        migrate_retired_engine_flags(args);
        f += check(desktop_reserve_launch_mib(args, -1).has_value(),
                   "replacement accepted by the engine parser: " + std::string(entry.flag));
    }

    const fs::path dir = fs::temp_directory_path() / "ninfer_supervisor_migration_test";
    fs::remove_all(dir);
    fs::create_directories(dir);
    const auto path               = (dir / "supervisor.json").string();
    const nlohmann::json original = {
        {"engine",
         {{"executable", "ninfer-serve.exe"},
          {"args", {"model.ninfer", "--kv-capacity", "32768", "--desktop-reserve-gib", "3"}}}},
        {"models",
         {{{"id", "dense"},
           {"artifact", "dense.ninfer"},
           {"args", {"--lm-head-draft", "--spec", "mtp", "--draft-tokens", "3"}}}}},
        {"active_model", "dense"}};
    {
        std::ofstream out(path, std::ios::binary);
        out << original.dump(2);
    }
    const std::string before  = read_file_text(path);
    auto cfg                  = load_config_json(before);
    cfg.source_path           = path;
    cfg.source_stamp          = config_file_stamp(path);
    const auto config_changes = migrate_retired_flags(cfg);
    f += check(config_changes.size() == 3, "launch line and catalog are both migrated");
    f += check(config_changes.back().starts_with("dense: "), "a catalog change names its entry");
    persist_migrated_config(cfg);
    f += check(read_file_text(path + ".pre-migration") == before, "the backup holds the old file");
    auto reloaded = load_config_json(read_file_text(path));
    f += check(migrate_retired_flags(reloaded).empty(), "the saved file needs no second migration");
    f += check(contains(reloaded.models.at(0).args, "--proposal-head"), "the catalog was saved");
    f += check(cfg.source_stamp == config_file_stamp(path), "the file stamp tracks our own write");
    cfg.engine.args.emplace_back("--cors");
    persist_migrated_config(cfg);
    f += check(read_file_text(path + ".pre-migration") == before,
               "an existing backup is not replaced");
    fs::remove_all(dir);
    return f;
}

// One handler's failure costs its request; the dashboard and the engine it manages stay up.
int test_handler_exception_answers_error() {
    int f = 0;
    httplib::Server server;
    server.Get("/throw", [](const httplib::Request&, httplib::Response&) {
        throw std::runtime_error("handler failure");
    });
    server.Get("/ok", [](const httplib::Request&, httplib::Response& res) {
        res.set_content("ok", "text/plain");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    std::thread thread([&server] { server.listen_after_bind(); });
    server.wait_until_ready();
    httplib::Client client("127.0.0.1", port);
    const auto failed = client.Get("/throw");
    f += check(failed && failed->status == 500, "a throwing handler answers 500");
    const auto ok = client.Get("/ok");
    f += check(ok && ok->status == 200, "the server keeps answering after a throwing handler");
    server.stop();
    thread.join();
    return f;
}

int test_vram_auto_ple_policy() {
    using namespace ninfer::supervisor;
    int f = 0;

    // Default config omits vram_policy.
    SupervisorConfig def;
    def.engine.executable = "ninfer-serve.exe";
    f += check(!config_to_json(def).contains("vram_policy"),
               "default vram_policy is omitted from config_to_json");

    // Non-default vram_policy round-trips through JSON.
    def.vram_policy.enabled            = true;
    def.vram_policy.release_debounce_s = 7;
    def.vram_policy.reclaim_cooldown_s = 90;
    def.vram_policy.reclaim_margin_gib = 3.5;
    const auto reloaded = load_config_json(config_to_json(def).dump());
    f += check(reloaded.vram_policy.enabled && reloaded.vram_policy.release_debounce_s == 7 &&
                   reloaded.vram_policy.reclaim_cooldown_s == 90 &&
                   reloaded.vram_policy.reclaim_margin_gib == 3.5,
               "vram_policy round-trips through config JSON");

    // State machine: disabled never acts.
    constexpr std::uint64_t GiB = 1024ULL * 1024ULL * 1024ULL;
    AutoPleEvictionController ctl;
    AutoPleObservation obs;
    obs.engine_ready   = true;
    obs.supported      = true;
    obs.ple_released   = false;
    obs.ple_held_bytes = 11 * GiB;
    obs.ple_max_bytes  = 11 * GiB;
    obs.reserve_bytes  = 8 * GiB;
    obs.free_bytes     = 4 * GiB;
    f += check(ctl.tick(obs, 1000) == AutoPleAction::None && ctl.state == "disabled",
               "disabled auto-PLE controller does not act");

    // Enabled: requires consecutive ticks >= release_debounce_s.
    VramAutoPlePolicy pol;
    pol.enabled            = true;
    pol.release_debounce_s = 3;
    pol.reclaim_cooldown_s = 2;
    pol.reclaim_margin_gib = 2.0;
    pol.failure_backoff_s  = 10;
    ctl.set_policy(pol);
    f += check(ctl.tick(obs, 2000) == AutoPleAction::None && ctl.pressure_seconds == 1,
               "pressure tick 1 debounces");
    f += check(ctl.tick(obs, 3000) == AutoPleAction::None && ctl.pressure_seconds == 2,
               "pressure tick 2 debounces");
    // Transient relief resets counter.
    obs.free_bytes = 10 * GiB;
    f += check(ctl.tick(obs, 4000) == AutoPleAction::None && ctl.pressure_seconds == 0 &&
                   ctl.state == "idle",
               "transient headroom relief resets pressure debounce");
    // Three consecutive ticks trigger Release.
    obs.free_bytes = 5 * GiB;
    f += check(ctl.tick(obs, 5000) == AutoPleAction::None, "debounce 1/3");
    f += check(ctl.tick(obs, 6000) == AutoPleAction::None, "debounce 2/3");
    f += check(ctl.tick(obs, 7000) == AutoPleAction::Release, "debounce 3/3 triggers Release");

    // Failure enters backoff and suppresses retries until retry_after_ms.
    ctl.record_result(false, "host ram reserve", 7000);
    f += check(ctl.tick(obs, 12000) == AutoPleAction::None && ctl.state == "backoff",
               "failure enters backoff window");
    f += check(ctl.tick(obs, 18000) == AutoPleAction::None && ctl.pressure_seconds == 1,
               "pressure resumes after backoff expires");

    // Manual release is NEVER overridden by auto-reclaim.
    ctl.record_result(true, "", 19000);
    obs.ple_released   = true;
    obs.ple_held_bytes = 0;
    obs.last_reason    = "manual_release";
    obs.free_bytes     = 40 * GiB;
    f += check(ctl.tick(obs, 20000) == AutoPleAction::None && ctl.state == "released_manual",
               "manual release is preserved");
    f += check(ctl.tick(obs, 21000) == AutoPleAction::None && ctl.state == "released_manual",
               "manual release stays preserved across ticks");

    // Auto release waits for ple_max + reserve + margin (11 + 8 + 2 = 21 GiB).
    obs.last_reason = "auto_pressure";
    obs.free_bytes  = 20 * GiB;
    f += check(ctl.tick(obs, 22000) == AutoPleAction::None && ctl.state == "released_auto",
               "auto release does not reclaim below margin");
    obs.free_bytes = 22 * GiB;
    f += check(ctl.tick(obs, 23000) == AutoPleAction::None && ctl.state == "reclaiming_wait",
               "auto reclaim cooldown 1/2");
    f += check(ctl.tick(obs, 24000) == AutoPleAction::Reclaim,
               "auto reclaim cooldown 2/2 triggers Reclaim");

    // HTTP proxy round-trip for /admin/vram/release and /admin/vram/reclaim.
    httplib::Server server;
    std::string seen_path;
    nlohmann::json seen_body;
    server.Post("/admin/vram/release", [&](const httplib::Request& req, httplib::Response& res) {
        seen_path = req.path;
        seen_body = nlohmann::json::parse(req.body, nullptr, false);
        res.set_content(nlohmann::json{{"ok", true}, {"current", "host"}}.dump(), "application/json");
    });
    server.Post("/admin/vram/reclaim", [&](const httplib::Request& req, httplib::Response& res) {
        seen_path = req.path;
        seen_body = nlohmann::json::parse(req.body, nullptr, false);
        res.set_content(nlohmann::json{{"ok", true}, {"current", "device"}}.dump(),
                        "application/json");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    std::thread th([&server] { server.listen_after_bind(); });
    server.wait_until_ready();
    EngineSpec eng;
    eng.engine_host = "127.0.0.1";
    eng.engine_port = port;
    auto r1 = post_engine_vram_transition(eng, true, "auto_pressure");
    f += check(r1.reachable && r1.status == 200 && seen_path == "/admin/vram/release" &&
                   seen_body.value("tier", "") == "ple" &&
                   seen_body.value("reason", "") == "auto_pressure",
               "post_engine_vram_transition release posts /admin/vram/release");
    auto r2 = post_engine_vram_transition(eng, false, "manual_reclaim");
    f += check(r2.reachable && r2.status == 200 && seen_path == "/admin/vram/reclaim" &&
                   seen_body.value("tier", "") == "ple" &&
                   seen_body.value("reason", "") == "manual_reclaim",
               "post_engine_vram_transition reclaim posts /admin/vram/reclaim");
    server.stop();
    th.join();
    return f;
}

int test_sidecars_config_and_lifecycle() {
    using namespace ninfer::supervisor;
    int f = 0;

    // 1. Existing configs without sidecars omit "sidecars" from config_to_json().
    {
        const std::string raw = R"({
            "engine": {"executable": "C:/ninfer/ninfer-serve.exe", "engine_port": 8010},
            "supervisor": {"host": "127.0.0.1", "port": 8099}
        })";
        const auto cfg = load_config_json(raw);
        f += check(cfg.sidecars.empty(), "default config has empty sidecars");
        const auto j = config_to_json(cfg);
        f += check(!j.contains("sidecars"), "empty sidecars omitted from serialized JSON");
    }

    // 2. Full sidecars[] round-trip with all 10 fields.
    {
        const std::string raw = R"({
            "engine": {"executable": "C:/ninfer/ninfer-serve.exe", "engine_port": 8010},
            "supervisor": {"host": "127.0.0.1", "port": 8099, "logs_dir": ""},
            "sidecars": [
                {
                    "id": "embed",
                    "name": "EmbeddingGemma-2",
                    "executable": "C:/ninfer/ninfer-serve.exe",
                    "args": ["C:/models/embeddinggemma2.ninfer", "--port", "8011", "--max-batch-tokens", "8192"],
                    "workdir": "C:/ninfer",
                    "engine_host": "127.0.0.1",
                    "engine_port": 8011,
                    "api_key_file": "C:/ninfer/embed.key",
                    "enabled": true,
                    "auto_start": false
                },
                {
                    "id": "disabled-sidecar",
                    "name": "Disabled Helper",
                    "executable": "",
                    "args": [],
                    "workdir": "",
                    "engine_host": "127.0.0.1",
                    "engine_port": 8012,
                    "api_key_file": "",
                    "enabled": false,
                    "auto_start": false
                }
            ]
        })";
        const auto cfg = load_config_json(raw);
        f += check(cfg.sidecars.size() == 2, "parsed 2 sidecars");
        const auto& s0 = cfg.sidecars[0];
        f += check(s0.id == "embed" && s0.name == "EmbeddingGemma-2" &&
                       s0.executable == "C:/ninfer/ninfer-serve.exe" &&
                       s0.args.size() == 5 && s0.workdir == "C:/ninfer" &&
                       s0.engine_host == "127.0.0.1" && s0.engine_port == 8011 &&
                       s0.api_key_file == "C:/ninfer/embed.key" &&
                       s0.enabled && !s0.auto_start,
                   "sidecar[0] fields parsed faithfully");
        const auto j  = config_to_json(cfg);
        f += check(j.contains("sidecars") && j.at("sidecars").size() == 2,
                   "non-empty sidecars written to JSON");
        const auto rt = load_config_json(j.dump());
        f += check(rt.sidecars.size() == 2 && rt.sidecars[0].id == "embed" &&
                       rt.sidecars[0].engine_port == 8011 && !rt.sidecars[0].auto_start &&
                       !rt.sidecars[1].enabled,
                   "sidecars[] round-trips through config_to_json / load_config_json");

        // Sub-config derivation
        const auto sub = make_sidecar_supervisor_config(cfg, s0);
        f += check(sub.engine.engine_port == 8011 && sub.engine.executable == s0.executable &&
                       !sub.engine.unmanaged,
                   "make_sidecar_supervisor_config maps enabled sidecar");
        const auto sub_disabled = make_sidecar_supervisor_config(cfg, cfg.sidecars[1]);
        f += check(sub_disabled.engine.unmanaged,
                   "disabled sidecar maps to unmanaged EngineChild");

        // SidecarManager lifecycle & control logic (auto_start=false does not spawn a process)
        namespace fs       = std::filesystem;
        const fs::path dir = fs::temp_directory_path() / "ninfer_sidecar_test_logs";
        std::error_code ec;
        fs::remove_all(dir, ec);
        auto mgr_cfg     = cfg;
        mgr_cfg.logs_dir = dir.string();
        {
            SidecarManager mgr(mgr_cfg);
            f += check(!mgr.empty(), "SidecarManager reports non-empty");
            const auto st = mgr.status_json();
            f += check(st.is_array() && st.size() == 2 &&
                           st[0].at("id") == "embed" && st[0].at("state") == "Stopped" &&
                           st[0].at("port") == 8011 && st[1].at("state") == "Disabled",
                       "SidecarManager status_json reflects Stopped & Disabled states");
            f += check(mgr.control("missing", "start").status == 404,
                       "unknown sidecar id returns 404");
            f += check(mgr.control("embed", "bogus").status == 400,
                       "unknown sidecar action returns 400");
            f += check(mgr.control("disabled-sidecar", "start").status == 409,
                       "disabled sidecar rejects start with 409");
            f += check(mgr.control("embed", "stop").status == 200,
                       "stop on stopped enabled sidecar succeeds");
            mgr.start_all();
            mgr.stop_all();
        }
        fs::remove_all(dir, ec);
    }

    // 3. Validation failures: duplicate id, port conflict, missing executable on enabled sidecar.
    auto expect_invalid = [&](const std::string& json, const char* label) {
        bool threw = false;
        try {
            (void)load_config_json(json);
        } catch (const std::invalid_argument&) { threw = true; }
        f += check(threw, label);
    };
    expect_invalid(R"({
        "engine": {"executable": "e.exe", "engine_port": 8010},
        "supervisor": {"port": 8099},
        "sidecars": [{"id": "a", "executable": "e.exe", "engine_port": 8010}]
    })",
                   "sidecar colliding with main engine_port rejected");
    expect_invalid(R"({
        "engine": {"executable": "e.exe", "engine_port": 8010},
        "supervisor": {"port": 8099},
        "sidecars": [
            {"id": "dup", "executable": "e.exe", "engine_port": 8011},
            {"id": "dup", "executable": "e.exe", "engine_port": 8012}
        ]
    })",
                   "duplicate sidecar id rejected");
    expect_invalid(R"({
        "engine": {"executable": "e.exe", "engine_port": 8010},
        "supervisor": {"port": 8099},
        "sidecars": [{"id": "no-exe", "executable": "", "engine_port": 8011, "enabled": true}]
    })",
                   "enabled managed sidecar without executable rejected");
    expect_invalid(R"({
        "engine": {"executable": "e.exe", "engine_port": 8010},
        "supervisor": {"port": 8099},
        "sidecars": [{"id": ".", "executable": "e.exe", "engine_port": 8011}]
    })",
                   "sidecar id '.' rejected");
    expect_invalid(R"({
        "engine": {"executable": "e.exe", "engine_port": 8010},
        "supervisor": {"port": 8099},
        "sidecars": [{"id": "..", "executable": "e.exe", "engine_port": 8011}]
    })",
                   "sidecar id '..' rejected");
    expect_invalid(R"({
        "engine": {"executable": "e.exe", "engine_port": 8010},
        "supervisor": {"port": 8099},
        "sidecars": [{"id": "../escape", "executable": "e.exe", "engine_port": 8011}]
    })",
                   "sidecar id '../escape' rejected");
    expect_invalid(R"({
        "engine": {"executable": "e.exe", "engine_port": 8010},
        "supervisor": {"port": 8099},
        "sidecars": [{"id": "a..b", "executable": "e.exe", "engine_port": 8011}]
    })",
                   "sidecar id containing '..' rejected");
    expect_invalid(R"({
        "engine": {"executable": "e.exe", "engine_port": 8010},
        "supervisor": {"port": 8099},
        "sidecars": [{"id": "embed", "executable": "e.exe", "engine_port": 8099}]
    })",
                   "sidecar colliding with supervisor port rejected");
    expect_invalid(R"({
        "engine": {"executable": "e.exe", "engine_port": 8010},
        "supervisor": {"port": 8099},
        "frontends": [{"name": "UI", "dir": "C:/ui", "port": 8011}],
        "sidecars": [{"id": "embed", "executable": "e.exe", "engine_port": 8011}]
    })",
                   "sidecar colliding with frontend port rejected");

    // Direct validate_sidecars check matching DashboardServer::apply_config & apply_frontends
    {
        SidecarSpec sc;
        sc.id          = "embed";
        sc.executable  = "e.exe";
        sc.engine_port = 8011;
        sc.enabled     = true;
        FrontendSpec fe{.name = "UI", .dir = "C:/ui", .port = 8011};
        bool fe_conflict = false;
        try {
            validate_sidecars({sc}, 8099, 8010, {fe}, false);
        } catch (const std::invalid_argument&) { fe_conflict = true; }
        f += check(fe_conflict, "validate_sidecars rejects frontend port collision");

        bool eng_conflict = false;
        try {
            validate_sidecars({sc}, 8099, 8011, {}, false);
        } catch (const std::invalid_argument&) { eng_conflict = true; }
        f += check(eng_conflict, "validate_sidecars rejects edited engine port collision");

        bool sup_conflict = false;
        try {
            validate_sidecars({sc}, 8011, 8010, {}, false);
        } catch (const std::invalid_argument&) { sup_conflict = true; }
        f += check(sup_conflict, "validate_sidecars rejects edited supervisor port collision");
    }

    // 4. Tray command IDs for sidecars
    {
        const auto d_start   = decode_tray_command(tray_cmd_sidecar_start(2));
        const auto d_stop    = decode_tray_command(tray_cmd_sidecar_stop(2));
        const auto d_restart = decode_tray_command(tray_cmd_sidecar_restart(2));
        f += check(d_start.action == TrayAction::SidecarStart && d_start.value == 2 &&
                       d_stop.action == TrayAction::SidecarStop && d_stop.value == 2 &&
                       d_restart.action == TrayAction::SidecarRestart && d_restart.value == 2,
                   "sidecar tray command IDs round-trip cleanly");
    }

    return f;
}

int test_sidecar_metrics_parsing_and_rates() {
    using namespace ninfer::supervisor;
    int f = 0;

    // 1. Parse real embeddinggemma-2 Prometheus exposition.
    const std::string sample_prom =
        "# HELP ninfer_engine_ready Whether Engine can accept work.\n"
        "# TYPE ninfer_engine_ready gauge\n"
        "ninfer_engine_ready 1\n"
        "ninfer_server_start_time_seconds 1796945657.5\n"
        "ninfer_model_info{model_name=\"embeddinggemma-2\",speculative_backend=\"none\"} 1\n"
        "ninfer_max_context_tokens 8192\n"
        "ninfer_prompt_tokens_total 384\n"
        "ninfer_generation_tokens_total 0\n"
        "ninfer_requests_running 2\n"
        "ninfer_requests_waiting 1\n"
        "ninfer_rank_compute_units_total{rank=\"0\",node=\"0\",path=\"graph\"} 18\n"
        "ninfer_rank_compute_units_total{rank=\"0\",node=\"0\",path=\"eager\"} 2\n"
        "ninfer_memory_allocation_bytes{rank=\"0\",node=\"0\",resource=\"weights\",location=\"device\"} 542011140\n"
        "ninfer_memory_allocation_bytes{rank=\"0\",node=\"0\",resource=\"workspace\",location=\"device\"} 328681216\n"
        "ninfer_memory_allocation_bytes{rank=\"0\",node=\"0\",resource=\"io\",location=\"host_pinned\"} 1246220\n"
        "ninfer_engine_requests_total{outcome=\"submitted\"} 20\n"
        "ninfer_engine_requests_total{outcome=\"completed\"} 18\n"
        "ninfer_engine_requests_total{outcome=\"failed\"} 1\n"
        "ninfer_engine_requests_total{outcome=\"cancelled\"} 1\n";

    const auto s0 = parse_sidecar_metrics(sample_prom);
    f += check(s0.valid, "sidecar metrics parsed as valid");
    f += check(s0.model_id == "embeddinggemma-2", "sidecar model_id parsed");
    f += check(s0.max_context_tokens == 8192, "sidecar max_context_tokens parsed");
    f += check(s0.prompt_tokens_total == 384 && s0.generation_tokens_total == 0,
               "sidecar prompt/gen tokens parsed");
    f += check(s0.requests_submitted == 20 && s0.requests_completed == 18 &&
                   s0.requests_failed == 1 && s0.requests_cancelled == 1,
               "sidecar request outcomes parsed");
    f += check(s0.requests_running == 2 && s0.requests_waiting == 1,
               "sidecar running/waiting gauges parsed");
    f += check(s0.compute_units_graph == 18 && s0.compute_units_eager == 2,
               "sidecar graph/eager compute units parsed");
    f += check(s0.weights_bytes == 542011140 && s0.workspace_bytes == 328681216 &&
                   s0.device_bytes == 542011140ULL + 328681216ULL,
               "sidecar device_bytes sums only location=device allocations");

    // 2. Rate tracker: baseline -> burst -> idle -> restart safety -> window prune -> unreachable.
    SidecarStatsTracker tracker;
    const std::int64_t t0 = 1'000'000;
    tracker.observe(t0, s0);
    f += check(tracker.available() && tracker.tok_s() == 0.0 && tracker.series_size() == 0,
               "first observation sets baseline without emitting a rate point");

    auto s1 = s0;
    s1.prompt_tokens_total += 2500;
    s1.requests_completed += 5;
    tracker.observe(t0 + 1000, s1);
    f += check(std::fabs(tracker.tok_s() - 2500.0) < 1e-6 &&
                   std::fabs(tracker.req_s() - 5.0) < 1e-6 && tracker.series_size() == 1,
               "1s delta computes exact tok/s and req/s and appends burst point");

    // Idle poll: live rate returns to 0 without pushing zero into sparse series.
    tracker.observe(t0 + 2000, s1);
    f += check(tracker.tok_s() == 0.0 && tracker.req_s() == 0.0 && tracker.series_size() == 1,
               "idle poll zeroes live rates without polluting sparse series");

    // Sidecar restart with lower counters & new start timestamp must not emit bogus spikes.
    auto s_restart = s0;
    s_restart.server_start_time_s = 1796949999.0;
    s_restart.prompt_tokens_total = 100;
    s_restart.requests_completed  = 1;
    tracker.observe(t0 + 3000, s_restart);
    f += check(tracker.tok_s() == 0.0 && tracker.req_s() == 0.0 && tracker.series_size() == 0,
               "restart drops stale history and resets counter baseline without a spike");

    // After restart, next positive delta works normally.
    auto s_after = s_restart;
    s_after.prompt_tokens_total = 600;
    s_after.requests_completed  = 3;
    tracker.observe(t0 + 4000, s_after);
    f += check(std::fabs(tracker.tok_s() - 500.0) < 1e-6 &&
                   std::fabs(tracker.req_s() - 2.0) < 1e-6 && tracker.series_size() == 1,
               "deltas recover cleanly after sidecar restart");

    // Window pruning (> 11 minutes later drops old peak).
    tracker.observe(t0 + SidecarStatsTracker::kWindowMs + 10'000, s_after);
    f += check(tracker.series_size() == 0 && tracker.peak_tok_s() == 0.0,
               "points older than 11 min window are pruned");

    // Unreachable zeroes live gauges and marks available=false.
    tracker.note_unreachable(t0 + SidecarStatsTracker::kWindowMs + 11'000);
    const auto unreach_j = tracker.to_json(t0 + SidecarStatsTracker::kWindowMs + 11'000);
    f += check(!unreach_j.at("available").get<bool>() &&
                   unreach_j.at("requests_running").get<std::uint64_t>() == 0 &&
                   unreach_j.at("tok_s").get<double>() == 0.0,
               "unreachable sidecar clears live availability and running gauges");

    auto ocr = parse_sidecar_metrics(
        "ninfer_max_concurrency 12\n"
        "ninfer_request_duration_seconds_sum 3.5\n"
        "ninfer_request_duration_seconds_count 2\n"
        "ninfer_time_to_first_token_seconds_sum 0.4\n"
        "ninfer_time_to_first_token_seconds_count 2\n"
        "ninfer_engine_requests_total{outcome=\"completed\"} 2\n"
        "ninfer_requests_total{outcome=\"completed\"} 14\n"
        "ninfer_prompt_tokens_total 1200\nninfer_generation_tokens_total 350\n");
    SidecarStatsTracker stream;
    stream.observe(t0, ocr);
    ocr.requests_completed += 2;
    ocr.prompt_tokens_total += 400;
    ocr.generation_tokens_total += 250;
    stream.observe(t0 + 2000, ocr);
    const auto live = stream.to_json(t0 + 2000);
    f += check(live.at("mean_latency_ms") == 1750 && live.at("mean_ttft_ms") == 200 &&
               live.at("max_concurrency") == 12 && live.at("requests_completed") == 4 &&
               live.at("series").at("gen_tok_s").at(0) == 125 &&
               live.at("series").at("prompt_tok_s").at(0) == 200 &&
               live.at("series").at("tok_s").at(0) == 325 && live.at("req_s") == 1,
               "generation rates split input and output with independent engine counters");
    stream.note_unreachable(t0 + 3000);
    ocr.requests_completed += 10;
    stream.observe(t0 + 5000, ocr);
    f += check(stream.req_s() == 0 && stream.series_size() == 1 &&
               unreach_j.at("mean_latency_ms").is_null(),
               "a missed scrape cannot create a burst and unavailable latency stays unknown");

    // 3. Live loopback poll via SidecarManager in monitor_only mode.
    httplib::Server mock;
    std::atomic<std::uint64_t> scrape_n{0};
    mock.Get("/health", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(R"({"status":"ok","model":"loaded"})", "application/json");
    });
    mock.Get("/metrics", [&scrape_n](const httplib::Request&, httplib::Response& res) {
        const std::uint64_t n = ++scrape_n;
        const std::string body =
            "ninfer_engine_ready 1\n"
            "ninfer_server_start_time_seconds 1700000000.0\n"
            "ninfer_model_info{model_name=\"mock-embed\"} 1\n"
            "ninfer_max_context_tokens 4096\n"
            "ninfer_prompt_tokens_total " + std::to_string(n * 1000) + "\n"
            "ninfer_engine_requests_total{outcome=\"completed\"} " + std::to_string(n * 4) + "\n"
            "ninfer_rank_compute_units_total{rank=\"0\",node=\"0\",path=\"graph\"} " + std::to_string(n * 4) + "\n"
            "ninfer_memory_allocation_bytes{rank=\"0\",node=\"0\",resource=\"weights\",location=\"device\"} 1048576\n";
        res.set_content(body, "text/plain");
    });
    const int port = mock.bind_to_any_port("127.0.0.1");
    std::thread mock_thread([&mock] { mock.listen_after_bind(); });

    SupervisorConfig cfg;
    cfg.monitor_only = true;
    SidecarSpec spec;
    spec.id          = "mock-embed";
    spec.name        = "Mock Embed";
    spec.engine_host = "127.0.0.1";
    spec.engine_port = port;
    spec.enabled     = true;
    cfg.sidecars.push_back(spec);

    {
        SidecarManager mgr(cfg);
        mgr.start_all();
        nlohmann::json st;
        for (int i = 0; i < 40; ++i) {
            st = mgr.status_json();
            if (st.is_array() && st.size() == 1 && st[0].contains("stats") &&
                st[0]["stats"].value("available", false) &&
                st[0]["stats"].value("tok_s", 0.0) > 0.0) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        mgr.stop_all();
        const bool ok_live = st.is_array() && st.size() == 1 && st[0].contains("stats") &&
                             st[0]["stats"].value("available", false) &&
                             st[0]["stats"].value("model_id", "") == "mock-embed" &&
                             st[0]["stats"].value("device_bytes", std::uint64_t{0}) == 1048576ULL &&
                             st[0]["stats"].value("tok_s", 0.0) > 0.0 &&
                             st[0]["stats"].value("req_s", 0.0) > 0.0 &&
                             !st[0]["stats"]["series"]["t_ms"].empty();
        f += check(ok_live, "SidecarManager live health_loop scrapes /metrics and emits live stats");
    }

    mock.stop();
    if (mock_thread.joinable()) { mock_thread.join(); }
    return f;
}

// Hold an inheritable pipe open exactly as a concurrent engine launch would.
// A long-lived sibling must not keep that pipe writable after its owner exits.
int test_child_pipe_isolation(const char* executable) {
    using namespace ninfer::supervisor;
    SupervisorConfig cfg;
    cfg.engine.executable = std::filesystem::absolute(executable).string();
    cfg.engine.args = {"--test-supervisor-child"};
    cfg.logs_dir = std::filesystem::temp_directory_path().string();
#ifdef _WIN32
    const auto log = "ninfer-child-" + std::to_string(GetCurrentProcessId()) + ".log";
    EngineChild child(cfg, log);
    SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE reader{}, writer{};
    if (!CreatePipe(&reader, &writer, &sa, 0)) { return fail("create adjacent log pipe"); }
    std::thread worker([&] { child.run_loop(); });
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!child.status().ready && std::chrono::steady_clock::now() < end) {
        Sleep(10);
    }
    CloseHandle(writer);
    const bool closed = !PeekNamedPipe(reader, nullptr, 0, nullptr, nullptr, nullptr) &&
                        GetLastError() == ERROR_BROKEN_PIPE;
    CloseHandle(reader);
#else
    const auto log = "ninfer-child-" + std::to_string(getpid()) + ".log";
    EngineChild child(cfg, log);
    int fds[2]{-1, -1};
    if (pipe(fds) != 0) { return fail("create adjacent log pipe"); }
    std::thread worker([&] { child.run_loop(); });
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!child.status().ready && std::chrono::steady_clock::now() < end) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    close(fds[1]);
    fcntl(fds[0], F_SETFL, O_NONBLOCK);
    char byte = 0;
    const ssize_t n = read(fds[0], &byte, 1);
    const bool closed = (n == 0);
    close(fds[0]);
#endif
    const auto status = child.status();
    child.request_quit();
    child.stop();
    worker.join();
    std::error_code ec;
    std::filesystem::remove(std::filesystem::path(cfg.logs_dir) / log, ec);
    return check(status.ready && status.pid, "child can write its own startup log") +
           check(closed, "a live sibling must not block EOF on a stopped engine's log pipe");
}

int test_gpu_adapter_selection() {
    using namespace ninfer::supervisor;
    constexpr std::uint64_t mib = 1024ULL * 1024ULL;
    constexpr std::uint64_t gib = 1024ULL * mib;
    int f                       = 0;

    // 1. Intel Arc Pro B70 workstation (including duplicate virtual-display LUID and WARP software adapter).
    const std::vector<GpuAdapterCandidate> b70_host{
        {kGpuVendorIntel, 0xE223, 32558 * mib, false, "Intel(R) Arc(TM) Pro B70 Graphics"},
        {kGpuVendorIntel, 0xE223, 32558 * mib, false, "Intel(R) Arc(TM) Pro B70 Graphics"},
        {0x1414, 0x008C, 0, true, "Microsoft Basic Render Driver"},
    };
    f += check(select_gpu_adapter(b70_host, 0) == std::optional<std::size_t>{0},
               "Arc Pro B70 host selects primary discrete Intel adapter at device 0");
    f += check(select_gpu_adapter(b70_host, 1) == std::optional<std::size_t>{1},
               "Arc Pro B70 host preserves DXGI order for equal-VRAM second adapter");
    f += check(!select_gpu_adapter(b70_host, 2).has_value(),
               "software adapter is never selected");
    f += check(!select_gpu_adapter(b70_host, -1).has_value(),
               "negative device index is rejected");

    // 2. Intel iGPU + Intel Arc Pro B70: discrete B70 wins over iGPU even if iGPU is enumerated first.
    const std::vector<GpuAdapterCandidate> intel_hybrid{
        {kGpuVendorIntel, 0x4680, 128 * mib, false, "Intel(R) UHD Graphics 770"},
        {kGpuVendorIntel, 0xE223, 32558 * mib, false, "Intel(R) Arc(TM) Pro B70 Graphics"},
        {0x1414, 0x008C, 0, true, "Microsoft Basic Render Driver"},
    };
    f += check(select_gpu_adapter(intel_hybrid, 0) == std::optional<std::size_t>{1},
               "discrete Intel Arc B70 is preferred over integrated Intel GPU");
    f += check(!select_gpu_adapter(intel_hybrid, 1).has_value(),
               "integrated Intel GPU is excluded when discrete Intel GPU exists");

    // 3. Two discrete Intel GPUs of different VRAM: highest VRAM wins for device 0.
    const std::vector<GpuAdapterCandidate> intel_mixed_discrete{
        {kGpuVendorIntel, 0x56A5, 6 * gib, false, "Intel(R) Arc(TM) A380 Graphics"},
        {kGpuVendorIntel, 0xE223, 32558 * mib, false, "Intel(R) Arc(TM) Pro B70 Graphics"},
    };
    f += check(select_gpu_adapter(intel_mixed_discrete, 0) == std::optional<std::size_t>{1} &&
                   select_gpu_adapter(intel_mixed_discrete, 1) == std::optional<std::size_t>{0},
               "higher-VRAM discrete Intel card is preferred ahead of smaller discrete card");

    // 4. Intel integrated-only host falls back cleanly to the hardware iGPU.
    const std::vector<GpuAdapterCandidate> intel_igpu_only{
        {0x1414, 0x008C, 0, true, "Microsoft Basic Render Driver"},
        {kGpuVendorIntel, 0x7D55, 128 * mib, false, "Intel(R) Arc(TM) Graphics"},
    };
    f += check(select_gpu_adapter(intel_igpu_only, 0) == std::optional<std::size_t>{1},
               "Intel integrated-only host still selects hardware iGPU");

    // 5. Existing NVIDIA semantics stay 100% intact, including Intel iGPU + NVIDIA and multi-NVIDIA.
    const std::vector<GpuAdapterCandidate> nvidia_with_igpu{
        {kGpuVendorIntel, 0x4680, 128 * mib, false, "Intel(R) UHD Graphics 770"},
        {kGpuVendorNvidia, 0x2B85, 32 * gib, false, "NVIDIA GeForce RTX 5090"},
        {kGpuVendorNvidia, 0x2BB1, 96 * gib, false, "NVIDIA RTX PRO 6000 Blackwell"},
    };
    f += check(select_gpu_adapter(nvidia_with_igpu, 0) == std::optional<std::size_t>{1},
               "NVIDIA device 0 preserves DXGI enumeration order even with Intel iGPU present");
    f += check(select_gpu_adapter(nvidia_with_igpu, 1) == std::optional<std::size_t>{2},
               "NVIDIA device 1 preserves exact DXGI enumeration order");
    f += check(!select_gpu_adapter(nvidia_with_igpu, 2).has_value(),
               "NVIDIA out-of-range index never silently falls onto Intel iGPU");

    // 6. Dual discrete vendor workstation with explicit vendor override.
    const std::vector<GpuAdapterCandidate> dual_vendor{
        {kGpuVendorNvidia, 0x2B85, 32 * gib, false, "NVIDIA GeForce RTX 5090"},
        {kGpuVendorIntel, 0xE223, 32558 * mib, false, "Intel(R) Arc(TM) Pro B70 Graphics"},
    };
    f += check(select_gpu_adapter(dual_vendor, 0) == std::optional<std::size_t>{0},
               "auto keeps NVIDIA default on dual-vendor NVIDIA+Intel machine");
    f += check(select_gpu_adapter(dual_vendor, 0, kGpuVendorIntel) == std::optional<std::size_t>{1},
               "explicit Intel vendor filter binds Arc Pro B70 on dual-vendor machine");
    f += check(select_gpu_adapter(dual_vendor, 0, kGpuVendorNvidia) == std::optional<std::size_t>{0},
               "explicit NVIDIA vendor filter binds NVIDIA on dual-vendor machine");
    f += check(!select_gpu_adapter(b70_host, 0, kGpuVendorNvidia).has_value(),
               "explicit NVIDIA filter returns none on Intel-only host");

    return f;
}

int test_device_memory_backend_routing() {
    using namespace ninfer::supervisor;
    constexpr std::uint64_t gib = 1024ULL * 1024ULL * 1024ULL;
    int f                       = 0;

    // Backend selection and nvidia-smi guard.
    f += check(choose_device_memory_backend(kGpuVendorIntel, true) == DeviceMemoryBackend::LevelZero,
               "Intel DXGI adapter routes to Level Zero");
    f += check(!should_try_nvidia_smi(kGpuVendorIntel, true),
               "Intel DXGI adapter never invokes nvidia-smi");
    f += check(choose_device_memory_backend(kGpuVendorNvidia, true) == DeviceMemoryBackend::Nvml,
               "NVIDIA DXGI adapter routes to NVML");
    f += check(should_try_nvidia_smi(kGpuVendorNvidia, true),
               "NVIDIA DXGI adapter permits nvidia-smi fallback when NVML cannot load");
    f += check(!should_try_nvidia_smi(0, false, 0),
               "missing DXGI adapter in auto mode does not spam nvidia-smi");
    f += check(!should_try_nvidia_smi(kGpuVendorNvidia, true, kGpuVendorIntel),
               "explicit Intel override never invokes nvidia-smi");
    f += check(choose_device_memory_backend(kGpuVendorNvidia, true, kGpuVendorIntel) ==
                   DeviceMemoryBackend::LevelZero,
               "explicit Intel override selects Level Zero");
    f += check(should_try_nvidia_smi(0, false, kGpuVendorNvidia),
               "explicit NVIDIA override permits nvidia-smi fallback");
    f += check(choose_device_memory_backend(0x1002, true) == DeviceMemoryBackend::WddmPdh,
               "other hardware DXGI vendor routes to WDDM PDH fallback");

    // Display name preference: marketing DXGI name replaces generic Intel Level Zero name.
    f += check(prefer_gpu_display_name("Intel(R) Graphics [0xe223]",
                                       "Intel(R) Arc(TM) Pro B70 Graphics") ==
                   "Intel(R) Arc(TM) Pro B70 Graphics",
               "generic Intel Level Zero name yields to DXGI marketing name");
    f += check(prefer_gpu_display_name("", "Intel(R) Arc(TM) Pro B70 Graphics") ==
                   "Intel(R) Arc(TM) Pro B70 Graphics",
               "empty telemetry name falls back to DXGI name");
    f += check(prefer_gpu_display_name("NVIDIA GeForce RTX 5090", "NVIDIA GeForce RTX 5090") ==
                   "NVIDIA GeForce RTX 5090",
               "NVML device name is preserved");
    f += check(prefer_gpu_display_name("Intel(R) Graphics [0xe223]", "") ==
                   "Intel(R) Graphics [0xe223]",
               "Linux without DXGI keeps Level Zero device name");

    // Level Zero memory module aggregation.
    std::uint64_t total = 0, free_b = 0;
    f += check(aggregate_level_zero_memory(
                   {{true, false, 32 * gib, 32558ULL << 20, 31138ULL << 20},
                    {false, false, 64 * gib, 64 * gib, 40 * gib}},
                   total, free_b) &&
                   total == (32558ULL << 20) && free_b == (31138ULL << 20),
               "system memory modules are ignored while device-local VRAM is summed");
    // Multi-tile card reporting both root and subdevice modules must not double count.
    f += check(aggregate_level_zero_memory(
                   {{true, false, 32 * gib, 32 * gib, 20 * gib},
                    {true, true, 16 * gib, 16 * gib, 10 * gib},
                    {true, true, 16 * gib, 16 * gib, 10 * gib}},
                   total, free_b) &&
                   total == 32 * gib && free_b == 20 * gib,
               "root + subdevice Level Zero modules are not double counted");
    // Subdevice-only modules sum together cleanly, and size==0 falls back to physicalSize.
    f += check(aggregate_level_zero_memory(
                   {{true, true, 16 * gib, 0, 12 * gib},
                    {true, true, 16 * gib, 16 * gib, 18 * gib}},
                   total, free_b) &&
                   total == 32 * gib && free_b == 28 * gib,
               "subdevice-only modules sum and clamp free <= total");
    f += check(!aggregate_level_zero_memory({{false, false, 64 * gib, 64 * gib, 32 * gib}},
                                            total, free_b),
               "system-only Level Zero modules report no device-local VRAM");

    return f;
}

int test_gpu_vendor_config() {
    using namespace ninfer::supervisor;
    int f = 0;
    f += check(parse_gpu_vendor_filter("") == std::optional<std::uint32_t>{0} &&
                   parse_gpu_vendor_filter("AUTO") == std::optional<std::uint32_t>{0} &&
                   parse_gpu_vendor_filter("Intel") == std::optional<std::uint32_t>{kGpuVendorIntel} &&
                   parse_gpu_vendor_filter("nvidia") == std::optional<std::uint32_t>{kGpuVendorNvidia} &&
                   !parse_gpu_vendor_filter("tpu").has_value(),
               "gpu_vendor filter parsing handles auto, intel, nvidia, and rejects invalid");

    const auto def_cfg = load_config_json(
        R"({"engine":{"executable":"x"},"supervisor":{"host":"127.0.0.1"}})");
    f += check(def_cfg.engine.gpu_vendor.empty() &&
                   !config_to_json(def_cfg).at("engine").contains("gpu_vendor"),
               "omitted gpu_vendor stays omitted on save");

    const auto intel_cfg = load_config_json(
        R"({"engine":{"executable":"x","gpu_vendor":"Intel"},"supervisor":{"host":"127.0.0.1"}})");
    f += check(intel_cfg.engine.gpu_vendor == "intel" &&
                   config_to_json(intel_cfg).at("engine").at("gpu_vendor") == "intel",
               "explicit intel gpu_vendor normalizes and round-trips");

    bool rejected = false;
    try {
        (void)load_config_json(
            R"({"engine":{"executable":"x","gpu_vendor":"bogus"},"supervisor":{"host":"127.0.0.1"}})");
    } catch (const std::invalid_argument&) { rejected = true; }
    f += check(rejected, "invalid gpu_vendor in config JSON is rejected");
    return f;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--test-supervisor-child") {
        std::cerr << "server status=ready\n" << std::flush;
        std::this_thread::sleep_for(std::chrono::seconds(15));
        return 0;
    }
    int failures = 0;
    failures += test_child_pipe_isolation(argv[0]);
    failures += test_retired_flag_migration();
    failures += test_reserve_budget_with_planned_capacity();
    failures += test_context_plan_from_server_start();
    failures += test_settings_flags_are_engine_flags();
    failures += test_handler_exception_answers_error();
    failures += test_client_activity_causes();
    failures += test_loopback();
    failures += test_engine_probe_destination();
    failures += test_crash_loop();
    failures += test_backoff();
    failures += test_config_bind();
    failures += test_host_header();
    failures += test_nvidia_csv();
    failures += test_gpu_adapter_selection();
    failures += test_device_memory_backend_routing();
    failures += test_gpu_vendor_config();
    failures += test_context_line();
    failures += test_monitor_only_config();
    failures += test_insights_honesty();
    failures += test_insights_prefix();
    failures += test_insights_prefix_collapse();
    failures += test_insights_prefix_collapse_run_boundary();
    failures += test_request_log_tail();
    failures += test_request_log_tail_window_and_budget();
    failures += test_request_log_fold_follows_growth();
    failures += test_insights_speculative();
    failures += test_insights_capacity();
    failures += test_admin_vram_markers();
    failures += test_insights_pinned_tier();
    failures += test_jsonl_event_key();
    failures += test_series_persist();
    failures += test_series_ring();
    failures += test_throughput_ring_reset();
    failures += test_health_threshold();
    failures += test_with_desktop_reserve();
    failures += test_model_reserve_budget();
    failures += test_engine_param_round_trip();
    failures += test_artifact_headers();
    failures += test_engine_param_validation();
    failures += test_context_limits();
    failures += test_muse_glimmer_rules();
    failures += test_inkling_rules();
    failures += test_redact_engine_args();
    failures += test_engine_endpoint_sync();
    failures += test_with_request_log();
    failures += test_with_idle_unload();
    failures += test_with_api_key_file();
    failures += test_tray_command_ids();
    failures += test_classify_engine_line();
    failures += test_process_scoped_error();
    failures += test_format_halt_notice();
    failures += test_model_label();
    failures += test_single_instance_name();
    failures += test_run_at_login_command();
    failures += test_tray_prefs();
    failures += test_frontend_config();
    failures += test_frontend_routing();
    failures += test_frontend_proxy();
    failures += test_engine_bench();
    failures += test_embeddings_playground();
    failures += test_frontends_request();
    failures += test_frontend_host_apply();
    failures += test_vram_auto_ple_policy();
    failures += test_sidecars_config_and_lifecycle();
    failures += test_sidecar_metrics_parsing_and_rates();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
