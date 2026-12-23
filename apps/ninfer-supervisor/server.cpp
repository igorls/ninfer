#include "server.hpp"
#include "engine_proxy.hpp"
#include "insights.hpp"
#include "product/config/quantity.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#endif

#include "listen_socket.hpp"

#include "embeddings_proxy.hpp"
#include "ocr_proxy.hpp"

#include <chrono>
#include <cstdio>
#include <iostream>
#include <thread>

namespace ninfer::supervisor {
namespace {

const char* state_name(EngineState s) {
    switch (s) {
    case EngineState::Stopped: return "Stopped";
    case EngineState::Starting: return "Starting";
    case EngineState::Running: return "Running";
    case EngineState::Stopping: return "Stopping";
    case EngineState::BackingOff: return "BackingOff";
    case EngineState::Halted: return "Halted";
    }
    return "?";
}

std::int64_t now_unix_s() {
    using namespace std::chrono;
    return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

} // namespace

DashboardServer::DashboardServer(SupervisorConfig cfg, EngineChild& child, Collector& collector)
    : cfg_(std::move(cfg)), child_(child), collector_(collector), server_(std::make_unique<httplib::Server>()) {}

DashboardServer::~DashboardServer() { stop(); }

bool DashboardServer::control_allowed(const std::string& remote) const {
    return is_loopback_peer(remote);
}

namespace {

const char* param_kind_name(ParamKind kind) noexcept {
    switch (kind) {
    case ParamKind::Int: return "int";
    case ParamKind::Text:
    case ParamKind::Decimal:
    case ParamKind::Capacity:
    case ParamKind::Duration:
    case ParamKind::IntOrNone: return "text";
    case ParamKind::Enum: return "enum";
    case ParamKind::Flag: return "flag";
    case ParamKind::CapacityOrAuto: return "capacity_or_auto";
    }
    return "text";
}

} // namespace

nlohmann::json DashboardServer::config_json() const {
    const ParsedEngineArgs parsed = parse_engine_args(cfg_.engine.args);
    const std::string identity = artifact_model_identity(parsed.artifact);
    const ArtifactPositionLimits positions = artifact_position_limits(parsed.artifact);

    // The form's field list comes from the engine parameter table, so a knob added
    // in C++ appears in the page with its own label, help text and bounds, and no
    // second description can go stale.
    nlohmann::json schema = nlohmann::json::array();
    const bool muse = is_muse_glimmer_architecture(positions.architecture);
    for (const auto& spec : engine_param_specs()) {
        if (muse && (spec.key == "draft_model" || spec.key == "host_cache_capacity" ||
                     (spec.key == "vision" && !positions.has_vision)) &&
            !find_param_value(parsed.params, spec.key))
            continue;
        nlohmann::json choices = nlohmann::json::array();
        for (const auto& choice : spec.choices) {
            if (choice.empty()) { continue; }
            if (spec.key == "spec" && !model_accepts_spec_backend(choice, identity, positions.architecture))
                continue;
            if (muse && (((spec.key == "kv_dtype" || spec.key == "swa_kv_dtype") && choice != "bf16") ||
                         (spec.key == "proposal_head" && choice != "full") ||
                         (spec.key == "spec" && choice == "dflash2" && !positions.draft)))
                continue;
            choices.push_back(std::string(choice));
        }
        long long maximum = spec.max_value;
        if (spec.key == "max_context" && positions.text != 0)
            maximum = static_cast<long long>(model_context_limit(positions.text, parsed.params));
        if (spec.key == "max_concurrency") maximum = positions.max_concurrency;
        schema.push_back({{"key", std::string(spec.key)},
                          {"flag", std::string(spec.flag)},
                          {"kind", param_kind_name(spec.kind)},
                          {"group", std::string(spec.group)},
                          {"label", std::string(spec.label)},
                          {"help", std::string(spec.help)},
                          {"min", spec.min_value},
                          {"max", maximum},
                          {"choices", choices}});
    }

    nlohmann::json values = nlohmann::json::object();
    for (const auto& param : parsed.params) { values[param.key] = param.value; }

    nlohmann::json lookup_backends = nlohmann::json::array();
    for (const auto* candidate : {"mtp", "dflash2"}) {
        if (model_accepts_lookup_draft(candidate, identity, positions.architecture)) {
            lookup_backends.push_back(candidate);
        }
    }

    return {
        {"config_path", cfg_.source_path},
        {"model_identity", identity},
        {"mtp_max_drafts", is_qwen4_architecture(positions.architecture) ? 7 : 5},
        {"lookup_draft_backend", lookup_draft_backend(identity, positions.architecture)},
        {"lookup_draft_backends", std::move(lookup_backends)},
        // The page recomputes the context ceiling as the YaRN choice changes.
        {"context_limits",
         {{"native", positions.text},
          {"draft", positions.draft},
          {"yarn_supported", positions.text != 0 && model_accepts_yarn(identity, positions.architecture)}}},
        {"writable", !cfg_.source_path.empty()},
        {"manages_engine", manages_engine_process(cfg_)},
        {"engine",
         {// Shown, never editable here: changing which binary runs is a file-only
          // decision. See the note on the parameter table.
          {"executable", cfg_.engine.executable},
          {"workdir", cfg_.engine.workdir},
          {"artifact", parsed.artifact},
          {"engine_host", cfg_.engine.engine_host},
          {"engine_port", cfg_.engine.engine_port},
          {"device", cfg_.engine.device},
          {"request_log", cfg_.engine.request_log},
          {"unmanaged", cfg_.engine.unmanaged},
          // The path, and whether it resolves to something. Never the key itself.
          {"api_key_file", cfg_.engine.api_key_file},
          {"api_key_present", !read_api_key_quiet(cfg_.engine.api_key_file).empty()},
          {"args", redact_engine_args(cfg_.engine.args)},
          {"passthrough", parsed.passthrough}}},
        {"supervisor",
         {{"host", cfg_.host},
          {"port", cfg_.port},
          {"bind_any", cfg_.bind_any},
          {"monitor_only", cfg_.monitor_only},
          {"logs_dir", cfg_.logs_dir},
          {"restart",
           {{"max_backoff_s", cfg_.restart.max_backoff_s},
            {"crash_loop_window_s", cfg_.restart.crash_loop_window_s},
            {"crash_loop_max", cfg_.restart.crash_loop_max},
            {"health_fail_threshold", cfg_.restart.health_fail_threshold}}}}},
        {"params", values},
        {"frontends", frontends_to_json(cfg_.frontends)},
        {"schema", schema}};
}

DashboardServer::ConfigResult DashboardServer::apply_config(const std::string& request_body) {
    if (cfg_.source_path.empty()) {
        return {409, {{"error", "this supervisor has no config file to write to"}}};
    }
    nlohmann::json body;
    try {
        body = nlohmann::json::parse(request_body);
    } catch (const std::exception& ex) {
        return {400, {{"error", std::string("request is not valid JSON: ") + ex.what()}}};
    }

    SupervisorConfig next = cfg_;
    std::vector<std::string> errors;
    bool engine_restart_required     = false;
    bool supervisor_restart_required = false;

    if (body.contains("params") && body.at("params").is_object()) {
        ParsedEngineArgs parsed = parse_engine_args(cfg_.engine.args);
        std::vector<EngineParam> edited;
        for (const auto& [key, value] : body.at("params").items()) {
            const EngineParamSpec* spec = find_engine_param(key);
            if (spec == nullptr) {
                errors.push_back(key + " is not an editable parameter");
                continue;
            }
            // Everything is compared and stored as text: it is what the argument
            // vector holds, and it keeps "8192" from a number field and "8192"
            // from a text field indistinguishable, as they should be.
            std::string text;
            if (value.is_string()) {
                text = value.get<std::string>();
            } else if (value.is_boolean()) {
                text = value.get<bool>() ? "true" : "false";
            } else if (value.is_number_integer()) {
                text = std::to_string(value.get<long long>());
            } else if (value.is_null()) {
                text = ""; // explicit removal
            } else {
                errors.push_back(std::string(spec->label) + " has an unsupported value type");
                continue;
            }
            edited.push_back({key, text});
        }
        // An empty value means "unset this parameter", which is not the same as a
        // bad value: validating "" as an integer would reject every removal.
        std::vector<EngineParam> to_check;
        for (const auto& param : edited) {
            if (!param.value.empty()) { to_check.push_back(param); }
        }
        for (const auto& message : validate_engine_params(to_check)) { errors.push_back(message); }

        // Apply onto a copy so a later cross-field failure leaves nothing behind.
        std::vector<EngineParam> merged = parsed.params;
        for (const auto& param : edited) {
            const bool remove = param.value.empty() ||
                                (find_engine_param(param.key)->kind == ParamKind::Flag &&
                                 param.value == "false");
            std::erase_if(merged, [&](const EngineParam& p) { return p.key == param.key; });
            if (!remove) { merged.push_back(param); }
        }
        for (const auto& message : validate_engine_param_combination(
                 merged, artifact_model_identity(parsed.artifact),
                 artifact_position_limits(parsed.artifact))) {
            errors.push_back(message);
        }
        parsed.params            = std::move(merged);
        next.engine.args         = render_engine_args(parsed);
        engine_restart_required  = next.engine.args != cfg_.engine.args;
    }

    if (body.contains("engine") && body.at("engine").is_object()) {
        const auto& e = body.at("engine");
        if (e.contains("engine_host")) {
            next.engine.engine_host = e.value("engine_host", cfg_.engine.engine_host);
        }
        if (e.contains("engine_port")) {
            const int port = e.value("engine_port", cfg_.engine.engine_port);
            if (port < 1 || port > 65535) {
                errors.emplace_back("Engine port must be between 1 and 65535");
            } else {
                next.engine.engine_port = port;
            }
        }
        if (e.contains("device")) {
            const int device = e.value("device", cfg_.engine.device);
            if (device < 0 || device > 15) {
                errors.emplace_back("Device index must be between 0 and 15");
            } else {
                next.engine.device = device;
            }
        }
        if (e.contains("request_log")) {
            next.engine.request_log = e.value("request_log", cfg_.engine.request_log);
        }
        if (e.contains("api_key_file")) {
            next.engine.api_key_file = e.value("api_key_file", cfg_.engine.api_key_file);
        }
        // Where the engine listens and where the supervisor polls have to be the same
        // place. Rewriting --host/--port here is what keeps a port edit from producing
        // an engine that starts and is then permanently unreachable.
        if (next.engine.engine_host != cfg_.engine.engine_host ||
            next.engine.engine_port != cfg_.engine.engine_port) {
            next.engine.args = with_engine_endpoint(std::move(next.engine.args),
                                                    next.engine.engine_host,
                                                    next.engine.engine_port);
        }
        // The engine's own listen address and its launch-time flags both only take
        // effect when the process is started again.
        engine_restart_required =
            engine_restart_required || next.engine.engine_host != cfg_.engine.engine_host ||
            next.engine.engine_port != cfg_.engine.engine_port ||
            next.engine.device != cfg_.engine.device ||
            next.engine.request_log != cfg_.engine.request_log ||
            next.engine.api_key_file != cfg_.engine.api_key_file;
    }

    if (body.contains("supervisor") && body.at("supervisor").is_object()) {
        const auto& s = body.at("supervisor");
        if (s.contains("port")) {
            const int port = s.value("port", cfg_.port);
            if (port < 1 || port > 65535) {
                errors.emplace_back("Dashboard port must be between 1 and 65535");
            } else {
                next.port = port;
            }
        }
        if (s.contains("host")) { next.host = s.value("host", cfg_.host); }
        if (s.contains("bind_any")) { next.bind_any = s.value("bind_any", cfg_.bind_any); }
        // Refusing this in the UI rather than at startup: a non-loopback host with
        // bind_any off is a config the supervisor will not start with, and finding
        // that out at the next login is worse than being told now.
        if (!next.bind_any && !is_loopback_host(next.host)) {
            errors.emplace_back("Dashboard host must be a loopback address unless 'bind beyond "
                                "loopback' is enabled");
        }
        if (s.contains("restart") && s.at("restart").is_object()) {
            const auto& r                     = s.at("restart");
            next.restart.max_backoff_s        = r.value("max_backoff_s", cfg_.restart.max_backoff_s);
            next.restart.crash_loop_window_s  = r.value("crash_loop_window_s",
                                                        cfg_.restart.crash_loop_window_s);
            next.restart.crash_loop_max       = r.value("crash_loop_max", cfg_.restart.crash_loop_max);
            next.restart.health_fail_threshold =
                r.value("health_fail_threshold", cfg_.restart.health_fail_threshold);
        }
        supervisor_restart_required = next.host != cfg_.host || next.port != cfg_.port ||
                                      next.bind_any != cfg_.bind_any;
    }

    // A frontend or sidecar on the new dashboard or engine port would leave a file the supervisor
    // refuses to start with.
    try {
        validate_frontends(next.frontends, next.port, next.engine.engine_port);
        validate_sidecars(next.sidecars, next.port, next.engine.engine_port, next.frontends,
                          next.monitor_only);
    } catch (const std::exception& ex) {
        errors.emplace_back(ex.what());
    }

    if (!errors.empty()) { return {400, {{"error", "invalid configuration"}, {"details", errors}}}; }

    // Keep the selected preset in sync, so selecting it again preserves edits.
    for (auto& model : next.models) {
        if (model.id == cfg_.active_model && model_engine_args(model) == cfg_.engine.args) {
            model.args.assign(next.engine.args.begin() + 1, next.engine.args.end());
            break;
        }
    }

    const bool dry_run = body.value("dry_run", false);
    if (!dry_run) {
        try {
            save_config_json(cfg_.source_path, next, cfg_.source_stamp);
        } catch (const std::exception& ex) {
            return {500, {{"error", ex.what()}}};
        }
        // Re-read the stamp we just created. `next` still carries the stamp from
        // BEFORE this write, and storing that makes the supervisor refuse its own
        // next edit as an external change -- which it did: saving anything here
        // then blocked every later model switch with "config file changed on disk"
        // until the supervisor was restarted.
        next.source_stamp = config_file_stamp(cfg_.source_path);
        cfg_              = next;
        // The child owns the copy that spawn() reads; without this the file would
        // change and the next restart would still launch the old parameters.
        child_.update_config(next);
    }

    nlohmann::json out          = config_json();
    out["saved"]                = !dry_run;
    out["engine_restart_required"]     = engine_restart_required;
    out["supervisor_restart_required"] = supervisor_restart_required;
    return {200, out};
}

DashboardServer::ConfigResult DashboardServer::apply_frontends(const std::string& request_body) {
    if (cfg_.source_path.empty()) {
        return {409, {{"error", "this supervisor has no config file to write to"}}};
    }
    const auto body = nlohmann::json::parse(request_body, nullptr, false);
    const FrontendsRequest request = parse_frontends_request(body, cfg_.port, cfg_.engine.engine_port);
    if (!request.error.empty()) {
        return {400, {{"error", "invalid frontends"}, {"details", {request.error}}}};
    }
    SupervisorConfig next = cfg_;
    next.frontends        = request.frontends;
    try {
        validate_sidecars(next.sidecars, next.port, next.engine.engine_port, next.frontends,
                          next.monitor_only);
    } catch (const std::exception& ex) {
        return {400, {{"error", "invalid frontends"}, {"details", {ex.what()}}}};
    }
    try {
        save_config_json(cfg_.source_path, next, cfg_.source_stamp);
    } catch (const std::exception& ex) {
        return {500, {{"error", ex.what()}}};
    }
    // The stamp of the write just made, as in apply_config, so the next edit is not refused as
    // an external change.
    next.source_stamp = config_file_stamp(cfg_.source_path);
    cfg_              = next;
    child_.update_config(next);
    if (frontends_ != nullptr) { frontends_->apply(next.frontends); }
    return {200,
            {{"frontends", frontends_to_json(cfg_.frontends)},
             {"status", frontends_ != nullptr ? frontends_->status_json() : nlohmann::json::array()}}};
}

// Blocks until the engine answers /health, or the breaker halts, or time runs out.
//
// Health, not the process existing: the failure mode being waited on is a process
// that starts and then exits during target planning, so "is it serving" is the
// only question worth asking. A Halted breaker short-circuits, since nothing
// changes by waiting once it has given up.
bool DashboardServer::wait_until_serving(std::chrono::seconds limit, int replaced_pid) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        const EngineStatus st = child_.status();
        if (st.state == EngineState::Halted) { return false; }
        // Two guards, and both are needed.
        //
        // The pid must have changed, or a health reading could describe the
        // engine being replaced rather than the one being waited for. Spawning
        // is fast -- it is the model load that takes 15 to 60 seconds -- so the
        // pid turns over almost immediately and this alone is not enough.
        //
        // And the probe must be fresh. Using the collector's snapshot here made a
        // failed switch answer "serving: true" in one second, because that
        // snapshot is sampled on its own schedule and still held the old
        // engine's 200 well after the process it described was gone. Asking the
        // engine directly is the only reading that cannot be stale.
        if (st.pid == 0 || st.pid == replaced_pid) { continue; }
        httplib::Client probe(engine_connect_host(cfg_.engine), cfg_.engine.engine_port);
        probe.set_connection_timeout(1, 0);
        probe.set_read_timeout(2, 0);
        // /health is exempt from the engine's API key, so no credential is needed.
        if (auto res = probe.Get("/health"); res && res->status == 200) { return true; }
    }
    return false;
}

nlohmann::json DashboardServer::models_json() const {
    nlohmann::json models = nlohmann::json::array();
    const std::string active_label = model_label_from_args(cfg_.engine.args);
    for (const auto& model : cfg_.models) {
        const ModelAvailability status = check_model_available(model);
        models.push_back({
            {"id", model.id},
            {"name", model.name.empty() ? model.id : model.name},
            {"description", model.description},
            {"artifact", model.artifact},
            {"available", status.available},
            {"reason", status.reason},
            {"size_bytes", status.size_bytes},
            // Active is decided by what the engine is actually configured to
            // launch, not by the active_model field, so a hand-edited args array
            // cannot make the dashboard claim a model that is not being served.
            {"active", model_engine_args(model) == cfg_.engine.args},
        });
    }
    return {{"models", models},
            {"active_model", cfg_.active_model},
            {"active_artifact_label", active_label}};
}

DashboardServer::ConfigResult DashboardServer::select_model(const std::string& request_body) {
    if (cfg_.source_path.empty()) {
        return {409, {{"error", "this supervisor has no config file to write to"}}};
    }
    if (cfg_.models.empty()) {
        return {409, {{"error", "no models are configured; add a \"models\" array to the config"}}};
    }
    if (!manages_engine_process(cfg_)) {
        return {409, {{"error", "this supervisor does not manage the engine process"}}};
    }
    nlohmann::json body;
    try {
        body = nlohmann::json::parse(request_body);
    } catch (const std::exception& ex) {
        return {400, {{"error", std::string("request is not valid JSON: ") + ex.what()}}};
    }
    const std::string id = body.value("id", "");
    if (id.empty()) { return {400, {{"error", "id is required"}}}; }
    const ModelEntry* model = find_model(cfg_, id);
    if (model == nullptr) { return {404, {{"error", "no configured model with id " + id}}}; }

    // Checked here and not only in the listing: the file can move between the
    // dashboard rendering a picker and someone clicking it, and a switch that
    // fails leaves the engine down and crash-looping on a missing artifact.
    const ModelAvailability status = check_model_available(*model);
    if (!status.available) {
        return {409, {{"error", "model " + id + " is unavailable: " + status.reason}}};
    }
    const auto parsed = parse_engine_args(model_engine_args(*model));
    auto errors = validate_engine_params(parsed.params);
    const auto combinations = validate_engine_param_combination(
        parsed.params, artifact_model_identity(model->artifact),
        artifact_position_limits(model->artifact));
    errors.insert(errors.end(), combinations.begin(), combinations.end());
    if (!errors.empty()) {
        return {400, {{"error", "invalid launch preset"}, {"details", errors}}};
    }

    SupervisorConfig next = cfg_;
    next.engine.args      = model_engine_args(*model);
    next.active_model     = model->id;

    try {
        save_config_json(cfg_.source_path, next, cfg_.source_stamp);
    } catch (const std::exception& ex) {
        // 409, not 500: the usual cause is that the file was edited while the
        // supervisor held it, which is the operator's to resolve, not a fault.
        return {409, {{"error", ex.what()}}};
    }
    next.source_stamp = config_file_stamp(cfg_.source_path);
    const SupervisorConfig previous = cfg_;
    // Captured before the restart: the wait needs to know which process it is
    // replacing, or a stale health sample from the old one reads as success.
    const int replaced_pid = child_.status().pid;
    cfg_ = next;
    child_.update_config(next);
    // Restarting is the switch. Loading a different model means tearing down the
    // device state that belongs to the old one, so there is no in-place path, and
    // saying so beats a dashboard that looks changed while the old model serves.
    child_.restart();

    // Wait for the new model to actually serve, and put the old one back if it
    // does not.
    //
    // A valid artifact is not a valid configuration: flags are per-model, and a
    // catalog entry carrying another model's tuning fails in target planning
    // seconds after launch. Without this the switch leaves the engine crash-
    // looping until the breaker halts it, and the only way back is another API
    // call that the operator has to know to make. Observed exactly that twice
    // while building this, on a live engine.
    const bool healthy = wait_until_serving(std::chrono::seconds(180), replaced_pid);
    if (!healthy) {
        cfg_ = previous;
        try {
            save_config_json(cfg_.source_path, previous);
            // Same reason as the config editor above: the rollback wrote the file,
            // so the cached stamp has to describe what is on disk now.
            cfg_.source_stamp = config_file_stamp(cfg_.source_path);
        } catch (const std::exception&) { /* reported below either way */ }
        child_.update_config(previous);
        const int failed_pid = child_.status().pid;
        child_.restart();
        // Wait for the previous model too, and say which of the two things
        // actually happened.
        //
        // Returning as soon as the rollback was REQUESTED made "rolled back to Y"
        // a claim about an intention, not an observation: the caller was told it
        // was serving Y while Y was still loading, or had itself failed to come
        // back. Those are very different situations for whoever is reading it --
        // one is a bad model entry, the other is an engine that is now down.
        const bool restored = wait_until_serving(std::chrono::seconds(180), failed_pid);
        nlohmann::json out   = models_json();
        out["rolled_back_to"] = previous.active_model;
        out["serving"]        = restored;
        if (restored) {
            // Do not name a cause. This used to say the flags were probably not
            // valid, which was wrong often enough to matter: the same entry that
            // failed here has succeeded on a later attempt with nothing changed
            // but how much device memory was free at the time. The dashboard
            // shows this string verbatim, so guessing here becomes a guess the
            // operator reads as a finding.
            out["error"] = "model " + model->id + " did not start; rolled back to " +
                           previous.active_model +
                           ", which is serving again. The engine log records the phase it "
                           "failed in -- commonly this entry's launch settings, or too "
                           "little free device memory at that moment, in which case "
                           "retrying can succeed unchanged.";
        } else {
            out["error"] = "model " + model->id + " did not start, and " +
                           previous.active_model +
                           " has not come back either. The engine is down; check the engine "
                           "log and the crash-loop state.";
        }
        return {409, out};
    }

    nlohmann::json out = models_json();
    out["switched_to"] = model->id;
    out["serving"]     = true;
    return {200, out};
}

nlohmann::json DashboardServer::state_json() {
    const EngineStatus st = child_.status();
    Collected snap        = collector_.snapshot();
    nlohmann::json engine = {
        {"state", state_name(st.state)},
        {"pid", st.pid},
        {"restart_count", st.restart_count},
        {"last_exit_code", st.last_exit_code},
        {"last_event", st.last_event},
        {"crash_loop_halted", st.crash_loop_halted},
        {"launch_args", st.launch_args},
        {"uptime_s", st.started_unix_ms == 0
                         ? 0
                         : now_unix_s() - st.started_unix_ms / 1000},
    };
#ifdef _WIN32
    nlohmann::json dxgi = {
        {"ok", snap.dxgi.ok},
        {"error", snap.dxgi.error},
        {"adapter_name", snap.dxgi.adapter_name},
        {"vendor_id", snap.dxgi.vendor_id},
        {"device_id", snap.dxgi.device_id},
        {"dedicated_video_memory_bytes", snap.dxgi.dedicated_video_memory_bytes},
        {"budget_bytes", snap.dxgi.budget_bytes},
        {"supervisor_usage_bytes", snap.dxgi.current_usage_bytes},
        {"supervisor_usage_note", "DXGI CurrentUsage of the supervisor process, not the engine"},
    };
#else
    nlohmann::json dxgi = nullptr;
#endif
    nlohmann::json nvidia = {{"ok", snap.nvidia.ok},
                             {"error", snap.nvidia.error},
                             {"source", snap.nvidia.source},
                             {"index", snap.nvidia.index},
                             {"name", snap.nvidia.name},
                             {"used_bytes", snap.nvidia.ok ? nlohmann::json(mib_to_bytes(snap.nvidia.used_mib)) : nlohmann::json(nullptr)},
                             {"total_bytes", mib_to_bytes(snap.nvidia.total_mib)}};
    nlohmann::json req  = {{"done", snap.requests.done},
                           {"ttft_ms_mean", snap.requests.ttft_ms_mean},
                           {"decode_tok_s_mean", snap.requests.decode_tok_s_mean},
                           {"decode_tok_s_total", snap.requests.decode_tok_s_total},
                           {"prefill_tok_s_total", snap.requests.prefill_tok_s_total},
                           {"throughput_window_s", snap.requests.throughput_window_s},
                           {"running_requests", snap.requests.running_requests},
                           {"clients_window_minutes", snap.requests.clients_window_minutes},
                           {"client_engine_starts", snap.requests.client_engine_starts},
                           {"client_window_limited", snap.requests.client_window_limited},
                           {"reuse_full_reset", snap.requests.reuse_full_reset},
                           {"reuse_append", snap.requests.reuse_append},
                           {"reuse_seed", snap.requests.reuse_seed},
                           {"last_reuse", snap.requests.last_reuse},
                           {"log_available", snap.requests.log_available},
                           {"log_error", snap.requests.log_error},
                           {"mtp_backend", snap.requests.mtp_backend},
                           {"mtp_draft_window", snap.requests.mtp_draft_window},
                           {"mtp_drafted", snap.requests.mtp_drafted},
                           {"mtp_accepted", snap.requests.mtp_accepted},
                           {"mtp_fallback_steps", snap.requests.mtp_fallback_steps},
                           {"mtp_rounds", snap.requests.mtp_rounds},
                           {"mtp_accepted_per_position", snap.requests.mtp_accepted_per_position},
                           {"mtp_last_accept_rate", snap.requests.mtp_last_accept_rate},
                           {"lookup_rounds", snap.requests.lookup_rounds},
                           {"lookup_drafted", snap.requests.lookup_drafted},
                           {"lookup_accepted", snap.requests.lookup_accepted}};
    req["clients"] = snap.requests.clients;
    nlohmann::json health = {{"status", snap.health_status}, {"body", snap.health_body}};
    // Health observation and engine-state transitions are driven by the
    // Collector's 1 Hz observe_loop, not from here. Doing it here as well made
    // note_health_fail() count twice per second whenever a dashboard was open,
    // which halves the effective health-fail threshold.
    const std::string log = child_.log_tail(16 * 1024);
    std::string cap       = extract_context_capacity_line(log);
    if (cap.empty()) { cap = snap.engine_capacity_line; }
    nlohmann::json insights = collector_.insights_report();
    const auto next_reserve_mib =
        desktop_reserve_launch_mib(child_.config().engine.args, st.desktop_reserve_gib);
    return {{"monitor_only", !manages_engine_process(cfg_)},
            {"engine", std::move(engine)},
            {"dxgi", std::move(dxgi)},
            {"host_memory", snap.host_memory},
            {"device_memory", std::move(nvidia)},
            {"gpu_processes", snap.gpu_processes},
            {"reserve_budget", child_.reserve_budget()},
            {"desktop_reserve", {{"next_gib", next_reserve_mib ? nlohmann::json(double(*next_reserve_mib) / 1024.0) : nlohmann::json()},
                                  {"pinned", desktop_reserve_pinned(child_.config().engine.args)}}},
            {"engine_capacity_line", cap},
            {"engine_start", snap.engine_start},
            {"admin_vram", snap.admin_vram},
            {"admin_vram_note", snap.admin_vram_note},
            {"vram_control", collector_.vram_control_json()},
            {"requests", std::move(req)},
            {"insights", insights},
            {"series", collector_.series_json()},
            {"throughput", collector_.throughput_series_json()},
            {"health", std::move(health)},
            {"frontends", frontends_ != nullptr ? frontends_->status_json() : nlohmann::json::array()},
            {"sidecars", sidecars_ != nullptr ? sidecars_->status_json() : nlohmann::json::array()},
            {"log_tail", log}};
}

nlohmann::json DashboardServer::overlays_json() const {
    const ParsedEngineArgs parsed     = parse_engine_args(cfg_.engine.args);
    const std::string active_artifact = parsed.artifact;
    std::string active_art_id         = artifact_id_hex(active_artifact);
    std::string effective_dir         = cfg_.overlays_dir;
    if (effective_dir.empty() && !active_artifact.empty()) {
        std::error_code ec;
        const auto parent = std::filesystem::path(active_artifact).parent_path();
        if (!parent.empty() && std::filesystem::is_directory(parent, ec)) {
            effective_dir = parent.string();
        }
    }

    const auto live = fetch_engine_overlays(child_.config().engine);
    nlohmann::json loaded_json       = nlohmann::json::array();
    nlohmann::json default_live_json = nlohmann::json::array();
    std::string model_id             = artifact_model_identity(active_artifact);
    const bool engine_ok             = live.reachable && live.status == 200 && live.body.is_object();
    if (engine_ok) {
        if (live.body.contains("base_artifact_id") && live.body.at("base_artifact_id").is_string() &&
            !live.body.at("base_artifact_id").get_ref<const std::string&>().empty()) {
            active_art_id = live.body.at("base_artifact_id").get<std::string>();
        }
        if (live.body.contains("model_id") && live.body.at("model_id").is_string() &&
            !live.body.at("model_id").get_ref<const std::string&>().empty()) {
            model_id = live.body.at("model_id").get<std::string>();
        }
        if (live.body.contains("overlays") && live.body.at("overlays").is_array()) {
            loaded_json = live.body.at("overlays");
        }
        if (live.body.contains("default_overlays") && live.body.at("default_overlays").is_array()) {
            default_live_json = live.body.at("default_overlays");
        }
    }

    const auto scanned             = scan_overlays_dir(effective_dir, active_art_id);
    nlohmann::json discovered_json = nlohmann::json::array();
    for (const auto& entry : scanned) {
        discovered_json.push_back({{"id", entry.id},
                                   {"path", entry.path},
                                   {"filename", entry.filename},
                                   {"kind", entry.kind},
                                   {"name", entry.name},
                                   {"architecture", entry.architecture},
                                   {"base_artifact_id", entry.base_artifact_id},
                                   {"default_scale", entry.default_scale},
                                   {"size_bytes", entry.size_bytes},
                                   {"layer_count", entry.layer_count},
                                   {"max_rank", entry.max_rank},
                                   {"row_count", entry.row_count},
                                   {"has_row_norm_scales", entry.has_row_norm_scales},
                                   {"has_routed_expert_mask", entry.has_routed_expert_mask},
                                   {"compatible", entry.compatible},
                                   {"supported", entry.supported},
                                   {"reason", entry.reason}});
    }

    return {
        {"overlays_dir", cfg_.overlays_dir},
        {"effective_overlays_dir", effective_dir},
        {"active_artifact", active_artifact},
        {"active_artifact_id", active_art_id},
        {"model_id", model_id},
        {"writable", !cfg_.source_path.empty()},
        {"engine_reachable", engine_ok},
        {"engine_error", engine_ok ? std::string{} : live.error},
        {"autoload_overlays", cfg_.autoload_overlays},
        {"default_overlay", cfg_.default_overlay},
        {"default_overlays_live", std::move(default_live_json)},
        {"loaded", std::move(loaded_json)},
        {"discovered", std::move(discovered_json)},
    };
}

DashboardServer::ConfigResult DashboardServer::overlay_load(const std::string& request_body) {
    const auto body = nlohmann::json::parse(request_body, nullptr, false);
    if (!body.is_object() || !body.contains("path") || !body.at("path").is_string() ||
        body.at("path").get_ref<const std::string&>().empty()) {
        return {400, {{"error", "path must be a non-empty string"}}};
    }
    const std::string path = body.at("path").get<std::string>();
    std::string id         = body.value("id", "");
    if (id.empty()) id = derive_supervisor_overlay_id(std::filesystem::path(path));
    const bool autoload = body.value("autoload", true);

    const auto resp = load_engine_overlay(child_.config().engine, id, path);
    if (!resp.reachable) {
        return {502, {{"error", "engine is not reachable (" + resp.error + ")"}}};
    }
    if (resp.status != 200) {
        return {resp.status, {{"error", resp.error.empty() ? "engine rejected overlay" : resp.error},
                              {"engine_body", resp.body}}};
    }

    if (autoload && !cfg_.source_path.empty()) {
        SupervisorConfig next = cfg_;
        const std::string spec = id + "=" + path;
        const std::string prefix = id + "=";
        std::erase_if(next.autoload_overlays, [&](const std::string& s) {
            return s == spec || s.rfind(prefix, 0) == 0 || s == path;
        });
        next.autoload_overlays.push_back(spec);
        sync_overlay_engine_args(next.engine.args, next);
        for (auto& model : next.models) {
            if (model.id == next.active_model) {
                sync_overlay_engine_args(model.args, next);
                break;
            }
        }
        try {
            save_config_json(cfg_.source_path, next, cfg_.source_stamp);
            next.source_stamp = config_file_stamp(cfg_.source_path);
            cfg_              = next;
            child_.update_config(next);
        } catch (const std::exception&) {
            // Live load already succeeded; report state even if config write skipped.
        }
    }

    auto out = overlays_json();
    out["ok"] = true;
    out["overlay"] = resp.body.contains("overlay") ? resp.body.at("overlay") : nlohmann::json::object();
    return {200, std::move(out)};
}

DashboardServer::ConfigResult DashboardServer::overlay_unload(const std::string& request_body) {
    const auto body = nlohmann::json::parse(request_body, nullptr, false);
    if (!body.is_object() || !body.contains("id") || !body.at("id").is_string() ||
        body.at("id").get_ref<const std::string&>().empty()) {
        return {400, {{"error", "id must be a non-empty string"}}};
    }
    const std::string id = body.at("id").get<std::string>();
    const auto resp      = unload_engine_overlay(child_.config().engine, id);
    if (!resp.reachable) {
        return {502, {{"error", "engine is not reachable (" + resp.error + ")"}}};
    }
    if (resp.status != 200) {
        return {resp.status, {{"error", resp.error.empty() ? "engine refused unload" : resp.error},
                              {"engine_body", resp.body}}};
    }

    if (!cfg_.source_path.empty()) {
        SupervisorConfig next    = cfg_;
        const std::string prefix = id + "=";
        std::erase_if(next.autoload_overlays, [&](const std::string& s) {
            return s.rfind(prefix, 0) == 0 ||
                   derive_supervisor_overlay_id(std::filesystem::path(s)) == id;
        });
        // Rebuild default_overlay spec removing the unloaded id if it was part of the spec.
        if (!next.default_overlay.empty()) {
            std::vector<std::string> kept;
            std::size_t pos = 0;
            while (pos <= next.default_overlay.size()) {
                const std::size_t plus = next.default_overlay.find('+', pos);
                const std::string tok = plus == std::string::npos
                                            ? next.default_overlay.substr(pos)
                                            : next.default_overlay.substr(pos, plus - pos);
                const std::size_t at  = tok.find('@');
                const std::string tid = at == std::string::npos ? tok : tok.substr(0, at);
                if (!tok.empty() && tid != id) kept.push_back(tok);
                if (plus == std::string::npos) break;
                pos = plus + 1;
            }
            next.default_overlay.clear();
            for (std::size_t i = 0; i < kept.size(); ++i) {
                if (i > 0) next.default_overlay.push_back('+');
                next.default_overlay += kept[i];
            }
        }
        sync_overlay_engine_args(next.engine.args, next);
        for (auto& model : next.models) {
            if (model.id == next.active_model) {
                sync_overlay_engine_args(model.args, next);
                break;
            }
        }
        try {
            save_config_json(cfg_.source_path, next, cfg_.source_stamp);
            next.source_stamp = config_file_stamp(cfg_.source_path);
            cfg_              = next;
            child_.update_config(next);
        } catch (const std::exception&) {}
    }

    auto out     = overlays_json();
    out["ok"]    = true;
    out["unloaded"] = id;
    return {200, std::move(out)};
}

DashboardServer::ConfigResult DashboardServer::overlay_set_default(const std::string& request_body) {
    const auto body = nlohmann::json::parse(request_body, nullptr, false);
    if (!body.is_object()) {
        return {400, {{"error", "request body must be a JSON object"}}};
    }
    nlohmann::json engine_payload;
    std::string spec_to_save;
    if (body.contains("spec") && body.at("spec").is_string()) {
        spec_to_save   = body.at("spec").get<std::string>();
        engine_payload = {{"spec", spec_to_save}};
    } else if (body.contains("overlays") && body.at("overlays").is_array()) {
        engine_payload = {{"overlays", body.at("overlays")}};
        for (std::size_t i = 0; i < body.at("overlays").size(); ++i) {
            const auto& item = body.at("overlays")[i];
            if (!item.is_object() || !item.contains("id") || !item.at("id").is_string()) continue;
            if (!spec_to_save.empty()) spec_to_save.push_back('+');
            spec_to_save += item.at("id").get<std::string>();
            if (item.contains("scale") && item.at("scale").is_number()) {
                char buf[32]{};
                std::snprintf(buf, sizeof(buf), "%.4g", item.at("scale").get<double>());
                spec_to_save += "@";
                spec_to_save += buf;
            }
        }
    } else {
        return {400, {{"error", "provide 'spec' string or 'overlays' array"}}};
    }

    const auto resp = set_engine_default_overlay(child_.config().engine, engine_payload);
    if (!resp.reachable) {
        return {502, {{"error", "engine is not reachable (" + resp.error + ")"}}};
    }
    if (resp.status != 200) {
        return {resp.status, {{"error", resp.error.empty() ? "engine rejected default overlay" : resp.error},
                              {"engine_body", resp.body}}};
    }

    if (!cfg_.source_path.empty()) {
        SupervisorConfig next = cfg_;
        next.default_overlay  = (spec_to_save == "stock" || spec_to_save == "STOCK") ? "" : spec_to_save;
        sync_overlay_engine_args(next.engine.args, next);
        for (auto& model : next.models) {
            if (model.id == next.active_model) {
                sync_overlay_engine_args(model.args, next);
                break;
            }
        }
        try {
            save_config_json(cfg_.source_path, next, cfg_.source_stamp);
            next.source_stamp = config_file_stamp(cfg_.source_path);
            cfg_              = next;
            child_.update_config(next);
        } catch (const std::exception&) {}
    }

    auto out  = overlays_json();
    out["ok"] = true;
    return {200, std::move(out)};
}

DashboardServer::ConfigResult DashboardServer::overlay_save_config(const std::string& request_body) {
    const auto body = nlohmann::json::parse(request_body, nullptr, false);
    if (!body.is_object() || !body.contains("overlays_dir") || !body.at("overlays_dir").is_string()) {
        return {400, {{"error", "overlays_dir must be a string"}}};
    }
    if (cfg_.source_path.empty()) {
        return {409, {{"error", "this supervisor has no config file to write to"}}};
    }
    SupervisorConfig next = cfg_;
    next.overlays_dir     = body.at("overlays_dir").get<std::string>();
    try {
        save_config_json(cfg_.source_path, next, cfg_.source_stamp);
    } catch (const std::exception& ex) {
        return {500, {{"error", ex.what()}}};
    }
    next.source_stamp = config_file_stamp(cfg_.source_path);
    cfg_              = next;
    child_.update_config(next);
    auto out  = overlays_json();
    out["ok"] = true;
    return {200, std::move(out)};
}

DashboardServer::ConfigResult DashboardServer::vram_transition(bool release,
                                                               const std::string& request_body) {
    std::string reason = release ? "manual_release" : "manual_reclaim";
    if (!request_body.empty()) {
        const auto body = nlohmann::json::parse(request_body, nullptr, false);
        if (!body.is_object()) {
            return {400, {{"error", "request body must be a JSON object"}}};
        }
        if (body.contains("reason")) {
            if (!body.at("reason").is_string()) {
                return {400, {{"error", "reason must be a string"}}};
            }
            reason = body.at("reason").get<std::string>();
        }
    }
    const auto resp = post_engine_vram_transition(child_.config().engine, release, reason);
    if (!resp.reachable) {
        return {502, {{"error", "engine is not reachable (" + resp.error + ")"}}};
    }
    if (resp.status != 200) {
        return {resp.status,
                {{"error", resp.error.empty() ? "engine rejected VRAM transition" : resp.error},
                 {"engine_body", resp.body}}};
    }
    collector_.refresh_admin_vram_now();
    nlohmann::json out = resp.body.is_object() ? resp.body : nlohmann::json::object();
    out["ok"]           = true;
    out["vram_control"] = collector_.vram_control_json();
    return {200, std::move(out)};
}

DashboardServer::ConfigResult DashboardServer::vram_update_policy(const std::string& request_body) {
    const auto body = nlohmann::json::parse(request_body, nullptr, false);
    if (!body.is_object() || !body.contains("enabled") || !body.at("enabled").is_boolean()) {
        return {400, {{"error", "enabled must be a boolean"}}};
    }
    SupervisorConfig next = cfg_;
    next.vram_policy.enabled = body.at("enabled").get<bool>();
    if (body.contains("release_debounce_s")) {
        if (!body.at("release_debounce_s").is_number_integer() ||
            body.at("release_debounce_s").get<int>() < 1) {
            return {400, {{"error", "release_debounce_s must be an integer >= 1"}}};
        }
        next.vram_policy.release_debounce_s = body.at("release_debounce_s").get<int>();
    }
    if (body.contains("reclaim_cooldown_s")) {
        if (!body.at("reclaim_cooldown_s").is_number_integer() ||
            body.at("reclaim_cooldown_s").get<int>() < 1) {
            return {400, {{"error", "reclaim_cooldown_s must be an integer >= 1"}}};
        }
        next.vram_policy.reclaim_cooldown_s = body.at("reclaim_cooldown_s").get<int>();
    }
    if (body.contains("reclaim_margin_gib")) {
        if (!body.at("reclaim_margin_gib").is_number() ||
            body.at("reclaim_margin_gib").get<double>() < 0.0) {
            return {400, {{"error", "reclaim_margin_gib must be a number >= 0"}}};
        }
        next.vram_policy.reclaim_margin_gib = body.at("reclaim_margin_gib").get<double>();
    }
    collector_.set_auto_ple_policy(next.vram_policy);
    std::string persist_warning;
    if (!cfg_.source_path.empty()) {
        try {
            save_config_json(cfg_.source_path, next, cfg_.source_stamp);
            next.source_stamp = config_file_stamp(cfg_.source_path);
            cfg_              = next;
            child_.update_config(next);
        } catch (const std::exception& ex) {
            cfg_.vram_policy = next.vram_policy;
            persist_warning  = ex.what();
        }
    } else {
        cfg_.vram_policy = next.vram_policy;
    }
    nlohmann::json out = {{"ok", true}, {"vram_control", collector_.vram_control_json()}};
    if (!persist_warning.empty()) { out["persist_warning"] = persist_warning; }
    return {200, std::move(out)};
}

void DashboardServer::stop() {
    stop_ = true;
    server_->stop();
}

bool DashboardServer::bind() {
    const std::string host = cfg_.bind_any ? "0.0.0.0" : cfg_.host;
    configure_listen_socket(*server_);
    if (server_->bind_to_port(host, cfg_.port)) return true;
    std::cerr << "ninfer-supervisor: cannot bind dashboard at " << host << ":" << cfg_.port << "\n";
    listen_failed_ = true;
    return false;
}

void DashboardServer::run() {
    if (listen_failed_ || stop_) return;
    auto& svr = *server_;
    // No Access-Control-Allow-Origin. The custom mutating header is a CSRF
    // brake only because cross-origin preflight then fails closed.
    svr.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        if (!host_header_allowed(req.get_header_value("Host"), cfg_.port, cfg_.host, cfg_.bind_any)) {
            res.status = 403;
            res.set_content(nlohmann::json{{"error", "host not allowed"}}.dump(), "application/json; charset=utf-8");
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });
    svr.Get("/", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(std::string(dashboard_html()), "text/html; charset=utf-8");
    });
    svr.Get("/favicon.ico", [](const httplib::Request&, httplib::Response& res) {
        res.status = 204;
    });
    svr.Get("/api/state", [this](const httplib::Request&, httplib::Response& res) {
        res.set_content(state_json().dump(-1, ' ', false, nlohmann::json::error_handler_t::replace), "application/json; charset=utf-8");
    });
    svr.Get("/api/insights", [this](const httplib::Request&, httplib::Response& res) {
        (void)collector_.snapshot();
        res.set_content(collector_.insights_report().dump(), "application/json; charset=utf-8");
    });
    svr.Get("/api/events", [this](const httplib::Request&, httplib::Response& res) {
        res.set_header("Cache-Control", "no-cache");
        res.set_header("Connection", "keep-alive");
        res.set_chunked_content_provider("text/event-stream", [this](std::size_t, httplib::DataSink& sink) {
            if (stop_.load()) {
                sink.done();
                return false;
            }
            const std::string payload = "data: " + state_json().dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n\n";
            sink.write(payload.data(), payload.size());
            for (int i = 0; i < 10 && !stop_.load(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            return !stop_.load();
        });
    });
    auto control = [this](const httplib::Request& req, httplib::Response& res, auto fn) {
        if (!control_allowed(req.remote_addr)) {
            res.status = 403;
            res.set_content(nlohmann::json{{"error", "control is loopback-only"}}.dump(),
                            "application/json; charset=utf-8");
            return;
        }
        if (!supervisor_control_header_ok(req.get_header_value(std::string(kSupervisorControlHeader)))) {
            res.status = 403;
            res.set_content(nlohmann::json{{"error", "missing X-NInfer-Supervisor header"}}.dump(),
                            "application/json; charset=utf-8");
            return;
        }
        if (!manages_engine_process(cfg_)) {
            res.status = 409;
            res.set_content(nlohmann::json{{"error", "engine is unmanaged"}}.dump(),
                            "application/json; charset=utf-8");
            return;
        }
        fn();
        res.set_content(state_json().dump(-1, ' ', false, nlohmann::json::error_handler_t::replace), "application/json; charset=utf-8");
    };
    svr.Post("/api/start", [this, control](const httplib::Request& req, httplib::Response& res) {
        control(req, res, [this] { child_.start(); });
    });
    svr.Post("/api/stop", [this, control](const httplib::Request& req, httplib::Response& res) {
        control(req, res, [this] { child_.stop(); });
    });
    svr.Post("/api/restart", [this, control](const httplib::Request& req, httplib::Response& res) {
        control(req, res, [this] { child_.restart(); });
    });

    svr.Post(R"(/api/sidecars/([^/]+)/(start|stop|restart))",
             [this](const httplib::Request& req, httplib::Response& res) {
                 if (!control_allowed(req.remote_addr)) {
                     res.status = 403;
                     res.set_content(nlohmann::json{{"error", "control is loopback-only"}}.dump(),
                                     "application/json; charset=utf-8");
                     return;
                 }
                 if (!supervisor_control_header_ok(
                         req.get_header_value(std::string(kSupervisorControlHeader)))) {
                     res.status = 403;
                     res.set_content(
                         nlohmann::json{{"error", "missing X-NInfer-Supervisor header"}}.dump(),
                         "application/json; charset=utf-8");
                     return;
                 }
                 if (sidecars_ == nullptr) {
                     res.status = 404;
                     res.set_content(nlohmann::json{{"error", "no sidecars configured"}}.dump(),
                                     "application/json; charset=utf-8");
                     return;
                 }
                 const std::string id     = req.matches.size() > 1 ? req.matches[1].str() : "";
                 const std::string action = req.matches.size() > 2 ? req.matches[2].str() : "";
                 const SidecarControlResult result = sidecars_->control(id, action);
                 if (result.status != 200) {
                     res.status = result.status;
                     res.set_content(nlohmann::json{{"error", result.error}}.dump(),
                                     "application/json; charset=utf-8");
                     return;
                 }
                 res.set_content(state_json().dump(-1, ' ', false, nlohmann::json::error_handler_t::replace), "application/json; charset=utf-8");
             });

    svr.Post("/api/desktop-reserve", [this](const httplib::Request& req, httplib::Response& res) {
        auto error = [&res](int status, const char* message) {
            res.status = status;
            res.set_content(nlohmann::json{{"error", message}}.dump(), "application/json; charset=utf-8");
        };
        if (!control_allowed(req.remote_addr) || !supervisor_control_header_ok(req.get_header_value(std::string(kSupervisorControlHeader)))) {
            error(403, "Reserve changes require a local supervisor request."); return;
        }
        if (!manages_engine_process(cfg_)) { error(409, "This supervisor does not manage the engine."); return; }
        const auto body = nlohmann::json::parse(req.body, nullptr, false);
        if (!body.is_object() || !body.contains("gib") || !body["gib"].is_number_integer() || body["gib"] < 0 || body["gib"] > 64) {
            error(400, "Choose engine default (0), or a whole number from 1 to 64 GiB."); return;
        }
        if (desktop_reserve_pinned(child_.config().engine.args)) { error(409, "Reserve is pinned by a quantity finer than whole GiB in the launch configuration."); return; }
        // The page saves the reserve and the Context capacity together, so the limit follows the
        // capacity being saved rather than the one still running.
        std::optional<PlannedContext> planned;
        if (body.contains("context_capacity")) {
            if (!body["context_capacity"].is_string()) { error(400, "context_capacity must be a quantity such as 20GiB, or auto."); return; }
            const auto text = body["context_capacity"].get<std::string>();
            if (text.empty() || text == "auto") {
                planned = PlannedContext{true, 0};
            } else {
                try {
                    planned = PlannedContext{false, static_cast<double>(product::parse_capacity_quantity(text))};
                } catch (const std::invalid_argument&) { error(400, "context_capacity must be a quantity such as 20GiB, or auto."); return; }
            }
        }
        const auto budget = child_.reserve_budget(planned);
        if (!budget.value("ok", false)) { error(409, "Wait for a ready engine with the saved model settings before changing the reserve."); return; }
        const int gib = body["gib"].get<int>();
        if ((gib == 0 ? 8 : gib) > budget.value("max_gib", 0)) { error(409, "That reserve would leave too little memory for this model and its configured capacity. Choose a value within the current slider limit."); return; }
        if (!child_.save_desktop_reserve_gib(gib, planned)) { error(409, "Could not save: the available model budget changed or the preferences folder is not writable. Refresh and try again."); return; }
        res.set_content(state_json().dump(-1, ' ', false, nlohmann::json::error_handler_t::replace), "application/json; charset=utf-8");
    });

    // Reading the configuration is gated exactly like changing it. The payload
    // describes how to reach the engine and what it was launched with, which is
    // not something to hand to any page that can reach the port.
    svr.Get("/api/config", [this](const httplib::Request& req, httplib::Response& res) {
        if (!control_allowed(req.remote_addr)) {
            res.status = 403;
            res.set_content(nlohmann::json{{"error", "config is loopback-only"}}.dump(),
                            "application/json; charset=utf-8");
            return;
        }
        res.set_content(config_json().dump(), "application/json; charset=utf-8");
    });

    svr.Post("/api/config", [this](const httplib::Request& req, httplib::Response& res) {
        if (!control_allowed(req.remote_addr)) {
            res.status = 403;
            res.set_content(nlohmann::json{{"error", "config is loopback-only"}}.dump(),
                            "application/json; charset=utf-8");
            return;
        }
        if (!supervisor_control_header_ok(
                req.get_header_value(std::string(kSupervisorControlHeader)))) {
            res.status = 403;
            res.set_content(nlohmann::json{{"error", "missing X-NInfer-Supervisor header"}}.dump(),
                            "application/json; charset=utf-8");
            return;
        }
        const ConfigResult result = apply_config(req.body);
        res.status                = result.status;
        res.set_content(result.body.dump(), "application/json; charset=utf-8");
    });

    svr.Post("/api/frontends", [this](const httplib::Request& req, httplib::Response& res) {
        if (!control_allowed(req.remote_addr)) {
            res.status = 403;
            res.set_content(nlohmann::json{{"error", "frontends are loopback-only"}}.dump(),
                            "application/json; charset=utf-8");
            return;
        }
        if (!supervisor_control_header_ok(
                req.get_header_value(std::string(kSupervisorControlHeader)))) {
            res.status = 403;
            res.set_content(nlohmann::json{{"error", "missing X-NInfer-Supervisor header"}}.dump(),
                            "application/json; charset=utf-8");
            return;
        }
        const ConfigResult result = apply_frontends(req.body);
        res.status                = result.status;
        res.set_content(result.body.dump(), "application/json; charset=utf-8");
    });

    // The catalog, with each artifact checked as the request is served rather
    // than at load. A model whose file has been moved or is still copying should
    // read as unavailable now, not at the next restart when the engine fails to
    // start and trips the crash-loop breaker.
    svr.Get("/api/models", [this](const httplib::Request& req, httplib::Response& res) {
        if (!control_allowed(req.remote_addr)) {
            res.status = 403;
            res.set_content(nlohmann::json{{"error", "models are loopback-only"}}.dump(),
                            "application/json; charset=utf-8");
            return;
        }
        res.set_content(models_json().dump(), "application/json; charset=utf-8");
    });

    svr.Post("/api/model", [this](const httplib::Request& req, httplib::Response& res) {
        if (!control_allowed(req.remote_addr)) {
            res.status = 403;
            res.set_content(nlohmann::json{{"error", "models are loopback-only"}}.dump(),
                            "application/json; charset=utf-8");
            return;
        }
        if (!supervisor_control_header_ok(
                req.get_header_value(std::string(kSupervisorControlHeader)))) {
            res.status = 403;
            res.set_content(nlohmann::json{{"error", "missing X-NInfer-Supervisor header"}}.dump(),
                            "application/json; charset=utf-8");
            return;
        }
        const ConfigResult result = select_model(req.body);
        res.status                = result.status;
        res.set_content(result.body.dump(), "application/json; charset=utf-8");
    });

    // Runtime overlays: scan overlays_dir + query/mutate live engine /admin/overlays without
    // restarting base weights.
    svr.Get("/api/overlays", [this](const httplib::Request& req, httplib::Response& res) {
        if (!control_allowed(req.remote_addr)) {
            res.status = 403;
            res.set_content(nlohmann::json{{"error", "overlays are loopback-only"}}.dump(),
                            "application/json; charset=utf-8");
            return;
        }
        res.set_header("Cache-Control", "no-store");
        res.set_content(overlays_json().dump(), "application/json; charset=utf-8");
    });
    const auto post_overlay = [this, &svr](const char* path,
                                           ConfigResult (DashboardServer::*fn)(const std::string&)) {
        svr.Post(path, [this, fn](const httplib::Request& req, httplib::Response& res) {
            if (!control_allowed(req.remote_addr)) {
                res.status = 403;
                res.set_content(nlohmann::json{{"error", "overlays are loopback-only"}}.dump(),
                                "application/json; charset=utf-8");
                return;
            }
            if (!supervisor_control_header_ok(
                    req.get_header_value(std::string(kSupervisorControlHeader)))) {
                res.status = 403;
                res.set_content(nlohmann::json{{"error", "missing X-NInfer-Supervisor header"}}.dump(),
                                "application/json; charset=utf-8");
                return;
            }
            const ConfigResult result = (this->*fn)(req.body);
            res.status                = result.status;
            res.set_header("Cache-Control", "no-store");
            res.set_content(result.body.dump(), "application/json; charset=utf-8");
        });
    };
    post_overlay("/api/overlays/load", &DashboardServer::overlay_load);
    post_overlay("/api/overlays/unload", &DashboardServer::overlay_unload);
    post_overlay("/api/overlays/default", &DashboardServer::overlay_set_default);
    post_overlay("/api/overlays/config", &DashboardServer::overlay_save_config);

    const auto post_vram = [this, &svr](const char* path, auto fn) {
        svr.Post(path, [this, fn](const httplib::Request& req, httplib::Response& res) {
            if (!control_allowed(req.remote_addr)) {
                res.status = 403;
                res.set_content(nlohmann::json{{"error", "VRAM control is loopback-only"}}.dump(),
                                "application/json; charset=utf-8");
                return;
            }
            if (!supervisor_control_header_ok(
                    req.get_header_value(std::string(kSupervisorControlHeader)))) {
                res.status = 403;
                res.set_content(nlohmann::json{{"error", "missing X-NInfer-Supervisor header"}}.dump(),
                                "application/json; charset=utf-8");
                return;
            }
            const ConfigResult result = fn(req.body);
            res.status                = result.status;
            res.set_header("Cache-Control", "no-store");
            res.set_content(result.body.dump(), "application/json; charset=utf-8");
        });
    };
    post_vram("/api/vram/release", [this](const std::string& body) { return vram_transition(true, body); });
    post_vram("/api/vram/reclaim", [this](const std::string& body) { return vram_transition(false, body); });
    post_vram("/api/vram/policy", [this](const std::string& body) { return vram_update_policy(body); });

    // The dashboard's API test bench: the engine's own routes, with the supervisor's
    // key, from the dashboard's origin.
    add_engine_bench_routes(svr, [this] { return child_.config().engine; }, stop_,
                            [this](const std::string& remote) { return control_allowed(remote); });
    add_ocr_routes(svr, cfg_, sidecars_, stop_);
    add_embeddings_route(svr, cfg_, sidecars_, stop_);

    if (!svr.listen_after_bind() && !stop_) listen_failed_ = true;
}

} // namespace ninfer::supervisor
