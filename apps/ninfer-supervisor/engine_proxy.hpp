#pragma once

#include "config.hpp"

#include <atomic>
#include <functional>
#include <string>

namespace httplib {
class Server;
struct Request;
struct Response;
} // namespace httplib

namespace ninfer::supervisor {

// The engine a proxied request goes to, read for every request so a key file or port changed
// through the dashboard applies without restarting the supervisor.
using EngineSpecProvider = std::function<EngineSpec()>;

// An OpenAI-shaped error body, the shape the engine itself answers with.
void write_engine_error(httplib::Response& res, int status, const std::string& type,
                        const std::string& message);

// Forwards one request to the engine at `upstream_target` (path and query). The supervisor's key,
// when it holds one, replaces the caller's credentials; the answer streams back chunk by chunk as
// the engine writes it, and a caller that leaves, or `stopping`, cancels the engine request.
void forward_to_engine(const httplib::Request& req, httplib::Response& res,
                       const EngineSpec& engine, const std::atomic<bool>& stopping,
                       const std::string& upstream_target);

// Sets the running engine's idle-unload limit (POST /admin/residency); 0 keeps the model loaded.
// The engine keeps listening while unloaded and reloads on the next request. False when the
// engine is unreachable or refuses the change; the next spawn passes the limit as --idle-unload.
bool apply_engine_idle_unload(const EngineSpec& engine, int minutes);

struct EngineJsonResponse {
    bool reachable = false;
    int status     = 0;
    nlohmann::json body;
    std::string error;
};

EngineJsonResponse fetch_engine_overlays(const EngineSpec& engine);
EngineJsonResponse load_engine_overlay(const EngineSpec& engine, const std::string& id,
                                       const std::string& path);
EngineJsonResponse unload_engine_overlay(const EngineSpec& engine, const std::string& id);
EngineJsonResponse set_engine_default_overlay(const EngineSpec& engine,
                                              const nlohmann::json& payload);
EngineJsonResponse post_engine_vram_transition(const EngineSpec& engine, bool release,
                                               const std::string& reason);

// The dashboard's API test bench: /api/engine/<engine route> forwards to that engine route.
// Every method needs a local caller and the supervisor control header, like the engine controls,
// so another site's page cannot reach the engine through the bench. Unlike a frontend, the bench
// may call the engine's admin writes; the page asks before sending them.
void add_engine_bench_routes(httplib::Server& server, EngineSpecProvider engine,
                             const std::atomic<bool>& stopping,
                             std::function<bool(const std::string& remote)> local_peer);

} // namespace ninfer::supervisor
