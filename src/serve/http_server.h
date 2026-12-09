#pragma once

#include "serve/embedding_service.h"
#include "serve/generation_service.h"
#include "serve/kb_cartridge.h"
#include "serve/metrics.h"
#include "serve/model_residency.h"
#include "serve/openai_common.h"
#include "serve/operational_log.h"
#include "serve/openai_responses_store.h"
#include "serve/request_log.h"
#include "product/config/options.h"
#include "serve/typesafe_systemone.h"

#include <httplib.h>

#include <atomic>
#include <condition_variable>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>

namespace ninfer::serve {

void write_openai_error(httplib::Response& response, const ApiError& error);
void write_anthropic_error(httplib::Response& response, const ApiError& error,
                           const std::string& request_id);
void write_typesafe_error(httplib::Response& response, const ApiError& error);
void write_typesafe_failure(httplib::Response& response, const SystemOneError& error);
// A System One request's JSON body and transport: the images header and, for
// multipart/form-data, the `request` part as the body and every other part as an upload. Views
// borrow `request`. A multipart form without exactly one JSON `request` part is a 400.
struct SystemOneHttpInput {
    std::string_view body;
    SystemOneTransport transport;
};
[[nodiscard]] SystemOneHttpInput read_systemone_input(const httplib::Request& request);
// Authentication failure for a route that requires --api-key. System One keeps TypeSafe's
// detail envelope (403 when no credential header was sent, 401 when one was). Every other
// route, including POST /v1/rerank, uses the OpenAI or Anthropic error object and HTTP 401
// for both a missing and a wrong key. `credential_supplied` is header presence, not a match.
void write_authentication_failure(std::string_view path, httplib::Response& response,
                                  bool credential_supplied);

// cpp-httplib invokes the error handler for every application response with status >= 400. Its
// own body-reading rejections arrive empty and are rendered in the route's protocol: 413 for a
// body, wire or decoded, over the payload limit; 415 for a content coding it was built without
// (brotli); 400 for a compressed body it could not decode. Application-authored errors, and an
// empty 400 for a request without Content-Encoding, are left untouched.
httplib::Server::HandlerResponse handle_unrendered_http_error(const product::ServeOptions& options,
                                                              const httplib::Request& request,
                                                              httplib::Response& response);

// cpp-httplib decodes a request body sent with exactly one gzip, deflate or zstd coding (any
// case) and passes any other coding through undecoded. This returns the 415 for a body it left
// encoded: an unknown coding, x-gzip, or more than one coding. No Content-Encoding, an empty one
// and identity are accepted.
[[nodiscard]] std::optional<ApiError> unsupported_content_encoding(const httplib::Request& request);

[[nodiscard]] bool matches_bearer_credential(std::string_view authorization,
                                             std::string_view api_key) noexcept;

using GenerationResidency = ModelResidency<GenerationService>;
using EmbeddingResidency  = ModelResidency<EmbeddingService>;

class HttpServer {
public:
    // Builds one ready GenerationService: Engine load and warmup with the startup options. The
    // startup load and every reload after an idle unload run the same loader.
    using ServiceLoader          = std::function<std::unique_ptr<GenerationService>(LoadCause)>;
    using EmbeddingServiceLoader = std::function<std::unique_ptr<EmbeddingService>(LoadCause)>;

    HttpServer(product::ServeOptions options, std::shared_ptr<spdlog::logger> logger);
    ~HttpServer();

    // Reserves the configured address before model loading. attach() / attach_embedding() runs
    // the startup load and owns the service from then on; listen() enters the blocking accept
    // loop on the already-bound socket. With --idle-unload the model can later be unloaded and
    // reloaded while the socket keeps listening.
    bool bind();
    void attach(ServiceLoader loader);
    void attach_embedding(EmbeddingServiceLoader loader);
    bool listen();
    void stop();

    [[nodiscard]] EnginePurpose purpose() const noexcept { return purpose_; }
    [[nodiscard]] const std::string& public_model_id() const noexcept {
        return served_model_names_.id;
    }

private:
    class RequestLifecycle {
    public:
        RequestLifecycle(HttpServer& owner, RequestLogContext context);

        void done(const GenerationOutcome& outcome);
        void failure(const RequestFailure& failure);
        void response_failure(const RequestFailure& failure);

        [[nodiscard]] std::uint64_t request_id() const noexcept { return context_.id; }

    private:
        enum class State : std::uint8_t {
            Pending,
            Done,
            Error,
        };

        [[nodiscard]] bool claim(State terminal) noexcept;

        HttpServer* owner_ = nullptr;
        RequestLogContext context_;
        std::atomic<State> state_{State::Pending};
    };

    [[nodiscard]] std::shared_ptr<RequestLifecycle> begin_request(RequestLogContext context);

    void register_routes();
    // A use lease on the resident model, loading it first when it is unloaded. Throws an
    // ApiException (503) when the load fails or the server is stopping. Every handler that
    // reaches service_ holds one for as long as it, or its streaming response, uses the model.
    [[nodiscard]] std::shared_ptr<GenerationResidency::Lease> acquire_model();
    [[nodiscard]] std::shared_ptr<EmbeddingResidency::Lease> acquire_embedding_model();
    [[nodiscard]] ResidencyStatus residency_status() const;
    [[nodiscard]] bool has_residency() const noexcept {
        return residency_ != nullptr || embedding_residency_ != nullptr;
    }
    // The load error text can name local paths and device details, so only the authenticated
    // admin route includes it; the unauthenticated /health does not.
    [[nodiscard]] nlohmann::json residency_json(bool include_load_error) const;
    // 503 for a status route whose answer needs the model while it is not resident.
    void write_model_not_resident(httplib::Response& res) const;
    void handle_admin_residency_get(const httplib::Request& req, httplib::Response& res) const;
    void handle_admin_residency_set(const httplib::Request& req, httplib::Response& res);
    void attach_service(GenerationService& service, LoadCause cause);
    void detach_service(GenerationService& service);
    void attach_embedding_service(EmbeddingService& service, LoadCause cause);
    void detach_embedding_service(EmbeddingService& service);
    void handle_openai_embeddings(const httplib::Request& req, httplib::Response& res);
    void handle_ollama_embed(const httplib::Request& req, httplib::Response& res);
    // Writes the endpoint-shaped rejection and returns true when a configured key is missing or
    // wrong.
    [[nodiscard]] bool reject_unauthenticated(const httplib::Request& req,
                                              httplib::Response& res) const;
    void register_monitor_routes();
    void handle_chat_completions(const httplib::Request& req, httplib::Response& res);
    void handle_hidden_states(const httplib::Request& req, httplib::Response& res);
    void handle_patch_ple(const httplib::Request& req, httplib::Response& res);
    void handle_admin_overlays_get(const httplib::Request& req, httplib::Response& res) const;
    void handle_admin_overlays_load(const httplib::Request& req, httplib::Response& res);
    void handle_admin_overlays_unload(const httplib::Request& req, httplib::Response& res);
    void handle_admin_overlays_default(const httplib::Request& req, httplib::Response& res);
    void apply_request_overlays(
        GenerationRequest& request,
        const std::optional<std::vector<ninfer::OverlayRequestBinding>>& explicit_overlays) const;
    void apply_kb_cartridges(GenerationRequest& request) const;
    [[nodiscard]] std::vector<ninfer::OverlaySlotInfo> list_all_overlays() const;
    void mount_configured_overlays(GenerationService& service, LoadCause cause);
    void handle_score(const httplib::Request& req, httplib::Response& res);
    void handle_systemone(const httplib::Request& req, httplib::Response& res);
    void handle_rerank(const httplib::Request& req, httplib::Response& res);
    // Runs a parsed System One request on the loaded model. `http_request_id` is the response's
    // request id and `endpoint` the request-log name; one coalesced parent log record is emitted.
    // A read-only run publishes and captures nothing in the prompt cache; it only reads.
    [[nodiscard]] SystemOneExecution execute_systemone(const SystemOneRequest& request,
                                                       const httplib::Request& http_request,
                                                       const std::string& http_request_id,
                                                       std::string_view endpoint, bool read_only);
    void handle_messages(const httplib::Request& req, httplib::Response& res);
    void handle_count_tokens(const httplib::Request& req, httplib::Response& res);
    void handle_responses(const httplib::Request& req, httplib::Response& res);
    void handle_response_input_tokens(const httplib::Request& req, httplib::Response& res);
    void handle_response_get(const httplib::Request& req, httplib::Response& res);
    void handle_response_delete(const httplib::Request& req, httplib::Response& res);
    void handle_response_input_items(const httplib::Request& req, httplib::Response& res);
    void handle_response_cancel(const httplib::Request& req, httplib::Response& res);
    void handle_response_compact(const httplib::Request& req, httplib::Response& res);
    void handle_models(const httplib::Request& req, httplib::Response& res) const;
    void handle_model(const httplib::Request& req, httplib::Response& res) const;
    // llama.cpp server properties, read by llama.cpp's web UI at startup.
    void handle_props(const httplib::Request& req, httplib::Response& res) const;
    // Read-only memory report: the engine's own plan plus device-wide truth from NVML.
    // Deliberately has no release/reclaim counterpart. Declarations for those existed here
    // for months with no definition and no route, so an external supervisor polled a 404
    // and reported a feature that had never shipped. Anything that frees device memory has
    // to come with a residency path in the target that can rebuild what it drops; until a
    // target has one, `release.supported` in this payload stays false and says why.
    void handle_admin_vram(const httplib::Request& req, httplib::Response& res) const;
    void handle_admin_vram_release(const httplib::Request& req, httplib::Response& res);
    void handle_admin_vram_reclaim(const httplib::Request& req, httplib::Response& res);
    void handle_admin_vram_transition(const httplib::Request& req, httplib::Response& res,
                                      bool release);
    // Holds the engine at a boundary where residency can be changed safely, and
    // reports what the hold cost. Runs no capacity change yet: this is the fence
    // the change will sit inside, exposed so the drain and the request-holding
    // behaviour can be exercised against a real engine rather than a fake.
    void handle_admin_quiesce(const httplib::Request& req, httplib::Response& res) const;
    void handle_admin_stats(const httplib::Request& req, httplib::Response& res) const;
    void handle_admin_experts(const httplib::Request& req, httplib::Response& res) const;

    void record_request_start(const RequestLogContext& context);
    [[nodiscard]] ninfer::GenerationSchedulingObserver
    scheduling_observer(std::uint64_t request_id, std::string http_request_id);
    [[nodiscard]] ninfer::GenerationFirstTokenObserver
    first_token_observer(std::uint64_t request_id);
    void record_request_rejected(const RequestRejectionLogContext& context);
    void record_request_done(const RequestLogContext& context, const GenerationOutcome& outcome);
    void record_request_failure(const RequestLogContext& context, const RequestFailure& failure);
    void record_response_failure(std::uint64_t request_id, const RequestFailure& failure);
    void record_throughput(const ThroughputReport& report);
    void run_stats_reporter();
    void stop_stats_reporter();

    // The resident service. Written only by the residency's attach/detach hooks, which run while
    // no lease exists; read only by a thread that holds a lease from residency_ /
    // embedding_residency_, so the lease's acquire/release ordering makes every read see the
    // attached service.
    EnginePurpose purpose_                 = EnginePurpose::Generation;
    GenerationService* service_            = nullptr;
    std::unique_ptr<GenerationResidency> residency_;
    EmbeddingService* embedding_service_   = nullptr;
    std::unique_ptr<EmbeddingResidency> embedding_residency_;
    std::string props_body_; // /props from the startup load; every reload uses the same options
    product::ServeOptions options_;
    ServedModelNames served_model_names_; // id is the public model id; aliases from --model-alias
    std::int64_t loaded_unix_seconds_ = 0;
    std::unordered_set<std::string> handler_authenticated_posts_;
    OpenAIResponsesStore openai_responses_store_;
    OperationalLog operational_log_;
    ServiceObservations observations_;
    JsonlRequestLog request_jsonl_;
    Metrics metrics_;
    httplib::Server server_;
    std::atomic<std::uint64_t> request_seq_{0};
    std::mutex stats_mutex_;
    std::condition_variable stats_cv_;
    std::thread stats_thread_;
    bool stats_stopping_ = false;
    mutable std::mutex overlays_mutex_;
    mutable std::mutex vram_transition_mutex_;
    std::string last_vram_transition_;
    std::string last_vram_reason_;
    KbCartridgeStore kb_cartridges_;
    std::vector<ninfer::OverlayRequestBinding> default_overlays_;
    std::vector<std::pair<std::string, std::string>> mounted_overlay_specs_;
};

} // namespace ninfer::serve
