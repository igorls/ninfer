#include "serve/http_server.h"

#include "serve/anthropic_messages.h"
#include "serve/device_snapshot_cache.h"
#include "serve/http_transport.h"
#include "serve/llamacpp_props.h"
#include "serve/ollama_embed.h"
#include "serve/openai_common.h"
#include "serve/openai_embeddings.h"
#include "serve/ninfer_overlays.h"
#include "serve/request_log.h"
#include "serve/ninfer_rerank.h"
#include "serve/typesafe_systemone.h"
#include "product/statistics.h"

#include "core/device_memory.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <exception>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace ninfer::serve {
namespace {

nlohmann::json admin_context_transfers(const ContextTransferStats& stats) {
    const auto directions = [](const auto& values) {
        nlohmann::json result;
        constexpr const char* names[]{"d2h", "h2d", "d2d"};
        for (std::size_t i = 0; i < 3; ++i) {
            const auto& value = values[i];
            result[names[i]] = {{"bytes", value.bytes}, {"seconds", value.seconds},
                                {"images", value.images}, {"page_groups", value.page_groups},
                                {"copy_operations", value.copy_operations}};
        }
        return result;
    };
    auto pools = nlohmann::json::array();
    for (std::size_t i = 0; i < stats.kv.size(); ++i)
        pools.push_back({{"pool_id", i}, {"transfers", directions(stats.kv[i])}});
    return {{"state", directions(stats.state)}, {"kv_pools", std::move(pools)}};
}

void write_exception(httplib::Response& res, const std::exception& ex) {
    ApiError error;
    error.status  = 500;
    error.type    = "internal_error";
    error.message = ex.what();
    write_openai_error(res, error);
}

bool is_anthropic_path(std::string_view path) { return path.starts_with("/v1/messages"); }

bool is_openai_path(std::string_view path) {
    return path.starts_with("/v1/") && !is_anthropic_path(path);
}

bool is_systemone_path(std::string_view path) {
    return path == "/v1/systemone" || path == "/systemone";
}

bool is_ollama_path(std::string_view path) { return path == "/api/embed"; }

void write_ollama_error(httplib::Response& response, const ApiError& error) {
    response.status = error.status;
    response.set_content(make_ollama_error_body(error), "application/json");
}

ApiError unsupported_endpoint_error(bool server_is_embedding) {
    ApiError error;
    error.status  = 400;
    error.type    = "invalid_request_error";
    error.code    = "unsupported_endpoint";
    error.message = server_is_embedding
                        ? "this server is serving an embedding model; use /v1/embeddings or /api/embed"
                        : "this server is serving a generation model; embedding endpoints require an embedding model";
    return error;
}

void ensure_http_request_id(const httplib::Request& request, httplib::Response& response) {
    if (is_anthropic_path(request.path) && !response.has_header("request-id")) {
        response.set_header("request-id", new_anthropic_request_id());
    } else if ((is_openai_path(request.path) || is_systemone_path(request.path)) &&
               !response.has_header("x-request-id")) {
        response.set_header("x-request-id", new_openai_request_id());
    }
    // TypeSafe clients read their request id from this header.
    if (is_systemone_path(request.path) && !response.has_header("x-typesafe-request-id")) {
        response.set_header("x-typesafe-request-id", response.get_header_value("x-request-id"));
    }
}

ThroughputReport make_throughput_report(const ninfer::EngineSnapshot& before,
                                        const ninfer::EngineSnapshot& after,
                                        double interval_seconds) {
    const auto& previous = before.runtime;
    const auto& current  = after.runtime;
    return ThroughputReport{
        .previous_execution = before.executions,
        .current_execution  = after.executions,
        .interval_seconds   = interval_seconds,
        .computed_prefill_tokens =
            current.computed_prefill_tokens - previous.computed_prefill_tokens,
        .committed_decode_tokens =
            current.committed_decode_tokens - previous.committed_decode_tokens,
        .decode_rounds     = current.decode_rounds - previous.decode_rounds,
        .decode_row_rounds = current.decode_row_rounds - previous.decode_row_rounds,
        .previous          = previous,
        .current           = current,
    };
}

bool report_has_activity(const ThroughputReport& report) {
    return report.computed_prefill_tokens != 0 || report.committed_decode_tokens != 0 ||
           report.decode_rounds != 0 || report.current.running_requests != 0 ||
           report.current.waiting_requests != 0 || report.current.paused_requests != 0 ||
           report.current.replaying_requests != 0 || report.current.materializing_requests != 0 ||
           report.current.capture_pending_requests != 0 ||
           report.current.terminal_pending_requests != 0 ||
           report.current.active_captures_completed != report.previous.active_captures_completed ||
           report.current.active_captures_aborted != report.previous.active_captures_aborted ||
           report.current.preemptions != report.previous.preemptions ||
           report.current.snapshot_restores != report.previous.snapshot_restores ||
           report.current.direct_restores != report.previous.direct_restores ||
           report.current.replay_restores != report.previous.replay_restores ||
           report.current.replayed_tokens != report.previous.replayed_tokens ||
           report.current.root_selections != report.previous.root_selections ||
           report.current.checkpoint_selections != report.previous.checkpoint_selections ||
           report.current.state_moves != report.previous.state_moves ||
           report.current.state_forks != report.previous.state_forks ||
           report.current.materialization_state_forks !=
               report.previous.materialization_state_forks ||
           report.current.state_restores != report.previous.state_restores ||
           report.current.context_transfers != report.previous.context_transfers ||
           report.current.pressure_spill_pages != report.previous.pressure_spill_pages ||
           report.current.partial_tail_cow_pages != report.previous.partial_tail_cow_pages ||
           report.current.state_objects != report.previous.state_objects ||
           report.current.history_objects != report.previous.history_objects ||
           report.current.kv_pools != report.previous.kv_pools ||
           report.current.context_pools != report.previous.context_pools ||
           report.current.context_metadata != report.previous.context_metadata ||
           report.current.host_work.engine_boundary_ns !=
               report.previous.host_work.engine_boundary_ns ||
           report.current.host_work.session_call_ns != report.previous.host_work.session_call_ns ||
           report.current.host_work.executor_poll_ns !=
               report.previous.host_work.executor_poll_ns ||
           report.current.host_work.engine_commit_output_ns !=
               report.previous.host_work.engine_commit_output_ns ||
           report.current.host_work.engine_maintenance_ns !=
               report.previous.host_work.engine_maintenance_ns ||
           report.current.host_work.scheduler_yield_ns !=
               report.previous.host_work.scheduler_yield_ns;
}

const char* endpoint_name(std::string_view path) noexcept {
    if (path == "/v1/chat/completions") { return "openai_chat_completions"; }
    if (path == "/v1/embeddings") { return "openai_embeddings"; }
    if (path == "/api/embed") { return "ollama_embed"; }
    if (path == "/v1/hidden_states") { return "ninfer_hidden_states"; }
    if (path == "/v1/overlays/patch-ple") { return "ninfer_overlays_patch_ple"; }
    if (path == "/admin/overlays" || path.starts_with("/admin/overlays/")) {
        return "ninfer_admin_overlays";
    }
    if (path == "/v1/score") { return "ninfer_score"; }
    if (path == "/v1/rerank") { return "ninfer_rerank"; }
    if (path == "/v1/systemone" || path == "/systemone") { return "typesafe_systemone"; }
    if (path == "/v1/responses") { return "openai_responses"; }
    if (path == "/v1/responses/input_tokens") { return "openai_responses_input_tokens"; }
    if (path == "/v1/messages") { return "anthropic_messages"; }
    if (path == "/v1/messages/count_tokens") { return "anthropic_count_tokens"; }
    return "http_route";
}

std::string response_request_id(const httplib::Response& response) {
    if (response.has_header("x-request-id")) { return response.get_header_value("x-request-id"); }
    if (response.has_header("request-id")) { return response.get_header_value("request-id"); }
    return {};
}

bool ascii_iequals(std::string_view lhs, std::string_view rhs) noexcept {
    if (lhs.size() != rhs.size()) { return false; }
    for (std::size_t index = 0; index < lhs.size(); ++index) {
        char a = lhs[index];
        char b = rhs[index];
        if (a >= 'A' && a <= 'Z') { a = static_cast<char>(a - 'A' + 'a'); }
        if (b >= 'A' && b <= 'Z') { b = static_cast<char>(b - 'A' + 'a'); }
        if (a != b) { return false; }
    }
    return true;
}

// Every Content-Encoding header value, comma-joined as sent.
std::string content_encoding_value(const httplib::Request& request) {
    std::string value;
    const std::size_t count = request.get_header_value_count("Content-Encoding");
    for (std::size_t index = 0; index < count; ++index) {
        if (index != 0) { value += ", "; }
        value += request.get_header_value("Content-Encoding", "", index);
    }
    return value;
}

// An error in the protocol the request's route speaks.
void write_route_error(const httplib::Request& request, httplib::Response& response,
                       const ApiError& error) {
    if (request.path.rfind("/v1/messages", 0) == 0) {
        write_anthropic_error(response, error, response.get_header_value("request-id"));
    } else if (is_systemone_path(request.path)) {
        write_typesafe_error(response, error);
    } else if (is_ollama_path(request.path)) {
        write_ollama_error(response, error);
    } else {
        write_openai_error(response, error);
    }
}

} // namespace

void write_openai_error(httplib::Response& response, const ApiError& error) {
    response.status = error.status;
    response.set_content(make_error_body(error), "application/json");
}

void write_authentication_failure(std::string_view path, httplib::Response& response,
                                  bool credential_supplied) {
    if (is_systemone_path(path)) {
        // TypeSafe answers a missing key with 403 and a wrong one with 401.
        write_typesafe_failure(response, credential_supplied ? systemone_invalid_api_key()
                                                             : systemone_missing_api_key());
        return;
    }
    ApiError error;
    error.status  = 401;
    error.type    = "invalid_request_error";
    error.code    = "invalid_api_key";
    error.message = "missing or invalid API key";
    // Render the 401 in the shape the target endpoint speaks. /v1/rerank uses this OpenAI
    // object for both a missing and a wrong key.
    if (path.rfind("/v1/messages", 0) == 0) {
        write_anthropic_error(response, error, new_anthropic_request_id());
    } else if (is_ollama_path(path)) {
        write_ollama_error(response, error);
    } else {
        write_openai_error(response, error);
    }
}

void write_anthropic_error(httplib::Response& response, const ApiError& api_error,
                           const std::string& request_id) {
    const ApiError error = normalize_anthropic_error(api_error);
    response.status      = error.status;
    response.headers.erase("request-id");
    response.set_header("request-id", request_id);
    response.set_content(make_anthropic_error_body(error, request_id), "application/json");
}

httplib::Server::HandlerResponse handle_unrendered_http_error(const product::ServeOptions& options,
                                                              const httplib::Request& request,
                                                              httplib::Response& response) {
    ensure_http_request_id(request, response);
    if (!response.body.empty()) { return httplib::Server::HandlerResponse::Unhandled; }

    ApiError error;
    if (response.status == 413) {
        error.status  = 413;
        error.type    = "invalid_request_error";
        error.code    = "request_too_large";
        error.message = "request body exceeds the configured payload limit of " +
                        std::to_string(options.max_request_bytes) + " bytes";
    } else if (response.status == 404 && request.path.rfind("/v1/messages", 0) == 0) {
        error.status  = 404;
        error.code    = "not_found";
        error.message = "requested Anthropic resource was not found";
    } else if (response.status == 415) {
        if (std::optional<ApiError> unsupported = unsupported_content_encoding(request)) {
            error = std::move(*unsupported);
        } else {
            error.status  = 415;
            error.type    = "invalid_request_error";
            error.code    = "unsupported_content_encoding";
            error.message = "unsupported request body encoding";
        }
    } else if (response.status == 400 && request.has_header("Content-Encoding")) {
        error.status  = 400;
        error.type    = "invalid_request_error";
        error.code    = "invalid_content_encoding";
        error.message = "request body could not be read or decoded as Content-Encoding \"" +
                        content_encoding_value(request) + "\"";
    } else if (response.status == 400 && is_systemone_path(request.path)) {
        // The transport rejected the body before the handler ran: a malformed multipart form.
        error.status  = 400;
        error.message = "The request body could not be read.";
    } else {
        return httplib::Server::HandlerResponse::Unhandled;
    }
    write_route_error(request, response, error);
    return httplib::Server::HandlerResponse::Handled;
}

std::optional<ApiError> unsupported_content_encoding(const httplib::Request& request) {
    const std::size_t count = request.get_header_value_count("Content-Encoding");
    if (count == 0) { return std::nullopt; }
    if (count == 1) {
        const std::string coding = request.get_header_value("Content-Encoding");
        for (const std::string_view accepted : {"", "identity", "gzip", "deflate", "zstd"}) {
            if (ascii_iequals(coding, accepted)) { return std::nullopt; }
        }
    }
    ApiError error;
    error.status  = 415;
    error.type    = "invalid_request_error";
    error.code    = "unsupported_content_encoding";
    error.message = "unsupported request Content-Encoding \"" + content_encoding_value(request) +
                    "\": send the body uncompressed or with one gzip, deflate or zstd coding";
    return error;
}

bool matches_bearer_credential(std::string_view authorization, std::string_view api_key) noexcept {
    if (api_key.empty()) { return false; }
    const auto is_whitespace = [](char value) { return value == ' ' || value == '\t'; };
    const auto ascii_equal   = [](char lhs, char rhs) {
        if (lhs >= 'A' && lhs <= 'Z') { lhs = static_cast<char>(lhs - 'A' + 'a'); }
        if (rhs >= 'A' && rhs <= 'Z') { rhs = static_cast<char>(rhs - 'A' + 'a'); }
        return lhs == rhs;
    };

    std::size_t position = 0;
    while (position < authorization.size() && is_whitespace(authorization[position])) {
        ++position;
    }
    constexpr std::string_view scheme = "Bearer";
    if (authorization.size() - position < scheme.size()) { return false; }
    for (std::size_t index = 0; index < scheme.size(); ++index) {
        if (!ascii_equal(authorization[position + index], scheme[index])) { return false; }
    }
    position += scheme.size();
    if (position == authorization.size() || !is_whitespace(authorization[position])) {
        return false;
    }
    while (position < authorization.size() && is_whitespace(authorization[position])) {
        ++position;
    }
    std::size_t end = authorization.size();
    while (end > position && is_whitespace(authorization[end - 1])) { --end; }
    return authorization.substr(position, end - position) == api_key;
}

HttpServer::HttpServer(product::ServeOptions options, std::shared_ptr<spdlog::logger> logger)
    : options_(std::move(options)), openai_responses_store_(options_.response_store_max_records,
                                                            options_.response_store_max_bytes),
      operational_log_(logger),
      request_jsonl_(observations_.instance_id(), options_.launch.logging.request_jsonl.string(),
                     options_.launch.engine.artifact_path.string(), std::move(logger),
                     options_.launch.logging.request_jsonl_max_bytes) {
    request_jsonl_.write_startup_config(options_);
    const std::size_t queued_requests =
        static_cast<std::size_t>(options_.launch.engine.max_concurrency) +
        options_.launch.engine.max_pending_requests;
    const std::size_t worker_count = queued_requests + 1 + MonitorEvents::kMaxSubscribers;
    server_.new_task_queue         = [queued_requests, worker_count] {
        return make_http_task_queue(worker_count, queued_requests).release();
    };
    server_.set_socket_options(configure_http_server_socket);
    server_.set_payload_max_length(options_.max_request_bytes);
    register_routes();
}

HttpServer::RequestLifecycle::RequestLifecycle(HttpServer& owner, RequestLogContext context)
    : owner_(&owner), context_(std::move(context)) {
    owner_->record_request_start(context_);
}

bool HttpServer::RequestLifecycle::claim(State terminal) noexcept {
    State expected = State::Pending;
    return state_.compare_exchange_strong(expected, terminal, std::memory_order_acq_rel);
}

void HttpServer::RequestLifecycle::done(const GenerationOutcome& outcome) {
    if (claim(State::Done)) { owner_->record_request_done(context_, outcome); }
}

void HttpServer::RequestLifecycle::failure(const RequestFailure& failure) {
    if (claim(State::Error)) { owner_->record_request_failure(context_, failure); }
}

void HttpServer::RequestLifecycle::response_failure(const RequestFailure& failure) {
    owner_->record_response_failure(context_.id, failure);
}

std::shared_ptr<HttpServer::RequestLifecycle> HttpServer::begin_request(RequestLogContext context) {
    return std::make_shared<RequestLifecycle>(*this, std::move(context));
}

void HttpServer::record_request_start(const RequestLogContext& context) {
    observations_.prepared(context);
    request_jsonl_.write_request_start(context);
    operational_log_.request_start(context);
}

void HttpServer::record_request_rejected(const RequestRejectionLogContext& context) {
    observations_.rejected(context.id);
    request_jsonl_.write_request_rejected(context);
    operational_log_.request_rejected(context);
}

ninfer::GenerationFirstTokenObserver HttpServer::first_token_observer(std::uint64_t request_id) {
    return [this, request_id](const ninfer::GenerationFirstTokenObservation& observation) {
        observations_.first_token(request_id, observation);
    };
}

ninfer::GenerationSchedulingObserver HttpServer::scheduling_observer(std::uint64_t request_id,
                                                                     std::string http_request_id) {
    return [this, request_id, http_request_id = std::move(http_request_id)](
               const ninfer::GenerationSchedulingObservation& observation) {
        observations_.scheduling(request_id, observation);
        request_jsonl_.write_request_scheduling(request_id, http_request_id, observation);
    };
}

void HttpServer::record_request_done(const RequestLogContext& context,
                                     const GenerationOutcome& outcome) {
    observations_.done(context.id, outcome);
    request_jsonl_.write_request_done(context, outcome);
    operational_log_.request_done(context, outcome);
}

void HttpServer::record_request_failure(const RequestLogContext& context,
                                        const RequestFailure& failure) {
    observations_.failed(context.id,
                         failure.classification == RequestFailureClass::ClientDisconnected);
    request_jsonl_.write_request_error(context, failure.machine_message);
    operational_log_.request_failure(context, failure);
}

void HttpServer::record_response_failure(std::uint64_t request_id, const RequestFailure& failure) {
    observations_.response_failed(request_id);
    operational_log_.response_failure(request_id, failure);
}

void HttpServer::record_throughput(const ThroughputReport& report) {
    request_jsonl_.write_throughput(report);
    operational_log_.throughput(report);
}

void HttpServer::run_stats_reporter() {
    using Clock = std::chrono::steady_clock;
    // Runtime counters belong to one Engine instance. An interval is reported only between two
    // samples of the same load; an unloaded model has nothing to report.
    struct Sample {
        ninfer::EngineSnapshot snapshot;
        std::uint64_t load = 0;
    };
    const auto sample = [this]() -> std::optional<Sample> {
        if (purpose_ == EnginePurpose::Embedding) {
            const auto model = embedding_residency_->peek();
            if (!model) return std::nullopt;
            return Sample{.snapshot = embedding_service_->snapshot(),
                          .load     = embedding_residency_->status().loads};
        }
        const auto model = residency_->peek();
        if (!model) return std::nullopt;
        return Sample{.snapshot = service_->snapshot(), .load = residency_->status().loads};
    };
    std::optional<Sample> previous  = sample();
    Clock::time_point previous_time = Clock::now();
    const auto interval = std::chrono::milliseconds(options_.launch.logging.stats_interval_ms);
    Clock::time_point next_deadline = previous_time + interval;

    for (;;) {
        {
            std::unique_lock lock(stats_mutex_);
            if (stats_cv_.wait_until(lock, next_deadline, [this] { return stats_stopping_; })) {
                break;
            }
        }

        std::optional<Sample> current = sample();
        const Clock::time_point now   = Clock::now();
        if (previous && current && previous->load == current->load) {
            const ThroughputReport report =
                make_throughput_report(previous->snapshot, current->snapshot,
                                       std::chrono::duration<double>(now - previous_time).count());
            if (report_has_activity(report)) { record_throughput(report); }
        }
        previous      = std::move(current);
        previous_time = now;
        next_deadline += interval;
        const Clock::time_point after_write = Clock::now();
        if (next_deadline <= after_write) { next_deadline = after_write + interval; }
    }

    const std::optional<Sample> current = sample();
    if (!previous || !current || previous->load != current->load) return;
    const Clock::time_point now = Clock::now();
    ThroughputReport tail       = make_throughput_report(
        previous->snapshot, current->snapshot,
        std::chrono::duration<double>(now - previous_time).count());
    // The exact partial interval remains useful to measurement consumers. Pretty throughput is a
    // fixed-cadence operational record and deliberately has no irregular shutdown tail.
    tail.final_interval = true;
    request_jsonl_.write_throughput(tail);
}

void HttpServer::stop_stats_reporter() {
    if (!stats_thread_.joinable()) { return; }
    {
        std::lock_guard lock(stats_mutex_);
        stats_stopping_ = true;
    }
    stats_cv_.notify_one();
    stats_thread_.join();
}

void HttpServer::register_routes() {
    server_.set_error_handler([this](const httplib::Request& request, httplib::Response& response) {
        return handle_unrendered_http_error(options_, request, response);
    });
    if (options_.enable_cors) {
        server_.set_default_headers(
            {{"Access-Control-Allow-Origin", "*"},
             {"Access-Control-Expose-Headers", "x-request-id, request-id, x-typesafe-request-id"},
             {"Access-Control-Allow-Headers",
              "Authorization, Content-Type, Content-Encoding, X-API-Key, anthropic-version, "
              "anthropic-beta, anthropic-user-profile-id, TypeSafe-Danger-Zone-Images, "
              "TypeSafe-Danger-Zone-Long-Context"},
             {"Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"}});
        // CORS preflight: browsers send OPTIONS with no credentials before the real
        // request; answer it without auth so the actual GET/POST can carry the key.
        server_.Options(R"(.*)",
                        [](const httplib::Request&, httplib::Response& res) { res.status = 204; });
    }

    server_.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        ensure_http_request_id(req, res);
        if (req.method == "POST" && handler_authenticated_posts_.contains(req.path)) {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        return reject_unauthenticated(req, res) ? httplib::Server::HandlerResponse::Handled
                                                : httplib::Server::HandlerResponse::Unhandled;
    });

    server_.set_exception_handler(
        [this](const httplib::Request& req, httplib::Response& res, std::exception_ptr ep) {
            ensure_http_request_id(req, res);
            try {
                std::rethrow_exception(ep);
            } catch (const ApiException& e) {
                if (e.error().status >= 500) {
                    operational_log_.http_failure(
                        endpoint_name(req.path),
                        make_request_failure(RequestFailurePhase::Http, e.error()),
                        response_request_id(res));
                }
                if (req.path.rfind("/v1/messages", 0) == 0) {
                    write_anthropic_error(res, e.error(), res.get_header_value("request-id"));
                } else if (is_systemone_path(req.path)) {
                    write_typesafe_error(res, e.error());
                } else if (is_ollama_path(req.path)) {
                    write_ollama_error(res, e.error());
                } else {
                    write_openai_error(res, e.error());
                }
            } catch (const std::exception& e) {
                operational_log_.http_failure(
                    endpoint_name(req.path),
                    make_internal_request_failure(RequestFailurePhase::Http, e.what()),
                    response_request_id(res));
                if (req.path.rfind("/v1/messages", 0) == 0) {
                    ApiError error;
                    error.status  = 500;
                    error.message = e.what();
                    write_anthropic_error(res, error, res.get_header_value("request-id"));
                } else if (is_systemone_path(req.path)) {
                    ApiError error;
                    error.status  = 500;
                    error.type    = "internal_error";
                    error.message = e.what();
                    write_typesafe_error(res, error);
                } else if (is_ollama_path(req.path)) {
                    ApiError error;
                    error.status  = 500;
                    error.type    = "internal_error";
                    error.message = e.what();
                    write_ollama_error(res, error);
                } else {
                    write_exception(res, e);
                }
            } catch (...) {
                operational_log_.http_failure(
                    endpoint_name(req.path),
                    make_internal_request_failure(RequestFailurePhase::Http, "unknown error"),
                    response_request_id(res));
                ApiError error;
                error.status  = 500;
                error.type    = "internal_error";
                error.message = "unknown error";
                if (req.path.rfind("/v1/messages", 0) == 0) {
                    write_anthropic_error(res, error, res.get_header_value("request-id"));
                } else if (is_systemone_path(req.path)) {
                    write_typesafe_error(res, error);
                } else if (is_ollama_path(req.path)) {
                    write_ollama_error(res, error);
                } else {
                    write_openai_error(res, error);
                }
            }
        });

    register_monitor_routes();
    // Liveness of the server, which keeps listening while the model is unloaded. A resident model
    // reports its Engine availability as before; an unloaded or loading one is not a failure,
    // because the next request that needs it loads it.
    server_.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
        nlohmann::json body = residency_json(false);
        bool available      = true;
        if (purpose_ == EnginePurpose::Embedding) {
            if (const auto model = embedding_residency_->peek()) {
                available = embedding_service_->is_available();
            }
        } else {
            if (const auto model = residency_->peek()) available = service_->is_available();
        }
        body["status"] = available ? "ok" : "unavailable";
        res.status     = available ? 200 : 503;
        res.set_content(body.dump(), "application/json");
    });
    server_.Get("/v1/models", [this](const httplib::Request& req, httplib::Response& res) {
        handle_models(req, res);
    });
    server_.Get("/metrics", [this](const httplib::Request&, httplib::Response& res) {
        std::string body;
        bool resident = false;
        if (purpose_ == EnginePurpose::Embedding) {
            if (const auto model = embedding_residency_->peek()) {
                resident = true;
                body     = metrics_.render(observations_.normalize(embedding_service_->snapshot()),
                                           observations_.snapshot(),
                                           embedding_service_->is_available());
            } else {
                body = metrics_.render(ninfer::EngineSnapshot{}, observations_.snapshot(), false);
            }
        } else if (const auto model = residency_->peek()) {
            resident = true;
            body     = metrics_.render(observations_.normalize(service_->snapshot()),
                                       observations_.snapshot(), service_->is_available());
        } else {
            // Engine counters restart with each load, so an unloaded model reports none.
            body = metrics_.render(ninfer::EngineSnapshot{}, observations_.snapshot(), false);
        }
        body += "# HELP ninfer_model_resident Whether the model is loaded; 0 while it is unloaded "
                "after --idle-unload.\n# TYPE ninfer_model_resident gauge\nninfer_model_resident ";
        body += resident ? "1\n" : "0\n";
        res.set_header("Cache-Control", "no-store");
        res.set_content(body, "text/plain; version=0.0.4; charset=utf-8");
    });
    server_.Get(R"(/v1/models/(.+))", [this](const httplib::Request& req, httplib::Response& res) {
        handle_model(req, res);
    });
    server_.Get("/props", [this](const httplib::Request& req, httplib::Response& res) {
        handle_props(req, res);
    });
    // A rejection must follow reading the body: closing a socket with unread request bytes resets
    // the connection, and the reset can overtake the 401. Exact POST routes therefore authenticate
    // in their handler; the pre-routing check covers every other request. A body httplib left
    // encoded is refused here too, once it has been read.
    const auto post = [this](const std::string& path, auto handler) {
        handler_authenticated_posts_.insert(path);
        server_.Post(path, [this, handler](const httplib::Request& req, httplib::Response& res) {
            if (reject_unauthenticated(req, res)) { return; }
            if (const std::optional<ApiError> error = unsupported_content_encoding(req)) {
                write_route_error(req, res, *error);
                return;
            }
            std::invoke(handler, this, req, res);
        });
    };
    const auto post_generation = [this](const std::string& path, auto handler) {
        handler_authenticated_posts_.insert(path);
        server_.Post(path, [this, handler](const httplib::Request& req, httplib::Response& res) {
            if (reject_unauthenticated(req, res)) { return; }
            if (const std::optional<ApiError> error = unsupported_content_encoding(req)) {
                write_route_error(req, res, *error);
                return;
            }
            if (purpose_ == EnginePurpose::Embedding) {
                write_route_error(req, res, unsupported_endpoint_error(true));
                return;
            }
            std::invoke(handler, this, req, res);
        });
    };
    const auto post_embedding = [this](const std::string& path, auto handler) {
        handler_authenticated_posts_.insert(path);
        server_.Post(path, [this, handler](const httplib::Request& req, httplib::Response& res) {
            if (reject_unauthenticated(req, res)) { return; }
            if (const std::optional<ApiError> error = unsupported_content_encoding(req)) {
                write_route_error(req, res, *error);
                return;
            }
            if (purpose_ != EnginePurpose::Embedding) {
                write_route_error(req, res, unsupported_endpoint_error(false));
                return;
            }
            std::invoke(handler, this, req, res);
        });
    };
    post_embedding("/v1/embeddings", &HttpServer::handle_openai_embeddings);
    post_embedding("/api/embed", &HttpServer::handle_ollama_embed);
    post_generation("/v1/chat/completions", &HttpServer::handle_chat_completions);
    post_generation("/v1/hidden_states", &HttpServer::handle_hidden_states);
    post_generation("/v1/overlays/patch-ple", &HttpServer::handle_patch_ple);
    post_generation("/v1/score", &HttpServer::handle_score);
    post_generation("/v1/rerank", &HttpServer::handle_rerank);
    post_generation("/v1/systemone", &HttpServer::handle_systemone);
    post_generation("/systemone", &HttpServer::handle_systemone);
    for (const char* path : {"/v1/systemone", "/systemone"}) {
        const auto not_allowed = [](const httplib::Request&, httplib::Response& res) {
            write_typesafe_failure(res, systemone_method_not_allowed());
        };
        server_.Get(path, not_allowed);
        server_.Put(path, not_allowed);
        server_.Patch(path, not_allowed);
        server_.Delete(path, not_allowed);
    }
    post_generation("/v1/responses", &HttpServer::handle_responses);
    post_generation("/v1/responses/input_tokens", &HttpServer::handle_response_input_tokens);
    post_generation("/v1/responses/compact", &HttpServer::handle_response_compact);
    server_.Post(R"(/v1/responses/([^/]+)/cancel)",
                 [this](const httplib::Request& req, httplib::Response& res) {
                     if (purpose_ == EnginePurpose::Embedding) {
                         write_openai_error(res, unsupported_endpoint_error(true));
                         return;
                     }
                     handle_response_cancel(req, res);
                 });
    server_.Get(R"(/v1/responses/([^/]+)/input_items)",
                [this](const httplib::Request& req, httplib::Response& res) {
                    if (purpose_ == EnginePurpose::Embedding) {
                        write_openai_error(res, unsupported_endpoint_error(true));
                        return;
                    }
                    handle_response_input_items(req, res);
                });
    server_.Get(R"(/v1/responses/([^/]+))",
                [this](const httplib::Request& req, httplib::Response& res) {
                    if (purpose_ == EnginePurpose::Embedding) {
                        write_openai_error(res, unsupported_endpoint_error(true));
                        return;
                    }
                    handle_response_get(req, res);
                });
    server_.Delete(R"(/v1/responses/([^/]+))",
                   [this](const httplib::Request& req, httplib::Response& res) {
                       if (purpose_ == EnginePurpose::Embedding) {
                           write_openai_error(res, unsupported_endpoint_error(true));
                           return;
                       }
                       handle_response_delete(req, res);
                   });
    post_generation("/v1/messages/count_tokens", &HttpServer::handle_count_tokens);
    post_generation("/v1/messages", &HttpServer::handle_messages);
    server_.Get("/admin/vram", [this](const httplib::Request& req, httplib::Response& res) {
        handle_admin_vram(req, res);
    });
    post_generation("/admin/vram/release", &HttpServer::handle_admin_vram_release);
    post_generation("/admin/vram/reclaim", &HttpServer::handle_admin_vram_reclaim);
    server_.Get("/admin/stats", [this](const httplib::Request& req, httplib::Response& res) {
        handle_admin_stats(req, res);
    });
    server_.Get("/admin/experts", [this](const httplib::Request& req, httplib::Response& res) {
        if (purpose_ == EnginePurpose::Embedding) {
            write_openai_error(res, unsupported_endpoint_error(true));
            return;
        }
        handle_admin_experts(req, res);
    });
    post_generation("/admin/quiesce", &HttpServer::handle_admin_quiesce);
    server_.Get("/admin/residency", [this](const httplib::Request& req, httplib::Response& res) {
        handle_admin_residency_get(req, res);
    });
    post("/admin/residency", &HttpServer::handle_admin_residency_set);
    server_.Get("/admin/overlays", [this](const httplib::Request& req, httplib::Response& res) {
        if (purpose_ == EnginePurpose::Embedding) {
            write_openai_error(res, unsupported_endpoint_error(true));
            return;
        }
        handle_admin_overlays_get(req, res);
    });
    post_generation("/admin/overlays", &HttpServer::handle_admin_overlays_load);
    post_generation("/admin/overlays/default", &HttpServer::handle_admin_overlays_default);
    server_.Delete(R"(/admin/overlays/([^/]+))",
                   [this](const httplib::Request& req, httplib::Response& res) {
                       if (purpose_ == EnginePurpose::Embedding) {
                           write_openai_error(res, unsupported_endpoint_error(true));
                           return;
                       }
                       handle_admin_overlays_unload(req, res);
                   });
}

bool HttpServer::reject_unauthenticated(const httplib::Request& req, httplib::Response& res) const {
    if (options_.api_key.empty() || req.path == "/health" || req.method == "OPTIONS") {
        return false;
    }
    // Accept both the OpenAI-style bearer token and the Anthropic-style
    // x-api-key header so OpenAI clients and Claude Code (ANTHROPIC_API_KEY
    // -> x-api-key, ANTHROPIC_AUTH_TOKEN -> Authorization: Bearer) both work.
    const bool bearer_ok =
        matches_bearer_credential(req.get_header_value("Authorization"), options_.api_key);
    const bool x_api_key_ok = req.get_header_value("x-api-key") == options_.api_key;
    if (bearer_ok || x_api_key_ok) { return false; }
    const bool supplied = req.has_header("Authorization") || req.has_header("x-api-key");
    write_authentication_failure(req.path, res, supplied);
    return true;
}

namespace {

const char* kv_cache_storage_name(KvCacheStorage storage) noexcept {
    switch (storage) {
    case KvCacheStorage::BFloat16:
        return "bf16";
    case KvCacheStorage::Int8Group64:
        return "int8";
    case KvCacheStorage::Fp8E4m3fnGroup128Ue8m0:
        return "fp8";
    case KvCacheStorage::Nvfp4Group16:
        return "nvfp4";
    case KvCacheStorage::Fp8KeyNvfp4Value:
        return "k8v4";
    }
    return "unknown";
}

// NVML process enumeration can take seconds on Windows. Only the refreshing
// request waits for the driver; concurrent readers receive the previous snapshot
// with its age, or unavailable until the first snapshot has been published.
std::optional<DeviceSnapshotReading> device_snapshot(int device) {
    static DeviceSnapshotCache cache;
    return cache.read([device] { return query_device_memory(device); });
}

} // namespace

// The memory report an operator or supervisor needs, from the process that actually owns the
// memory. Two rules it exists to enforce:
//
//   1. Device-wide free comes from NVML, never cudaMemGetInfo and never the DXGI budget. Both
//      of those report an empty card while another process holds 70 GiB under WDDM, which is
//      how this workstation's desktop got starved twice; `device.source` says which one
//      answered so a reader can distrust the number when NVML is missing.
//   2. The plan and the live device numbers are reported side by side. The gap between
//      `plan.runtime_reservation_bytes` and what is actually resident is the engine's own
//      overshoot; free memory falling without that gap moving is somebody else's doing, and
//      the two must never be conflated when deciding whether to shed load.
void HttpServer::handle_admin_vram(const httplib::Request&, httplib::Response& res) const {
    const auto gen_model = purpose_ == EnginePurpose::Embedding ? GenerationResidency::Lease{}
                                                                : residency_->peek();
    const auto emb_model = purpose_ == EnginePurpose::Embedding ? embedding_residency_->peek()
                                                                : EmbeddingResidency::Lease{};
    if (!gen_model && !emb_model) {
        write_model_not_resident(res);
        return;
    }

    // Copy published observations; telemetry never waits for model execution.
    static std::mutex memory_cache_mu;
    static std::optional<EngineSnapshot> memory_cached;
    EngineSnapshot snapshot;
    const StartupReport& startup_rep = purpose_ == EnginePurpose::Embedding
                                           ? embedding_service_->startup_report()
                                           : service_->startup_report();
    {
        auto fresh = purpose_ == EnginePurpose::Embedding ? embedding_service_->try_snapshot()
                                                          : service_->try_snapshot();
        std::lock_guard lock(memory_cache_mu);
        if (fresh) memory_cached = std::move(*fresh);
        if (!memory_cached || memory_cached->ranks.empty() || startup_rep.ranks.empty()) {
            ApiError error;
            error.status = 503;
            error.type = "service_unavailable";
            error.message = "engine resource observations are not available yet";
            write_openai_error(res, error);
            return;
        }
        snapshot = *memory_cached;
    }
    const auto& description = purpose_ == EnginePurpose::Embedding
                                  ? embedding_service_->description()
                                  : service_->description();
    const auto& budget = startup_rep.ranks.front();
    const auto& memory = snapshot.ranks.front().memory;
    const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    const auto memory_age_ms = snapshot.stamp.sampled_ns && now_ns > snapshot.stamp.sampled_ns
        ? (now_ns - snapshot.stamp.sampled_ns) / 1000000 : 0;
    const EngineOptions& engine = purpose_ == EnginePurpose::Embedding
                                      ? embedding_service_->engine_options()
                                      : service_->engine_options();
    const auto reading          = device_snapshot(engine.device);
    if (!reading) {
        ApiError error;
        error.status  = 503;
        error.type    = "service_unavailable";
        error.message = "device memory snapshot is not available yet";
        write_openai_error(res, error);
        return;
    }
    const DeviceMemorySnapshot& device = reading->snapshot;
    const std::int64_t device_age_ms   = reading->age_ms;

    nlohmann::json processes = nlohmann::json::array();
    for (const ProcessMemoryInfo& process : device.compute_processes) {
        processes.push_back({{"pid", process.pid}, {"used_bytes", process.used_bytes}});
    }

    // `runtime_floor_bytes` is the value an allocation is actually checked against at run time
    // (Sequence D23); `configured_bytes` is what was asked for. They differ when the floor has
    // not been armed, which is worth seeing rather than assuming.
    const std::size_t floor = runtime_desktop_reserve_floor();
    nlohmann::json reserve  = {{"configured_bytes", engine.desktop_reserve_bytes},
                               {"runtime_floor_bytes", floor},
                               {"free_bytes", device.free_bytes},
                               {"holding", floor == 0 || device.free_bytes >= floor}};

    nlohmann::json plan = {
        {"runtime_reservation_bytes", budget.runtime_reservation_bytes},
        {"minimum_runtime_reservation_bytes", budget.minimum_runtime_reservation_bytes},
        {"available_after_weights_bytes", budget.available_after_weights_bytes},
        {"available_after_startup_bytes", budget.available_after_startup_bytes},
        {"planned_slack_bytes", budget.planned_slack_bytes},
        {"cuda_graph_rebuild_estimate_bytes", budget.graphs ? budget.graphs->rebuild_estimate_bytes : 0},
        {"cuda_graph_prepare_increment_bytes", budget.graphs ? budget.graphs->preparation_increment_bytes : 0},
        {"cuda_graph_calibration_increment_bytes", budget.graphs ? budget.graphs->calibration_increment_bytes : 0},
        {"cuda_graph_calibration_peak_bytes", budget.graphs ? budget.graphs->calibration_peak_bytes : 0},
        {"headroom_bytes", budget.headroom_bytes}};
    const auto& runtime = snapshot.runtime;
    nlohmann::json context = product::context_usage_json(runtime);
    context["capacities"] = product::context_capacity_json(description.context_pools);
    context["kv_storage"] = kv_cache_storage_name(description.kv_cache);
    plan["context_capacity_bytes"] = budget.context_capacity_bytes;
    plan["minimum_context_capacity_bytes"] = budget.minimum_context_capacity_bytes;
    plan["context_control_budget_bytes"] = budget.context_control_budget_bytes;
    plan["context_capacity_automatic"] = engine.context_capacity.mode == ContextCapacityMode::Automatic;
    plan["requested_concurrency"] = budget.requested_concurrency;
    plan["effective_concurrency"] = engine.max_concurrency;
    const auto ple_status = purpose_ == EnginePurpose::Embedding
                                ? embedding_service_->ple_residency_status()
                                : service_->ple_residency_status();
    nlohmann::json tiers  = nlohmann::json::array();
    if (ple_status.supported || ple_status.max_bytes > 0 || ple_status.host_bytes > 0) {
        tiers.push_back(
            {{"name", "ple"},
             {"released", ple_status.released},
             {"held_bytes", ple_status.held_bytes},
             {"min_bytes", 0},
             {"max_bytes", ple_status.max_bytes},
             {"reclaimable_bytes",
              (ple_status.supported && !ple_status.released) ? ple_status.held_bytes : 0},
             {"host_bytes", ple_status.host_bytes}});
    }
    std::string last_transition, last_reason;
    {
        std::lock_guard lock(vram_transition_mutex_);
        last_transition = last_vram_transition_;
        last_reason     = last_vram_reason_;
    }
    nlohmann::json body = {
        {"schema_version", 2},
        {"model_id", served_model_names_.id},
        // Non-zero when the engine was busy and this payload reports the previous
        // reading rather than blocking behind execution to take a fresh one.
        {"memory_age_ms", memory_age_ms},
        {"device",
         {{"index", engine.device},
          {"name", device.device_name},
          {"pci_bus_id", device.pci_bus_id},
          {"total_bytes", device.total_bytes},
          {"free_bytes", device.free_bytes},
          {"used_bytes", device.used_bytes},
          {"source", !device.telemetry_source.empty()
                         ? device.telemetry_source
                         : std::string(device.is_nvml ? "nvml" : "cudaMemGetInfo")},
          // How old this reading is. Non-zero means it was served from cache
          // while a refresh was in flight or still fresh; a caller deciding
          // anything on free memory should know it is not reading the driver.
          {"age_ms", device_age_ms},
          {"warning", device.warning},
          {"compute_processes", processes}}},
        {"desktop_reserve", reserve},
        {"plan", plan},
        {"resources", product::resource_json(snapshot.ranks.front())},
        {"context", std::move(context)},
        {"options",
         {{"max_concurrency", engine.max_concurrency}, {"vision", engine.enable_vision}}},
        {"tiers", std::move(tiers)},
        {"last_transition", last_transition},
        {"last_reason", last_reason},
        {"release",
         {{"supported", ple_status.supported},
          {"reason", ple_status.supported ? std::string{} : ple_status.reason}}}};

    res.set_content(body.dump(), "application/json");
}

void HttpServer::handle_admin_vram_release(const httplib::Request& req, httplib::Response& res) {
    handle_admin_vram_transition(req, res, true);
}

void HttpServer::handle_admin_vram_reclaim(const httplib::Request& req, httplib::Response& res) {
    handle_admin_vram_transition(req, res, false);
}

void HttpServer::handle_admin_vram_transition(const httplib::Request& req, httplib::Response& res,
                                              bool release) {
    const auto model = residency_->peek();
    if (!model) {
        write_model_not_resident(res);
        return;
    }
    std::string tier   = "ple";
    std::string reason = release ? "manual_release" : "manual_reclaim";
    if (!req.body.empty()) {
        try {
            const auto body = nlohmann::json::parse(req.body);
            if (!body.is_object()) throw std::invalid_argument("body must be a JSON object");
            if (body.contains("tier")) {
                if (!body["tier"].is_string())
                    throw std::invalid_argument("tier must be a string");
                tier = body["tier"].get<std::string>();
            }
            if (body.contains("reason")) {
                if (!body["reason"].is_string())
                    throw std::invalid_argument("reason must be a string");
                reason = body["reason"].get<std::string>();
            }
        } catch (const std::exception& e) {
            ApiError error;
            error.status  = 400;
            error.type    = "invalid_request_error";
            error.message = e.what();
            write_openai_error(res, error);
            return;
        }
    }
    if (tier != "ple") {
        ApiError error;
        error.status  = 400;
        error.type    = "invalid_request_error";
        error.param   = "tier";
        error.message = "unsupported VRAM tier '" + tier + "'; supported tiers: ple";
        write_openai_error(res, error);
        return;
    }
    const auto placement_name = [](PlePlacement p) -> const char* {
        switch (p) {
        case PlePlacement::Device:
            return "device";
        case PlePlacement::Host:
            return "host";
        case PlePlacement::Disk:
            return "disk";
        default:
            return "auto";
        }
    };
    try {
        const auto tr = service_->set_ple_residency(release ? PlePlacement::Host
                                                            : PlePlacement::Device);
        if (tr.changed) {
            std::lock_guard lock(vram_transition_mutex_);
            last_vram_transition_ = release ? "release" : "reclaim";
            last_vram_reason_     = reason;
        }
        res.set_header("Cache-Control", "no-store");
        res.set_content(nlohmann::json{{"ok", true},
                                       {"tier", "ple"},
                                       {"transition", release ? "release" : "reclaim"},
                                       {"changed", tr.changed},
                                       {"previous", placement_name(tr.previous)},
                                       {"current", placement_name(tr.current)},
                                       {"held_bytes", tr.held_bytes},
                                       {"host_bytes", tr.host_bytes},
                                       {"elapsed_ms", tr.elapsed_ms},
                                       {"reason", reason}}
                            .dump(),
                        "application/json");
    } catch (const std::invalid_argument& e) {
        ApiError error;
        error.status  = 400;
        error.type    = "invalid_request_error";
        error.message = e.what();
        write_openai_error(res, error);
    } catch (const std::exception& e) {
        ApiError error;
        error.status  = 409;
        error.type    = "conflict_error";
        error.message = e.what();
        write_openai_error(res, error);
    }
}

void HttpServer::handle_admin_experts(const httplib::Request& req, httplib::Response& res) const {
    const auto model = residency_->peek();
    if (!model) {
        write_model_not_resident(res);
        return;
    }
    const ExpertRouteRecorder* recorder = service_->expert_route_recorder();
    if (recorder == nullptr) {
        ApiError error;
        error.status  = 404;
        error.type    = "not_found";
        error.code    = "expert_stats_disabled";
        error.message = "routed-expert statistics are off; start the server with --expert-stats";
        write_openai_error(res, error);
        return;
    }
    res.set_content(recorder->snapshot(req.has_param("totals")).dump(), "application/json");
}

void HttpServer::handle_admin_stats(const httplib::Request&, httplib::Response& res) const {
    const auto gen_model = purpose_ == EnginePurpose::Embedding ? GenerationResidency::Lease{}
                                                                : residency_->peek();
    const auto emb_model = purpose_ == EnginePurpose::Embedding ? embedding_residency_->peek()
                                                                : EmbeddingResidency::Lease{};
    if (!gen_model && !emb_model) {
        write_model_not_resident(res);
        return;
    }
    const ninfer::RuntimeStats s = purpose_ == EnginePurpose::Embedding
                                       ? embedding_service_->snapshot().runtime
                                       : service_->snapshot().runtime;
    const auto ns                = [](std::uint64_t value) { return value; };
    nlohmann::json body          = {
        {"schema_version", 2},
        {"host_work",
                  {{"engine_boundary_ns", ns(s.host_work.engine_boundary_ns)},
                   {"session_call_ns", ns(s.host_work.session_call_ns)},
                   {"executor_poll_ns", ns(s.host_work.executor_poll_ns)},
                   {"executor_flush_ns", ns(s.host_work.executor_flush_ns)},
                   {"engine_commit_output_ns", ns(s.host_work.engine_commit_output_ns)},
                   {"engine_maintenance_ns", ns(s.host_work.engine_maintenance_ns)},
                   {"scheduler_yield_ns", ns(s.host_work.scheduler_yield_ns)},
                   {"prefill_host_ns", ns(s.host_work.prefill_host_ns)},
                   {"prefill_scheduler_yield_ns", ns(s.host_work.prefill_scheduler_yield_ns)},
                   {"control_host_ns", ns(s.host_work.control_host_ns)},
                   {"control_scheduler_yield_ns", ns(s.host_work.control_scheduler_yield_ns)},
                   {"decode_host_ns", ns(s.host_work.decode_host_ns)},
                   {"decode_scheduler_yield_ns", ns(s.host_work.decode_scheduler_yield_ns)},
                   {"stats_publication_ns", ns(s.host_work.stats_publication_ns)},
                   {"prefill_units", s.host_work.prefill_units},
                   {"control_units", s.host_work.control_units},
                   {"stats_publication_invocations", s.host_work.stats_publication_invocations},
                   {"reclaim_exec_ns", ns(s.host_work.reclaim_exec_ns)},
                   {"reclaim_exec_invocations", s.host_work.reclaim_exec_invocations},
                   {"reclaim_admit_ns", ns(s.host_work.reclaim_admit_ns)},
                   {"reclaim_admit_invocations", s.host_work.reclaim_admit_invocations},
                   {"prepare_semantic_capture_ns", ns(s.host_work.prepare_semantic_capture_ns)},
                   {"prepare_semantic_capture_invocations",
                    s.host_work.prepare_semantic_capture_invocations},
                   {"candidates_ns", ns(s.host_work.candidates_ns)},
                   {"candidates_invocations", s.host_work.candidates_invocations},
                   {"reclaim_calls", s.host_work.reclaim_calls},
                   {"capture_probes", s.host_work.capture_probes},
                   {"capture_rejected", s.host_work.capture_rejected},
                   {"capture_preserve_calls", s.host_work.capture_preserve_calls},
                   {"start_demote_started", s.host_work.start_demote_started},
                   {"start_demote_deferred", s.host_work.start_demote_deferred},
                   {"start_demote_stale", s.host_work.start_demote_stale},
                   {"demotion_tier_stops", s.host_work.demotion_tier_stops},
                   {"demotion_waiting_stops", s.host_work.demotion_waiting_stops}}},
        {"computed_prefill_tokens", s.computed_prefill_tokens},
        {"committed_decode_tokens", s.committed_decode_tokens},
        {"active_captures_completed", s.active_captures_completed},
        {"active_captures_aborted", s.active_captures_aborted},
        {"root_selections", s.root_selections},
        {"checkpoint_selections", s.checkpoint_selections},
        {"preemptions", s.preemptions},
        {"snapshot_restores", s.snapshot_restores},
        {"replay_restores", s.replay_restores},
        {"replayed_tokens", s.replayed_tokens},
        {"paused_requests", s.paused_requests},
        {"reused_prompt_tokens", s.reused_prompt_tokens},
        {"context_transfers", admin_context_transfers(s.context_transfers)},
        {"actual_context_transfer_seconds", s.actual_context_transfer_seconds},
    };
    res.status = 200;
    res.set_content(body.dump(), "application/json");
}

void HttpServer::handle_admin_quiesce(const httplib::Request& req, httplib::Response& res) const {
    const auto model = residency_->peek();
    if (!model) {
        write_model_not_resident(res);
        return;
    }

    // An optional hold, so the request-holding behaviour can be observed rather
    // than inferred from a fence that returns instantly. Bounded because this
    // stops the engine for everyone: a caller cannot use it to take the server
    // down. Real residency work will replace it and is not expected to need it.
    std::int64_t hold_ms = 0;
    if (!req.body.empty()) {
        try {
            const auto parsed = nlohmann::json::parse(req.body);
            hold_ms           = parsed.value("hold_ms", static_cast<std::int64_t>(0));
        } catch (const std::exception&) {
            ApiError error;
            error.status  = 400;
            error.type    = "invalid_request_error";
            error.message = "body must be JSON with an optional integer hold_ms";
            write_openai_error(res, error);
            return;
        }
    }
    if (hold_ms < 0 || hold_ms > 10'000) {
        ApiError error;
        error.status  = 400;
        error.type    = "invalid_request_error";
        error.message = "hold_ms must be between 0 and 10000";
        write_openai_error(res, error);
        return;
    }

    try {
        const ninfer::Engine::QuiescenceReport report = service_->run_at_quiescence([hold_ms] {
            if (hold_ms > 0) { std::this_thread::sleep_for(std::chrono::milliseconds(hold_ms)); }
        });
        const auto ms                                 = [](std::chrono::nanoseconds value) {
            return std::chrono::duration<double, std::milli>(value).count();
        };
        nlohmann::json body = {{"schema_version", 1},
                               // How long the in-flight work took to finish once admission stopped.
                               // This is the part a residency change cannot avoid paying.
                               {"drain_ms", ms(report.drain)},
                               {"work_ms", ms(report.work)},
                               // Requests that waited through the hold and were carried across with
                               // their admission deadlines extended. None of them were dropped;
                               // that is the property this endpoint exists to demonstrate.
                               {"requests_held", report.requests_held},
                               {"capacity_change", nullptr}};
        res.set_content(body.dump(), "application/json");
    } catch (const std::exception& ex) {
        // A fence that cannot run is a refusal, not a broken engine. The engine
        // keeps serving either way.
        ApiError error;
        error.status  = 409;
        error.type    = "conflict";
        error.message = std::string("engine could not be quiesced: ") + ex.what();
        write_openai_error(res, error);
    }
}

void HttpServer::handle_models(const httplib::Request&, httplib::Response& res) const {
    if (purpose_ == EnginePurpose::Embedding) {
        res.set_content(make_models_list(served_model_names_, unix_time_now(),
                                         options_.launch.engine.max_context),
                        "application/json");
        return;
    }
    // One body serves OpenAI clients (`data`) and TypeSafe SDKs (`models`), which both request
    // this path and ignore the other's key. `data` also lists the advertised rerank id.
    nlohmann::ordered_json payload =
        make_service_models_list(served_model_names_, options_.rerank_model_id, unix_time_now(),
                                 loaded_unix_seconds_, options_.launch.engine.max_context);
    if (const auto resident = residency_->peek()) {
        const auto overlays = list_all_overlays();
        bool has_default_overlays = false;
        {
            std::lock_guard lock(overlays_mutex_);
            has_default_overlays = !default_overlays_.empty();
        }
        const auto alias_ids =
            overlay_model_alias_ids(served_model_names_.id, overlays, has_default_overlays);
        if (!alias_ids.empty() && payload.contains("data") && payload["data"].is_array() &&
            !payload["data"].empty()) {
            const nlohmann::ordered_json base_entry = payload["data"].front();
            for (const auto& alias_id : alias_ids) {
                nlohmann::ordered_json alias_entry = base_entry;
                alias_entry["id"]                  = alias_id;
                payload["data"].push_back(std::move(alias_entry));
            }
        }
    }
    res.set_content(payload.dump(), "application/json");
}

void HttpServer::handle_model(const httplib::Request& req, httplib::Response& res) const {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    if (purpose_ == EnginePurpose::Embedding) {
        if (!served_model_names_.accepts(id)) {
            ApiError error;
            error.status  = 404;
            error.type    = "invalid_request_error";
            error.code    = "model_not_found";
            error.message = "model '" + id + "' not found";
            write_openai_error(res, error);
            return;
        }
        res.set_content(make_model_object(id, unix_time_now(), options_.launch.engine.max_context),
                        "application/json");
        return;
    }
    // Any accepted name resolves, including the reserved `default` and loaded overlay aliases,
    // so a client can retrieve the model it is configured with before using it.
    bool accepted = served_model_names_.accepts(id) || id == options_.rerank_model_id;
    if (!accepted) {
        try {
            const auto resolved = resolve_model_and_overlays(id, served_model_names_);
            if (resolved.explicit_overlays.has_value()) {
                accepted = true;
                if (!resolved.explicit_overlays->empty()) {
                    if (const auto resident = residency_->peek()) {
                        const auto loaded = list_all_overlays();
                        for (const auto& req_ov : *resolved.explicit_overlays) {
                            const bool found = std::any_of(
                                loaded.begin(), loaded.end(),
                                [&](const auto& info) { return info.id == req_ov.id; });
                            if (!found) {
                                accepted = false;
                                break;
                            }
                        }
                    } else {
                        accepted = false;
                    }
                }
            }
        } catch (const ApiException&) { accepted = false; }
    }
    if (!accepted) {
        ApiError error;
        error.status  = 404;
        error.type    = "invalid_request_error";
        error.code    = "model_not_found";
        error.message = "model '" + id + "' not found";
        write_openai_error(res, error);
        return;
    }
    res.set_content(make_model_object(id, unix_time_now(), options_.launch.engine.max_context),
                    "application/json");
}

void HttpServer::handle_props(const httplib::Request&, httplib::Response& res) const {
    // One model is served, so llama.cpp's per-model `?model=` query selects the same answer. The
    // body is fixed by the startup load, which a reload repeats, so it answers while unloaded.
    res.set_content(props_body_, "application/json");
}

bool HttpServer::bind() { return server_.bind_to_port(options_.host, options_.port); }

HttpServer::~HttpServer() {
    // The service goes before the observers its Engine callbacks report to.
    embedding_residency_.reset();
    residency_.reset();
}

void HttpServer::attach(ServiceLoader loader) {
    if (has_residency()) { throw std::logic_error("HTTP service is already attached"); }
    purpose_ = EnginePurpose::Generation;
    GenerationResidency::Hooks hooks{
        .attach = [this](GenerationService& service,
                         LoadCause cause) { attach_service(service, cause); },
        .detach = [this](GenerationService& service) { detach_service(service); },
        .load_started =
            [this](LoadCause cause) {
                if (cause == LoadCause::Request) operational_log_.model_reload_started();
            },
        .loaded =
            [this](LoadCause cause, double seconds) {
                if (cause == LoadCause::Request) operational_log_.model_reloaded(seconds);
            },
        .load_failed =
            [this](LoadCause cause, double seconds, const std::string& error) {
                if (cause == LoadCause::Request)
                    operational_log_.model_reload_failure(seconds, error);
            },
        .unloaded =
            [this](double idle_seconds, double unload_seconds) {
                operational_log_.model_unloaded(idle_seconds, unload_seconds);
            },
    };
    residency_ = std::make_unique<GenerationResidency>(std::move(loader), std::move(hooks),
                                                       options_.idle_unload_ms);
    residency_->load_at_startup();
}

void HttpServer::attach_embedding(EmbeddingServiceLoader loader) {
    if (has_residency()) { throw std::logic_error("HTTP service is already attached"); }
    purpose_ = EnginePurpose::Embedding;
    EmbeddingResidency::Hooks hooks{
        .attach = [this](EmbeddingService& service,
                         LoadCause cause) { attach_embedding_service(service, cause); },
        .detach = [this](EmbeddingService& service) { detach_embedding_service(service); },
        .load_started =
            [this](LoadCause cause) {
                if (cause == LoadCause::Request) operational_log_.model_reload_started();
            },
        .loaded =
            [this](LoadCause cause, double seconds) {
                if (cause == LoadCause::Request) operational_log_.model_reloaded(seconds);
            },
        .load_failed =
            [this](LoadCause cause, double seconds, const std::string& error) {
                if (cause == LoadCause::Request)
                    operational_log_.model_reload_failure(seconds, error);
            },
        .unloaded =
            [this](double idle_seconds, double unload_seconds) {
                operational_log_.model_unloaded(idle_seconds, unload_seconds);
            },
    };
    embedding_residency_ = std::make_unique<EmbeddingResidency>(std::move(loader), std::move(hooks),
                                                                options_.idle_unload_ms);
    embedding_residency_->load_at_startup();
}

void HttpServer::attach_service(GenerationService& service, LoadCause cause) {
    if (cause == LoadCause::Startup) {
        const ninfer::LoadSummary load = service.startup_report().load;
        if (!options_.model_id_override && load.model_name.empty())
            throw std::logic_error("loaded artifact model name must not be empty");
        served_model_names_.id = options_.model_id_override.value_or(load.model_name);
        served_model_names_.aliases.clear();
        for (const std::string& alias : options_.model_aliases) {
            // An alias equal to an artifact-derived id adds no name.
            if (alias != served_model_names_.id) { served_model_names_.aliases.push_back(alias); }
        }
        const ninfer::EngineOptions& engine = service.engine_options();
        props_body_ = make_llamacpp_props(
            {.model_alias =
                 served_model_names_.id,
             .model_path =
                 std::filesystem::path(options_.launch.engine.artifact_path).filename().string(),
             .n_ctx         = engine.max_context,
             .total_slots   = engine.max_concurrency,
             .vision        = engine.enable_vision,
             .chat_template = service.chat_template_source()});
    } else if (const std::string& name = service.startup_report().load.model_name;
               !options_.model_id_override && name != served_model_names_.id) {
        // The artifact on disk was replaced since startup; clients hold the startup name.
        throw std::runtime_error("reloaded artifact is named '" + name + "', not '" +
                                 served_model_names_.id + "'");
    }
    service_ = &service;
    // Engine counters start again with every load, so measurement restarts from this baseline.
    const auto initial_snapshot = service.snapshot();
    observations_.attach(initial_snapshot);
    metrics_.configure(served_model_names_.id, service.engine_options(), service.startup_report(),
                       observations_.start_seconds());
    if (cause == LoadCause::Startup) {
        request_jsonl_.write_server_start(
            options_, service.engine_options(), service.sampling_defaults(), served_model_names_.id,
            service.description(), service.startup_report(), initial_snapshot);
    }
    if (ExpertRouteRecorder* recorder = service.expert_route_recorder()) {
        recorder->configure(request_jsonl_.server_instance_id(), served_model_names_.id,
                            options_.launch.engine.artifact_path.string());
    }
    mount_configured_overlays(service, cause);
}

void HttpServer::detach_service(GenerationService&) { service_ = nullptr; }

void HttpServer::attach_embedding_service(EmbeddingService& service, LoadCause cause) {
    if (cause == LoadCause::Startup) {
        const ninfer::LoadSummary load = service.startup_report().load;
        if (!options_.model_id_override && load.model_name.empty()) {
            throw std::logic_error("loaded artifact model name must not be empty");
        }
        served_model_names_.id = options_.model_id_override.value_or(load.model_name);
        served_model_names_.aliases.clear();
        for (const std::string& alias : options_.model_aliases) {
            if (alias != served_model_names_.id) { served_model_names_.aliases.push_back(alias); }
        }
        const ninfer::EngineOptions& engine = service.engine_options();
        props_body_                         = nlohmann::json{
            {"model_alias", served_model_names_.id},
            {"model_path",
             std::filesystem::path(options_.launch.engine.artifact_path).filename().string()},
            {"purpose", "embedding"},
            {"embedding_dim", service.native_output_dim()},
            {"modalities",
             {{"vision", service.supports_vision()},
              {"video", service.supports_vision()},
              {"audio", service.supports_audio()}}},
            {"default_generation_settings", {{"n_ctx", engine.max_context}}},
            {"total_slots", 1},
            {"role", "model"}}.dump();
    } else if (const std::string& name = service.startup_report().load.model_name;
               !options_.model_id_override && name != served_model_names_.id) {
        throw std::runtime_error("reloaded artifact is named '" + name + "', not '" +
                                 served_model_names_.id + "'");
    }
    embedding_service_          = &service;
    const auto initial_snapshot = service.snapshot();
    observations_.attach(initial_snapshot);
    metrics_.configure(served_model_names_.id, service.engine_options(), service.startup_report(),
                       observations_.start_seconds());
    if (cause == LoadCause::Startup) {
        request_jsonl_.write_server_start(options_, service.engine_options(),
                                          ninfer::ModelSamplingDefaults{}, served_model_names_.id,
                                          service.description(), service.startup_report(),
                                          initial_snapshot);
    }
}

void HttpServer::detach_embedding_service(EmbeddingService&) { embedding_service_ = nullptr; }

std::shared_ptr<EmbeddingResidency::Lease> HttpServer::acquire_embedding_model() {
    try {
        return std::make_shared<EmbeddingResidency::Lease>(embedding_residency_->acquire());
    } catch (const ModelUnavailable& exception) {
        ApiError error;
        error.status  = 503;
        error.type    = "service_unavailable";
        error.code    = "model_unavailable";
        error.message = exception.what();
        throw ApiException(std::move(error));
    }
}

void HttpServer::handle_openai_embeddings(const httplib::Request& req, httplib::Response& res) {
    try {
        const RequestJson body = parse_json_body(req);
        const auto model       = acquire_embedding_model();
        const EmbeddingValidationLimits limits{.native_output_dim =
                                                   embedding_service_->native_output_dim()};
        OpenAIEmbeddingRequest request = parse_openai_embedding_request(body, limits);
        const std::string& public_model =
            request.model.empty() ? served_model_names_.id
                                  : resolve_openai_model(request.model, served_model_names_);
        const auto cancelled = [&req] { return client_disconnected(req); };
        embedding_service_->acquire_media(request, cancelled,
                                          is_loopback_remote_addr(req.remote_addr));
        const ninfer::EmbeddingResult result =
            embedding_service_->embed(std::move(request.engine_request), cancelled);
        res.set_content(
            make_openai_embedding_response(public_model, result, request.encoding_format),
            "application/json");
    } catch (const ApiException& exception) {
        write_openai_error(res, exception.error());
    }
}

void HttpServer::handle_ollama_embed(const httplib::Request& req, httplib::Response& res) {
    using Clock                 = std::chrono::steady_clock;
    const Clock::time_point t0  = Clock::now();
    try {
        const RequestJson body = parse_json_body(req);
        const auto model       = acquire_embedding_model();
        const EmbeddingValidationLimits limits{.native_output_dim =
                                                   embedding_service_->native_output_dim()};
        OllamaEmbedRequest request = parse_ollama_embed_request(body, limits);
        const std::string& public_model =
            request.model.empty() ? served_model_names_.id
                                  : resolve_openai_model(request.model, served_model_names_);
        const ninfer::EmbeddingResult result = embedding_service_->embed(
            std::move(request.engine_request), [&req] { return client_disconnected(req); });
        const auto elapsed_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count();
        res.set_content(make_ollama_embed_response(
                            public_model, result,
                            static_cast<std::uint64_t>(elapsed_ns > 0 ? elapsed_ns : 0)),
                        "application/json");
    } catch (const ApiException& exception) {
        write_ollama_error(res, exception.error());
    }
}

ResidencyStatus HttpServer::residency_status() const {
    if (purpose_ == EnginePurpose::Embedding) { return embedding_residency_->status(); }
    return residency_->status();
}

std::shared_ptr<GenerationResidency::Lease> HttpServer::acquire_model() {
    try {
        return std::make_shared<GenerationResidency::Lease>(residency_->acquire());
    } catch (const ModelUnavailable& exception) {
        ApiError error;
        error.status  = 503;
        error.type    = "service_unavailable";
        error.code    = "model_unavailable";
        error.message = exception.what();
        throw ApiException(std::move(error));
    }
}

nlohmann::json HttpServer::residency_json(bool include_load_error) const {
    const ResidencyStatus status = residency_status();
    nlohmann::json body          = {{"model", residency_state_name(status.state)},
                                    {"idle_unload_ms", status.idle_unload_ms},
                                    {"loads", status.loads},
                                    {"unloads", status.unloads},
                                    {"last_load_seconds", status.last_load_seconds},
                                    {"last_unload_seconds", status.last_unload_seconds}};
    if (include_load_error && !status.last_load_error.empty()) {
        body["last_load_error"] = status.last_load_error;
    }
    return body;
}

void HttpServer::write_model_not_resident(httplib::Response& res) const {
    ApiError error;
    error.status  = 503;
    error.type    = "service_unavailable";
    error.code    = "model_not_resident";
    error.message = std::string("the model is ") +
                    residency_state_name(residency_status().state) +
                    "; the next inference request loads it";
    write_openai_error(res, error);
}

void HttpServer::handle_admin_residency_get(const httplib::Request&,
                                            httplib::Response& res) const {
    res.set_header("Cache-Control", "no-store");
    res.set_content(residency_json(true).dump(), "application/json");
}

// Changes the idle limit of the running server; the startup option is only the initial value.
void HttpServer::handle_admin_residency_set(const httplib::Request& req, httplib::Response& res) {
    std::uint32_t idle_unload_ms = 0;
    try {
        const auto body = nlohmann::json::parse(req.body);
        if (!body.is_object() || !body.contains("idle_unload_ms") ||
            !body["idle_unload_ms"].is_number_unsigned() ||
            body["idle_unload_ms"].get<std::uint64_t>() > 0xffffffffULL)
            throw std::invalid_argument("idle_unload_ms");
        idle_unload_ms = body["idle_unload_ms"].get<std::uint32_t>();
    } catch (const std::exception&) {
        ApiError error;
        error.status  = 400;
        error.param   = "idle_unload_ms";
        error.message = "body must be JSON with a non-negative integer idle_unload_ms; 0 keeps the "
                        "model loaded";
        write_openai_error(res, error);
        return;
    }
    if (purpose_ == EnginePurpose::Embedding) {
        embedding_residency_->set_idle_unload_ms(idle_unload_ms);
    } else {
        residency_->set_idle_unload_ms(idle_unload_ms);
    }
    operational_log_.idle_unload_changed(idle_unload_ms);
    res.set_header("Cache-Control", "no-store");
    res.set_content(residency_json(true).dump(), "application/json");
}

bool HttpServer::listen() {
    if (!has_residency()) { throw std::logic_error("HTTP service is not attached"); }
    if (served_model_names_.id.empty()) {
        throw std::logic_error("HTTP public model id is not resolved");
    }
    if (options_.launch.logging.stats_interval_ms != 0) {
        stats_stopping_ = false;
        stats_thread_   = std::thread([this] { run_stats_reporter(); });
    }
    try {
        const bool result = server_.listen_after_bind();
        observations_.stop();
        stop_stats_reporter();
        return result;
    } catch (...) {
        observations_.stop();
        stop_stats_reporter();
        throw;
    }
}

void HttpServer::stop() {
    // Wake generation/embedding handlers before cpp-httplib joins its HTTP worker queue. Requests
    // waiting for a reload are refused instead.
    if (residency_) residency_->stop([](GenerationService& service) { service.request_stop(); });
    if (embedding_residency_) {
        embedding_residency_->stop([](EmbeddingService& service) { service.request_stop(); });
    }
    observations_.stop();
    server_.stop();
}

} // namespace ninfer::serve
