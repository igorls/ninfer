#include "serve_tool_stream_fixture.h"
#include "serve/generation_service.h"
#include "serve/llamacpp_props.h"
#include "serve/openai_chat.h"
#include "serve/openai_common.h"
#include "serve/translate.h"
#include "text/json_schema.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Json = ninfer::serve::RequestJson;
using namespace ninfer::serve;
using ninfer::product::ServeOptions;

int check(bool condition, const std::string& label) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << label << '\n';
    return 1;
}

template <typename Function>
ApiError api_error(Function&& function) {
    try {
        function();
    } catch (const ApiException& exception) { return exception.error(); }
    return ApiError{.status = 0, .message = "no exception"};
}

template <typename Function>
bool throws_logic(Function&& function) {
    try {
        function();
    } catch (const std::logic_error&) { return true; }
    return false;
}

RequestLimits limits() { return RequestLimits{.default_max_tokens = 512, .max_context = 4096}; }

Json base_request() {
    return Json{{"model", "qwen"},
                {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})}};
}

OpenAIChatRequest parse(Json body) { return parse_chat_completion_request(body, limits()); }

// What the frontend observes from the maintained Qwen3.8 template (tests/models/qwen3_5).
ninfer::PromptCapabilities reasoning_effort_template() {
    ninfer::PromptCapabilities capabilities;
    capabilities.reasoning_effort.supported      = {ninfer::ReasoningEffort::Low,
                                                    ninfer::ReasoningEffort::Medium,
                                                    ninfer::ReasoningEffort::XHigh};
    capabilities.reasoning_effort.default_effort = ninfer::ReasoningEffort::XHigh;
    return capabilities;
}

PromptOptionInputs semantics(const GenerationRequest& request) {
    ninfer::product::ServeOptions server;
    return resolve_prompt_semantics(request, server, reasoning_effort_template());
}

ninfer::PromptInput prompt(const GenerationRequest& request) {
    return to_prompt_input(request, semantics(request), {});
}

ninfer::RequestOptions options(const GenerationRequest& request) {
    ninfer::product::ServeOptions server;
    return to_request_options(request, server, semantics(request), true);
}

Json parse_sse(const std::string& event) {
    constexpr std::string_view prefix = "data: ";
    if (!event.starts_with(prefix) || !event.ends_with("\n\n")) {
        throw std::runtime_error("invalid SSE framing");
    }
    return Json::parse(event.substr(prefix.size(), event.size() - prefix.size() - 2));
}

int test_repetition_penalty() {
    int failures = 0;
    ServeOptions server;
    server.launch.generation.sampling.repetition_penalty = 1.25F;
    const auto translate                                 = [&](const GenerationRequest& request) {
        return to_request_options(
            request, server, resolve_prompt_semantics(request, server, reasoning_effort_template()),
            true);
    };
    for (bool stream : {false, true}) {
        Json body      = base_request();
        body["stream"] = stream;
        for (double penalty : {0.5, 1.0, 1.1}) {
            body["repetition_penalty"] = penalty;
            const auto error           = api_error([&] { (void)parse(body); });
            failures += check(error.status == 0,
                              "valid Chat repetition penalty rejected: " + error.message);
            if (error.status != 0) { continue; }
            const auto request = parse(body).generation;
            failures += check(request.sampling.repetition_penalty == penalty,
                              "Chat repetition penalty is retained");
            failures += check(translate(request).execution.sampling.repetition_penalty ==
                                  static_cast<float>(penalty),
                              "Chat repetition penalty overrides the server value");
        }
        body.erase("repetition_penalty");
        failures += check(
            !parse(body).generation.sampling.repetition_penalty &&
                translate(parse(body).generation).execution.sampling.repetition_penalty == 1.25F,
            "omitted penalty preserves the server default");
        body["repetition_penalty"] = nullptr;
        failures += check(
            !parse(body).generation.sampling.repetition_penalty &&
                translate(parse(body).generation).execution.sampling.repetition_penalty == 1.25F,
            "null penalty preserves the server default");
    }
    for (const Json& value :
         std::vector<Json>{0, -0.5, 1e-100, 1e100, std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::quiet_NaN(), true, "1.1", Json::array(),
                           Json::object()}) {
        Json body                  = base_request();
        body["repetition_penalty"] = value;
        const auto error           = api_error([&] { (void)options(parse(body).generation); });
        failures += check(error.status == 400 && error.param == "repetition_penalty",
                          "invalid repetition penalty has a field-specific 400");
    }
    return failures;
}

int test_request_envelope_and_sampling() {
    int failures                  = 0;
    Json body                     = base_request();
    body["stream"]                = true;
    body["stream_options"]        = Json{{"include_usage", true}, {"include_obfuscation", false}};
    body["max_completion_tokens"] = 48;
    body["max_tokens"]            = 9;
    body["temperature"]           = 0.7;
    body["top_p"]                 = 0.8;
    body["presence_penalty"]      = 0.3;
    body["frequency_penalty"]     = -0.2;
    body["seed"]                  = -1;
    body["top_k"]                 = 17;
    body["min_p"]                 = 0.05;
    body["timings_per_token"]     = true;
    body["return_progress"]       = true;

    const OpenAIChatRequest request = parse(body);
    failures += check(request.model == "qwen", "model remains in OpenAI envelope");
    failures += check(request.stream && request.include_usage, "stream metadata parsed");
    failures += check(request.timings_per_token && request.return_progress,
                      "llama.cpp response observations remain in the protocol envelope");
    failures += check(request.output_tokens_explicit && request.generation.max_tokens == 48,
                      "max_completion_tokens wins and explicitness stays in envelope");
    failures += check(request.generation.sampling.seed == std::numeric_limits<std::uint64_t>::max(),
                      "signed seed maps modulo 2^64");
    failures +=
        check(request.generation.sampling.top_k == 17 && request.generation.sampling.min_p == 0.05,
              "compatible sampler extensions parsed");
    const ninfer::RequestOptions translated = options(request.generation);
    failures +=
        check(translated.execution.sampling.top_k == 17, "top_k reaches Engine request options");
    {
        // Clients that carry the llama.cpp/Ollama default of 40 must be served,
        // not refused: the sampler's candidate domain is 20, so the value is
        // clamped on the way to the Engine rather than failing the request.
        Json wide                            = body;
        wide["top_k"]                        = 40;
        const ninfer::RequestOptions clamped = options(parse(wide).generation);
        failures += check(clamped.execution.sampling.top_k == 20,
                          "top_k above the candidate domain clamps instead of erroring");
    }
    failures +=
        check(translated.execution.sampling.min_p && *translated.execution.sampling.min_p == 0.05F,
              "min_p reaches Engine request options");
    failures +=
        check(translated.execution.sampling.seed == std::numeric_limits<std::uint64_t>::max(),
              "signed seed reaches Engine request options");

    const OpenAIChatRequest defaults = parse(base_request());
    failures +=
        check(!defaults.stream && !defaults.include_usage && !defaults.output_tokens_explicit &&
                  !defaults.timings_per_token && !defaults.return_progress &&
                  defaults.generation.max_tokens == limits().default_max_tokens,
              "protocol defaults remain outside GenerationRequest");

    Json malformed              = base_request();
    malformed["stream_options"] = true;
    failures += check(api_error([&] { (void)parse(malformed); }).param == "stream_options",
                      "malformed stream_options rejected");
    malformed                      = base_request();
    malformed["timings_per_token"] = "yes";
    failures += check(api_error([&] { (void)parse(malformed); }).param == "timings_per_token",
                      "non-boolean timings_per_token rejected");
    malformed                    = base_request();
    malformed["return_progress"] = 1;
    failures += check(api_error([&] { (void)parse(malformed); }).param == "return_progress",
                      "non-boolean return_progress rejected");
    return failures;
}

int test_standard_field_policy() {
    int failures  = 0;
    auto rejected = [&](const char* key, Json value, const char* code) {
        Json body            = base_request();
        body[key]            = std::move(value);
        const ApiError error = api_error([&] { (void)parse(body); });
        failures += check(error.param == key && error.code == code,
                          std::string(key) + " non-neutral value rejected");
    };

    rejected("n", 2, "n_not_supported");
    rejected("logit_bias", Json{{"12", 1}}, "logit_bias_not_supported");
    {
        Json body                      = base_request();
        body["logprobs"]               = true;
        body["top_logprobs"]           = 5;
        body["logprob_candidates"]     = Json::array({"yes", 17});
        const OpenAIChatRequest parsed = parse(body);
        failures += check(parsed.generation.logprobs && parsed.generation.top_logprobs == 5 &&
                              parsed.generation.logprob_candidates.size() == 2 &&
                              parsed.generation.logprob_candidates[0].text == "yes" &&
                              parsed.generation.logprob_candidates[1].token_id == 17,
                          "logprobs, top_logprobs and candidates reach the generation request");
        failures += check(!parse(base_request()).generation.logprobs, "logprobs default to off");
        Json read_only                      = base_request();
        read_only["prompt_cache_read_only"] = true;
        failures += check(parse(read_only).generation.prompt_cache_read_only &&
                              !parse(base_request()).generation.prompt_cache_read_only,
                          "prompt_cache_read_only reaches the generation request, default off");

        auto invalid = [&](Json request, const char* param, const std::string& what) {
            const ApiError error = api_error([&] { (void)parse(request); });
            failures += check(error.param == param, what);
        };
        Json without_flag            = base_request();
        without_flag["top_logprobs"] = 2;
        invalid(without_flag, "top_logprobs", "top_logprobs without logprobs rejected");
        Json too_many            = body;
        too_many["top_logprobs"] = 21;
        invalid(too_many, "top_logprobs", "top_logprobs above 20 rejected");
        Json bad_candidate                  = body;
        bad_candidate["logprob_candidates"] = Json::array({""});
        invalid(bad_candidate, "logprob_candidates", "empty candidate rejected");
        Json orphan_candidates                  = base_request();
        orphan_candidates["logprob_candidates"] = Json::array({"yes"});
        invalid(orphan_candidates, "logprob_candidates", "candidates without logprobs rejected");
        Json streamed                  = body;
        streamed["stream"]             = true;
        const OpenAIChatRequest s_req  = parse(streamed);
        failures += check(s_req.stream && s_req.generation.logprobs &&
                              s_req.generation.top_logprobs == 5,
                          "streaming logprobs and top_logprobs are accepted");
    }
    rejected("modalities", Json::array({"text", "audio"}), "modality_not_supported");
    rejected("web_search_options", Json::object(), "web_search_not_supported");
    rejected("moderation", Json::object(), "moderation_not_supported");
    rejected("verbosity", "high", "verbosity_not_supported");
    rejected("store", true, "store_not_supported");
    rejected("functions", Json::array({Json{{"name", "legacy"}}}), "legacy_tools_not_supported");

    Json neutral                      = base_request();
    neutral["n"]                      = 1;
    neutral["logit_bias"]             = Json{{"12", 0}, {"13", 0.0}};
    neutral["logprobs"]               = false;
    neutral["top_logprobs"]           = 0;
    neutral["response_format"]        = Json{{"type", "text"}};
    neutral["modalities"]             = Json::array({"text"});
    neutral["audio"]                  = Json{{"voice", "alloy"}};
    neutral["prediction"]             = Json{{"type", "content"}, {"content", "expected"}};
    neutral["verbosity"]              = "medium";
    neutral["store"]                  = false;
    neutral["functions"]              = Json::array();
    neutral["function_call"]          = "auto";
    neutral["metadata"]               = Json{{"trace", "client"}};
    neutral["user"]                   = "user-1";
    neutral["safety_identifier"]      = "safe-1";
    neutral["prompt_cache_key"]       = "cache-1";
    neutral["prompt_cache_options"]   = Json{{"retention", "24h"}};
    neutral["prompt_cache_retention"] = "24h";
    neutral["service_tier"]           = "priority";
    neutral["future_unknown_field"]   = Json{{"value", 1}};
    failures += check(parse(neutral).generation.messages.size() == 1,
                      "neutral controls and advisory hints are accepted");

    // Engine discovery of repeated prefixes stays on unless the request disables automatic
    // caching (fork issue #23).
    failures += check(parse(base_request()).generation.allow_engine_automatic_shared_prefixes,
                      "automatic prefix discovery is enabled by default");
    Json explicit_only                    = base_request();
    explicit_only["prompt_cache_options"] = Json{{"mode", "explicit"}};
    failures += check(!parse(explicit_only).generation.allow_engine_automatic_shared_prefixes,
                      "explicit cache mode disables automatic prefix discovery");

    Json zero_limit                     = base_request();
    zero_limit["max_completion_tokens"] = 0;
    const OpenAIChatRequest zero        = parse(zero_limit);
    failures += check(zero.output_tokens_explicit && zero.generation.max_tokens == 0,
                      "an explicit zero output limit reaches Engine's no-generation path");
    return failures;
}

int test_prompt_cache_boundaries() {
    using Location = ninfer::PromptCacheMarkerLocation;
    using Evidence = ninfer::SharedCandidateEvidence;
    int failures   = 0;
    for (const char* role : {"user", "system", "developer"}) {
        Json body = base_request();
        body["messages"].push_back(Json{{"role", role}, {"content", "complete message"}});
        const auto prepared = prompt(parse(body).generation);
        const auto& markers = prepared.context_cache.markers;
        failures += check(prepared.context_cache.allow_engine_automatic_shared_prefixes,
                          "default OpenAI policy suppressed structural prefix candidates");
        failures += check(
            markers.size() == 1 && markers[0].location == Location::MessagePartBoundary &&
                markers[0].after_message_count == 2 && markers[0].after_message_part_count == 1 &&
                markers[0].evidence == Evidence::DefaultAutomatic,
            std::string(role) + " automatic cache ends at the final source part");
    }

    Json multipart                      = base_request();
    multipart["messages"][0]["content"] = Json::array(
        {Json{{"type", "text"}, {"text", "first"}}, Json{{"type", "text"}, {"text", "second"}}});
    multipart["prompt_cache_options"] = Json{{"mode", "implicit"}};
    const auto requested              = prompt(parse(multipart).generation);
    failures += check(requested.context_cache.allow_engine_automatic_shared_prefixes,
                      "implicit policy suppressed structural prefix candidates");
    failures +=
        check(requested.context_cache.markers.size() == 1 &&
                  requested.context_cache.markers[0].location == Location::MessagePartBoundary &&
                  requested.context_cache.markers[0].after_message_part_count == 2 &&
                  requested.context_cache.markers[0].evidence == Evidence::RequestedAutomatic,
              "requested implicit caching uses the final source part");
    multipart["prompt_cache_options"] = Json{{"mode", "explicit"}};
    const auto disabled               = prompt(parse(multipart).generation);
    failures += check(disabled.context_cache.markers.empty() &&
                          !disabled.context_cache.allow_engine_automatic_shared_prefixes,
                      "explicit mode without markers disables automatic shared writes");

    Json marked                      = base_request();
    marked["messages"][0]["content"] = Json::array();
    for (int index = 0; index < 4; ++index) {
        marked["messages"][0]["content"].push_back(
            Json{{"type", "text"},
                 {"text", "section " + std::to_string(index)},
                 {"prompt_cache_breakpoint", Json{{"mode", "explicit"}}}});
    }
    const auto merged = prompt(parse(marked).generation);
    failures += check(merged.context_cache.markers.size() == 4,
                      "automatic caching reuses an explicitly marked final part");
    for (std::size_t index = 0; index < merged.context_cache.markers.size(); ++index) {
        const auto& marker = merged.context_cache.markers[index];
        failures += check(
            marker.location == Location::MessagePartBoundary &&
                marker.after_message_part_count == index + 1 &&
                ninfer::has_shared_candidate_evidence(marker.evidence, Evidence::ExplicitBoundary),
            "explicit part locations survive automatic merging");
    }
    failures +=
        check(merged.context_cache.markers.size() == 4 &&
                  ninfer::has_shared_candidate_evidence(
                      merged.context_cache.markers.back().evidence, Evidence::DefaultAutomatic),
              "the final explicit part also carries the automatic opportunity");
    marked["messages"][0]["content"].push_back(Json{{"type", "text"}, {"text", "new tail"}});
    const auto full = prompt(parse(marked).generation);
    failures += check(full.context_cache.markers.size() == 4,
                      "automatic caching yields to four explicit boundaries");
    for (std::size_t index = 0; index < full.context_cache.markers.size(); ++index) {
        const auto& marker = full.context_cache.markers[index];
        failures += check(marker.location == Location::MessagePartBoundary &&
                              marker.after_message_part_count == index + 1 &&
                              marker.evidence == Evidence::ExplicitBoundary,
                          "a later implicit target does not displace an explicit boundary");
    }

    Json assistant = base_request();
    assistant["messages"].push_back(Json{{"role", "assistant"}, {"content", "partial answer"}});
    const auto assistant_prompt = prompt(parse(assistant).generation);
    failures += check(assistant_prompt.context_cache.markers.size() == 1 &&
                          assistant_prompt.context_cache.markers[0].location ==
                              Location::MessagePartBoundary &&
                          assistant_prompt.context_cache.markers[0].after_message_count == 2,
                      "assistant content retains its part boundary for continuation");

    Json tool = base_request();
    tool["messages"].push_back(
        Json{{"role", "assistant"},
             {"tool_calls",
              Json::array({Json{{"id", "call_cache"},
                                {"type", "function"},
                                {"function", Json{{"name", "lookup"}, {"arguments", "{}"}}}}})}});
    tool["messages"].push_back(
        Json{{"role", "tool"}, {"tool_call_id", "call_cache"}, {"content", "result"}});
    const auto tool_prompt = prompt(parse(tool).generation);
    failures +=
        check(tool_prompt.context_cache.markers.size() == 1 &&
                  tool_prompt.context_cache.markers[0].location == Location::MessagePartBoundary &&
                  tool_prompt.context_cache.markers[0].after_message_count == 3,
              "tool results retain their content boundary when a result group grows");
    return failures;
}

int test_constrained_decoding_extensions() {
    int failures               = 0;
    Json body                  = base_request();
    body["structured_outputs"] = Json{{"choice", {"", "yes", "你好"}}};
    const auto choice          = options(parse(body).generation).constraint;
    failures += check(choice == ninfer::OutputConstraint::choice({"", "yes", "你好"}),
                      "choice literals were changed in Engine translation");
    body["structured_outputs"] = Json{{"regex", ""}};
    failures +=
        check(options(parse(body).generation).constraint == ninfer::OutputConstraint::regex(""),
              "empty regex was dropped in Engine translation");
    for (const auto& value : {Json{{"choice", Json::array()}}, Json{{"choice", {"a", 1}}},
                              Json{{"regex", 7}}, Json{{"regex", "a"}, {"choice", {"a"}}}}) {
        body["structured_outputs"] = value;
        failures += check(api_error([&] { (void)parse(body); }).status == 400,
                          "invalid choice/regex request accepted");
    }
    for (const auto kind :
         {ninfer::RequestErrorKind::InvalidChoice, ninfer::RequestErrorKind::InvalidRegex}) {
        const auto param = kind == ninfer::RequestErrorKind::InvalidChoice
                               ? "structured_outputs.choice"
                               : "structured_outputs.regex";
        const auto error = request_error_to_api_error(ninfer::RequestError(kind, "invalid"), param);
        failures += check(error.status == 400 && error.param == param &&
                              error.code == (kind == ninfer::RequestErrorKind::InvalidChoice
                                                 ? "invalid_choice"
                                                 : "invalid_regex"),
                          "choice/regex error was misclassified");
    }
    body["structured_outputs"] = Json{{"grammar", "root ::= \"yes\" | \"no\""}};
    const auto parsed          = parse(body);
    failures += check(parsed.generation.constraint->source == "root ::= \"yes\" | \"no\"" &&
                          options(parsed.generation).constraint == parsed.generation.constraint,
                      "GBNF must survive protocol-to-Engine translation");
    body["stop"] = "yes";
    failures +=
        check(parse(body).generation.constraint && !parse(body).generation.stop_strings.empty(),
              "grammar/custom-stop request did not reach the Frontend");
    for (const auto& value : {Json{{"grammar", ""}}, Json{{"json", Json::object()}}, Json("bad")}) {
        body                       = base_request();
        body["structured_outputs"] = value;
        failures += check(api_error([&] { (void)parse(body); }).status == 400,
                          "malformed structured_outputs accepted");
    }
    for (const char* alias :
         {"grammar", "guided_json", "guided_regex", "guided_choice", "guided_grammar"}) {
        body        = base_request();
        body[alias] = "root ::= \"yes\"";
        failures += check(api_error([&] { (void)parse(body); }).param == alias,
                          "unsupported constrained-decoding alias accepted");
    }
    body                    = base_request();
    body["response_format"] = Json{{"type", "json_object"}};
    failures += check(options(parse(body).generation).constraint->kind ==
                          ninfer::OutputConstraintKind::JsonObject,
                      "JSON object mode lost in Engine translation");
    const Json schema = {
        {"type", "object"},
        {"properties", {{"description", {{"type", "string"}}}, {"a", {{"type", "integer"}}}}}};
    body["response_format"] =
        Json{{"type", "json_schema"},
             {"json_schema", {{"name", "answer"}, {"strict", false}, {"schema", schema}}}};
    const auto typed = parse(body).generation;
    failures += check(typed.constraint->kind == ninfer::OutputConstraintKind::JsonSchema &&
                          typed.constraint->source == schema.dump() &&
                          typed.constraint_param == "response_format.json_schema.schema",
                      "JSON schema source/order or diagnostic location lost");
    body["tools"] = Json::array(
        {Json{{"type", "function"},
              {"function", {{"name", "lookup"}, {"parameters", {{"type", "object"}}}}}}});
    const auto combined = parse(body).generation;
    failures +=
        check(combined.constraint && combined.uses_tools(), "JSON output blocked active tools");
    const std::vector<std::string> schema_paths{combined.tools[0].schema_param};
    const auto tool_error = request_error_to_api_error(
        ninfer::RequestError(ninfer::RequestErrorKind::UnsupportedJsonSchema, "bad tool schema",
                             "/0/parameters/properties/x/format",
                             ninfer::RequestErrorSource::Tools),
        combined.constraint_param, schema_paths);
    failures += check(tool_error.param == "tools/0/function/parameters/properties/x/format",
                      "combined request attributed tool error to body schema");
    body["structured_outputs"] = Json{{"grammar", "root ::= \"x\""}};
    failures +=
        check(api_error([&] { (void)parse(body); }).status == 400, "conflicting formats accepted");
    const auto error = request_error_to_api_error(
        ninfer::RequestError(ninfer::RequestErrorKind::UnsupportedJsonSchema, "unsupported keyword",
                             "/properties/x/format"),
        typed.constraint_param);
    failures += check(error.param == "response_format.json_schema.schema/properties/x/format" &&
                          error.code == "unsupported_json_schema",
                      "schema error lost its source path");
    return failures;
}

Json function_tool(std::string name = "weather", bool strict = false) {
    return Json{{"type", "function"},
                {"function", Json{{"name", std::move(name)},
                                  {"description", "Get weather"},
                                  {"parameters", Json{{"type", "object"}}},
                                  {"strict", strict}}}};
}

int test_tools() {
    int failures                      = 0;
    Json body                         = base_request();
    body["tools"]                     = Json::array({function_tool()});
    const OpenAIChatRequest automatic = parse(body);
    failures += check(automatic.generation.uses_tools(), "function tools default to auto");
    failures += check(automatic.generation.constrains_tools() &&
                          !options(automatic.generation).output.preserve_special_tokens,
                      "ordinary auto tools must receive basic constraints");
    failures += check(prompt(automatic.generation).options.tool_jsons.size() == 1,
                      "auto tools reach PromptInput");
    body["tool_constraints"] = "auto";
    failures += check(!parse(body).generation.constrains_tools(),
                      "explicit auto did not select request-driven constraints");
    body["tool_choice"] = "required";
    failures +=
        check(parse(body).generation.constrains_tools(), "auto relaxed required tool choice");
    body.erase("tool_choice");
    body.erase("tool_constraints");

    body["tools"][0]["future_item_field"]                 = "ignored";
    body["tools"][0]["function"]["future_function_field"] = "ignored";
    const std::string normalized_definition = prompt(parse(body).generation).options.tool_jsons[0];
    failures += check(normalized_definition.find("future_item_field") == std::string::npos &&
                          normalized_definition.find("future_function_field") == std::string::npos,
                      "unknown tool fields do not silently alter the model prompt");

    body["tool_choice"]          = "none";
    body["parallel_tool_calls"]  = false;
    const OpenAIChatRequest none = parse(body);
    failures += check(!none.generation.uses_tools() &&
                          prompt(none.generation).options.tool_jsons.size() == 1,
                      "tool_choice none keeps declarations in the prompt");

    body.erase("parallel_tool_calls");
    body["tool_choice"] = "required";
    failures += check(parse(body).generation.tool_choice.mode == ToolChoiceMode::Required,
                      "required choice reaches generation");
    body["tool_choice"] = Json{{"type", "function"}, {"function", Json{{"name", "weather"}}}};
    failures += check(parse(body).generation.tool_choice.allowed_names ==
                              std::vector<std::string>{"weather"} &&
                          !parse(body).generation.tool_choice.parallel,
                      "named choice selects exactly one invocation");

    body          = base_request();
    body["tools"] = Json::array({function_tool(), function_tool("search")});
    body["tool_choice"] =
        Json{{"type", "allowed_tools"},
             {"allowed_tools",
              Json{{"mode", "auto"},
                   {"tools", Json::array({Json{{"type", "function"}, {"name", "search"}}})}}}};
    const GenerationRequest allowed = parse(body).generation;
    failures += check(allowed.tools.size() == 2 &&
                          allowed.tool_choice.allowed_names == std::vector<std::string>{"search"} &&
                          prompt(allowed).options.tool_jsons.size() == 2,
                      "allowed_tools preserves declarations and selects callable names");

    // OpenAI's Chat Completions reference spells the entries with a nested function object.
    body["tool_choice"] =
        Json{{"type", "allowed_tools"},
             {"allowed_tools",
              Json{{"mode", "required"},
                   {"tools", Json::array({Json{{"type", "function"},
                                               {"function", Json{{"name", "search"}}}}})}}}};
    const GenerationRequest nested_allowed = parse(body).generation;
    failures +=
        check(nested_allowed.tool_choice.allowed_names == std::vector<std::string>{"search"} &&
                  nested_allowed.tool_choice.mode == ToolChoiceMode::Required,
              "allowed_tools rejects the documented nested function entry");

    body["tool_choice"] =
        Json{{"type", "allowed_tools"},
             {"mode", "auto"},
             {"tools", Json::array({Json{{"type", "function"}, {"name", "weather"}}})}};
    const GenerationRequest direct_allowed = parse(body).generation;
    failures +=
        check(direct_allowed.tools.size() == 2 &&
                  direct_allowed.tool_choice.allowed_names == std::vector<std::string>{"weather"},
              "direct allowed_tools compatibility shape is accepted");
    body["tool_choice"]["mode"] = "required";
    failures += check(parse(body).generation.tool_choice.mode == ToolChoiceMode::Required,
                      "allowed_tools required reaches generation");
    body["tool_choice"]["mode"]             = "auto";
    body["tool_choice"]["tools"][0]["name"] = "missing";
    failures += check(api_error([&] { (void)parse(body); }).param == "tool_choice",
                      "allowed_tools rejects names absent from the declared tool set");

    body          = base_request();
    body["tools"] = Json::array({function_tool("weather", true)});
    failures += check(
        parse(body).generation.tools[0].strict &&
            Json::parse(
                prompt(parse(body).generation).options.tool_jsons[0])["function"]["strict"] == true,
        "strict survives prompt and request translation");
    body["tools"] = Json::array({Json{{"type", "custom"}, {"name", "shell"}}});
    failures += check(api_error([&] { (void)parse(body); }).code == "tool_type_not_supported",
                      "custom tools rejected");

    body                        = base_request();
    body["tools"]               = Json::array({function_tool()});
    body["parallel_tool_calls"] = false;
    failures += check(!parse(body).generation.tool_choice.parallel,
                      "parallel_tool_calls=false reaches generation");
    body.erase("tools");
    failures += check(parse(body).generation.tools.empty(),
                      "parallel_tool_calls=false is neutral without tools");
    body["tool_choice"] = "auto";
    failures +=
        check(parse(body).generation.tools.empty(), "tool_choice auto is neutral without tools");

    Json history = base_request();
    history["messages"] =
        Json::array({Json{{"role", "user"}, {"content", "weather?"}},
                     Json{{"role", "assistant"},
                          {"content", nullptr},
                          {"tool_calls",
                           Json::array({Json{{"id", "call_1"},
                                             {"type", "function"},
                                             {"function", Json{{"name", "weather"},
                                                               {"arguments", "not-json-yet"}}}}})}},
                     Json{{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "sunny"}}});
    failures += check(parse(history).generation.has_tool_history(),
                      "tool-call history follows wire types without inventing JSON validation");

    Json mixed_assistant        = base_request();
    mixed_assistant["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "inspect"}},
         Json{{"role", "assistant"},
              {"content", "I will inspect it"},
              {"tool_calls",
               Json::array({Json{
                   {"id", "call_2"},
                   {"type", "function"},
                   {"function", Json{{"name", "inspect"}, {"arguments", R"({"path":"a"})"}}}}})}}});
    const GenerationRequest mixed_request  = parse(mixed_assistant).generation;
    const ninfer::PromptInput mixed_prompt = prompt(mixed_request);
    failures += check(mixed_request.messages[1].cache_boundary_after &&
                          !mixed_request.messages[1].content[0].cache_boundary_after &&
                          !mixed_prompt.context_cache.markers.empty() &&
                          mixed_prompt.context_cache.markers.back().location ==
                              ninfer::PromptCacheMarkerLocation::MessageBoundary &&
                          mixed_prompt.context_cache.markers.back().after_message_count == 2,
                      "automatic caching stops after a complete assistant text/tool-call turn");

    const Json ordered = Json::parse(
        R"({"model":"qwen","messages":[{"role":"user","content":"probe"}],"tools":[{"type":"function","function":{"name":"probe","parameters":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}}}}}]})");
    const ninfer::PromptInput ordered_prompt = prompt(parse(ordered).generation);
    failures += check(
        ordered_prompt.options.tool_jsons.size() == 1 &&
            ordered_prompt.options.tool_jsons.front() ==
                R"({"type":"function","function":{"name":"probe","parameters":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}}},"strict":false}})",
        "OpenAI Chat changed tool-schema member order before PromptInput");
    return failures;
}

int test_messages_and_media() {
    int failures                   = 0;
    Json body                      = base_request();
    body["messages"][0]["content"] = Json::array(
        {Json{{"type", "text"}, {"text", "alpha"}}, Json{{"type", "text"}, {"text", "beta"}}});
    const ninfer::PromptInput translated = prompt(parse(body).generation);
    failures += check(translated.messages[0].parts.size() == 2 &&
                          translated.messages[0].parts[0].text == "alpha" &&
                          translated.messages[0].parts[1].text == "beta",
                      "adjacent text parts preserve exact text without inserted newline");

    body                           = base_request();
    body["messages"][0]["content"] = Json::array(
        {Json{{"type", "image_url"},
              {"image_url", Json{{"url", "https://example.test/a.png"}, {"detail", "auto"}}}},
         Json{{"type", "video_url"}, {"video_url", "https://example.test/a.mp4"}}});
    const GenerationRequest media = parse(body).generation;
    failures += check(media.media_item_count() == 2 &&
                          media.messages[0].content[0].kind == ContentKind::Image &&
                          media.messages[0].content[1].kind == ContentKind::Video,
                      "image and video compatibility inputs normalize to Engine media");

    body["messages"][0]["content"][0]["image_url"]["detail"] = "high";
    failures += check(api_error([&] { (void)parse(body); }).code == "image_detail_not_supported",
                      "explicit image preprocessing detail rejected");

    auto content_rejected = [&](const char* role, const char* type) {
        Json invalid                   = base_request();
        invalid["messages"][0]["role"] = role;
        invalid["messages"][0]["content"] =
            Json::array({Json{{"type", type}, {type, "https://example.test/x"}}});
        return api_error([&] { (void)parse(invalid); }).code == "modality_not_supported";
    };
    failures +=
        check(content_rejected("assistant", "image_url"), "assistant media history rejected");
    failures += check(content_rejected("system", "image_url"),
                      "system media rejected at protocol boundary");

    body["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "capture it"}},
         Json{{"role", "assistant"},
              {"content", nullptr},
              {"tool_calls",
               Json::array({Json{{"id", "call_capture"},
                                 {"type", "function"},
                                 {"function", Json{{"name", "capture"}, {"arguments", "{}"}}}}})}},
         Json{{"role", "tool"},
              {"tool_call_id", "call_capture"},
              {"content",
               Json::array({Json{{"type", "text"}, {"text", "captured"}},
                            Json{{"type", "image_url"},
                                 {"image_url", Json{{"url", "https://example.test/capture.png"},
                                                    {"detail", "auto"}}}}})}}});
    const GenerationRequest tool_image = parse(body).generation;
    failures += check(tool_image.messages.back().role == ninfer::ChatRole::Tool &&
                          tool_image.messages.back().tool_call_id == "call_capture" &&
                          tool_image.messages.back().content.size() == 2 &&
                          tool_image.messages.back().content[0].kind == ContentKind::Text &&
                          tool_image.messages.back().content[1].kind == ContentKind::Image,
                      "tool result text and image parts normalize to one tool turn");

    body["messages"].back()["content"] = Json::array(
        {Json{{"type", "video_url"}, {"video_url", "https://example.test/capture.mp4"}}});
    failures += check(api_error([&] { (void)parse(body); }).code == "modality_not_supported",
                      "tool result video remains outside the Chat compatibility extension");

    body = base_request();
    body["messages"][0]["content"] =
        Json::array({Json{{"type", "input_audio"}, {"input_audio", Json::object()}}});
    failures += check(api_error([&] { (void)parse(body); }).code == "modality_not_supported",
                      "input audio rejected");
    body["messages"][0]["content"] =
        Json::array({Json{{"type", "file"}, {"file", Json::object()}}});
    failures += check(api_error([&] { (void)parse(body); }).code == "modality_not_supported",
                      "file input rejected");

    body                        = base_request();
    body["messages"][0]["name"] = "speaker";
    failures += check(api_error([&] { (void)parse(body); }).code == "message_name_not_supported",
                      "message name rejected");

    body = base_request();
    body["messages"].push_back(Json{
        {"role", "assistant"},
        {"content", nullptr},
        {"tool_calls",
         Json::array({Json{{"id", "call_1"},
                           {"type", "function"},
                           {"function", Json{{"name", "get_status"}, {"arguments", "{}"}}}}})}});
    body["messages"].push_back(Json{
        {"role", "tool"}, {"name", "get_status"}, {"tool_call_id", "call_1"}, {"content", "ok"}});
    const GenerationRequest named_tool_history = parse(body).generation;
    const ChatTurn& named_tool                 = named_tool_history.messages.back();
    failures += check(named_tool.role == ninfer::ChatRole::Tool &&
                          named_tool.tool_call_id == "call_1" && !named_tool.tool_result_name &&
                          named_tool.content.size() == 1 && named_tool.content[0].text == "ok",
                      "tool message name is an ignored compatibility extension");

    body["messages"].back()["name"] = Json::array();
    failures +=
        check(api_error([&] { (void)parse(body); }).message == "message name must be a string",
              "tool message name remains type checked");

    body                           = base_request();
    body["messages"][0]["name"]    = "";
    body["messages"][0]["content"] = Json::array();
    failures += check(parse(body).generation.messages[0].content.empty(),
                      "empty names and empty content arrays remain neutral");

    body = base_request();
    body["messages"].push_back(
        Json{{"role", "assistant"},
             {"content", Json::array({Json{{"type", "refusal"}, {"refusal", "part"}}})},
             {"refusal", "top-level"}});
    const GenerationRequest refusal_history = parse(body).generation;
    const ChatTurn& refusal                 = refusal_history.messages.back();
    failures += check(refusal.content.size() == 2 && refusal.content[0].text == "part" &&
                          refusal.content[1].text == "top-level",
                      "assistant refusal history is preserved as assistant text");

    body = base_request();
    body["messages"].push_back(Json{{"role", "assistant"}});
    failures += check(parse(body).generation.messages.back().content.empty(),
                      "an empty assistant history turn is representable");

    body["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "run it"}},
         Json{{"role", "assistant"},
              {"content", nullptr},
              {"function_call", Json{{"name", "legacy"}, {"arguments", R"({"value":1})"}}}},
         Json{{"role", "function"}, {"name", "legacy"}, {"content", "done"}}});
    const GenerationRequest legacy = parse(body).generation;
    failures += check(legacy.messages[1].tool_calls.size() == 1 &&
                          legacy.messages[1].tool_calls[0].name == "legacy" &&
                          legacy.messages[2].role == ninfer::ChatRole::Tool,
                      "legacy function-call history lowers to Engine tool history");

    body["messages"] = Json::array(
        {Json{{"role", "assistant"},
              {"content", nullptr},
              {"tool_calls",
               Json::array({Json{{"id", ""},
                                 {"type", "function"},
                                 {"function", Json{{"name", "weather"}, {"arguments", "{}"}}}}})}},
         Json{{"role", "tool"}, {"tool_call_id", ""}, {"content", "done"}}});
    failures += check(parse(body).generation.has_tool_history(),
                      "string tool-call identifiers may be empty without changing history");
    return failures;
}

int test_reasoning_and_extensions() {
    int failures = 0;
    Json body    = base_request();
    body["messages"].push_back(Json{{"role", "assistant"},
                                    {"content", "answer"},
                                    {"reasoning_content", "thought"},
                                    {"reasoning", "thought"}});
    failures += check(parse(body).generation.messages.back().reasoning_content == "thought",
                      "assistant reasoning aliases normalize");
    body["messages"].back()["reasoning"] = "different";
    failures += check(api_error([&] { (void)parse(body); }).code == "conflicting_template_option",
                      "conflicting assistant reasoning aliases rejected");
    body["messages"].back()["reasoning_content"] = "";
    failures += check(parse(body).generation.messages.back().reasoning_content == "different",
                      "an empty reasoning alias does not conflict with a meaningful alias");
    body = base_request();
    body["messages"].push_back(Json{
        {"role", "assistant"}, {"content", nullptr}, {"reasoning_content", "unfinished thought"}});
    failures +=
        check(parse(body).generation.messages.back().reasoning_content == "unfinished thought",
              "reasoning-only assistant history is preserved");

    body                         = base_request();
    body["enable_thinking"]      = true;
    body["preserve_thinking"]    = false;
    body["chat_template_kwargs"] = Json{{"enable_thinking", true}, {"preserve_thinking", false}};
    const GenerationRequest normalized = parse(body).generation;
    failures += check(normalized.enable_thinking == true && normalized.preserve_thinking == false,
                      "Qwen/vLLM template aliases normalize");
    body["chat_template_kwargs"]["enable_thinking"] = false;
    failures += check(api_error([&] { (void)parse(body); }).code == "conflicting_template_option",
                      "conflicting thinking aliases rejected");
    body                         = base_request();
    body["chat_template_kwargs"] = Json{{"future", 1}};
    failures +=
        check(Json::parse(parse(body).generation.chat_template_kwargs_json).at("future") == 1,
              "custom template keyword did not survive protocol parsing");
    body["chat_template_kwargs"] = Json{{"future", nullptr}};
    failures += check(parse(body).generation.messages.size() == 1,
                      "null unknown template option is neutral");

    body                         = base_request();
    body["reasoning_effort"]     = "high";
    const GenerationRequest high = parse(body).generation;
    failures += check(high.reasoning_effort == RequestedReasoningEffort::High,
                      "a standard effort the template lacks was not parsed");
    ApiError effort = api_error([&] { (void)semantics(high); });
    failures += check(effort.status == 400 && effort.code == "reasoning_effort_not_supported" &&
                          effort.param == "reasoning_effort" &&
                          effort.message == "Unexpected reasoning effort high. Supported types are "
                                            "xhigh (default), medium, and low.",
                      "Chat Completions reasoning_effort:high did not name the supported efforts");
    body                         = base_request();
    body["chat_template_kwargs"] = Json{{"reasoning_effort", "minimal"}};
    const GenerationRequest minimal_kwargs = parse(body).generation;
    failures += check(minimal_kwargs.reasoning_effort == RequestedReasoningEffort::Minimal,
                      "chat_template_kwargs.reasoning_effort did not populate parsed request");
    effort                       = api_error([&] { (void)semantics(minimal_kwargs); });
    failures += check(effort.code == "reasoning_effort_not_supported" &&
                          effort.param == "reasoning_effort" &&
                          effort.message == "Unexpected reasoning effort minimal. Supported types "
                                            "are xhigh (default), medium, and low.",
                      "chat_template_kwargs.reasoning_effort bypassed template validation");
    body["chat_template_kwargs"] = Json{{"reasoning_effort", "low"}};
    failures +=
        check(semantics(parse(body).generation).reasoning_effort == ninfer::ReasoningEffort::Low,
              "a supported kwargs effort was not resolved");
    body["reasoning_effort"] = "high";
    failures += check(api_error([&] { (void)parse(body); }).code == "conflicting_template_option",
                      "conflicting top-level and kwargs reasoning_effort not rejected at parse");
    body                     = base_request();
    body["reasoning_effort"] = "off";
    const GenerationRequest off_effort = parse(body).generation;
    failures += check(off_effort.reasoning_effort == RequestedReasoningEffort::None &&
                          semantics(off_effort).enable_thinking == false &&
                          semantics(off_effort).reasoning_effort == ninfer::ReasoningEffort::None,
                      "Qwen4 reasoning_effort:off did not map cleanly to disabled thinking");
    body                         = base_request();
    body["chat_template_kwargs"] = Json{{"reasoning_effort", "off"}};
    const GenerationRequest off_kwargs = parse(body).generation;
    failures += check(off_kwargs.reasoning_effort == RequestedReasoningEffort::None &&
                          semantics(off_kwargs).enable_thinking == false,
                      "chat_template_kwargs.reasoning_effort:off did not disable thinking");
    body["enable_thinking"] = true;
    failures += check(api_error([&] { (void)semantics(parse(body).generation); }).code ==
                          "conflicting_template_option",
                      "reasoning_effort:off did not conflict with enable_thinking:true");

    body                        = base_request();
    body["repetition_penalty"]  = 1.0;
    body["mm_processor_kwargs"] = Json{{"max_pixels", nullptr}};
    failures +=
        check(parse(body).generation.messages.size() == 1, "neutral ecosystem defaults accepted");
    body                        = base_request();
    body["mm_processor_kwargs"] = Json{{"max_pixels", 100}};
    failures +=
        check(api_error([&] { (void)parse(body); }).code == "mm_processor_kwargs_not_supported",
              "non-empty media processor kwargs rejected");
    return failures;
}

int test_stops_and_ranges() {
    int failures                            = 0;
    Json body                               = base_request();
    body["stop"]                            = Json::array({"A", "B"});
    const ninfer::RequestOptions translated = options(parse(body).generation);
    failures += check(translated.stop.strings.size() == 4,
                      "each stop string applies to Content and Reasoning");
    failures += check(translated.stop.strings[0].channel == ninfer::OutputChannel::Content &&
                          translated.stop.strings[1].channel == ninfer::OutputChannel::Reasoning,
                      "stop channel ordering is explicit");

    body["stop"] = Json::array({"1", "2", "3", "4", "5"});
    failures += check(api_error([&] { (void)parse(body); }).param == "stop",
                      "more than four stop strings rejected");
    body["stop"] = "";
    failures +=
        check(api_error([&] { (void)parse(body); }).param == "stop", "empty stop string rejected");

    // The translator still owns the sampler value range; above the 20-candidate
    // domain it now clamps instead of erroring, so a client carrying the common
    // default of 40 is served rather than refused. Negative values remain errors.
    body                               = base_request();
    body["top_k"]                      = 21;
    const GenerationRequest wide_top_k = parse(body).generation;
    failures += check(options(wide_top_k).execution.sampling.top_k == 20,
                      "Engine translator clamps top_k to the candidate domain");
    body                              = base_request();
    body["top_k"]                     = -3;
    const GenerationRequest bad_top_k = parse(body).generation;
    failures += check(api_error([&] { (void)options(bad_top_k); }).param == "top_k",
                      "Engine translator still rejects negative top_k");
    body["top_k"]                         = 5;
    body["min_p"]                         = 1.1;
    const GenerationRequest invalid_min_p = parse(body).generation;
    failures += check(api_error([&] { (void)options(invalid_min_p); }).param == "min_p",
                      "min_p range enforced by common Engine translator");
    return failures;
}

GenerationOutcome sample_outcome() {
    GenerationOutcome outcome;
    outcome.text                                  = "answer";
    outcome.reasoning                             = "thought";
    outcome.prompt_tokens                         = 20;
    outcome.completion_tokens                     = 7;
    outcome.reasoning_tokens                      = 3;
    outcome.finish_reason                         = ninfer::FinishReason::StopToken;
    outcome.stats.reused_prompt_tokens            = 12;
    outcome.stats.timings.prompt_wall_seconds     = 0.04;
    outcome.stats.timings.generation_wall_seconds = 0.03;
    outcome.stats.speculative.drafted_tokens      = 9;
    outcome.stats.speculative.accepted_tokens     = 6;
    return outcome;
}

OpenAIChatResponseIdentity identity() {
    return OpenAIChatResponseIdentity{.id = "chatcmpl-test", .model = "qwen", .created = 42};
}

int test_aggregate_response() {
    int failures              = 0;
    GenerationOutcome outcome = sample_outcome();
    Json response             = Json::parse(make_chat_completion_response(identity(), outcome));
    failures += check(response["choices"][0]["message"]["content"] == "answer" &&
                          response["choices"][0]["message"]["reasoning_content"] == "thought" &&
                          response["choices"][0]["message"]["refusal"].is_null(),
                      "aggregate response separates reasoning and content");
    failures += check(response["choices"][0]["logprobs"].is_null(),
                      "aggregate choice carries nullable logprobs");
    failures += check(response["usage"]["prompt_tokens_details"]["cached_tokens"] == 12 &&
                          response["usage"]["completion_tokens_details"]["reasoning_tokens"] == 3,
                      "aggregate usage exposes cache hits and reasoning tokens");
    failures += check(
        response["timings"]["cache_n"] == 12 && response["timings"]["prompt_n"] == 8 &&
            response["timings"]["prompt_ms"] == 40.0 &&
            response["timings"]["prompt_per_second"] == 200.0 &&
            response["timings"]["predicted_n"] == 7 &&
            response["timings"]["predicted_ms"] == 30.0 &&
            response["timings"]["predicted_per_second"] == 200.0 &&
            response["timings"]["draft_n"] == 9 && response["timings"]["draft_n_accepted"] == 6,
        "aggregate timings use exact cache and N-1 generation intervals");

    outcome.text.clear();
    outcome.tool_calls.push_back(ninfer::GeneratedToolCall{
        .name = "Edit",
        .arguments_json =
            R"({"file_path":"/tmp/probe.cpp","old_string":"old","new_string":"new"})"});
    response         = Json::parse(make_chat_completion_response(identity(), outcome));
    const Json& call = response["choices"][0]["message"]["tool_calls"][0];
    failures += check(response["choices"][0]["finish_reason"] == "tool_calls" &&
                          response["choices"][0]["message"]["content"].is_null(),
                      "aggregate tool call has OpenAI terminal shape");
    failures += check(
        call["id"].get<std::string>().starts_with("call_") && call["function"]["name"] == "Edit" &&
            !Json::parse(call["function"]["arguments"].get<std::string>()).contains("replace_all"),
        "OpenAI adapter owns wire tool-call identifiers");
    outcome.finish_reason    = ninfer::FinishReason::OutputLimit;
    outcome.stats.constraint = ninfer::ConstraintObservation{
        .branch = ninfer::ConstraintOutputBranch::Tools, .complete = true, .terminated = false};
    response = Json::parse(make_chat_completion_response(identity(), outcome));
    failures += check(response["choices"][0]["finish_reason"] == "length" &&
                          response["choices"][0]["message"]["tool_calls"].size() == 1 &&
                          response["constraint"]["complete"] == true &&
                          response["constraint"]["terminated"] == false,
                      "length limit lost a completed call or hid the interruption");
    return failures;
}

int test_stream_response() {
    int failures = 0;
    OpenAIChatStream stream(identity(), true);
    Json role = parse_sse(stream.start());
    failures += check(role["choices"][0]["delta"]["role"] == "assistant" &&
                          role["choices"][0]["logprobs"].is_null() && role["usage"].is_null(),
                      "stream starts with role, nullable logprobs, and null usage");
    Json reasoning = parse_sse(stream.reasoning_delta("thought"));
    Json content   = parse_sse(stream.content_delta("ans"));
    failures += check(reasoning["choices"][0]["delta"]["reasoning_content"] == "thought" &&
                          content["choices"][0]["delta"]["content"] == "ans",
                      "stream separates reasoning and content deltas");

    GenerationOutcome outcome = sample_outcome();
    outcome.token_logprobs.push_back(TokenLogprobPosition{
        .sampled = TokenLogprobEntry{.token_id    = 101,
                                     .bytes       = "ans",
                                     .logprob     = -0.25F,
                                     .raw_logprob = -0.25F},
        .top     = {TokenLogprobEntry{.token_id    = 101,
                                      .bytes       = "ans",
                                      .logprob     = -0.25F,
                                      .raw_logprob = -0.25F}},
    });
    outcome.stats.constraint        = ninfer::ConstraintObservation{
               .branch = ninfer::ConstraintOutputBranch::Content, .complete = true, .terminated = true};
    const std::vector<std::string> events = stream.finish(outcome);
    failures +=
        check(events.size() == 4, "finish emits buffered suffix, terminal, usage, and done");
    failures += check(parse_sse(events[0])["choices"][0]["delta"]["content"] == "wer" &&
                          parse_sse(events[0])["choices"][0]["logprobs"].is_null(),
                      "terminal content suffix is emitted exactly once with null logprobs");
    const Json finish_chunk = parse_sse(events[1]);
    failures += check(finish_chunk["choices"][0]["finish_reason"] == "stop" &&
                          finish_chunk["choices"][0]["logprobs"]["content"].size() == 1 &&
                          finish_chunk["choices"][0]["logprobs"]["content"][0]["token"] == "ans" &&
                          finish_chunk["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
                                      .size() == 1,
                      "stream terminal finish chunk carries finish_reason and logprobs");
    const Json usage = parse_sse(events[2]);
    failures += check(usage["choices"].empty() &&
                          usage["usage"]["prompt_tokens_details"]["cached_tokens"] == 12 &&
                          usage["usage"]["completion_tokens_details"]["reasoning_tokens"] == 3 &&
                          usage["timings"]["predicted_n"] == 7,
                      "dedicated stream usage carries token accounting and terminal timings");
    failures += check(events.back() == "data: [DONE]\n\n", "stream ends with DONE sentinel");
    failures += check(usage["constraint"]["branch"] == "content" &&
                          usage["constraint"]["terminated"] == true &&
                          !parse_sse(events[0]).contains("constraint") &&
                          !parse_sse(events[1]).contains("constraint"),
                      "Chat constraint state must appear once, with terminal usage");

    OpenAIChatStream mismatch(identity(), false);
    (void)mismatch.start();
    (void)mismatch.content_delta("different");
    failures += check(throws_logic([&] { (void)mismatch.finish(outcome); }),
                      "stream encoder rejects terminal/content divergence");

    OpenAIChatStream tool_stream(identity(), false);
    (void)tool_stream.start();
    GenerationOutcome tool_outcome;
    tool_outcome.tool_calls.push_back(ninfer::GeneratedToolCall{
        .name = "Edit", .arguments_json = R"({"file_path":"/tmp/probe.cpp"})"});
    tool_outcome.finish_reason = ninfer::FinishReason::StopToken;
    const auto tool_events     = emit_tools(tool_stream, tool_outcome.tool_calls);
    const auto tool_finish     = tool_stream.finish(tool_outcome);
    const Json tool_delta      = parse_sse(tool_events[0]);
    failures += check(
        tool_delta["choices"][0]["delta"]["tool_calls"][0]["id"].get<std::string>().starts_with(
            "call_") &&
            tool_delta["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == "Edit" &&
            parse_sse(tool_finish[0])["choices"][0]["finish_reason"] == "tool_calls",
        "stream encoder owns stable OpenAI tool-call shape");
    OpenAIChatStream interrupted(identity(), false);
    (void)interrupted.start();
    tool_outcome.finish_reason = ninfer::FinishReason::OutputLimit;
    (void)emit_tools(interrupted, tool_outcome.tool_calls);
    const auto partial_events = interrupted.finish(tool_outcome);
    failures += check(parse_sse(partial_events[0])["choices"][0]["finish_reason"] == "length",
                      "streamed completed call hid a later truncation");
    return failures;
}

int test_stream_observations() {
    int failures = 0;
    OpenAIChatStream stream(identity(), true, true, true);
    const Json role = parse_sse(stream.start());
    failures += check(!role.contains("timings") && !role.contains("prompt_progress"),
                      "transport role chunk precedes Engine observations");

    stream.note_start(
        ninfer::GenerationStart{.prompt = {.prompt_tokens = 32}, .reused_prompt_tokens = 12});
    const Json initial = parse_sse(stream.initial_prompt_progress());
    failures +=
        check(initial["choices"][0]["delta"].empty() && initial["prompt_progress"]["total"] == 32 &&
                  initial["prompt_progress"]["cache"] == 12 &&
                  initial["prompt_progress"]["processed"] == 12 &&
                  initial["prompt_progress"]["time_ms"] == 0,
              "initial prompt progress begins at the admitted cache frontier");

    const Json middle = parse_sse(stream.prompt_progress(ninfer::PromptProgress{
        .total_prompt_tokens     = 32,
        .reused_prompt_tokens    = 12,
        .processed_prompt_tokens = 20,
        .elapsed_ns              = 57000000,
    }));
    failures += check(middle["prompt_progress"]["processed"] == 20 &&
                          middle["prompt_progress"]["time_ms"] == 57,
                      "prompt progress exposes a cumulative completed frontier");
    const Json complete = parse_sse(stream.prompt_progress(ninfer::PromptProgress{
        .total_prompt_tokens     = 32,
        .reused_prompt_tokens    = 12,
        .processed_prompt_tokens = 32,
        .elapsed_ns              = 100000000,
    }));
    failures +=
        check(complete["prompt_progress"]["processed"] == complete["prompt_progress"]["total"],
              "final prompt progress reaches the complete prompt");

    stream.note_timing(ninfer::GenerationTimingObservation{
        .generated_tokens = 1, .prompt_elapsed_ns = 110000000, .generation_elapsed_ns = 0});
    stream.note_timing(ninfer::GenerationTimingObservation{
        .generated_tokens      = 3,
        .prompt_elapsed_ns     = 110000000,
        .generation_elapsed_ns = 20000000,
    });
    const Json content = parse_sse(stream.content_delta("answer"));
    failures +=
        check(content["timings"]["prompt_n"] == 20 && content["timings"]["predicted_n"] == 3 &&
                  content["timings"]["predicted_per_second"] == 100.0,
              "visible output uses the latest independent commit observation");

    GenerationOutcome outcome = sample_outcome();
    outcome.reasoning.clear();
    const std::vector<std::string> terminal = stream.finish(outcome);
    failures += check(parse_sse(terminal[1])["timings"]["predicted_n"] == 7,
                      "terminal usage replaces live timing with exact final accounting");
    return failures;
}

int test_common_objects() {
    int failures      = 0;
    const Json models = Json::parse(make_models_list(ServedModelNames{.id = "qwen"}, 7, 240000));
    failures +=
        check(models["data"][0]["id"] == "qwen" && models["data"][0]["max_model_len"] == 240000,
              "models list advertises the configured context limit");
    const ServedModelNames aliased{.id = "qwen3.8-flash-next", .aliases = {"flash-next-v3"}};
    const Json listed = Json::parse(make_models_list(aliased, 7, 1024));
    failures +=
        check(listed["data"].size() == 2 && listed["data"][0]["id"] == "qwen3.8-flash-next" &&
                  listed["data"][1]["id"] == "flash-next-v3" &&
                  listed["data"][1]["max_model_len"] == 1024,
              "models list does not list each alias after the model id");
    failures +=
        check(resolve_openai_model("flash-next-v3", aliased) == "qwen3.8-flash-next" &&
                  resolve_openai_model("default", aliased) == "qwen3.8-flash-next" &&
                  resolve_openai_model("qwen3.8-flash-next", aliased) == "qwen3.8-flash-next",
              "an alias or 'default' does not resolve to the model id");
    bool unknown_rejected = false;
    try {
        (void)resolve_openai_model("qwen3.8-27b", aliased);
    } catch (const ApiException& exception) {
        unknown_rejected =
            exception.error().status == 404 && exception.error().code == "model_not_found";
    }
    failures += check(unknown_rejected, "an unconfigured model name was accepted");
    const Json model = Json::parse(make_model_object("qwen", 7, 240000));
    failures += check(model["max_model_len"] == 240000,
                      "model lookup advertises the configured context limit");
    const Json error = Json::parse(make_error_body(
        ApiError{.status = 400, .message = "bad", .param = "messages", .code = "invalid"}));
    failures += check(error["error"]["param"] == "messages" && error["error"]["code"] == "invalid",
                      "OpenAI common error shape remains stable");
    return failures;
}

// llama.cpp's web UI addresses a single-model server without naming the model, spells an unlimited
// output as max_tokens=-1, maps its reasoning-effort menu to thinking_budget_tokens, and reads
// GET /props before it lets the user chat.
int test_llamacpp_web_ui_surface() {
    int failures = 0;
    Json unnamed = base_request();
    unnamed.erase("model");
    failures += check(parse(unnamed).model.empty(), "an omitted model is left to the server");
    unnamed["model"] = nullptr;
    failures += check(parse(unnamed).model.empty(), "a null model is left to the server");
    unnamed["model"] = "";
    failures += check(api_error([&] { (void)parse(unnamed); }).param == "model",
                      "an empty model name is rejected");

    Json unlimited                     = base_request();
    unlimited["max_tokens"]            = -1;
    const OpenAIChatRequest open_ended = parse(unlimited);
    failures += check(open_ended.output_tokens_explicit &&
                          open_ended.generation.max_tokens == limits().max_context,
                      "max_tokens=-1 leaves output bounded by the context ceiling only");
    unlimited["max_tokens"] = -2;
    failures += check(api_error([&] { (void)parse(unlimited); }).param == "max_tokens",
                      "other negative output limits are rejected");

    Json budgeted                      = base_request();
    budgeted["thinking_budget_tokens"] = 512;
    failures += check(parse(budgeted).generation.thinking_budget == 512U,
                      "thinking_budget_tokens reaches the request's thinking budget");
    budgeted["thinking_budget_tokens"] = -1;
    failures += check(!parse(budgeted).generation.thinking_budget,
                      "thinking_budget_tokens=-1 leaves reasoning unbounded");
    budgeted["thinking_budget_tokens"] = 0;
    failures += check(api_error([&] { (void)parse(budgeted); }).param == "thinking_budget_tokens",
                      "a zero thinking budget is rejected");

    const Json props = Json::parse(make_llamacpp_props({.model_alias   = "qwen3.8-27b",
                                                        .model_path    = "qwen3_8_27b.ninfer",
                                                        .n_ctx         = 131072,
                                                        .total_slots   = 8,
                                                        .vision        = true,
                                                        .chat_template = "{{ messages }}"}));
    failures += check(props["model_alias"] == "qwen3.8-27b" &&
                          props["model_path"] == "qwen3_8_27b.ninfer" && props["role"] == "model",
                      "props name the served model the way llama.cpp's MODEL mode does");
    failures +=
        check(props["default_generation_settings"]["n_ctx"] == 131072 && props["total_slots"] == 8,
              "props report the context ceiling and parallel slots");
    failures +=
        check(props["modalities"]["vision"] == true && props["modalities"]["audio"] == false &&
                  props["modalities"]["video"] == false,
              "props report only the input modalities the server accepts from the UI");
    failures += check(props["chat_template"] == "{{ messages }}",
                      "props carry the chat template the UI inspects for thinking support");
    failures += check(!props["default_generation_settings"].contains("params"),
                      "props omit sampling defaults that depend on the thinking mode");
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    {
        Json body{{"model", "qwen"},
                  {"messages", Json::array({Json{{"role", "user"}, {"content", "Return JSON"}}})},
                  {"response_format", Json{{"type", "json_object"}}}};
        failures += check(parse(body).generation.constraint->kind ==
                              ninfer::OutputConstraintKind::JsonObject,
                          "JSON object format reaches generation request");
        body["response_format"] = Json::parse(
            R"({"type":"json_schema","json_schema":{"name":"result","strict":true,"schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}}})");
        failures += check(parse(body).generation.constraint->kind ==
                              ninfer::OutputConstraintKind::JsonSchema,
                          "JSON schema format reaches generation request");
        body["response_format"]["json_schema"]["schema"]["unevaluatedProperties"] = false;
        const auto unsupported = parse(body).generation;
        ApiError schema_error;
        try {
            (void)ninfer::text::prepare_json_schema(unsupported.constraint->source);
        } catch (const ninfer::RequestError& error) {
            schema_error = request_error_to_api_error(error, unsupported.constraint_param);
        }
        failures += check(schema_error.code == "unsupported_json_schema" &&
                              schema_error.param ==
                                  "response_format.json_schema.schema/unevaluatedProperties",
                          "unsupported schema keyword is rejected rather than ignored");
        body["response_format"] = Json::parse(
            R"({"type":"json_schema","json_schema":{"name":"result","strict":true,"schema":{"type":"object","properties":{"zebra":{"type":"string"},"alpha":{"type":"string"}},"required":["zebra","alpha"],"additionalProperties":false}}})");
        const auto ordered_schema = parse(body).generation.constraint->source;
        const auto zebra_pos      = ordered_schema.find("\"zebra\"");
        const auto alpha_pos      = ordered_schema.find("\"alpha\"");
        failures +=
            check(zebra_pos != std::string::npos && alpha_pos != std::string::npos &&
                      zebra_pos < alpha_pos,
                  "schema properties retain declaration order instead of alphabetical sort");
        const auto default_req = parse(body);
        failures += check(default_req.generation.allow_engine_automatic_shared_prefixes,
                          "automatic prefix reuse is enabled by default");
        body["prompt_cache_options"] = Json{{"mode", "explicit"}};
        const auto explicit_req      = parse(body);
        failures += check(!explicit_req.generation.allow_engine_automatic_shared_prefixes,
                          "explicit cache mode disables automatic shared prefix reuse");
    }
    failures += test_request_envelope_and_sampling();
    failures += test_repetition_penalty();
    failures += test_standard_field_policy();
    failures += test_prompt_cache_boundaries();
    failures += test_constrained_decoding_extensions();
    failures += test_tools();
    failures += test_messages_and_media();
    failures += test_reasoning_and_extensions();
    failures += test_stops_and_ranges();
    failures += test_aggregate_response();
    failures += test_stream_response();
    failures += test_stream_observations();
    failures += test_common_objects();
    failures += test_llamacpp_web_ui_surface();
    if (failures == 0) { std::cout << "OpenAI Chat protocol tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
