#include "serve/ollama_embed.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::serve {
namespace {

using Json = nlohmann::ordered_json;

[[noreturn]] void ollama_bad_request(std::string message, std::string param = {},
                                     std::string code = {}) {
    ApiError error;
    error.status  = 400;
    error.type    = "invalid_request_error";
    error.message = std::move(message);
    error.param   = std::move(param);
    error.code    = std::move(code);
    throw ApiException(std::move(error));
}

} // namespace

OllamaEmbedRequest parse_ollama_embed_request(const RequestJson& body,
                                              const EmbeddingValidationLimits& limits) {
    if (!body.is_object()) { ollama_bad_request("request body must be a JSON object"); }

    OllamaEmbedRequest out;
    out.engine_request.truncate  = true; // Ollama /api/embed defaults to truncate: true.
    out.engine_request.normalize = true;

    if (body.contains("model") && !body.at("model").is_null()) {
        if (!body.at("model").is_string() ||
            body.at("model").get_ref<const std::string&>().empty()) {
            ollama_bad_request("model must be a nonempty string", "model");
        }
        out.model = body.at("model").get<std::string>();
    }

    if (body.contains("truncate") && !body.at("truncate").is_null()) {
        if (!body.at("truncate").is_boolean()) {
            ollama_bad_request("truncate must be a boolean", "truncate");
        }
        out.engine_request.truncate = body.at("truncate").get<bool>();
    }

    if (body.contains("dimensions") && !body.at("dimensions").is_null()) {
        const RequestJson& value = body.at("dimensions");
        if (!value.is_number_integer()) {
            ollama_bad_request("dimensions must be a positive integer", "dimensions");
        }
        std::uint64_t dim = 0;
        if (value.is_number_unsigned()) {
            dim = value.get<std::uint64_t>();
        } else {
            const auto signed_dim = value.get<std::int64_t>();
            if (signed_dim <= 0) {
                ollama_bad_request("dimensions must be a positive integer", "dimensions");
            }
            dim = static_cast<std::uint64_t>(signed_dim);
        }
        if (dim == 0 || dim > std::numeric_limits<std::uint32_t>::max()) {
            ollama_bad_request("dimensions must be a positive 32-bit integer", "dimensions");
        }
        if (limits.native_output_dim > 0 && dim > limits.native_output_dim) {
            ollama_bad_request("dimensions must be between 1 and " +
                                   std::to_string(limits.native_output_dim),
                               "dimensions");
        }
        out.engine_request.dimensions = static_cast<std::uint32_t>(dim);
    }

    if (!body.contains("input") || body.at("input").is_null()) {
        ollama_bad_request("input is required", "input");
    }
    const RequestJson& input = body.at("input");
    if (input.is_string()) {
        out.engine_request.inputs.emplace_back(input.get<std::string>());
    } else if (input.is_array()) {
        if (input.empty()) {
            ollama_bad_request("input array must not be empty", "input");
        }
        out.engine_request.inputs.reserve(input.size());
        for (const RequestJson& item : input) {
            if (!item.is_string()) {
                ollama_bad_request("input must be a string or array of strings", "input");
            }
            out.engine_request.inputs.emplace_back(item.get<std::string>());
        }
    } else {
        ollama_bad_request("input must be a string or array of strings", "input");
    }

    return out;
}

std::string make_ollama_embed_response(const std::string& model,
                                       const ninfer::EmbeddingResult& result,
                                       std::uint64_t total_duration_ns) {
    if (result.dimensions == 0) {
        throw std::invalid_argument("embedding result dimensions must be positive");
    }
    if (result.embeddings.size() % result.dimensions != 0) {
        throw std::invalid_argument("embedding buffer size is not divisible by dimensions");
    }
    const std::size_t count = result.embeddings.size() / result.dimensions;
    Json embeddings         = Json::array();
    for (std::size_t i = 0; i < count; ++i) {
        const std::span<const float> row(result.embeddings.data() + i * result.dimensions,
                                         result.dimensions);
        Json vec = Json::array();
        for (const float v : row) { vec.push_back(v); }
        embeddings.push_back(std::move(vec));
    }
    const Json payload = {
        {"model", model},
        {"embeddings", std::move(embeddings)},
        {"total_duration", total_duration_ns},
        {"load_duration", 0},
        {"prompt_eval_count", result.total_tokens},
    };
    return payload.dump();
}

std::string make_ollama_error_body(const ApiError& error) {
    return nlohmann::json{{"error", error.message}}.dump();
}

} // namespace ninfer::serve
