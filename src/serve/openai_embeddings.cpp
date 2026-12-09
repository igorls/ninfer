#include "serve/openai_embeddings.h"

#include <nlohmann/json.hpp>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::serve {
namespace {

using Json = nlohmann::ordered_json;

[[noreturn]] void embed_bad_request(std::string message, std::string param = {},
                                    std::string code = {}) {
    ApiError error;
    error.status  = 400;
    error.type    = "invalid_request_error";
    error.message = std::move(message);
    error.param   = std::move(param);
    error.code    = std::move(code);
    throw ApiException(std::move(error));
}

ninfer::TokenId parse_token_id(const RequestJson& value, std::string_view param) {
    if (!value.is_number_integer()) {
        embed_bad_request("token IDs must be non-negative integers", std::string(param));
    }
    if (value.is_number_unsigned()) {
        const auto raw = value.get<std::uint64_t>();
        if (raw > static_cast<std::uint64_t>(std::numeric_limits<ninfer::TokenId>::max())) {
            embed_bad_request("token ID is out of range", std::string(param));
        }
        return static_cast<ninfer::TokenId>(raw);
    }
    const auto raw = value.get<std::int64_t>();
    if (raw < 0 || raw > static_cast<std::int64_t>(std::numeric_limits<ninfer::TokenId>::max())) {
        embed_bad_request("token IDs must be non-negative 32-bit integers", std::string(param));
    }
    return static_cast<ninfer::TokenId>(raw);
}

std::vector<ninfer::TokenId> parse_token_array(const RequestJson& arr, std::string_view param) {
    if (!arr.is_array() || arr.empty()) {
        embed_bad_request("token input array must be non-empty", std::string(param));
    }
    std::vector<ninfer::TokenId> tokens;
    tokens.reserve(arr.size());
    for (const RequestJson& elem : arr) {
        tokens.push_back(parse_token_id(elem, param));
    }
    return tokens;
}

std::optional<std::uint32_t> parse_dimensions(const RequestJson& body,
                                              const EmbeddingValidationLimits& limits) {
    if (!body.contains("dimensions") || body.at("dimensions").is_null()) { return std::nullopt; }
    const RequestJson& value = body.at("dimensions");
    if (!value.is_number_integer()) {
        embed_bad_request("dimensions must be a positive integer", "dimensions");
    }
    std::uint64_t dim = 0;
    if (value.is_number_unsigned()) {
        dim = value.get<std::uint64_t>();
    } else {
        const auto signed_dim = value.get<std::int64_t>();
        if (signed_dim <= 0) {
            embed_bad_request("dimensions must be a positive integer", "dimensions");
        }
        dim = static_cast<std::uint64_t>(signed_dim);
    }
    if (dim == 0 || dim > std::numeric_limits<std::uint32_t>::max()) {
        embed_bad_request("dimensions must be a positive 32-bit integer", "dimensions");
    }
    if (limits.native_output_dim > 0 && dim > limits.native_output_dim) {
        embed_bad_request("dimensions must be between 1 and " +
                              std::to_string(limits.native_output_dim),
                          "dimensions");
    }
    return static_cast<std::uint32_t>(dim);
}

} // namespace

std::string encode_f32_le_base64(std::span<const float> values) {
    static_assert(sizeof(float) == 4, "IEEE-754 single precision float must be 4 bytes");
    static constexpr char kAlphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    const std::size_t byte_count = values.size() * 4U;
    if (byte_count == 0) { return {}; }

    std::vector<std::uint8_t> bytes(byte_count);
    for (std::size_t i = 0; i < values.size(); ++i) {
        const std::uint32_t bits = std::bit_cast<std::uint32_t>(values[i]);
        bytes[i * 4U + 0U]       = static_cast<std::uint8_t>(bits & 0xFFU);
        bytes[i * 4U + 1U]       = static_cast<std::uint8_t>((bits >> 8U) & 0xFFU);
        bytes[i * 4U + 2U]       = static_cast<std::uint8_t>((bits >> 16U) & 0xFFU);
        bytes[i * 4U + 3U]       = static_cast<std::uint8_t>((bits >> 24U) & 0xFFU);
    }

    std::string out;
    out.reserve(((byte_count + 2U) / 3U) * 4U);
    std::size_t i = 0;
    while (i + 3U <= byte_count) {
        const std::uint32_t triple = (static_cast<std::uint32_t>(bytes[i]) << 16U) |
                                     (static_cast<std::uint32_t>(bytes[i + 1U]) << 8U) |
                                     static_cast<std::uint32_t>(bytes[i + 2U]);
        out.push_back(kAlphabet[(triple >> 18U) & 0x3FU]);
        out.push_back(kAlphabet[(triple >> 12U) & 0x3FU]);
        out.push_back(kAlphabet[(triple >> 6U) & 0x3FU]);
        out.push_back(kAlphabet[triple & 0x3FU]);
        i += 3U;
    }
    const std::size_t rem = byte_count - i;
    if (rem == 1U) {
        const std::uint32_t triple = static_cast<std::uint32_t>(bytes[i]) << 16U;
        out.push_back(kAlphabet[(triple >> 18U) & 0x3FU]);
        out.push_back(kAlphabet[(triple >> 12U) & 0x3FU]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2U) {
        const std::uint32_t triple = (static_cast<std::uint32_t>(bytes[i]) << 16U) |
                                     (static_cast<std::uint32_t>(bytes[i + 1U]) << 8U);
        out.push_back(kAlphabet[(triple >> 18U) & 0x3FU]);
        out.push_back(kAlphabet[(triple >> 12U) & 0x3FU]);
        out.push_back(kAlphabet[(triple >> 6U) & 0x3FU]);
        out.push_back('=');
    }
    return out;
}

OpenAIEmbeddingRequest parse_openai_embedding_request(const RequestJson& body,
                                                      const EmbeddingValidationLimits& limits) {
    if (!body.is_object()) { embed_bad_request("request body must be a JSON object"); }

    OpenAIEmbeddingRequest out;
    out.engine_request.truncate  = false;
    out.engine_request.normalize = true;

    if (body.contains("model") && !body.at("model").is_null()) {
        if (!body.at("model").is_string() || body.at("model").get_ref<const std::string&>().empty()) {
            embed_bad_request("model must be a nonempty string", "model");
        }
        out.model = body.at("model").get<std::string>();
    }

    if (body.contains("user") && !body.at("user").is_null() && !body.at("user").is_string()) {
        embed_bad_request("user must be a string", "user");
    }

    if (body.contains("encoding_format") && !body.at("encoding_format").is_null()) {
        if (!body.at("encoding_format").is_string()) {
            embed_bad_request("encoding_format must be 'float' or 'base64'", "encoding_format");
        }
        const std::string& fmt = body.at("encoding_format").get_ref<const std::string&>();
        if (fmt == "float") {
            out.encoding_format = EmbeddingEncodingFormat::Float;
        } else if (fmt == "base64") {
            out.encoding_format = EmbeddingEncodingFormat::Base64;
        } else {
            embed_bad_request("encoding_format must be 'float' or 'base64'", "encoding_format");
        }
    }

    out.engine_request.dimensions = parse_dimensions(body, limits);

    if (!body.contains("input") || body.at("input").is_null()) {
        embed_bad_request("input is required", "input");
    }
    const RequestJson& input = body.at("input");
    if (input.is_string()) {
        out.engine_request.inputs.emplace_back(input.get<std::string>());
    } else if (input.is_array()) {
        if (input.empty()) {
            embed_bad_request("input array must not be empty", "input");
        }
        const RequestJson& first = input.front();
        if (first.is_string()) {
            out.engine_request.inputs.reserve(input.size());
            for (const RequestJson& item : input) {
                if (!item.is_string()) {
                    embed_bad_request("input string array cannot mix element types", "input");
                }
                out.engine_request.inputs.emplace_back(item.get<std::string>());
            }
        } else if (first.is_number_integer()) {
            out.engine_request.inputs.emplace_back(parse_token_array(input, "input"));
        } else if (first.is_array()) {
            out.engine_request.inputs.reserve(input.size());
            for (std::size_t idx = 0; idx < input.size(); ++idx) {
                const RequestJson& sub = input[idx];
                if (!sub.is_array()) {
                    embed_bad_request("input array of token arrays cannot mix element types",
                                      "input[" + std::to_string(idx) + "]");
                }
                out.engine_request.inputs.emplace_back(
                    parse_token_array(sub, "input[" + std::to_string(idx) + "]"));
            }
        } else {
            embed_bad_request(
                "input must be a string, array of strings, array of token IDs, or array of token ID arrays",
                "input");
        }
    } else {
        embed_bad_request(
            "input must be a string, array of strings, array of token IDs, or array of token ID arrays",
            "input");
    }

    return out;
}

std::string make_openai_embedding_response(const std::string& model,
                                           const ninfer::EmbeddingResult& result,
                                           EmbeddingEncodingFormat encoding_format) {
    if (result.dimensions == 0) {
        throw std::invalid_argument("embedding result dimensions must be positive");
    }
    if (result.embeddings.size() % result.dimensions != 0) {
        throw std::invalid_argument("embedding buffer size is not divisible by dimensions");
    }
    const std::size_t count = result.embeddings.size() / result.dimensions;
    Json data               = Json::array();
    for (std::size_t i = 0; i < count; ++i) {
        const std::span<const float> row(result.embeddings.data() + i * result.dimensions,
                                         result.dimensions);
        Json embedding_field;
        if (encoding_format == EmbeddingEncodingFormat::Base64) {
            embedding_field = encode_f32_le_base64(row);
        } else {
            embedding_field = Json::array();
            for (const float v : row) { embedding_field.push_back(v); }
        }
        data.push_back(Json{{"object", "embedding"},
                            {"index", i},
                            {"embedding", std::move(embedding_field)}});
    }
    const Json payload = {
        {"object", "list"},
        {"data", std::move(data)},
        {"model", model},
        {"usage",
         {{"prompt_tokens", result.total_tokens}, {"total_tokens", result.total_tokens}}},
    };
    return payload.dump();
}

} // namespace ninfer::serve
