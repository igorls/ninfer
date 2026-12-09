#pragma once

// OpenAI POST /v1/embeddings wire parsing, validation, and response formatting.

#include "ninfer/types.h"
#include "serve/request.h"
#include "serve/request_json.h"

#include <cstdint>
#include <span>
#include <string>

namespace ninfer::serve {

enum class EmbeddingEncodingFormat : std::uint8_t {
    Float,
    Base64,
};

struct EmbeddingValidationLimits {
    // Native model output dimension (e.g. 768 for GemmaEmbedding2). Zero defers the upper-bound
    // check to the Engine.
    std::uint32_t native_output_dim = 0;
};

struct OpenAIEmbeddingRequest {
    std::string model;
    EmbeddingEncodingFormat encoding_format = EmbeddingEncodingFormat::Float;
    ninfer::EmbeddingRequest engine_request;
};

// Encodes FP32 values as IEEE-754 little-endian bytes in standard RFC 4648 base64.
[[nodiscard]] std::string encode_f32_le_base64(std::span<const float> values);

// Parses and validates a POST /v1/embeddings JSON body. Throws ApiException (HTTP 400) on schema
// or value violations. Always sets engine_request.truncate = false (strict context overflow).
[[nodiscard]] OpenAIEmbeddingRequest
parse_openai_embedding_request(const RequestJson& body,
                               const EmbeddingValidationLimits& limits = {});

// Renders the exact OpenAI embeddings response object:
//   {"object":"list","data":[{"object":"embedding","index":i,"embedding":...}],
//    "model":...,"usage":{"prompt_tokens":N,"total_tokens":N}}
[[nodiscard]] std::string make_openai_embedding_response(const std::string& model,
                                                         const ninfer::EmbeddingResult& result,
                                                         EmbeddingEncodingFormat encoding_format);

} // namespace ninfer::serve
