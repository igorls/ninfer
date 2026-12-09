#pragma once

// Ollama-compatible POST /api/embed wire parsing, validation, and response formatting.

#include "ninfer/types.h"
#include "serve/openai_embeddings.h"
#include "serve/request.h"
#include "serve/request_json.h"

#include <cstdint>
#include <string>

namespace ninfer::serve {

struct OllamaEmbedRequest {
    std::string model;
    ninfer::EmbeddingRequest engine_request;
};

// Parses and validates a POST /api/embed JSON body. Defaults truncate = true to match Ollama's
// /api/embed contract. Throws ApiException (HTTP 400) on invalid inputs.
[[nodiscard]] OllamaEmbedRequest
parse_ollama_embed_request(const RequestJson& body,
                           const EmbeddingValidationLimits& limits = {});

// Renders the Ollama /api/embed response payload:
//   {"model":..., "embeddings":[[...]], "total_duration":ns, "load_duration":0,
//    "prompt_eval_count":N}
[[nodiscard]] std::string make_ollama_embed_response(const std::string& model,
                                                     const ninfer::EmbeddingResult& result,
                                                     std::uint64_t total_duration_ns);

// Renders an Ollama-shaped error payload: {"error": "..."}
[[nodiscard]] std::string make_ollama_error_body(const ApiError& error);

} // namespace ninfer::serve
