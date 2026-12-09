#include "models/gemma_embedding2/frontend.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::gemma_embedding2 {
namespace {

std::string overflow_message(std::size_t tokens, std::uint32_t max_context, bool at_least = false) {
    return std::string("embedding input has ") + (at_least ? "more than " : "") +
           std::to_string(tokens) + " tokens, exceeding Engine max_context " +
           std::to_string(max_context);
}

} // namespace

Frontend::Frontend(std::shared_ptr<const ModelDefinition> definition, std::uint32_t max_context)
    : Frontend(definition ? definition->resources().tokenizer : nullptr,
               definition ? definition->config() : Config{}, max_context) {
    definition_ = std::move(definition);
}

Frontend::Frontend(std::shared_ptr<const text::Tokenizer> tokenizer, Config config,
                   std::uint32_t max_context)
    : tokenizer_(std::move(tokenizer)), config_(std::move(config)), max_context_(max_context),
      identity_(std::make_shared<int>(0)) {
    if (!tokenizer_) {
        throw std::invalid_argument("GemmaEmbedding2 Frontend requires a valid tokenizer");
    }
    const std::uint32_t min_ctx = std::max<std::uint32_t>(1U, config_.min_wrapped_tokens());
    if (max_context_ < min_ctx) {
        throw std::invalid_argument("GemmaEmbedding2 max_context (" +
                                    std::to_string(max_context_) +
                                    ") must be at least " + std::to_string(min_ctx));
    }
    if (config_.max_position_embeddings > 0 && max_context_ > config_.max_position_embeddings) {
        throw std::invalid_argument("GemmaEmbedding2 max_context (" +
                                    std::to_string(max_context_) +
                                    ") exceeds max_position_embeddings (" +
                                    std::to_string(config_.max_position_embeddings) + ")");
    }
}

std::vector<TokenId> Frontend::encode_input(const EmbeddingInput& input, bool truncate) const {
    if (const auto* text_ptr = std::get_if<std::string>(&input)) {
        const std::uint32_t special_count = config_.min_wrapped_tokens();
        const std::size_t max_body        = static_cast<std::size_t>(max_context_ - special_count);

        text::EncodeOptions opts;
        opts.parse_added_tokens = true;
        // When strict, stop as soon as we prove overflow (> max_body) to avoid scanning huge text.
        opts.max_tokens = truncate ? max_body : (max_body + 1U);

        std::vector<int> raw = tokenizer_->encode(*text_ptr, opts);
        if (!truncate && raw.size() > max_body) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                               overflow_message(max_context_, max_context_, /*at_least=*/true));
        }
        if (raw.size() > max_body) {
            raw.resize(max_body);
        }

        std::vector<TokenId> out;
        out.reserve(raw.size() + special_count);
        if (config_.add_bos_token) {
            out.push_back(config_.bos_token_id);
        }
        for (const int id : raw) {
            if (id < 0 || static_cast<std::uint32_t>(id) >= config_.vocab_size) {
                throw std::runtime_error("GemmaEmbedding2 tokenizer emitted out-of-range token id");
            }
            out.push_back(static_cast<TokenId>(id));
        }
        if (config_.add_eos_token) {
            out.push_back(config_.eos_token_id);
        }
        if (out.empty()) {
            throw std::invalid_argument("embedding text input produced zero tokens");
        }
        return out;
    }

    const auto& tokens = std::get<std::vector<TokenId>>(input);
    if (tokens.empty()) {
        throw std::invalid_argument("embedding token input must not be empty");
    }
    for (const TokenId id : tokens) {
        if (id < 0 || static_cast<std::uint32_t>(id) >= config_.vocab_size) {
            throw std::invalid_argument("embedding token id " + std::to_string(id) +
                                        " is outside vocab_size " +
                                        std::to_string(config_.vocab_size));
        }
    }
    if (tokens.size() > max_context_) {
        if (!truncate) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                               overflow_message(tokens.size(), max_context_));
        }
        return std::vector<TokenId>(tokens.begin(),
                                    tokens.begin() + static_cast<std::ptrdiff_t>(max_context_));
    }
    return tokens;
}

PreparedEmbeddingRequest Frontend::prepare(const EmbeddingRequest& request) const {
    if (request.inputs.empty()) {
        throw std::invalid_argument("embedding request inputs must not be empty");
    }

    std::uint32_t resolved_dim = config_.output_dim;
    if (request.dimensions) {
        if (*request.dimensions == 0 || *request.dimensions > config_.output_dim) {
            throw std::invalid_argument("embedding dimensions (" +
                                        std::to_string(*request.dimensions) +
                                        ") must be in [1, " +
                                        std::to_string(config_.output_dim) + "]");
        }
        resolved_dim = *request.dimensions;
    }

    PreparedEmbeddingRequest out;
    out.dimensions = resolved_dim;
    out.normalize  = request.normalize;
    out.sequences.reserve(request.inputs.size());
    out.input_tokens.reserve(request.inputs.size());

    for (const auto& item : request.inputs) {
        auto ids = encode_input(item, request.truncate);
        const auto count = static_cast<std::uint32_t>(ids.size());
        out.input_tokens.push_back(count);
        out.total_tokens += count;
        out.sequences.push_back(std::move(ids));
    }
    return out;
}

std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    text::EncodeOptions opts;
    opts.parse_added_tokens = false;
    auto ids                = tokenizer_->encode(text, opts);
    return std::vector<TokenId>(ids.begin(), ids.end());
}

std::string Frontend::token_bytes(TokenId token) const {
    if (!tokenizer_->is_valid_token(token)) {
        throw std::out_of_range("token id is outside tokenizer domain");
    }
    return std::string(tokenizer_->decode_token_bytes(token));
}

} // namespace ninfer::models::gemma_embedding2
