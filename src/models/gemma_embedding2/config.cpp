#include "models/gemma_embedding2/config.h"

#include "models/gemma_embedding2/spec.h"

#include <cmath>
#include <limits>
#include <string>

namespace ninfer::models::gemma_embedding2 {
namespace {

using artifact::ArtifactError;
using artifact::Json;

std::uint32_t uint32_field(const Json& object, std::string_view name, bool positive = true) {
    const std::string key(name);
    if (!object.contains(key)) {
        throw ArtifactError("GemmaEmbedding2 config missing required field '" + key + "'");
    }
    const auto value = artifact::require_u64(object.at(key), name, positive);
    if (value > std::numeric_limits<std::uint32_t>::max()) {
        throw ArtifactError("GemmaEmbedding2 " + key + ": value exceeds uint32");
    }
    return static_cast<std::uint32_t>(value);
}

std::int32_t int32_nonnegative_field(const Json& object, std::string_view name) {
    const std::string key(name);
    if (!object.contains(key)) {
        throw ArtifactError("GemmaEmbedding2 config missing required field '" + key + "'");
    }
    const auto value = artifact::require_u64(object.at(key), name, false);
    if (value > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw ArtifactError("GemmaEmbedding2 " + key + ": value exceeds int32");
    }
    return static_cast<std::int32_t>(value);
}

float positive_float_field(const Json& object, std::string_view name) {
    const std::string key(name);
    if (!object.contains(key)) {
        throw ArtifactError("GemmaEmbedding2 config missing required field '" + key + "'");
    }
    const auto& entry = object.at(key);
    if (!entry.is_number()) {
        throw ArtifactError("GemmaEmbedding2 " + key + ": expected a finite positive number");
    }
    const float value = entry.get<float>();
    if (!std::isfinite(value) || value <= 0.0F) {
        throw ArtifactError("GemmaEmbedding2 " + key + ": expected a finite positive number");
    }
    return value;
}

bool bool_field(const Json& object, std::string_view name) {
    const std::string key(name);
    if (!object.contains(key)) {
        throw ArtifactError("GemmaEmbedding2 config missing required field '" + key + "'");
    }
    const auto& entry = object.at(key);
    if (!entry.is_boolean()) {
        throw ArtifactError("GemmaEmbedding2 " + key + ": expected a boolean");
    }
    return entry.get<bool>();
}

std::string string_field(const Json& object, std::string_view name) {
    const std::string key(name);
    if (!object.contains(key)) {
        throw ArtifactError("GemmaEmbedding2 config missing required field '" + key + "'");
    }
    const auto& entry = object.at(key);
    if (!entry.is_string()) {
        throw ArtifactError("GemmaEmbedding2 " + key + ": expected a string");
    }
    return entry.get<std::string>();
}

void require_token_in_vocab(std::int32_t token_id, std::uint32_t vocab_size,
                            std::string_view name) {
    if (token_id < 0 || static_cast<std::uint32_t>(token_id) >= vocab_size) {
        throw ArtifactError("GemmaEmbedding2 " + std::string(name) +
                            " is outside vocab_size");
    }
}

void require_exact_u32(std::uint32_t actual, std::uint32_t expected, std::string_view name) {
    if (actual != expected) {
        throw ArtifactError("GemmaEmbedding2 " + std::string(name) + ": expected " +
                            std::to_string(expected) + ", got " + std::to_string(actual));
    }
}

} // namespace

Config parse_text_config(const artifact::Json& json) {
    namespace ck = spec::config_keys;

    if (!json.is_object()) {
        throw ArtifactError("GemmaEmbedding2 text config must be a JSON object");
    }

    try {
        if (!json.contains(std::string(ck::kArchitectures))) {
            throw ArtifactError("GemmaEmbedding2 config missing required field 'architectures'");
        }
        const auto& archs = json.at(std::string(ck::kArchitectures));
        if (!archs.is_array() || archs.size() != 1 || !archs[0].is_string() ||
            archs[0].get<std::string>() != spec::kArchitecture) {
            throw ArtifactError("GemmaEmbedding2 architectures must be [\"GemmaEmbedding2\"]");
        }

        if (string_field(json, ck::kModelType) != spec::kModelType) {
            throw ArtifactError("GemmaEmbedding2 model_type must be \"gemma_embedding2\"");
        }

        if (string_field(json, ck::kPooling) != ck::kPoolingMean) {
            throw ArtifactError("GemmaEmbedding2 pooling must be \"mean\"");
        }

        Config out{};
        out.vocab_size               = uint32_field(json, ck::kVocabSize);
        out.hidden_size              = uint32_field(json, ck::kHiddenSize);
        out.intermediate_size        = uint32_field(json, ck::kIntermediateSize);
        out.num_hidden_layers        = uint32_field(json, ck::kNumHiddenLayers);
        out.num_attention_heads      = uint32_field(json, ck::kNumAttentionHeads);
        out.swa_num_key_value_heads  = uint32_field(json, ck::kSwaNumKeyValueHeads);
        out.full_num_key_value_heads = uint32_field(json, ck::kFullNumKeyValueHeads);
        out.swa_head_dim             = uint32_field(json, ck::kSwaHeadDim);
        out.full_head_dim            = uint32_field(json, ck::kFullHeadDim);
        out.sliding_window_half      = int32_nonnegative_field(json, ck::kSlidingWindowHalf);
        out.rope_theta_local         = positive_float_field(json, ck::kRopeThetaLocal);
        out.rope_theta_global        = positive_float_field(json, ck::kRopeThetaGlobal);
        out.attention_scale          = positive_float_field(json, ck::kAttentionScale);
        out.rms_norm_eps             = positive_float_field(json, ck::kRmsNormEps);
        out.hidden_size_per_layer_input = uint32_field(json, ck::kHiddenSizePerLayerInput);
        out.output_dim               = uint32_field(json, ck::kOutputDim);
        out.l2_normalize             = bool_field(json, ck::kL2Normalize);
        out.trained_context_length   = uint32_field(json, ck::kTrainedContextLength);
        out.max_position_embeddings  = uint32_field(json, ck::kMaxPositionEmbeddings);
        out.pad_token_id             = int32_nonnegative_field(json, ck::kPadTokenId);
        out.bos_token_id             = int32_nonnegative_field(json, ck::kBosTokenId);
        out.eos_token_id             = int32_nonnegative_field(json, ck::kEosTokenId);
        out.unk_token_id             = int32_nonnegative_field(json, ck::kUnkTokenId);
        out.add_bos_token            = bool_field(json, ck::kAddBosToken);
        out.add_eos_token            = bool_field(json, ck::kAddEosToken);

        // Validate against canonical GemmaEmbedding2 geometry supported by registered BF16 ops.
        require_exact_u32(out.hidden_size, spec::kHiddenSize, ck::kHiddenSize);
        require_exact_u32(out.intermediate_size, spec::kIntermediateSize, ck::kIntermediateSize);
        require_exact_u32(out.num_hidden_layers, spec::kNumHiddenLayers, ck::kNumHiddenLayers);
        require_exact_u32(out.num_attention_heads, spec::kNumAttentionHeads,
                          ck::kNumAttentionHeads);
        require_exact_u32(out.swa_num_key_value_heads, spec::kSwaNumKeyValueHeads,
                          ck::kSwaNumKeyValueHeads);
        require_exact_u32(out.full_num_key_value_heads, spec::kFullNumKeyValueHeads,
                          ck::kFullNumKeyValueHeads);
        require_exact_u32(out.swa_head_dim, spec::kSwaHeadDim, ck::kSwaHeadDim);
        require_exact_u32(out.full_head_dim, spec::kFullHeadDim, ck::kFullHeadDim);
        require_exact_u32(out.hidden_size_per_layer_input, spec::kHiddenSizePerLayerInput,
                          ck::kHiddenSizePerLayerInput);
        require_exact_u32(out.output_dim, spec::kOutputDim, ck::kOutputDim);

        if (out.trained_context_length > out.max_position_embeddings) {
            throw ArtifactError(
                "GemmaEmbedding2 trained_context_length exceeds max_position_embeddings");
        }
        if (out.num_attention_heads % out.swa_num_key_value_heads != 0 ||
            out.num_attention_heads % out.full_num_key_value_heads != 0) {
            throw ArtifactError("GemmaEmbedding2 attention heads must be divisible by KV heads");
        }

        require_token_in_vocab(out.pad_token_id, out.vocab_size, ck::kPadTokenId);
        require_token_in_vocab(out.bos_token_id, out.vocab_size, ck::kBosTokenId);
        require_token_in_vocab(out.eos_token_id, out.vocab_size, ck::kEosTokenId);
        require_token_in_vocab(out.unk_token_id, out.vocab_size, ck::kUnkTokenId);

        if (!json.contains(std::string(ck::kLayerTypes))) {
            throw ArtifactError("GemmaEmbedding2 config missing required field 'layer_types'");
        }
        const auto& layer_types = json.at(std::string(ck::kLayerTypes));
        if (!layer_types.is_array() || layer_types.size() != out.num_hidden_layers) {
            throw ArtifactError(
                "GemmaEmbedding2 layer_types must be an array of length num_hidden_layers");
        }
        out.layer_types.reserve(out.num_hidden_layers);
        for (std::size_t i = 0; i < layer_types.size(); ++i) {
            if (!layer_types[i].is_string()) {
                throw ArtifactError("GemmaEmbedding2 layer_types[" + std::to_string(i) +
                                    "] must be a string");
            }
            const auto kind = layer_types[i].get<std::string>();
            if (kind == ck::kLayerTypeSliding) {
                out.layer_types.push_back(LayerAttentionKind::Sliding);
                ++out.swa_layer_count;
            } else if (kind == ck::kLayerTypeFull) {
                out.layer_types.push_back(LayerAttentionKind::Full);
                ++out.full_layer_count;
            } else {
                throw ArtifactError("GemmaEmbedding2 layer_types[" + std::to_string(i) +
                                    "]: unsupported layer type '" + kind + "'");
            }
        }
        if (out.swa_layer_count == 0 || out.full_layer_count == 0) {
            throw ArtifactError(
                "GemmaEmbedding2 requires both sliding_attention and full_attention layers");
        }

        return out;
    } catch (const Json::exception& error) {
        throw ArtifactError(std::string("invalid GemmaEmbedding2 config: ") + error.what());
    }
}

Config parse_config(const artifact::Directory& directory) {
    return parse_text_config(directory.component(spec::kComponent).config);
}

} // namespace ninfer::models::gemma_embedding2
