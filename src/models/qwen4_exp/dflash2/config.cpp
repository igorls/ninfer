#include "models/qwen4_exp/dflash2/config.h"
#include "models/qwen4_exp/config.h"

#include "artifact/schema.h"

#include <cmath>
#include <limits>
#include <set>
#include <string>

namespace ninfer::models::qwen4_exp::dflash2 {
namespace {

using artifact::ArtifactError;
using artifact::Json;
using artifact::require_members;

std::uint32_t require_u32(const Json& value, std::string_view label, bool positive = true) {
    const auto n = artifact::require_u64(value, label, positive);
    if (n > std::numeric_limits<std::uint32_t>::max()) {
        throw ArtifactError(std::string(label) + ": config dimension exceeds u32");
    }
    return static_cast<std::uint32_t>(n);
}

float require_positive_float(const Json& value, std::string_view label) {
    if (!value.is_number()) {
        throw ArtifactError(std::string(label) + " must be numeric");
    }
    const float result = value.get<float>();
    if (!std::isfinite(result) || result <= 0.0f) {
        throw ArtifactError(std::string(label) + " must be positive finite FP32");
    }
    return result;
}

} // namespace

std::int32_t DrafterConfig::feature_slot_at_target_layer(std::uint32_t layer_idx) const noexcept {
    for (std::size_t i = 0; i < target_layer_ids.size(); ++i) {
        if (target_layer_ids[i] + 1 == layer_idx) {
            return static_cast<std::int32_t>(i);
        }
    }
    return -1;
}

DrafterConfig radixark_qwen4_35b_a3b_defaults() {
    return DrafterConfig{};
}

DrafterConfig parse_drafter_config_json(const artifact::Json& value, std::uint32_t target_hidden,
                                        std::uint32_t target_vocab, std::uint32_t target_layers) {
    require_members(value,
                    {"architectures", "model_type", "intermediate_size", "num_attention_heads",
                     "num_key_value_heads", "head_dim", "num_hidden_layers",
                     "max_position_embeddings", "rms_norm_eps", "rope_parameters", "layer_types",
                     "dflash_config"},
                    {"sliding_window", "is_causal", "hidden_size", "vocab_size",
                     "num_target_layers", "hidden_act", "attention_bias", "has_embed_tokens"},
                    "qwen4 dflash2 config");

    const auto& arch = value.at("architectures");
    if (!arch.is_array() || arch.size() != 1 || arch.at(0) != "DFlash2DraftModel" ||
        value.at("model_type") != "qwen3") {
        throw ArtifactError("Qwen4 DFlash2 requires architectures=[DFlash2DraftModel], model_type=qwen3");
    }

    DrafterConfig out{};
    out.hidden_size         = target_hidden;
    out.vocabulary          = target_vocab;
    out.intermediate_size   = require_u32(value.at("intermediate_size"), "intermediate_size");
    out.num_attention_heads = require_u32(value.at("num_attention_heads"), "num_attention_heads");
    out.num_key_value_heads = require_u32(value.at("num_key_value_heads"), "num_key_value_heads");
    out.head_dim            = require_u32(value.at("head_dim"), "head_dim");
    out.num_hidden_layers   = require_u32(value.at("num_hidden_layers"), "num_hidden_layers");
    out.rms_norm_eps        = require_positive_float(value.at("rms_norm_eps"), "rms_norm_eps");

    const auto& rope = value.at("rope_parameters");
    require_members(rope, {"rope_theta"}, {"rope_type"}, "dflash2 rope_parameters");
    out.rope_theta = require_positive_float(rope.at("rope_theta"), "rope_theta");

    if (out.num_attention_heads % out.num_key_value_heads != 0 || (out.head_dim % 2) != 0) {
        throw ArtifactError("Qwen4 DFlash2 attention geometry is invalid");
    }
    if (out.num_hidden_layers != ops::dflash2::kContextLayers) {
        throw ArtifactError("Qwen4 DFlash2 native drafter requires 5 draft layers");
    }

    const auto& layer_types = value.at("layer_types");
    if (!layer_types.is_array() || layer_types.size() != out.num_hidden_layers) {
        throw ArtifactError("Qwen4 DFlash2 layer_types length mismatch");
    }
    for (const auto& lt : layer_types) {
        if (lt != "sliding_attention") {
            throw ArtifactError("Qwen4 DFlash2 requires all layers to use sliding_attention");
        }
    }
    if (!value.contains("sliding_window")) {
        throw ArtifactError("Qwen4 DFlash2 requires sliding_window");
    }
    out.sliding_window = require_u32(value.at("sliding_window"), "sliding_window");

    if (value.contains("is_causal")) {
        if (!value.at("is_causal").is_boolean()) {
            throw ArtifactError("Qwen4 DFlash2 is_causal must be boolean");
        }
        out.is_causal = value.at("is_causal").get<bool>();
    } else {
        out.is_causal = false;
    }

    const auto& dcfg = value.at("dflash_config");
    require_members(dcfg,
                    {"target_layer_ids", "mask_token_id", "conv_kernel_size", "conv_group_size",
                     "selector_rank", "selector_top_k"},
                    {"block_size", "num_target_layers", "mask_token", "output_multiplier",
                     "final_logit_softcapping", "sample_from_anchor", "input_embedding_scale"},
                    "dflash_config");

    out.mask_token_id    = require_u32(dcfg.at("mask_token_id"), "mask_token_id", false);
    out.conv_kernel_size = require_u32(dcfg.at("conv_kernel_size"), "conv_kernel_size");
    out.conv_group_size  = require_u32(dcfg.at("conv_group_size"), "conv_group_size");
    out.selector_rank    = require_u32(dcfg.at("selector_rank"), "selector_rank");
    out.selector_top_k   = require_u32(dcfg.at("selector_top_k"), "selector_top_k");
    if (dcfg.contains("block_size")) {
        out.block_size = require_u32(dcfg.at("block_size"), "block_size");
    }

    if (out.mask_token_id >= target_vocab) {
        throw ArtifactError("Qwen4 DFlash2 mask_token_id out of target vocabulary range");
    }
    if (out.conv_kernel_size != 2 || out.conv_group_size != 16 ||
        (out.hidden_size % out.conv_group_size) != 0) {
        throw ArtifactError("Qwen4 DFlash2 requires conv_kernel_size=2 and conv_group_size=16");
    }
    if (out.selector_rank != 256 || out.selector_top_k != 16) {
        throw ArtifactError("Qwen4 DFlash2 requires selector_rank=256 and selector_top_k=16");
    }
    if (out.block_size < 2 || out.block_size > 16) {
        throw ArtifactError("Qwen4 DFlash2 block_size must be in [2,16]");
    }

    const auto& taps = dcfg.at("target_layer_ids");
    if (!taps.is_array() || taps.empty()) {
        throw ArtifactError("Qwen4 DFlash2 target_layer_ids must be a non-empty array");
    }
    out.target_layer_ids.clear();
    std::set<std::uint32_t> seen;
    for (const auto& item : taps) {
        const auto id = require_u32(item, "target_layer_ids[]", false);
        if (id + 1 >= target_layers || !seen.insert(id).second) {
            throw ArtifactError(
                "Qwen4 DFlash2 target_layer_ids must be unique and have a following target layer");
        }
        out.target_layer_ids.push_back(id);
    }

    return out;
}

DrafterConfig parse_drafter_config(const artifact::Component& component, const TextConfig& text) {
    return parse_drafter_config_json(component.config, text.hidden, text.vocabulary,
                                     static_cast<std::uint32_t>(text.layers.size()));
}

} // namespace ninfer::models::qwen4_exp::dflash2
