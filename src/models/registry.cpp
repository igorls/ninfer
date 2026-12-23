#include "models/registry.h"
#include "artifact/schema.h"

#include <stdexcept>
#include <string>

namespace ninfer::models {

Architecture resolve_architecture(std::string_view architecture, std::string_view model_type) {
    if (architecture == "Qwen3_5ForCausalLM" && model_type == "qwen3_5_text") {
#if NINFER_ENABLE_QWEN3_5
        return Architecture::Qwen3_5;
#else
        throw std::invalid_argument(
            "Qwen3_5ForCausalLM is disabled in this build (NINFER_ENABLE_QWEN3_5=OFF)");
#endif
    }
    if (architecture == "Qwen3_5MoeForCausalLM" && model_type == "qwen3_5_moe_text") {
#if NINFER_ENABLE_QWEN3_5
        return Architecture::Qwen3_5Moe;
#else
        throw std::invalid_argument(
            "Qwen3_5MoeForCausalLM is disabled in this build (NINFER_ENABLE_QWEN3_5=OFF)");
#endif
    }
    if ((architecture == "Qwen4ExpForCausalLM" &&
         (model_type == "qwen4_exp_text" || model_type == "qwen4_exp")) ||
        (architecture == "Qwen4MoeForCausalLM" &&
         (model_type == "qwen4_moe_text" || model_type == "qwen4_moe"))) {
#if NINFER_ENABLE_QWEN4_EXP
        return Architecture::Qwen4Exp;
#else
        throw std::invalid_argument(
            "Qwen4Exp architecture is disabled in this build (NINFER_ENABLE_QWEN4_EXP=OFF)");
#endif
    }
    if (architecture == "MuseGlimmerForConditionalGeneration" && model_type == "muse_glimmer_text")
        return Architecture::MuseGlimmer;
    if (architecture == "Inkling2ForCausalLM" && model_type == "inkling2_text") {
#if NINFER_ENABLE_INKLING2
        return Architecture::Inkling2;
#else
        throw std::invalid_argument(
            "Inkling2ForCausalLM is disabled in this build (NINFER_ENABLE_INKLING2=OFF)");
#endif
    }
    if (architecture == "GemmaEmbedding2" && model_type == "gemma_embedding2") {
#if NINFER_ENABLE_GEMMA_EMBEDDING2
        return Architecture::GemmaEmbedding2;
#else
        throw std::invalid_argument(
            "GemmaEmbedding2 is disabled in this build (NINFER_ENABLE_GEMMA_EMBEDDING2=OFF)");
#endif
    }
    throw std::invalid_argument("unsupported architecture/config pair " +
                                std::string(architecture) + "/" + std::string(model_type));
}

Architecture resolve_architecture(const artifact::Directory& directory) {
    const auto& config = directory.component("text").config;
    if (!config.is_object() || !config.contains("architectures") ||
        !config.contains("model_type")) {
        throw artifact::ArtifactError("text config must name its architecture and model_type");
    }
    const auto& names = config.at("architectures");
    if (!names.is_array() || names.size() != 1) {
        throw artifact::ArtifactError("architectures must name one implementation");
    }
    return resolve_architecture(artifact::require_id(names[0], "architecture"),
                                artifact::require_id(config.at("model_type"), "model_type"));
}

std::string_view architecture_name(Architecture architecture) noexcept {
    switch (architecture) {
    case Architecture::Qwen3_5:
        return "Qwen3_5ForCausalLM";
    case Architecture::Qwen3_5Moe:
        return "Qwen3_5MoeForCausalLM";
    case Architecture::Qwen4Exp:
        return "Qwen4ExpForCausalLM";
    case Architecture::MuseGlimmer:
        return "MuseGlimmerForConditionalGeneration";
    case Architecture::Inkling2:
        return "Inkling2ForCausalLM";
    case Architecture::GemmaEmbedding2:
        return "GemmaEmbedding2";
    }
    return {};
}

} // namespace ninfer::models
