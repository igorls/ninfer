#pragma once

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "core/startup.h"
#include "core/weight.h"
#include "models/qwen4_exp/dflash2/config.h"
#include "models/qwen4_exp/dflash2/drafter.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace ninfer::models::qwen4_exp::dflash2 {

struct CompanionLayerIds {
    std::size_t input_norm          = 0;
    std::size_t post_attention_norm = 0;
    std::size_t query               = 0;
    std::size_t key                 = 0;
    std::size_t value               = 0;
    std::size_t context_key         = 0;
    std::size_t context_value       = 0;
    std::size_t query_norm          = 0;
    std::size_t key_norm            = 0;
    std::size_t output              = 0;
    std::size_t gate                = 0;
    std::size_t up                  = 0;
    std::size_t down                = 0;
    std::size_t attn_conv_base      = 0;
    std::size_t attn_conv_proj      = 0;
    std::size_t mlp_conv_base       = 0;
    std::size_t mlp_conv_proj       = 0;
};

struct CompanionManifest {
    DrafterConfig config;
    std::filesystem::path artifact_path; // Empty if embedded inside the main .ninfer artifact.
    std::vector<artifact::ParameterReference> parameters;
    std::size_t feature_projection         = 0;
    std::size_t context_norm               = 0;
    std::size_t final_norm                 = 0;
    std::size_t selector_hidden_projection = 0;
    std::size_t predecessor_codebook       = 0;
    std::size_t successor_codebook         = 0;
    std::vector<CompanionLayerIds> layers;
    QType context_weight_qtype = QType::Q8_G32_FP16;
    std::size_t device_bytes   = 0;
};

struct CompanionStorage {
    DrafterConfig config;
    QType context_weight_qtype = QType::Q8_G32_FP16;
    artifact::MaterializedArtifact backing;
    std::vector<WeightView> views;
    std::size_t feature_projection         = 0;
    std::size_t context_norm               = 0;
    std::size_t final_norm                 = 0;
    std::size_t selector_hidden_projection = 0;
    std::size_t predecessor_codebook       = 0;
    std::size_t successor_codebook         = 0;
    std::vector<CompanionLayerIds> layers;

    // Build a Qwen4DFlash2Drafter borrowing weights from this storage + shared Main embedding/head.
    [[nodiscard]] Qwen4DFlash2Drafter build_drafter(const Weight& main_embedding,
                                                    const Weight& main_head,
                                                    std::uint32_t public_tokens) const;
};

// Inspect a companion (or combined) .ninfer Reader, validate all 91 logical DFlash2 parameters,
// and measure device materialization capacity for startup budgeting.
[[nodiscard]] CompanionManifest inspect_companion(const artifact::Reader& source,
                                                  const TextConfig& target_text,
                                                  const std::filesystem::path& companion_path,
                                                  Device device);

// Materialize the companion DFlash2 weights onto `device`. If `manifest.artifact_path` is non-empty,
// opens a local Reader for the standalone companion file; otherwise reads from `main_reader`.
[[nodiscard]] std::shared_ptr<const CompanionStorage>
materialize_companion(const artifact::Reader& main_reader, const CompanionManifest& manifest,
                      DeviceContext& device, const StartupObserver* observer = nullptr);

} // namespace ninfer::models::qwen4_exp::dflash2
