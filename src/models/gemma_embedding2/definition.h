#pragma once

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "models/common/weights.h"
#include "models/gemma_embedding2/config.h"
#include "text/tokenizer.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::gemma_embedding2 {

struct LayerWeights {
    WeightId attn_input_norm;
    WeightId attn_query;
    WeightId attn_key;
    WeightId attn_value;
    WeightId attn_q_norm;
    WeightId attn_k_norm;
    WeightId attn_output;
    WeightId attn_post_norm;
    WeightId ffn_input_norm;
    WeightId ffn_gate;
    WeightId ffn_up;
    WeightId ffn_down;
    WeightId ffn_post_norm;
    WeightId ple_input_gate;
    WeightId ple_proj;
    WeightId ple_post_norm;
    WeightId layer_output_scale;
};

struct ModelWeights {
    WeightId embedding;
    WeightId per_layer_model_proj;
    WeightId per_layer_proj_norm;
    WeightId final_norm;
    WeightId output_proj;
    std::vector<LayerWeights> layers;
};

struct FrontendResources {
    std::string_view tokenizer_json;
    std::string_view tokenizer_config_json;
    std::shared_ptr<const text::Tokenizer> tokenizer;
    std::uint32_t public_token_count = 0;
};

struct InstanceInfo {
    std::string name;
    std::uint32_t native_context    = 0;
    std::uint32_t position_capacity = 0;
    std::uint32_t embedding_dim     = 0;
};

class ModelDefinition {
public:
    ~ModelDefinition();

    ModelDefinition(const ModelDefinition&)            = delete;
    ModelDefinition& operator=(const ModelDefinition&) = delete;

    [[nodiscard]] const Config& config() const noexcept;
    [[nodiscard]] const ModelWeights& weights() const noexcept;
    [[nodiscard]] const FrontendResources& resources() const noexcept;
    [[nodiscard]] const InstanceInfo& info() const noexcept;
    [[nodiscard]] const artifact::ArtifactId& artifact_id() const noexcept;
    [[nodiscard]] const artifact::MaterializationStats& resource_stats() const noexcept;
    [[nodiscard]] const artifact::ParameterReference& parameter(WeightId id) const;
    [[nodiscard]] std::span<const BoundWeight> weight_data() const noexcept;
    [[nodiscard]] std::span<const float> layer_output_scales() const noexcept;
    [[nodiscard]] ops::WeightInput input(WeightId id) const;

private:
    struct Impl;
    explicit ModelDefinition(std::unique_ptr<Impl> impl);
    friend std::shared_ptr<const ModelDefinition> read_definition(const artifact::Reader& reader);

    std::unique_ptr<Impl> impl_;
};

[[nodiscard]] std::shared_ptr<const ModelDefinition> read_definition(const artifact::Reader& reader);

} // namespace ninfer::models::gemma_embedding2
