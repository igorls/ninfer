#pragma once

#include "artifact/materializer.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "models/common/weights.h"
#include "models/gemma_embedding2/definition.h"
#include "ninfer/ops/projection_weights.h"

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::models::gemma_embedding2 {

class ModelShard {
public:
    ~ModelShard() = default;

    ModelShard(const ModelShard&)            = delete;
    ModelShard& operator=(const ModelShard&) = delete;

    [[nodiscard]] const ModelDefinition& definition() const noexcept { return *definition_; }
    [[nodiscard]] const Config& config() const noexcept { return definition_->config(); }
    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const noexcept {
        return backing_.stats();
    }
    [[nodiscard]] const BoundWeight& weight(WeightId id) const { return weights_.at(id.index); }
    [[nodiscard]] std::span<const BoundWeight> weight_data() const noexcept { return weights_; }
    [[nodiscard]] ops::WeightInput input(WeightId id) const { return weight_input(weights_, id); }

private:
    friend std::unique_ptr<ModelShard> materialize_model(class ResolvedLoadPlan&&, DeviceContext&,
                                                         const StartupObserver*);

    ModelShard(std::shared_ptr<const ModelDefinition> definition,
               artifact::MaterializedArtifact backing, std::vector<BoundWeight> weights);

    std::shared_ptr<const ModelDefinition> definition_;
    artifact::MaterializedArtifact backing_;
    std::vector<BoundWeight> weights_;
};

struct LayerParameters {
    bool is_full_attention = false;
    Tensor attn_input_norm;
    ops::SingleProjectionWeight attn_qkv;
    Tensor attn_q_norm;
    Tensor attn_k_norm;
    ops::SingleProjectionWeight attn_output;
    Tensor attn_post_norm;
    Tensor ffn_input_norm;
    ops::SingleProjectionWeight ffn_gate_up;
    ops::SingleProjectionWeight ffn_down;
    Tensor ffn_post_norm;
    ops::SingleProjectionWeight ple_input_gate;
    ops::SingleProjectionWeight ple_proj;
    Tensor ple_post_norm;
    float layer_output_scale = 1.0F;
};

struct Parameters {
    explicit Parameters(const ModelShard& model);

    const ModelShard& model;
    Config config;
    std::size_t device_weight_bytes = 0;

    Weight embedding;
    ops::SingleProjectionWeight per_layer_model_proj;
    Tensor per_layer_proj_norm;
    Tensor final_norm;
    ops::SingleProjectionWeight output_proj;
    std::vector<LayerParameters> layers;
};

} // namespace ninfer::models::gemma_embedding2
