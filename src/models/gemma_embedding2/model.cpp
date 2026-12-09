#include "models/gemma_embedding2/model.h"

#include "core/weight_view.h"
#include "ninfer/ops/weight_input.h"

#include <array>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::gemma_embedding2 {
namespace {

template <class Fn>
auto with_context(const std::string& name, Fn&& fn) {
    try {
        return fn();
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(name + ": " + error.what());
    }
}

ops::SingleProjectionWeight prepare_single(const ModelShard& model, WeightId id) {
    return with_context(model.weight(id).name,
                        [&] { return ops::prepare_linear_weight(model.input(id)); });
}

Tensor prepare_tensor(const ModelShard& model, WeightId id) {
    const auto& bound = model.weight(id);
    return with_context(bound.name, [&] { return parameter_tensor(bound); });
}

} // namespace

ModelShard::ModelShard(std::shared_ptr<const ModelDefinition> definition,
                       artifact::MaterializedArtifact backing, std::vector<BoundWeight> weights)
    : definition_(std::move(definition)), backing_(std::move(backing)),
      weights_(std::move(weights)) {}

Parameters::Parameters(const ModelShard& source)
    : model(source), config(source.config()),
      device_weight_bytes(source.storage_stats().device_capacity_bytes) {
    const auto& def    = source.definition();
    const auto& w      = def.weights();
    const auto scales  = def.layer_output_scales();

    embedding            = native_weight(source.weight(w.embedding).view);
    per_layer_model_proj = prepare_single(source, w.per_layer_model_proj);
    per_layer_proj_norm  = prepare_tensor(source, w.per_layer_proj_norm);
    final_norm           = prepare_tensor(source, w.final_norm);
    output_proj          = prepare_single(source, w.output_proj);

    layers.reserve(config.num_hidden_layers);
    for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
        const auto& lw       = w.layers[i];
        const std::string p  = "text/layers/" + std::to_string(i);
        LayerParameters lp{};
        lp.is_full_attention = config.is_full_attention(i);
        lp.attn_input_norm   = prepare_tensor(source, lw.attn_input_norm);
        lp.attn_qkv          = with_context(p + "/attention/qkv", [&] {
            const std::array qkv{
                source.input(lw.attn_query),
                source.input(lw.attn_key),
                source.input(lw.attn_value),
            };
            return ops::prepare_linear_weight(qkv);
        });
        lp.attn_q_norm    = prepare_tensor(source, lw.attn_q_norm);
        lp.attn_k_norm    = prepare_tensor(source, lw.attn_k_norm);
        lp.attn_output    = prepare_single(source, lw.attn_output);
        lp.attn_post_norm = prepare_tensor(source, lw.attn_post_norm);
        lp.ffn_input_norm = prepare_tensor(source, lw.ffn_input_norm);
        lp.ffn_gate_up    = with_context(p + "/ffn/gate_up", [&] {
            const std::array gate_up{
                source.input(lw.ffn_gate),
                source.input(lw.ffn_up),
            };
            return ops::prepare_linear_weight(gate_up);
        });
        lp.ffn_down           = prepare_single(source, lw.ffn_down);
        lp.ffn_post_norm      = prepare_tensor(source, lw.ffn_post_norm);
        lp.ple_input_gate     = prepare_single(source, lw.ple_input_gate);
        lp.ple_proj           = prepare_single(source, lw.ple_proj);
        lp.ple_post_norm      = prepare_tensor(source, lw.ple_post_norm);
        lp.layer_output_scale = scales[i];
        layers.push_back(std::move(lp));
    }
}

} // namespace ninfer::models::gemma_embedding2
