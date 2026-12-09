#include "models/gemma_embedding2/definition.h"

#include "models/common/bindings.h"
#include "models/gemma_embedding2/spec.h"
#include "ninfer/ops/weight_input.h"

#include <array>
#include <cmath>
#include <set>
#include <string>
#include <utility>

namespace ninfer::models::gemma_embedding2 {
namespace {

using artifact::ArtifactError;

FrontendResources bind_resources(artifact::Binder& binder, const Config& config) {
    const auto read_text = [&](std::string_view role) {
        const auto data = binder.resource_bytes(binder.resource(spec::kComponent, role));
        return std::string_view(reinterpret_cast<const char*>(data.data()), data.size());
    };

    FrontendResources out;
    out.tokenizer_json        = read_text(spec::resources::kTokenizerRole);
    out.tokenizer_config_json = read_text(spec::resources::kTokenizerConfigRole);

    auto tokenizer = std::make_shared<const text::Tokenizer>(
        text::TokenizerResources{out.tokenizer_json, out.tokenizer_config_json});
    const auto count = tokenizer->vocab_size();
    if (count == 0 || count > config.vocab_size || !tokenizer->has_exact_token_domain(count)) {
        throw ArtifactError(
            "GemmaEmbedding2 tokenizer must expose a contiguous public domain within vocab_size");
    }
    for (const auto special :
         {config.pad_token_id, config.bos_token_id, config.eos_token_id, config.unk_token_id}) {
        if (!tokenizer->is_valid_token(special)) {
            throw ArtifactError("GemmaEmbedding2 special token id " + std::to_string(special) +
                                " is outside tokenizer domain");
        }
    }
    out.tokenizer          = std::move(tokenizer);
    out.public_token_count = static_cast<std::uint32_t>(count);
    return out;
}

ModelWeights bind_weights(Bindings& b, const Config& config, std::vector<float>& layer_scales) {
    namespace bk = spec::bindings;
    namespace uk = spec::uses_inputs;

    const auto v     = std::uint64_t{config.vocab_size};
    const auto h     = std::uint64_t{config.hidden_size};
    const auto inter = std::uint64_t{config.intermediate_size};
    const auto h_ple = std::uint64_t{config.hidden_size_per_layer_input};
    const auto layers = std::uint64_t{config.num_hidden_layers};
    const auto out_d  = std::uint64_t{config.output_dim};

    ModelWeights w{};
    w.embedding = b.direct(std::string(bk::kEmbedding), {v, h}, QType::BF16);
    w.per_layer_model_proj =
        b.parameter(std::string(bk::kPerLayerModelProj), {layers * h_ple, h},
                    {std::string(uk::kEmbeddingScaled)}, QType::BF16);
    w.per_layer_proj_norm =
        b.direct(std::string(bk::kPerLayerProjNorm), {h_ple}, QType::BF16);
    w.final_norm = b.direct(std::string(bk::kFinalNorm), {h}, QType::BF16);
    w.output_proj =
        b.parameter(std::string(bk::kOutputProj), {out_d, h}, {std::string(uk::kPooledHidden)},
                    QType::BF16);

    w.layers.reserve(config.num_hidden_layers);
    layer_scales.reserve(config.num_hidden_layers);
    for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
        const auto d     = std::uint64_t{config.head_dim(i)};
        const auto q_dim = std::uint64_t{config.query_dim(i)};
        const auto kv_d  = std::uint64_t{config.kv_dim(i)};

        const std::string attn_in   = uk::layer_input(i, uk::kAttnInput);
        const std::string attn_out  = uk::layer_input(i, uk::kAttnOutput);
        const std::string ffn_in    = uk::layer_input(i, uk::kFfnInput);
        const std::string ffn_act   = uk::layer_input(i, uk::kFfnAct);
        const std::string ple_gate  = uk::layer_input(i, uk::kPleGateInput);
        const std::string ple_proj  = uk::layer_input(i, uk::kPleProjInput);

        LayerWeights lw{};
        lw.attn_input_norm = b.direct(bk::layer_binding(i, bk::kAttnInputNorm), {h}, QType::BF16);
        lw.attn_query =
            b.parameter(bk::layer_binding(i, bk::kAttnQuery), {q_dim, h}, {attn_in}, QType::BF16);
        lw.attn_key =
            b.parameter(bk::layer_binding(i, bk::kAttnKey), {kv_d, h}, {attn_in}, QType::BF16);
        lw.attn_value =
            b.parameter(bk::layer_binding(i, bk::kAttnValue), {kv_d, h}, {attn_in}, QType::BF16);
        lw.attn_q_norm = b.direct(bk::layer_binding(i, bk::kAttnQNorm), {d}, QType::BF16);
        lw.attn_k_norm = b.direct(bk::layer_binding(i, bk::kAttnKNorm), {d}, QType::BF16);
        lw.attn_output =
            b.parameter(bk::layer_binding(i, bk::kAttnOutput), {h, q_dim}, {attn_out}, QType::BF16);
        lw.attn_post_norm = b.direct(bk::layer_binding(i, bk::kAttnPostNorm), {h}, QType::BF16);
        lw.ffn_input_norm = b.direct(bk::layer_binding(i, bk::kFfnInputNorm), {h}, QType::BF16);
        lw.ffn_gate =
            b.parameter(bk::layer_binding(i, bk::kFfnGate), {inter, h}, {ffn_in}, QType::BF16);
        lw.ffn_up =
            b.parameter(bk::layer_binding(i, bk::kFfnUp), {inter, h}, {ffn_in}, QType::BF16);
        lw.ffn_down =
            b.parameter(bk::layer_binding(i, bk::kFfnDown), {h, inter}, {ffn_act}, QType::BF16);
        lw.ffn_post_norm = b.direct(bk::layer_binding(i, bk::kFfnPostNorm), {h}, QType::BF16);
        lw.ple_input_gate = b.parameter(bk::layer_binding(i, bk::kPleInputGate), {h_ple, h},
                                        {ple_gate}, QType::BF16);
        lw.ple_proj =
            b.parameter(bk::layer_binding(i, bk::kPleProj), {h, h_ple}, {ple_proj}, QType::BF16);
        lw.ple_post_norm = b.direct(bk::layer_binding(i, bk::kPlePostNorm), {h}, QType::BF16);
        lw.layer_output_scale =
            b.direct(bk::layer_binding(i, bk::kLayerOutputScale), {1}, QType::FP32);

        const float scale =
            b.binder.values(b.at(lw.layer_output_scale).reference.binding, QType::FP32)
                .scalar_f32();
        if (!std::isfinite(scale)) {
            throw ArtifactError("GemmaEmbedding2 layer " + std::to_string(i) +
                                " layer_output_scale must be finite FP32");
        }
        layer_scales.push_back(scale);
        w.layers.push_back(lw);
    }

    return w;
}

} // namespace

struct ModelDefinition::Impl {
    // Kept first so string_views in resources outlive everything that references them.
    artifact::PreparedResources prepared_resources;
    artifact::ArtifactId artifact_id{};
    artifact::MaterializationStats resource_stats{};
    Config config;
    ModelWeights weights;
    FrontendResources resources;
    InstanceInfo info;
    std::vector<float> layer_output_scales;
    std::vector<artifact::ParameterReference> references;
    std::vector<WeightParent> parents;
    std::vector<BoundWeight> descriptions;
};

ModelDefinition::ModelDefinition(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

ModelDefinition::~ModelDefinition() = default;

const Config& ModelDefinition::config() const noexcept { return impl_->config; }

const ModelWeights& ModelDefinition::weights() const noexcept { return impl_->weights; }

const FrontendResources& ModelDefinition::resources() const noexcept { return impl_->resources; }

const InstanceInfo& ModelDefinition::info() const noexcept { return impl_->info; }

const artifact::ArtifactId& ModelDefinition::artifact_id() const noexcept {
    return impl_->artifact_id;
}

const artifact::MaterializationStats& ModelDefinition::resource_stats() const noexcept {
    return impl_->resource_stats;
}

const artifact::ParameterReference& ModelDefinition::parameter(WeightId id) const {
    return impl_->references.at(id.index);
}

std::span<const BoundWeight> ModelDefinition::weight_data() const noexcept {
    return impl_->descriptions;
}

std::span<const float> ModelDefinition::layer_output_scales() const noexcept {
    return impl_->layer_output_scales;
}

ops::WeightInput ModelDefinition::input(WeightId id) const {
    return weight_input(impl_->descriptions, id);
}

std::shared_ptr<const ModelDefinition> read_definition(const artifact::Reader& reader) {
    auto out         = std::make_unique<ModelDefinition::Impl>();
    out->artifact_id = reader.artifact_id();
    out->config      = parse_config(reader.directory());

    artifact::Binder binder(reader);
    out->resources = bind_resources(binder, out->config);

    Bindings bindings(binder);
    out->weights = bind_weights(bindings, out->config, out->layer_output_scales);

    auto pending            = std::move(bindings.weights);
    out->prepared_resources = std::move(binder).finish();

    out->info.name =
        reader.directory().metadata.value("name", std::string(spec::kArchitecture));
    out->info.native_context    = out->config.trained_context_length;
    out->info.position_capacity = out->config.max_position_embeddings;
    out->info.embedding_dim     = out->config.output_dim;

    out->parents.resize(reader.directory().objects.size());
    out->references.reserve(pending.size());
    out->descriptions.reserve(pending.size());

    std::set<std::size_t> unique_tensor_objects;
    for (auto& parameter : pending) {
        WeightView view{parameter.reference.shape, {}};
        for (const auto& part : parameter.reference.binding.parts) {
            unique_tensor_objects.insert(part.object.index);
            auto& parent = out->parents.at(part.object.index);
            if (!parent.geometry.elements) {
                parent.geometry = reader.geometry(part.object);
            }
            if (parent.geometry.layout != QuantLayout::Contiguous) {
                throw ArtifactError(parameter.reference.name +
                                    ": GemmaEmbedding2 requires contiguous_le_v1 storage layout");
            }
            view.parts.push_back({&parent, part.begin, part.end});
        }
        out->descriptions.push_back({parameter.reference.name, std::move(parameter.source_objects),
                                     std::move(view), std::move(parameter.uses)});
        out->references.push_back(std::move(parameter.reference));
    }

    if (out->descriptions.size() != spec::kTotalLogicalParameters) {
        throw ArtifactError("GemmaEmbedding2 expected " +
                            std::to_string(spec::kTotalLogicalParameters) +
                            " logical parameters, bound " +
                            std::to_string(out->descriptions.size()));
    }
    if (unique_tensor_objects.size() != spec::kTotalPhysicalTensorObjects) {
        throw ArtifactError("GemmaEmbedding2 expected " +
                            std::to_string(spec::kTotalPhysicalTensorObjects) +
                            " physical tensor objects, resolved " +
                            std::to_string(unique_tensor_objects.size()));
    }

    // Validate packed QKV and FFN gate+up contiguity eagerly at definition time.
    for (std::uint32_t i = 0; i < out->config.num_hidden_layers; ++i) {
        const auto& lw = out->weights.layers[i];
        try {
            const std::array qkv{
                weight_input(out->descriptions, lw.attn_query),
                weight_input(out->descriptions, lw.attn_key),
                weight_input(out->descriptions, lw.attn_value),
            };
            (void)ops::describe_linear_weight(qkv);
        } catch (const std::exception& error) {
            throw ArtifactError("GemmaEmbedding2 layer " + std::to_string(i) +
                                " packed QKV binding invalid: " + error.what());
        }
        try {
            const std::array gate_up{
                weight_input(out->descriptions, lw.ffn_gate),
                weight_input(out->descriptions, lw.ffn_up),
            };
            (void)ops::describe_linear_weight(gate_up);
        } catch (const std::exception& error) {
            throw ArtifactError("GemmaEmbedding2 layer " + std::to_string(i) +
                                " packed FFN gate+up binding invalid: " + error.what());
        }
    }

    out->prepared_resources.source = nullptr;
    auto& stats                    = out->resource_stats;
    stats.file_bytes               = reader.file_bytes();
    stats.read_bytes               = out->prepared_resources.read_bytes;
    stats.owned_value_bytes        = out->prepared_resources.owned_value_bytes;
    stats.host_object_count        = out->prepared_resources.objects.size();
    for (const auto& resource : out->prepared_resources.objects) {
        stats.retained_host_bytes += resource.data.size();
    }

    return std::shared_ptr<const ModelDefinition>(new ModelDefinition(std::move(out)));
}

} // namespace ninfer::models::gemma_embedding2
