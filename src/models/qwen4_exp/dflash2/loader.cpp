#include "models/qwen4_exp/dflash2/loader.h"

#include "artifact/views.h"
#include "core/weight_view.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/weight_input.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen4_exp::dflash2 {
namespace {

Tensor view_to_tensor(const WeightView& view) {
    if (view.shape.size() > 4) {
        throw artifact::ArtifactError("dflash2: direct parameter exceeds Tensor rank");
    }
    std::array<std::int32_t, 4> axes{1, 1, 1, 1};
    for (std::size_t i = 0; i < view.shape.size(); ++i) {
        const auto extent = view.shape[view.shape.size() - 1 - i];
        if (extent > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
            throw artifact::ArtifactError("dflash2: direct parameter exceeds Tensor extent");
        }
        axes[i] = static_cast<std::int32_t>(extent);
    }
    return weight_tensor(view, {axes[0], axes[1], axes[2], axes[3]});
}

Weight prepare_weight(const std::vector<WeightView>& views,
                      std::initializer_list<std::size_t> indices) {
    std::vector<ops::WeightInput> inputs;
    inputs.reserve(indices.size());
    for (const auto idx : indices) {
        inputs.push_back({views.at(idx), ops::LinearPolicy::A16Only, {}});
    }
    return ops::prepare_linear_weight(inputs).weight;
}

std::vector<artifact::PlacementRequest> build_placement_requests(const CompanionManifest& manifest,
                                                                 Device device) {
    std::vector<artifact::PlacementRequest> requests;
    for (const auto& ref : manifest.parameters) {
        for (const auto& part : ref.binding.parts) {
            requests.push_back({part.object, device, artifact::HostAccess::CpuOnly});
        }
    }
    return requests;
}

} // namespace

CompanionManifest inspect_companion(const artifact::Reader& source, const TextConfig& target_text,
                                    const std::filesystem::path& companion_path, Device device) {
    CompanionManifest out;
    out.config        = parse_drafter_config(source.directory().component("dflash2"), target_text);
    out.artifact_path = companion_path;

    artifact::Binder binder(source);
    const auto add_param = [&](std::string name, artifact::Shape shape,
                               bool direct_bf16 = false) -> std::size_t {
        auto ref = binder.parameter(std::move(name), std::move(shape));
        if (direct_bf16) {
            for (const auto& part : ref.binding.parts) {
                const auto fmt = source.geometry(part.object).format;
                if (fmt != QType::BF16) {
                    throw artifact::ArtifactError(ref.name + ": expected BF16 direct parameter");
                }
            }
        }
        const std::size_t idx = out.parameters.size();
        out.parameters.push_back(std::move(ref));
        return idx;
    };

    const auto& c    = out.config;
    const auto h     = std::uint64_t(c.hidden_size);
    const auto v     = std::uint64_t(c.vocabulary);
    const auto d     = std::uint64_t(c.head_dim);
    const auto q     = std::uint64_t(c.num_attention_heads) * d;
    const auto kv    = std::uint64_t(c.num_key_value_heads) * d;
    const auto inter = std::uint64_t(c.intermediate_size);
    const auto taps  = std::uint64_t(c.conv_kernel_size);
    const auto grps  = h / std::uint64_t(c.conv_group_size);
    const auto rank  = std::uint64_t(c.selector_rank);

    out.feature_projection         = add_param("dflash2/feature_projection",
                                               {h, std::uint64_t(c.target_layer_ids.size()) * h});
    out.context_norm               = add_param("dflash2/context_norm", {h}, true);
    out.final_norm                 = add_param("dflash2/final_norm", {h}, true);
    out.selector_hidden_projection = add_param("dflash2/candidate_selector/hidden_projection",
                                               {rank, h});
    out.predecessor_codebook       = add_param("dflash2/candidate_selector/predecessor_codebook",
                                               {v, rank});
    out.successor_codebook         = add_param("dflash2/candidate_selector/successor_codebook",
                                               {v, rank});

    out.layers.resize(c.num_hidden_layers);
    for (std::uint32_t i = 0; i < c.num_hidden_layers; ++i) {
        const std::string p = "dflash2/layers/" + std::to_string(i) + "/";
        auto& L             = out.layers[i];
        L.input_norm          = add_param(p + "input_norm", {h}, true);
        L.post_attention_norm = add_param(p + "post_attention_norm", {h}, true);
        L.query               = add_param(p + "attention/query", {q, h});
        L.key                 = add_param(p + "attention/key", {kv, h});
        L.value               = add_param(p + "attention/value", {kv, h});
        L.context_key         = add_param(p + "attention/context_key", {kv, h});
        L.context_value       = add_param(p + "attention/context_value", {kv, h});
        L.query_norm          = add_param(p + "attention/query_norm", {d}, true);
        L.key_norm            = add_param(p + "attention/key_norm", {d}, true);
        L.output              = add_param(p + "attention/output", {h, q});
        L.gate                = add_param(p + "mlp/gate", {inter, h});
        L.up                  = add_param(p + "mlp/up", {inter, h});
        L.down                = add_param(p + "mlp/down", {h, inter});
        L.attn_conv_base      = add_param(p + "attention_conv/base_kernel", {2, taps, h}, true);
        L.attn_conv_proj      = add_param(p + "attention_conv/kernel_projection",
                                          {2 * taps * grps, h});
        L.mlp_conv_base       = add_param(p + "mlp_conv/base_kernel", {2, taps, h}, true);
        L.mlp_conv_proj       = add_param(p + "mlp_conv/kernel_projection", {2 * taps * grps, h});
    }

    const auto& first_ck = out.parameters.at(out.layers.front().context_key);
    out.context_weight_qtype = source.geometry(first_ck.binding.parts.front().object).format;

    // Validate uniform context K/V QType across all 5 layers (required by context_kv_materialize).
    for (std::uint32_t i = 0; i < c.num_hidden_layers; ++i) {
        const auto k_fmt =
            source.geometry(out.parameters.at(out.layers[i].context_key).binding.parts.front().object)
                .format;
        const auto v_fmt =
            source.geometry(out.parameters.at(out.layers[i].context_value).binding.parts.front().object)
                .format;
        if (k_fmt != out.context_weight_qtype || v_fmt != out.context_weight_qtype) {
            throw artifact::ArtifactError("dflash2: context K/V QType must be uniform across layers");
        }
    }

    const auto mat_plan =
        artifact::plan_materialization(source, build_placement_requests(out, device));
    out.device_bytes = mat_plan.device_capacity_bytes;
    return out;
}

std::shared_ptr<const CompanionStorage>
materialize_companion(const artifact::Reader& main_reader, const CompanionManifest& manifest,
                      DeviceContext& device, const StartupObserver* observer) {
    std::unique_ptr<artifact::Reader> owned_reader;
    const artifact::Reader* source = &main_reader;
    if (!manifest.artifact_path.empty()) {
        owned_reader = std::make_unique<artifact::Reader>(manifest.artifact_path);
        source       = owned_reader.get();
    }
    auto plan = artifact::plan_materialization(
        *source, build_placement_requests(manifest, device.device()));
    auto backing =
        artifact::materialize(*source, std::move(plan), device.transfer_view(), observer);

    auto storage                        = std::make_shared<CompanionStorage>();
    storage->config                     = manifest.config;
    storage->context_weight_qtype       = manifest.context_weight_qtype;
    storage->backing                    = std::move(backing);
    storage->feature_projection         = manifest.feature_projection;
    storage->context_norm               = manifest.context_norm;
    storage->final_norm                 = manifest.final_norm;
    storage->selector_hidden_projection = manifest.selector_hidden_projection;
    storage->predecessor_codebook       = manifest.predecessor_codebook;
    storage->successor_codebook         = manifest.successor_codebook;
    storage->layers                     = manifest.layers;
    storage->views.reserve(manifest.parameters.size());
    for (const auto& ref : manifest.parameters) {
        storage->views.push_back(artifact::bind_view(ref, storage->backing, device.device()));
    }
    return storage;
}

Qwen4DFlash2Drafter CompanionStorage::build_drafter(const Weight& main_embedding,
                                                    const Weight& main_head,
                                                    std::uint32_t public_tokens) const {
    DrafterWeights w;
    w.embedding                  = main_embedding;
    w.output_head                = main_head;
    w.public_tokens              = public_tokens;
    w.feature_projection         = prepare_weight(views, {feature_projection});
    w.context_norm               = view_to_tensor(views.at(context_norm));
    w.final_norm                 = view_to_tensor(views.at(final_norm));
    w.selector_hidden_projection = prepare_weight(views, {selector_hidden_projection});
    w.predecessor_codebook       = prepare_weight(views, {predecessor_codebook});
    w.successor_codebook         = prepare_weight(views, {successor_codebook});

    w.layers.resize(layers.size());
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& ids = layers[i];
        auto& L         = w.layers[i];
        L.input_norm          = view_to_tensor(views.at(ids.input_norm));
        L.post_attention_norm = view_to_tensor(views.at(ids.post_attention_norm));
        L.query_norm          = view_to_tensor(views.at(ids.query_norm));
        L.key_norm            = view_to_tensor(views.at(ids.key_norm));
        L.qkv_weight          = prepare_weight(views, {ids.query, ids.key, ids.value});
        L.context_key         = prepare_weight(views, {ids.context_key});
        L.context_value       = prepare_weight(views, {ids.context_value});
        L.output_weight       = prepare_weight(views, {ids.output});
        L.gate_up_weight      = prepare_weight(views, {ids.gate, ids.up});
        L.down_weight         = prepare_weight(views, {ids.down});
        L.attention_conv      = {view_to_tensor(views.at(ids.attn_conv_base)),
                                 prepare_weight(views, {ids.attn_conv_proj})};
        L.mlp_conv            = {view_to_tensor(views.at(ids.mlp_conv_base)),
                                 prepare_weight(views, {ids.mlp_conv_proj})};
    }

    DrafterProfile prof;
    prof.config               = config;
    prof.context_weight_qtype = context_weight_qtype;
    prof.head_qtype           = main_head.qtype;
    prof.head_rows            = main_head.n;
    prof.head_cols            = main_head.k;
    return Qwen4DFlash2Drafter(std::move(prof), std::move(w));
}

} // namespace ninfer::models::qwen4_exp::dflash2
