#include "models/qwen4_exp/dflash2/drafter.h"

#include "core/layout.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/linear_topk.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ninfer::models::qwen4_exp::dflash2 {
namespace {

void reserve_scratch(WorkspaceLayoutBuilder& arena, std::size_t bytes) {
    auto scope = arena.scope();
    if (bytes > 0) (void)arena.alloc_bytes(bytes);
}

} // namespace

Qwen4DFlash2Drafter::Qwen4DFlash2Drafter(DrafterProfile profile, DrafterWeights weights)
    : profile_(std::move(profile)), weights_(std::move(weights)) {
    if (weights_.layers.size() != profile_.config.num_hidden_layers ||
        weights_.layers.size() != ops::dflash2::kContextLayers) {
        throw std::invalid_argument("Qwen4DFlash2Drafter: layer weight count must equal 5");
    }
    if (weights_.public_tokens == 0 || weights_.public_tokens > profile_.config.vocabulary) {
        throw std::invalid_argument("Qwen4DFlash2Drafter: invalid public_tokens");
    }
}

std::size_t Qwen4DFlash2Drafter::workspace_capacity_bytes(const DrafterProfile& profile, int width,
                                                          int max_batch, std::uint32_t max_context,
                                                          int multiprocessor_count,
                                                          bool use_external_head) {
    const auto& c = profile.config;
    if (width < 2 || width > 16 || max_batch <= 0) {
        throw std::invalid_argument("Qwen4DFlash2Drafter::workspace_capacity_bytes: invalid W/B");
    }
    WorkspaceLayoutBuilder arena;
    const int h        = static_cast<int>(c.hidden_size);
    const int inter    = static_cast<int>(c.intermediate_size);
    const int group    = static_cast<int>(c.conv_group_size);
    const int rank     = static_cast<int>(c.selector_rank);
    const int top_k    = static_cast<int>(c.selector_top_k);
    const auto g       = c.attention_geometry();
    const auto buckets = ops::ContextBucketRange::through(std::max<std::uint32_t>(1, max_context));

    for (int b = 1; b <= max_batch; ++b) {
        auto round = arena.scope();
        (void)arena.alloc(DType::BF16, {h, width, b}); // residual

        const auto prep_bytes =
            ops::dflash2::rmsnorm_conv_prepare_workspace_capacity_bytes(h, width, width, b, b);
        const auto attn_bytes = ops::dflash2::causal_sliding_window_attention_workspace_capacity_bytes(
            g, c.sliding_window, buckets, b, width, width, c.is_causal, multiprocessor_count);

        // Attention branch peak
        {
            auto scope = arena.scope();
            (void)arena.alloc(DType::BF16, {h, width, b});             // prepared
            (void)arena.alloc(DType::BF16, {h / group, 2, width, b});  // finish_delta
            (void)arena.alloc(DType::BF16, {g.head_dim, g.query_heads, width, b}); // q
            (void)arena.alloc(DType::BF16, {g.head_dim, g.kv_heads, width, b});    // k
            (void)arena.alloc(DType::BF16, {g.head_dim, g.kv_heads, width, b});    // v
            (void)arena.alloc(DType::BF16, {g.head_dim, g.query_heads, width, b}); // attn_out
            reserve_scratch(arena, prep_bytes);
            reserve_scratch(arena, attn_bytes);
            reserve_scratch(arena, ops::dflash2::linear_conv_finish_residual_add_workspace_capacity_bytes(
                                       h, g.head_dim * g.query_heads, width, width, b, b));
        }

        // MLP branch peak
        {
            auto scope = arena.scope();
            (void)arena.alloc(DType::BF16, {h, width, b});            // prepared
            (void)arena.alloc(DType::BF16, {h / group, 2, width, b}); // finish_delta
            (void)arena.alloc(DType::BF16, {inter, width, b});        // swiglu intermediate
            reserve_scratch(arena, prep_bytes);
            reserve_scratch(arena, ops::dflash2::linear_conv_finish_residual_add_workspace_capacity_bytes(
                                       h, inter, width, width, b, b));
        }

        // Finish stage peak (tail RMSNorm + head top-16 + selector projection + path walk)
        const int steps = width - 1;
        {
            auto scope        = arena.scope();
            const int columns = steps * b;
            (void)arena.alloc(DType::BF16, {h, columns});         // tail_hidden
            (void)arena.alloc(DType::FP32, {top_k, columns});     // unary_scores
            (void)arena.alloc(DType::BF16, {rank, steps, b});     // projected_hidden
            if (!use_external_head) {
                reserve_scratch(arena, ops::linear_topk_workspace_capacity_bytes(
                                           profile.head_qtype, profile.head_rows, profile.head_cols,
                                           columns, columns));
            }
            reserve_scratch(arena, ops::dflash2::candidate_selector_workspace_capacity_bytes(
                                       steps, steps, b, b));
        }
    }
    return arena.peak_bytes();
}

std::size_t Qwen4DFlash2Drafter::context_workspace_capacity_bytes(const DrafterProfile& profile,
                                                                  int max_batch, int prefill_chunk,
                                                                  int draft_tokens) {
    const auto& c = profile.config;
    if (max_batch <= 0 || prefill_chunk <= 0 || draft_tokens < 1 || draft_tokens > 15) {
        throw std::invalid_argument(
            "Qwen4DFlash2Drafter::context_workspace_capacity_bytes: invalid dimensions");
    }
    WorkspaceLayoutBuilder arena;
    const int h           = static_cast<int>(c.hidden_size);
    const auto ctx_prof   = c.context_profile(profile.context_weight_qtype);
    const int max_columns = std::max(prefill_chunk, (draft_tokens + 1) * max_batch);

    // normalized_context [H, cols] + projected scratch [H, cols]
    {
        auto scope = arena.scope();
        (void)arena.alloc(DType::BF16, {h, max_columns});
        (void)arena.alloc(DType::BF16, {h, max_columns});
        reserve_scratch(arena, ops::dflash2::context_kv_materialize_workspace_capacity_bytes(
                                   ctx_prof, max_batch, 1, draft_tokens + 1));
        reserve_scratch(arena, ops::dflash2::context_kv_materialize_workspace_capacity_bytes(
                                   ctx_prof, 1, prefill_chunk, 1, max_batch));
    }
    return arena.peak_bytes();
}

ops::OpGraphProfile Qwen4DFlash2Drafter::attention_graph_profile(ops::ContextBucket bucket,
                                                                 int batch, int width,
                                                                 int multiprocessor_count) const {
    return ops::dflash2::causal_sliding_window_attention_graph_profile(
        profile_.config.attention_geometry(), profile_.config.sliding_window, bucket, batch, width,
        profile_.config.is_causal, multiprocessor_count);
}

void Qwen4DFlash2Drafter::capture_feature(std::uint32_t target_layer_idx,
                                          const Tensor& attention_hc_input, Tensor& feature_buffer,
                                          CudaExecutionView cuda) const {
    const auto slot = profile_.config.feature_slot_at_target_layer(target_layer_idx);
    if (slot < 0) return;
    ops::dflash2::capture_target_feature_slot(attention_hc_input, slot, feature_buffer, cuda);
}

void Qwen4DFlash2Drafter::append_context(
    const Tensor& features, const Tensor& positions, const Tensor& counts,
    const std::array<CyclicKVCacheLayerView, ops::dflash2::kContextLayers>& dst,
    ops::ContextKVMaterializeExecutionEnvelope envelope, MemoryArena& workspace,
    CudaExecutionView cuda) const {
    auto scope      = workspace.scope();
    const auto& c   = profile_.config;
    const int h     = static_cast<int>(c.hidden_size);
    const int width = features.ne[1];
    const int batch = features.ne[2];
    const int cols  = width * batch;

    Tensor normalized = workspace.alloc(DType::BF16, {h, cols});
    ops::dflash2::project_and_norm_features(features.view({features.ne[0], cols}),
                                            weights_.feature_projection, weights_.context_norm,
                                            c.rms_norm_eps, normalized, workspace, cuda);

    std::array<ops::dflash2::ContextLayerView, ops::dflash2::kContextLayers> views;
    for (std::size_t i = 0; i < ops::dflash2::kContextLayers; ++i) {
        const auto& L = weights_.layers[i];
        views[i]      = {L.context_key, L.context_value, L.key_norm, dst[i]};
    }
    ops::dflash2::context_kv_materialize(normalized.view({h, width, batch}), positions, counts,
                                         views, c.context_profile(profile_.context_weight_qtype),
                                         envelope, workspace, cuda);
}

void Qwen4DFlash2Drafter::append_context(
    const Tensor& features, const ops::RaggedSequenceView& ragged, const Tensor& positions,
    const std::array<CyclicKVCacheLayerView, ops::dflash2::kContextLayers>& dst,
    MemoryArena& workspace, CudaExecutionView cuda) const {
    auto scope     = workspace.scope();
    const auto& c  = profile_.config;
    const int h    = static_cast<int>(c.hidden_size);
    const int cols = ragged.total_tokens();

    Tensor normalized = workspace.alloc(DType::BF16, {h, cols});
    ops::dflash2::project_and_norm_features(features.view({features.ne[0], cols}),
                                            weights_.feature_projection, weights_.context_norm,
                                            c.rms_norm_eps, normalized, workspace, cuda);

    std::array<ops::dflash2::ContextLayerView, ops::dflash2::kContextLayers> views;
    for (std::size_t i = 0; i < ops::dflash2::kContextLayers; ++i) {
        const auto& L = weights_.layers[i];
        views[i]      = {L.context_key, L.context_value, L.key_norm, dst[i]};
    }
    ops::dflash2::context_kv_materialize(normalized, ragged, positions, views,
                                         c.context_profile(profile_.context_weight_qtype),
                                         workspace, cuda);
}

void Qwen4DFlash2Drafter::propose(const DraftStepInputs& inputs, DraftStepOutputs& outputs,
                                  const LookupAssistInputs* lookup_assist, MemoryArena& workspace,
                                  CudaExecutionView cuda,
                                  const HeadTopKCallback& head_override) const {
    const auto& c     = profile_.config;
    const auto g      = c.attention_geometry();
    const int h       = static_cast<int>(c.hidden_size);
    const int inter   = static_cast<int>(c.intermediate_size);
    const int group   = static_cast<int>(c.conv_group_size);
    const int rank    = static_cast<int>(c.selector_rank);
    const int top_k   = static_cast<int>(c.selector_top_k);
    const int width   = outputs.ids.ne[0];
    const int batch   = outputs.ids.ne[1];
    const int steps   = outputs.drafts.ne[0];
    const int tokens  = width * batch;
    const float scale = 1.0f / std::sqrt(static_cast<float>(g.head_dim));

    if (steps != width - 1 || width < 2 || width > 16 || batch <= 0) {
        throw std::invalid_argument("Qwen4DFlash2Drafter::propose: invalid width/steps/batch");
    }

    auto round_scope = workspace.scope();
    Tensor residual  = workspace.alloc(DType::BF16, {h, width, batch});

    // 1. Stem: build [anchor, MASK, ..., MASK] block & embed via shared Main token_embedding.
    ops::prepare_masked_block(inputs.anchors, inputs.frontiers, inputs.valid_columns,
                              static_cast<std::int32_t>(c.mask_token_id), outputs.ids,
                              outputs.positions, cuda);
    auto residual_flat = residual.view({h, tokens});
    ops::embedding(outputs.ids.view({tokens}), weights_.embedding, residual_flat, cuda);

    // 2. Five Causal Sliding-Window DFlash2 Layers (fully PDL-chained!).
    for (std::size_t layer_idx = 0; layer_idx < weights_.layers.size(); ++layer_idx) {
        const auto& L = weights_.layers[layer_idx];

        // 2a. Attention branch: RMSNorm + input conv -> QKV split -> QK norm/RoPE ->
        //     Causal Sliding-Window GQA -> fused O-proj + output conv + residual add!
        {
            auto scope   = workspace.scope();
            Tensor prep  = workspace.alloc(DType::BF16, {h, width, batch});
            Tensor delta = workspace.alloc(DType::BF16, {h / group, 2, width, batch});
            Tensor q     = workspace.alloc(DType::BF16, {g.head_dim, g.query_heads, width, batch});
            Tensor k     = workspace.alloc(DType::BF16, {g.head_dim, g.kv_heads, width, batch});
            Tensor v     = workspace.alloc(DType::BF16, {g.head_dim, g.kv_heads, width, batch});
            Tensor a_out = workspace.alloc(DType::BF16, {g.head_dim, g.query_heads, width, batch});

            ops::dflash2::rmsnorm_conv_prepare(residual, L.input_norm, c.rms_norm_eps,
                                               L.attention_conv.base_kernel,
                                               L.attention_conv.kernel_projection, prep, delta,
                                               workspace, cuda);

            auto q_flat = q.view({g.head_dim * g.query_heads, tokens});
            auto k_flat = k.view({g.head_dim * g.kv_heads, tokens});
            auto v_flat = v.view({g.head_dim * g.kv_heads, tokens});
            ops::dflash2::linear_qkv_split(prep.view({h, tokens}), L.qkv_weight, q_flat, k_flat,
                                           v_flat, cuda);

            ops::dflash2::rmsnorm_rope_qk(outputs.positions, L.query_norm, L.key_norm,
                                          c.rms_norm_eps, c.rope_theta, q, k, cuda);

            ops::dflash2::causal_sliding_window_attention(
                q, k, v, outputs.positions, inputs.valid_columns, g, c.sliding_window, scale,
                inputs.context_layers[layer_idx], inputs.bucket, workspace, a_out, cuda,
                c.is_causal);

            ops::dflash2::linear_conv_finish_residual_add(
                a_out.view({g.head_dim * g.query_heads, width, batch}), L.output_weight,
                L.attention_conv.base_kernel, delta, residual, workspace, cuda);
        }

        // 2b. MLP branch: RMSNorm + input conv -> fused gate/up SwiGLU ->
        //     fused down-proj + output conv + residual add!
        {
            auto scope   = workspace.scope();
            Tensor prep  = workspace.alloc(DType::BF16, {h, width, batch});
            Tensor delta = workspace.alloc(DType::BF16, {h / group, 2, width, batch});
            Tensor mid   = workspace.alloc(DType::BF16, {inter, width, batch});

            ops::dflash2::rmsnorm_conv_prepare(residual, L.post_attention_norm, c.rms_norm_eps,
                                               L.mlp_conv.base_kernel, L.mlp_conv.kernel_projection,
                                               prep, delta, workspace, cuda);

            auto mid_flat = mid.view({inter, tokens});
            ops::dflash2::linear_swiglu(prep.view({h, tokens}), L.gate_up_weight, mid_flat, cuda);

            ops::dflash2::linear_conv_finish_residual_add(mid, L.down_weight,
                                                          L.mlp_conv.base_kernel, delta, residual,
                                                          workspace, cuda);
        }
    }

    // 3. Finish: final RMSNorm on mask columns [1..K] -> top-16 unary head -> selector projection
    //    -> rank-256 / top-16 conditional path walk -> optional --lookup-draft GPU splice!
    {
        auto scope       = workspace.scope();
        const int cols   = steps * batch;
        Tensor hidden    = workspace.alloc(DType::BF16, {h, cols});
        Tensor scores    = workspace.alloc(DType::FP32, {top_k, cols});
        Tensor projected = workspace.alloc(DType::BF16, {rank, steps, batch});

        ops::dflash2::rmsnorm_pack_tail(residual, weights_.final_norm, c.rms_norm_eps, hidden, cuda);

        auto ids_flat = outputs.candidate_ids.view({top_k, cols});
        if (head_override) {
            head_override(hidden, static_cast<std::int32_t>(weights_.public_tokens), ids_flat,
                          scores, workspace, cuda);
        } else {
            ops::linear_topk(hidden, weights_.output_head,
                             static_cast<std::int32_t>(weights_.public_tokens), ids_flat, scores,
                             workspace, cuda);
        }

        auto proj_flat = projected.view({rank, cols});
        ops::dflash2::linear_proj(hidden, weights_.selector_hidden_projection, proj_flat, cuda);

        ops::dflash2::candidate_selector(
            outputs.candidate_ids, scores.view({top_k, steps, batch}), projected, inputs.anchors,
            weights_.predecessor_codebook, weights_.successor_codebook,
            static_cast<std::int32_t>(weights_.public_tokens), inputs.frontiers, inputs.sampling,
            outputs.drafts, outputs.proposal_q, outputs.confidences, inputs.live_rows, workspace,
            cuda);

        if (lookup_assist && lookup_assist->mode != ops::dflash2::LookupAssistMode::Disabled) {
            ops::dflash2::merge_lookup_proposals(
                lookup_assist->lookup_ids, lookup_assist->lookup_lengths, inputs.live_rows,
                lookup_assist->mode, lookup_assist->confidence_threshold, outputs.candidate_ids,
                outputs.drafts, outputs.proposal_q, outputs.confidences, cuda);
        }
    }
}

} // namespace ninfer::models::qwen4_exp::dflash2
