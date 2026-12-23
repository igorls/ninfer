#include "models/muse_glimmer/execution/text.h"

#include "core/nvtx.h"
#include "core/transfer.h"
#include "models/muse_glimmer/execution/workspace.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/grouped_attention.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/overlay.h"
#include "ninfer/ops/packed_swiglu.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/residual_add_rmsnorm.h"
#include "ninfer/ops/rmsnorm.h"

namespace ninfer::models::muse_glimmer::execution {

void forward_text(const Parameters& p, MemoryArena& arena, const StateViews& states,
                  const CacheViews& cache, const BatchView& call, const StateUpdate& update,
                  Tensor hidden, std::optional<models::vision::EmbeddingView> visual, Tensor aux,
                  CudaExecutionView cuda, HiddenCapture capture,
                  const SubspaceExecution* subspace) {
    const auto& c        = p.profile->config.text;
    const auto columns   = dimension(std::uint64_t(call.tokens) * call.rows);
    const auto* packed   = std::get_if<PackedPrefillUpdate>(&update);
    const auto* deferred = std::get_if<RecordWindow>(&update);
    const bool use_subspace = subspace != nullptr && subspace->slots != nullptr &&
                              subspace->plan.any_loaded && call.row_overlays.data != nullptr;
    const auto* row_overlays =
        use_subspace ? static_cast<const ops::RowOverlayBinding*>(call.row_overlays.data) : nullptr;
    const auto* token_to_row =
        packed ? static_cast<const std::int32_t*>(packed->ragged.token_to_seq.data) : nullptr;
    const ops::GroupedAttentionBatch batch{call.positions.view({columns}), call.valid_columns,
                                           call.tokens, packed ? &packed->ragged : nullptr};
    auto scope = arena.scope();
    auto b     = workspace::text(arena, c, columns);
    ops::embedding(call.ids.view({columns}), p.text.embedding, b.norm, cuda);
    ops::unweighted_rmsnorm(b.norm, c.norm_epsilon, b.residual, cuda);
    if (visual)
        for (const auto& slice : visual->slices)
            if (slice.features.numel())
                ops::scatter(slice.features, slice.columns, b.residual, cuda);

    const auto record = [&](HiddenStateTapPoint point, std::int32_t index, const Tensor& value) {
        if (capture.layers.empty() || capture.point != point) return;
        const auto count = std::size_t(columns) * c.hidden;
        if (capture.rows.size() != capture.layers.size() * count || value.numel() != count)
            throw std::logic_error("invalid Muse Glimmer hidden capture extent");
        for (std::size_t k = 0; k < capture.layers.size(); ++k) {
            if (capture.layers[k] != index) continue;
            const auto dest = capture.rows.subspan(k * count, count);
            copy_bytes({dest.data(), dest.size_bytes(), Device::cpu()},
                       {value.data, dest.size_bytes(), value.device}, cuda);
        }
    };
    record(HiddenStateTapPoint::PostLayer, kHiddenStateTapEmbedding, b.residual);
    const auto project = [&](const Tensor& x, const LinearParameters& w, Tensor& out) {
        ops::linear(x, w.weight, out, w.policy, arena, cuda);
    };
    const auto post_norm = [&](const Tensor& gain) {
        ops::rmsnorm(b.projected, gain, c.post_epsilon, true, b.norm, cuda);
        ops::residual_add(b.norm, b.residual, cuda);
    };
    const bool fuse_norms = capture.layers.empty() && !c.layers.empty();
    auto out              = hidden.view({dimension(c.hidden), columns});
    bool qkvg_ready       = false;
    if (fuse_norms) {
        const auto& l0 = p.text.layers[0];
        ops::rmsnorm_linear(b.residual, l0.input_norm, c.norm_epsilon, true, b.norm, l0.qkvg.weight,
                            b.qkvg, l0.qkvg.policy, arena, cuda);
        qkvg_ready = true;
    }
    std::size_t tap = 0;
    for (std::size_t i = 0; i < c.layers.size(); ++i) {
        nvtx::ScopedRange range(nvtx::Name::TextLayer, nvtx::Category::Runtime, i);
        const auto& w            = p.text.layers[i];
        const auto [local, slot] = c.layers[i];
        if (!qkvg_ready) {
            if (!fuse_norms) {
                ops::rmsnorm(b.residual, w.input_norm, c.norm_epsilon, true, b.norm, cuda);
                record(HiddenStateTapPoint::AttnInput, extent(i), b.norm);
            }
            project(b.norm, w.qkvg, b.qkvg);
        }
        qkvg_ready = false;
        const ops::GroupedAttentionNorm norm{c.norm_epsilon, c.query_scale, local ? c.theta : 0.f};
        if (local) {
            const auto pending = deferred ? deferred->layers.at(slot) : VerifyLayerRecords{};
            ops::grouped_sliding_attention(b.qkvg, batch, norm,
                                           states.swa_layer(slot, call.destination_offsets),
                                           b.attended, arena, cuda, pending.k, pending.v);
        } else {
            ops::grouped_paged_attention(b.qkvg, batch, norm, cache.layer(slot), call.main_tables,
                                         b.attended, arena, cuda);
        }
        project(b.attended, w.output, b.projected);
        const bool nvfp4_mlp =
            columns > 128 && w.gate_up.weight.qtype == QType::NVFP4_MUL &&
            w.down.weight.qtype == QType::NVFP4_MUL && w.gate_up.weight.n == 39936 &&
            w.gate_up.weight.k == 6656 && w.down.weight.n == 6656 && w.down.weight.k == 19968 &&
            ops::allows_a4(w.gate_up.policy) && ops::allows_a4(w.down.policy);
        if (fuse_norms) {
            if (use_subspace && i < ops::kMaxSubspaceLayers && subspace->plan.has_attn[i]) {
                ops::post_rmsnorm_residual_add_rmsnorm_subspace(
                    b.residual, b.projected, w.post_attn_norm, c.post_epsilon, true, w.pre_ffn_norm,
                    c.norm_epsilon, true, b.residual, b.norm, ops::SubspaceTarget::AttnOut,
                    static_cast<std::uint32_t>(i), subspace->slots, row_overlays, call.tokens,
                    token_to_row, cuda);
                if (nvfp4_mlp) {
                    ops::gate_up_swiglu_down_linear(b.norm, w.gate_up.weight, w.down.weight,
                                                    b.projected, arena, cuda);
                } else {
                    project(b.norm, w.gate_up, b.gate_up);
                    ops::packed_swiglu_linear(b.gate_up, b.activated, w.down.weight, b.projected,
                                              w.down.policy, arena, cuda);
                }
            } else if (nvfp4_mlp) {
                ops::post_rmsnorm_residual_add_rmsnorm(b.residual, b.projected, w.post_attn_norm,
                                                       c.post_epsilon, true, w.pre_ffn_norm,
                                                       c.norm_epsilon, true, b.residual, b.norm,
                                                       cuda);
                ops::gate_up_swiglu_down_linear(b.norm, w.gate_up.weight, w.down.weight,
                                                b.projected, arena, cuda);
            } else {
                ops::post_rmsnorm_residual_add_rmsnorm_linear(
                    b.residual, b.projected, w.post_attn_norm, c.post_epsilon, true, w.pre_ffn_norm,
                    c.norm_epsilon, true, b.residual, b.norm, w.gate_up.weight, b.gate_up,
                    w.gate_up.policy, arena, cuda);
                ops::packed_swiglu_linear(b.gate_up, b.activated, w.down.weight, b.projected,
                                          w.down.policy, arena, cuda);
            }
        } else {
            if (use_subspace && i < ops::kMaxSubspaceLayers && subspace->plan.has_attn[i]) {
                ops::subspace_project(b.projected, nullptr, ops::SubspaceTarget::AttnOut,
                                      static_cast<std::uint32_t>(i), subspace->slots, row_overlays,
                                      call.tokens, token_to_row, cuda);
            }
            record(HiddenStateTapPoint::AttnOutput, extent(i), b.projected);
            post_norm(w.post_attn_norm);
            ops::rmsnorm(b.residual, w.pre_ffn_norm, c.norm_epsilon, true, b.norm, cuda);
            record(HiddenStateTapPoint::MlpInput, extent(i), b.norm);
            if (nvfp4_mlp) {
                ops::gate_up_swiglu_down_linear(b.norm, w.gate_up.weight, w.down.weight,
                                                b.projected, arena, cuda);
            } else {
                project(b.norm, w.gate_up, b.gate_up);
                ops::packed_swiglu_linear(b.gate_up, b.activated, w.down.weight, b.projected,
                                          w.down.policy, arena, cuda);
            }
        }
        if (fuse_norms) {
            const bool fused_sub =
                use_subspace && i < ops::kMaxSubspaceLayers && subspace->plan.has_shared[i];
            if (i + 1 < c.layers.size()) {
                if (fused_sub) {
                    ops::post_rmsnorm_residual_add_rmsnorm_subspace(
                        b.residual, b.projected, w.post_ffn_norm, c.post_epsilon, true,
                        p.text.layers[i + 1].input_norm, c.norm_epsilon, true, b.residual, b.norm,
                        ops::SubspaceTarget::SharedMlp, static_cast<std::uint32_t>(i),
                        subspace->slots, row_overlays, call.tokens, token_to_row, cuda);
                } else {
                    const auto& next_w = p.text.layers[i + 1];
                    ops::post_rmsnorm_residual_add_rmsnorm_linear(
                        b.residual, b.projected, w.post_ffn_norm, c.post_epsilon, true,
                        next_w.input_norm, c.norm_epsilon, true, b.residual, b.norm,
                        next_w.qkvg.weight, b.qkvg, next_w.qkvg.policy, arena, cuda);
                    qkvg_ready = true;
                }
            } else {
                if (fused_sub) {
                    ops::post_rmsnorm_residual_add_rmsnorm_subspace(
                        b.residual, b.projected, w.post_ffn_norm, c.post_epsilon, true,
                        p.text.final_norm, c.norm_epsilon, false, b.residual, out,
                        ops::SubspaceTarget::SharedMlp, static_cast<std::uint32_t>(i),
                        subspace->slots, row_overlays, call.tokens, token_to_row, cuda);
                } else {
                    ops::post_rmsnorm_residual_add_rmsnorm(b.residual, b.projected, w.post_ffn_norm,
                                                           c.post_epsilon, true, p.text.final_norm,
                                                           c.norm_epsilon, false, b.residual, out,
                                                           cuda);
                }
            }
        } else {
            if (use_subspace && i < ops::kMaxSubspaceLayers && subspace->plan.has_shared[i]) {
                ops::subspace_project(b.projected, nullptr, ops::SubspaceTarget::SharedMlp,
                                      static_cast<std::uint32_t>(i), subspace->slots, row_overlays,
                                      call.tokens, token_to_row, cuda);
            }
            record(HiddenStateTapPoint::MlpOutput, extent(i), b.projected);
            post_norm(w.post_ffn_norm);
            record(HiddenStateTapPoint::PostLayer, extent(i), b.residual);
        }

        if (const auto& d = p.profile->config.dflash2;
            d && tap < d->target_layer_ids.size() && d->target_layer_ids[tap] == i) {
            const auto bytes = std::size_t(c.hidden) * sizeof(std::uint16_t);
            const auto dst   = aux.slice(1, extent(tap++), 1);
            const auto size  = std::size_t(columns - 1) * dst.nb[2] + bytes;
            copy_rows_async({dst.data, size, dst.device}, dst.nb[2],
                            {b.residual.data, b.residual.bytes(), b.residual.device},
                            b.residual.nb[1], bytes, columns, cuda);
        }
    }
    if (!fuse_norms) {
        ops::rmsnorm(b.residual, p.text.final_norm, c.norm_epsilon, false, out, cuda);
        record(HiddenStateTapPoint::PostLayer, kHiddenStateTapFinalNorm, out);
    }
}

} // namespace ninfer::models::muse_glimmer::execution
