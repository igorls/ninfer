#include "models/muse_glimmer/execution/dflash2.h"

#include "core/transfer.h"
#include "models/muse_glimmer/execution/workspace.h"

#include "ninfer/ops/candidate_selector.h"
#include "ninfer/ops/dynamic_grouped_conv.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_topk.h"
#include "ninfer/ops/packed_swiglu.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rmsnorm_pack_tail.h"
#include "ninfer/ops/rmsnorm_rope.h"
#include "ninfer/ops/sequence.h"
#include "ninfer/ops/sliding_window_attention.h"

#include <cmath>

namespace ninfer::models::muse_glimmer::execution {
namespace {

// The fused projection has one contiguous group of Q, K and V features per token.
void unpack(const Tensor& packed, int begin, Tensor out, CudaExecutionView cuda) {
    const auto offset = std::size_t(begin) * sizeof(std::uint16_t);
    const auto bytes  = out.bytes() / packed.ne[1];
    copy_rows_async({out.data, out.bytes(), out.device}, bytes,
                    {static_cast<const std::byte*>(packed.data) + offset, packed.bytes() - offset,
                     packed.device},
                    packed.nb[1], bytes, packed.ne[1], cuda);
}

void project(const Tensor& x, const LinearParameters& w, Tensor out, MemoryArena& arena,
             CudaExecutionView cuda) {
    ops::linear(x, w.weight, out, w.policy, arena, cuda);
}

} // namespace

void append_dflash2(const Parameters& p, DFlash2Execution e, const BatchView& call, Tensor aux,
                    const Tensor& accepted, const ops::RaggedSequenceView* ragged,
                    CudaExecutionView cuda) {
    const auto& c  = *p.profile->config.dflash2;
    const auto& d  = *p.dflash2;
    const int n    = call.tokens * call.rows;
    auto scope     = e.arena.scope();
    auto b         = workspace::draft_context(e.arena, n);
    const auto pos = call.positions.view({n});
    project(aux.view({33280, n}), d.feature_projection, b.features, e.arena, cuda);
    ops::rmsnorm(b.features, d.context_norm, c.rms_norm_eps, false, b.normalized, cuda);
    for (std::uint32_t slot = 0; slot < d.layers.size(); ++slot) {
        const auto& l = d.layers[slot];
        project(b.normalized, l.context_kv, b.kv, e.arena, cuda);
        unpack(b.kv, 0, b.key, cuda);
        unpack(b.kv, 1024, b.value, cuda);
        ops::rmsnorm_rope(pos, l.key_norm, c.rms_norm_eps, c.rope_theta, b.key, cuda);
        const auto cache = e.states.dflash2_swa_layer(slot, call.destination_offsets);
        if (ragged) {
            ops::kv_cache_append(b.key, b.value, *ragged, pos, cache, cuda);
        } else {
            ops::kv_cache_append_prefix(b.key.view({128, 8, call.tokens, call.rows}),
                                        b.value.view({128, 8, call.tokens, call.rows}),
                                        call.positions, accepted,
                                        {0, static_cast<std::uint32_t>(call.tokens)}, cache, cuda);
        }
    }
}

void propose_dflash2(const Parameters& p, DFlash2Execution e, const BatchView& call,
                     const DFlash2Proposal& proposal, CudaExecutionView cuda) {
    const auto& c   = *p.profile->config.dflash2;
    const auto& d   = *p.dflash2;
    const int steps = proposal.drafts.ne[0], rows = call.rows;
    const int w = steps + 1, n = w * rows, masks = steps * rows;
    auto scope = e.arena.scope();
    auto b     = workspace::draft_proposal(e.arena, w, rows);
    ops::prepare_masked_block(proposal.anchors, proposal.base_positions, proposal.columns,
                              dimension(c.mask_token_id), b.ids, b.positions, cuda);
    // The assistant consumes the shared raw embedding before target-only normalization.
    auto flat = b.residual.view({6656, n});
    ops::embedding(b.ids.view({n}), p.text.embedding, flat, cuda);
    const auto prepared = b.prepared.view({6656, n});
    const auto qkv      = b.packed.view({39936 * n}).slice(0, 0, 6144 * n).view({6144, n});
    const auto prepare  = [&](const Tensor& norm, const Tensor& base,
                             const LinearParameters& kernel) {
        auto scratch_scope = e.arena.scope();
        MemoryArena scratch(
            e.arena.alloc_bytes(ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(
                6656, w, w, rows, rows)));
        ops::rmsnorm_dynamic_grouped_conv_prepare(b.residual, norm, c.rms_norm_eps, base,
                                                   kernel.weight, b.prepared, b.delta, scratch,
                                                   cuda);
    };
    const auto finish = [&](const Tensor& x, const LinearParameters& weight, const Tensor& base) {
        project(x, weight, b.projected.view({6656, n}), e.arena, cuda);
        ops::dynamic_grouped_conv_finish_add(b.projected, base, b.delta, b.residual, cuda);
    };
    for (std::uint32_t slot = 0; slot < d.layers.size(); ++slot) {
        const auto& l = d.layers[slot];
        prepare(l.input_norm, l.attention_base, l.attention_kernel);
        project(prepared, l.qkv, qkv, e.arena, cuda);
        unpack(qkv, 0, b.query, cuda);
        unpack(qkv, 4096, b.key, cuda);
        unpack(qkv, 5120, b.value, cuda);
        ops::rmsnorm_rope(b.positions, l.query_norm, l.key_norm, c.rms_norm_eps, c.rope_theta,
                          b.query, b.key, cuda);
        // At this window all context buckets use the same bounded ring readout.
        ops::sliding_window_attention(b.query, b.key, b.value, b.positions, proposal.columns,
                                      {128, 32, 8}, 2048, float(1.0 / std::sqrt(128.0)),
                                      e.states.dflash2_swa_layer(slot, call.source_offsets),
                                      ops::ContextBucket::M1, e.arena, b.attended, cuda);
        finish(b.attended.view({4096, n}), l.output, l.attention_base);
        prepare(l.post_attention_norm, l.mlp_base, l.mlp_kernel);
        project(prepared, l.gate_up, b.packed, e.arena, cuda);
        auto projected = b.projected.view({6656, n});
        ops::packed_swiglu_linear(b.packed, b.activated, l.down.weight, projected, l.down.policy,
                                  e.arena, cuda);
        ops::dynamic_grouped_conv_finish_add(b.projected, l.mlp_base, b.delta, b.residual, cuda);
    }
    auto s = workspace::draft_selector(e.arena, masks);
    ops::rmsnorm_pack_tail(b.residual, d.final_norm, c.rms_norm_eps, s.hidden, cuda);
    project(s.hidden, p.text.head, s.logits, e.arena, cuda);
    auto ids = proposal.candidate_ids.view({16, masks});
    ops::vocabulary_top16(s.logits, ids, s.scores, e.arena, cuda);
    project(s.hidden, d.hidden_projection, s.projection, e.arena, cuda);
    auto drafts = proposal.drafts, q = proposal.proposal_q, confidence = proposal.confidences;
    ops::candidate_selector_path(
        proposal.candidate_ids, s.scores.view({16, steps, rows}),
        s.projection.view({256, steps, rows}), proposal.anchors, d.predecessor_codebook,
        d.successor_codebook, dimension(p.profile->public_tokens), proposal.base_positions,
        proposal.sampling, drafts, q, confidence, proposal.live_rows, e.arena, cuda);
}

} // namespace ninfer::models::muse_glimmer::execution
