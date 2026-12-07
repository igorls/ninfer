#include "models/qwen4_exp/execution/workspace.h"
#include "models/common/vocabulary.h"
#include "core/platform.h"
#include "ninfer/ops/gdn_control.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gated_rmsnorm_linear.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_indexed_gather.h"
#include "ninfer/ops/linear_topk.h"
#include "models/qwen4_exp/shortlist.h"
#include "ninfer/ops/linear_split.h"
#include "ninfer/ops/ple.h"
#include "ninfer/ops/qsa.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/target_logprobs.h"

#include <algorithm>

namespace ninfer::models::qwen4_exp::execution {
SequenceParallelPolicy sequence_parallel_policy(std::uint32_t ranks) {
    return NINFER_TARGET_SPARK && ranks == 2 ? SequenceParallelPolicy{2, 129}
                                             : SequenceParallelPolicy{};
}

namespace {
std::size_t linear(const ops::LinearProfile& p, int first, int last) {
    return ops::linear_workspace_capacity_bytes(p.qtype, p.n, p.k, p.policy, first, last);
}

std::size_t hc_workspace(const HcMixProfile& p, int lo, int hi) {
    if (const auto* fp8 = std::get_if<ops::HcFp8MixProfile>(&p))
        return std::max(ops::hc_mix_workspace_capacity_bytes(*fp8, lo, hi),
                        ops::hc_combine_norm_mix_workspace_capacity_bytes(*fp8, lo, hi));
    return ops::hc_mix_workspace_capacity_bytes(std::get<ops::HcBf16MixProfile>(p), lo, hi);
}

std::size_t hc_final_workspace(const HcFinalMixProfile& p, int lo, int hi) {
    if (const auto* fp8 = std::get_if<ops::HcFp8FinalMixProfile>(&p))
        return std::max(ops::hc_mix_workspace_capacity_bytes(*fp8, lo, hi),
                        ops::hc_combine_norm_mix_workspace_capacity_bytes(*fp8, lo, hi));
    return ops::hc_mix_workspace_capacity_bytes(std::get<ops::HcBf16FinalMixProfile>(p), lo, hi);
}

std::size_t body(const ModelProfile& p, const EngineOptions& options, int first, int last,
                 int batch, bool prefill, bool mtp, int sm_count, const moe::Plan* offload,
                 bool ragged = false) {
    const auto policy = sequence_parallel_policy(p.local.size);
    if (prefill && !mtp && policy.minimum_columns && first < policy.minimum_columns &&
        last >= policy.minimum_columns)
        return std::max(body(p, options, first, policy.minimum_columns - 1, batch, prefill, mtp,
                             sm_count, offload, ragged),
                        body(p, options, policy.minimum_columns, last, batch, prefill, mtp,
                             sm_count, offload, ragged));
    WorkspaceLayoutBuilder a;
    const auto columns = dimension(std::uint64_t(last) * batch),
               minimum = dimension(std::uint64_t(first) * batch);
    const auto partition =
        prefill && !mtp ? policy.partition(columns, p.local.rank) : TokenPartition(columns);
    const auto local_minimum =
        partition.split() ? policy.partition(minimum, p.local.rank).count : minimum;
    (void)workspace::roots(a, p.config.text, columns, partition.padded);
    const auto scratch = [&](std::size_t bytes) {
        auto scope = a.scope();
        (void)a.alloc_bytes(bytes);
    };
    if (mtp) {
        auto scope = a.scope();
        (void)workspace::mtp_stem(a, p.config.text, columns);
        scratch(linear(p.mtp->fc_embedding, minimum, columns));
        scratch(linear(p.mtp->fc_hidden,
                       dimension(std::uint64_t(p.config.text.hc.streams) * minimum),
                       dimension(std::uint64_t(p.config.text.hc.streams) * columns)));
        scratch(hc_workspace(p.mtp->layer.attention_hc, minimum, columns));
    } else {
        auto scope = a.scope();
        (void)workspace::ple(a, p.config.text, columns, ragged);
        scratch(linear(p.text.ple.first, minimum, columns));
        if (p.text.ple.second) scratch(linear(*p.text.ple.second, minimum, columns));
        if (!ragged) {
            scratch(ops::ple_gate_conv_add_workspace_capacity_bytes(
                dimension(p.config.text.hidden), last, batch, prefill || last == 1));
        }
    }
    const auto layer = [&](const BlockProfile& layer, bool local) {
        const int lo = local ? local_minimum : minimum;
        const int hi = local ? partition.count : columns;
        scratch(hc_workspace(layer.attention_hc, lo, hi));
        {
            auto scope = a.scope();
            if (const auto* g = std::get_if<GdnProfile>(&layer.mixer)) {
                (void)workspace::gdn(a, p.local.gdn, columns, prefill);
                scratch(
                    ops::gdn_control_proj_workspace_capacity_bytes(g->control, minimum, columns));
                if (prefill) {
                    scratch(ops::linear_split_workspace_capacity_bytes(g->input, g->input_rows,
                                                                       first, last));
                    const auto kh = dimension(p.local.gdn.key_heads);
                    const auto vh = dimension(p.local.gdn.value_heads);
                    scratch(ragged ? ops::gated_delta_net_ragged_workspace_capacity_bytes(
                                         kh, vh, 1, last, 1, options.max_concurrency)
                                   : ops::gated_delta_net_workspace_capacity_bytes(kh, vh, first,
                                                                                   last));
                } else if (last == 1) {
                    scratch(ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
                        g->input, batch, 1, 1));
                } else {
                    scratch(ops::gdn_input_proj_conv_record_workspace_capacity_bytes(
                        g->input, batch, first, last));
                }
                scratch(ops::gated_rmsnorm_linear_workspace_capacity_bytes(
                    g->output.qtype, g->output.n, g->output.k, dimension(p.local.gdn.value_dim),
                    g->output.policy, minimum, columns));
            } else {
                const auto& q = std::get<QsaProfile>(layer.mixer);
                (void)workspace::qsa(a, p.local.qsa, columns, (prefill || mtp) && !ragged);
                scratch(qsa_projection_workspace_bytes(q, minimum, columns));
                const auto buckets = ops::ContextBucketRange::through(options.max_context);
                const auto qh      = dimension(p.local.qsa.query_heads);
                const auto kh      = dimension(p.local.qsa.kv_heads);
                if (ragged) {
                    const auto segments = dimension(options.max_concurrency);
                    scratch(ops::qsa_prepare_update_ragged_workspace_capacity_bytes(1, last, 1,
                                                                                    segments));
                    scratch(ops::qsa_indexer_ragged_workspace_capacity_bytes(buckets, 1, last, 1,
                                                                             segments));
                    scratch(ops::qsa_sparse_gqa_ragged_workspace_capacity_bytes(
                        options.kv_cache, qh, kh, buckets, 1, last, 1, segments, sm_count));
                } else {
                    scratch(ops::qsa_indexer_workspace_capacity_bytes(buckets, batch, first, last));
                    scratch(ops::qsa_sparse_gqa_workspace_capacity_bytes(
                        options.kv_cache, qh, kh, buckets, batch, first, last, sm_count));
                }
                scratch(linear(q.output, minimum, columns));
            }
        }
        scratch(hc_workspace(layer.moe_hc, lo, hi));
        scratch(moe::workspace_bytes(layer.moe.math, ops::MoeEpilogue::Write, minimum, columns,
                                     layer.moe.subset));
        if (!mtp && layer.moe.subset == ops::ExpertSubsetKind::All) {
            if (ops::topk_softmax_swiglu_moe_supports_split3(layer.moe.math)) {
                auto scope    = a.scope();
                const auto& r = layer.moe.math.routed;
                (void)a.alloc(DType::BF16, {r.ffn.hidden, columns});
                (void)a.alloc(DType::BF16, {r.ffn.hidden, columns});
                (void)a.alloc(DType::BF16, {r.ffn.hidden, columns});
                scratch(ops::topk_softmax_swiglu_moe_workspace_capacity_bytes(
                    layer.moe.math, ops::ExpertSubsetKind::All, ops::MoeEpilogue::Write, minimum,
                    columns));
            } else {
                auto scope    = a.scope();
                const auto& r = layer.moe.math.routed;
                (void)a.alloc(DType::I32, {r.top_k, columns});
                (void)a.alloc(DType::FP32, {r.top_k, columns});
                (void)a.alloc(DType::FP32, {columns});
                (void)a.alloc(DType::BF16, {r.ffn.hidden, columns});
                const ops::RouteProfile route_profile{r.ffn.hidden, r.experts, r.top_k};
                scratch(ops::topk_softmax_route_workspace_capacity_bytes(route_profile, minimum,
                                                                         columns));
                scratch(ops::routed_swiglu_workspace_capacity_bytes(
                    r, layer.moe.math.shared, ops::ExpertSubsetKind::None, DType::BF16,
                    ops::MoeEpilogue::Write, minimum, columns));
                scratch(ops::routed_swiglu_workspace_capacity_bytes(
                    r, ops::ExpertSubsetKind::MaskOnes, DType::BF16, ops::MoeEpilogue::Write,
                    minimum, columns));
                scratch(ops::routed_swiglu_workspace_capacity_bytes(
                    r, ops::ExpertSubsetKind::MaskZeros, DType::BF16, ops::MoeEpilogue::Write,
                    minimum, columns));
            }
        }
        if (!mtp && offload) {
            scratch(offload->workspace_bytes(layer.moe.bank, minimum, columns, !prefill));
        }
    };
    if (mtp)
        layer(p.mtp->layer, false);
    else
        for (std::size_t i = 0; i < p.text.layers.size(); ++i)
            layer(p.text.layers[i], partition.split() && i >= p.config.text.ple.layer);
    scratch(hc_final_workspace(mtp ? p.mtp->final_hc : p.text.final_hc, local_minimum,
                               partition.count));
    if (!mtp && !prefill && options.purpose == EnginePurpose::Generation)
        scratch(linear(p.text.head, minimum, columns));
    return a.peak_bytes();
}

std::size_t history(const ModelProfile& p, int first, int last, int batch, bool partitioned = false,
                    int ragged_segments = 0) {
    WorkspaceLayoutBuilder a;
    const auto columns = dimension(std::uint64_t(last) * batch),
               minimum = dimension(std::uint64_t(first) * batch);
    const auto& mtp    = *p.mtp;
    const TokenPartition partition(columns, partitioned ? p.local.size : 1,
                                   partitioned ? p.local.rank : 0);
    const int local_minimum = TokenPartition(minimum, partition.ranks, partition.rank).count;
    (void)workspace::history_roots(a, p.config.text, partition.count, partition.padded);
    const auto scratch = [&](std::size_t bytes) {
        auto scope = a.scope();
        (void)a.alloc_bytes(bytes);
    };
    {
        auto scope = a.scope();
        (void)workspace::mtp_stem(a, p.config.text, partition.count, columns);
        scratch(linear(mtp.fc_embedding, local_minimum, partition.count));
        scratch(linear(mtp.fc_hidden,
                       dimension(std::uint64_t(p.config.text.hc.streams) * local_minimum),
                       dimension(std::uint64_t(p.config.text.hc.streams) * partition.count)));
        scratch(hc_final_workspace(mtp.history.mix, local_minimum, partition.count));
    }
    scratch(hc_final_workspace(mtp.history.mix, local_minimum, partition.count));
    {
        auto scope = a.scope();
        const auto* packed = std::get_if<PackedQsaProjectionProfile>(&mtp.history.input);
        (void)workspace::qsa_history(a, p.local.qsa, columns, !ragged_segments, packed != nullptr);
        if (packed) {
            scratch(ops::linear_split_workspace_capacity_bytes(
                {packed->qgkv, {}}, packed->qgkv_rows, minimum, columns));
            scratch(ops::linear_split_workspace_capacity_bytes(
                {packed->index, {}}, packed->index_rows, minimum, columns));
        } else {
            scratch(ops::linear_split_workspace_capacity_bytes(
                {std::get<ops::LinearProfile>(mtp.history.input), {}},
                mtp.history.output_rows, minimum, columns));
        }
        if (ragged_segments)
            scratch(ops::qsa_prepare_kv_update_ragged_workspace_capacity_bytes(1, last, 1,
                                                                               ragged_segments));
    }
    return a.peak_bytes();
}
} // namespace

WorkspacePlan plan_workspace(const ModelProfile& p, const EngineOptions& o, std::uint32_t chunk,
                             std::int32_t sm_count, const moe::Plan* offload) {
    WorkspacePlan out;
    out.prefill = body(p, o, 1, chunk, 1, true, false, sm_count, offload);
    if (o.purpose == EnginePurpose::Generation)
        out.prefill =
            std::max(out.prefill, body(p, o, 1, chunk, 1, true, false, sm_count, offload, true));
    for (std::uint32_t b = 1; b <= o.max_concurrency; ++b) {
        out.ordinary = std::max(out.ordinary, body(p, o, 1, 1, b, false, false, sm_count, offload));
        if (p.mtp) {
            out.verify  = std::max(out.verify, body(p, o, 2, o.speculative.draft_tokens + 1, b,
                                                    false, false, sm_count, offload));
            out.mtp     = std::max(out.mtp, body(p, o, 1, 1, b, false, true, sm_count, nullptr));
            out.history = std::max(out.history, history(p, 1, o.speculative.draft_tokens, b));
        } else if (p.dflash2) {
            out.verify = std::max(out.verify, body(p, o, 2, o.speculative.draft_tokens + 1, b,
                                                   false, false, sm_count, offload));
        }
    }
    if (p.dflash2) {
        out.mtp = std::max(out.mtp,
                           dflash2::Qwen4DFlash2Drafter::workspace_capacity_bytes(
                               *p.dflash2, dimension(o.speculative.draft_tokens + 1),
                               dimension(o.max_concurrency), o.max_context, sm_count, false));
        out.history = std::max(out.history,
                               dflash2::Qwen4DFlash2Drafter::context_workspace_capacity_bytes(
                                   *p.dflash2, dimension(o.max_concurrency),
                                   dimension(std::min(chunk, p.dflash2->config.sliding_window)),
                                   dimension(o.speculative.draft_tokens)));
    }
    if (p.mtp) {
        const auto policy    = sequence_parallel_policy(p.local.size);
        const int replicated = policy.minimum_columns
                                   ? std::min(dimension(chunk), policy.minimum_columns - 1)
                                   : dimension(chunk);
        out.history          = std::max(out.history, history(p, 1, replicated, 1));
        const auto segments  = dimension(o.max_concurrency);
        out.history          = std::max(out.history, history(p, 1, replicated, 1, false, segments));
        if (policy.minimum_columns && chunk >= std::uint32_t(policy.minimum_columns))
            out.history =
                std::max(out.history, history(p, policy.minimum_columns - 1, chunk, 1, true));
        if (policy.minimum_columns && chunk >= std::uint32_t(policy.minimum_columns))
            out.history =
                std::max(out.history, history(p, policy.minimum_columns, chunk, 1, true, segments));
    }
    const auto head_columns =
        o.purpose == EnginePurpose::CausalScoring
            ? std::min(chunk, 1024U)
            : dimension(std::uint64_t(o.max_concurrency) * (o.speculative.draft_tokens + 1));
    out.finish = linear(p.text.head, 1, head_columns);
    if (p.mtp) {
        if (p.mtp->runtime_shortlist) {
            constexpr int kRows = shortlist::rows;
            const int batch     = dimension(o.max_concurrency);
            WorkspaceLayoutBuilder shortlist;
            {
                auto scope = shortlist.scope();
                (void)shortlist.alloc(DType::FP32, {kRows, batch});
            }
            out.finish = std::max(out.finish, shortlist.peak_bytes());
        } else {
            out.finish = std::max(out.finish, linear(p.mtp->head, 1, o.max_concurrency));
            if (p.mtp->head.qtype == QType::FP8_E4M3FN_ROW_BF16 && p.mtp->head.n == 248320 &&
                p.mtp->head.k == 2048 && p.public_tokens == 248077 && p.local.size == 1) {
                const int batch = dimension(o.max_concurrency);
                WorkspaceLayoutBuilder topk;
                {
                    auto scope = topk.scope();
                    (void)topk.alloc(DType::I32, {16, batch});
                    (void)topk.alloc(DType::FP32, {16, batch});
                    (void)topk.alloc_bytes(ops::linear_topk_workspace_capacity_bytes(
                        p.mtp->head.qtype, p.mtp->head.n, p.mtp->head.k, 1, batch));
                }
                out.finish = std::max(out.finish, topk.peak_bytes());
            }
        }
    }
    if (o.purpose == EnginePurpose::Generation) {
        const bool distributed = p.local.size > 1;
        const int vocab        = dimension(p.local.vocabulary);
        if (o.speculative.draft_tokens) {
            out.finish = std::max(
                out.finish,
                Vocabulary::workspace_bytes(vocab, o.max_concurrency, Vocabulary::candidates,
                                            ops::CandidateFormat::KeysWithLse, distributed));
            if (p.mtp)
                out.finish = std::max(
                    out.finish,
                    Vocabulary::workspace_bytes(vocab, o.max_concurrency,
                                                Vocabulary::greedy_candidates,
                                                ops::CandidateFormat::KeysWithLse, distributed));
        }
        out.finish =
            std::max(out.finish,
                     Vocabulary::workspace_bytes(vocab, head_columns, Vocabulary::candidates,
                                                 ops::CandidateFormat::Keys, distributed));
        // Fork token-logprob readouts (generated and prompt positions).
        WorkspaceLayoutBuilder readout;
        (void)workspace::token_readout(readout, o.speculative.draft_tokens + 1,
                                       kMaximumLogprobCandidates, kMaximumTopLogprobs);
        out.finish = std::max(out.finish, readout.peak_bytes());
        WorkspaceLayoutBuilder prompt;
        (void)prompt.alloc(DType::BF16, {dimension(p.config.text.hidden), 32});
        (void)workspace::score(prompt, p.config.text.vocabulary, 32);
        const auto head = linear(p.text.head, 1, 32);
        {
            auto scope = prompt.scope();
            (void)prompt.alloc_bytes(head);
        }
        (void)workspace::token_readout(prompt, 32, kMaximumLogprobCandidates, 0);
        out.finish = std::max(out.finish, prompt.peak_bytes());
    }
    if (o.purpose == EnginePurpose::CausalScoring) {
        WorkspaceLayoutBuilder a;
        (void)workspace::score(a, p.local.vocabulary, head_columns,
                               1 + kMaximumCausalReferenceTokens);
        if (p.local.size > 1) {
            (void)a.alloc(DType::FP32, {3, static_cast<int>(head_columns)});
            (void)a.alloc(DType::FP32,
                          {3, static_cast<int>(head_columns), dimension(p.local.size)});
            out.finish =
                std::max(out.finish, ops::vocabulary_logprob_stats_workspace_capacity_bytes(
                                         p.local.vocabulary, head_columns));
        } else {
            // Fork best-token readout (reference distributions): greedy candidates per column.
            out.finish = std::max(
                out.finish, Vocabulary::workspace_bytes(dimension(p.local.vocabulary),
                                                        head_columns, Vocabulary::greedy_candidates,
                                                        ops::CandidateFormat::KeysWithLse, false) +
                                std::size_t(head_columns) * sizeof(float) + 256);
        }
        (void)a.alloc_bytes(out.finish);
        out.finish = a.peak_bytes();
    }
    out.general_bytes =
        std::max({out.prefill, out.ordinary, out.verify, out.mtp, out.history, out.finish});
    out.bytes = out.general_bytes;
    if (p.vision) {
        out.vision = qwen::VisionContext::plan_resources(*p.config.vision, *p.vision, o.max_context,
                                                         o.vision_memory_budget_bytes);
        out.bytes  = std::max(out.bytes, out.vision->encoder.workspace_bytes);
    }
    return out;
}
} // namespace ninfer::models::qwen4_exp::execution
