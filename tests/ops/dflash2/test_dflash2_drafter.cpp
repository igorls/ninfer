#include "models/qwen4_exp/config.h"
#include "models/qwen4_exp/dflash2/config.h"
#include "models/qwen4_exp/dflash2/drafter.h"
#include "models/qwen4_exp/dflash2/loader.h"
#include "ops/dflash2/test_dflash2_helpers.h"

#include <chrono>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>

using namespace ninfer;
using namespace ninfer::models::qwen4_exp::dflash2;
using namespace ninfer::test;
using namespace ninfer::test::dflash2_test;

namespace {

int test_config_and_planning_host_only() {
    int failures = 0;
    const auto def = radixark_qwen4_35b_a3b_defaults();
    if (def.hidden_size != 2048 || def.vocabulary != 248320 || def.intermediate_size != 6144 ||
        def.num_attention_heads != 16 || def.num_key_value_heads != 2 || def.head_dim != 128 ||
        def.num_hidden_layers != 5 || def.sliding_window != 2048 || def.block_size != 8 ||
        !def.is_causal || def.mask_token_id != 248077 || def.default_draft_tokens() != 7 ||
        def.feature_width() != 10240) {
        std::cerr << "FAIL: radixark_qwen4_35b_a3b_defaults mismatch\n";
        ++failures;
    }
    if (def.cyclic_kv_state_bytes() != 10ULL * 1024ULL * 1024ULL) {
        std::cerr << "FAIL: expected 10 MiB cyclic KV state image, got "
                  << def.cyclic_kv_state_bytes() << '\n';
        ++failures;
    }
    // Target layers [19, 23, 27, 31, 35] capture at attention_hc boundaries [20, 24, 28, 32, 36].
    if (def.feature_slot_at_target_layer(20) != 0 || def.feature_slot_at_target_layer(24) != 1 ||
        def.feature_slot_at_target_layer(28) != 2 || def.feature_slot_at_target_layer(32) != 3 ||
        def.feature_slot_at_target_layer(36) != 4 || def.feature_slot_at_target_layer(19) != -1) {
        std::cerr << "FAIL: feature_slot_at_target_layer mismatch\n";
        ++failures;
    }

    // Parse RadixArk JSON spec directly
    const artifact::Json raw = {
        {"architectures", {"DFlash2DraftModel"}},
        {"model_type", "qwen3"},
        {"hidden_size", 2048},
        {"vocab_size", 248320},
        {"intermediate_size", 6144},
        {"num_attention_heads", 16},
        {"num_key_value_heads", 2},
        {"head_dim", 128},
        {"num_hidden_layers", 5},
        {"max_position_embeddings", 262144},
        {"rms_norm_eps", 1e-6},
        {"rope_parameters", {{"rope_theta", 10000000.0}, {"rope_type", "default"}}},
        {"layer_types",
         {"sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
          "sliding_attention"}},
        {"sliding_window", 2048},
        {"is_causal", true},
        {"dflash_config",
         {{"block_size", 8},
          {"target_layer_ids", {19, 23, 27, 31, 35}},
          {"mask_token_id", 248077},
          {"conv_kernel_size", 2},
          {"conv_group_size", 16},
          {"selector_rank", 256},
          {"selector_top_k", 16}}},
    };
    const auto parsed = parse_drafter_config_json(raw, 2048, 248320, 40);
    if (!parsed.is_causal || parsed.sliding_window != 2048 || parsed.block_size != 8) {
        std::cerr << "FAIL: parse_drafter_config_json mismatch\n";
        ++failures;
    }

    // Verify graph profile invariance across K2..M1 buckets when sliding_window=2048!
    const auto p_k2 = ops::dflash2::causal_sliding_window_attention_graph_profile(
        parsed.attention_geometry(), parsed.sliding_window, ops::ContextBucket::K2, 1, 8, true,
        188);
    const auto p_m1 = ops::dflash2::causal_sliding_window_attention_graph_profile(
        parsed.attention_geometry(), parsed.sliding_window, ops::ContextBucket::M1, 1, 8, true,
        188);
    if (p_k2 != p_m1) {
        std::cerr << "FAIL: graph profile changed across K2..M1 for window=2048\n";
        ++failures;
    }

    // Verify workspace planning succeeds for B=1..8 and C=32
    DrafterProfile prof{parsed, QType::Q8_G32_FP16, QType::BF16, 248320, 2048};
    const auto ws_b8  = Qwen4DFlash2Drafter::workspace_capacity_bytes(prof, 8, 8, 262144, 188, true);
    const auto ws_c32 = Qwen4DFlash2Drafter::workspace_capacity_bytes(prof, 8, 32, 262144, 188, true);
    const auto ws_ctx = Qwen4DFlash2Drafter::context_workspace_capacity_bytes(prof, 8, 2048, 7);
    if (ws_b8 == 0 || ws_c32 < ws_b8 || ws_ctx == 0) {
        std::cerr << "FAIL: invalid workspace capacities\n";
        ++failures;
    }
    return failures;
}

// Synthetic head top-16 callback for self-contained end-to-end drafter tests/benchmarks
// (decouples drafter backbone benchmark from full 248320-row lm_head memory when testing on small V).
struct MockHead {
    int vocab;
    DeviceBuffer ids_buf;
    DeviceBuffer scores_buf;

    explicit MockHead(int v, int max_cols)
        : vocab(v), ids_buf(alloc_dev(std::size_t(16) * max_cols * sizeof(std::int32_t))),
          scores_buf(alloc_dev(std::size_t(16) * max_cols * sizeof(float))) {
        std::vector<std::int32_t> ids(std::size_t(16) * max_cols);
        std::vector<float> scores(std::size_t(16) * max_cols);
        for (int c = 0; c < max_cols; ++c) {
            for (int k = 0; k < 16; ++k) {
                ids[std::size_t(c) * 16 + k]    = (c * 19 + k * 7) % vocab;
                scores[std::size_t(c) * 16 + k] = 3.0f - 0.15f * float(k);
            }
        }
        CUDA_CHECK(cudaMemcpy(ids_buf.data(), ids.data(), ids_buf.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(scores_buf.data(), scores.data(), scores_buf.size(),
                              cudaMemcpyHostToDevice));
    }

    HeadTopKCallback callback() const {
        return [this](const Tensor& /*tail_hidden*/, std::int32_t /*public_tokens*/,
                      Tensor& candidate_ids, Tensor& unary_scores, MemoryArena& /*workspace*/,
                      CudaExecutionView cuda) {
            CUDA_CHECK(cudaMemcpyAsync(candidate_ids.data, ids_buf.data(), candidate_ids.bytes(),
                                       cudaMemcpyDeviceToDevice, cuda.stream()));
            CUDA_CHECK(cudaMemcpyAsync(unary_scores.data, scores_buf.data(), unary_scores.bytes(),
                                       cudaMemcpyDeviceToDevice, cuda.stream()));
        };
    }
};

struct OwnedDrafterFixture {
    DrafterConfig cfg;
    DrafterProfile prof;
    std::vector<EncodedWeight> owned_weights;
    std::vector<DeviceBuffer> owned_tensors;
    DrafterWeights weights{};

    explicit OwnedDrafterFixture(int vocab, QType quant, int batch_cap) {
        cfg                 = radixark_qwen4_35b_a3b_defaults();
        cfg.vocabulary      = static_cast<std::uint32_t>(vocab);
        cfg.mask_token_id   = static_cast<std::uint32_t>(vocab - 1);
        prof.config         = cfg;
        prof.context_weight_qtype = quant;
        prof.head_qtype     = QType::BF16;
        prof.head_rows      = vocab;
        prof.head_cols      = 2048;

        const auto add_w = [&](int r, int c, std::uint64_t seed, QType q) -> Weight {
            if (q == QType::Q8_G32_FP16)
                owned_weights.push_back(make_q8_weight(r, c, seed, 0.05f));
            else if (q == QType::FP8_E4M3FN_ROW_BF16)
                owned_weights.push_back(make_fp8_weight(r, c, seed, false, 0.05f));
            else
                owned_weights.push_back(make_bf16_weight(r, c, seed, 0.05f));
            return owned_weights.back().weight;
        };
        const auto add_t = [&](std::initializer_list<std::int32_t> shape,
                               std::uint64_t seed) -> Tensor {
            std::size_t n = 1;
            for (auto d : shape) n *= static_cast<std::size_t>(d);
            auto h = random_bf16(n, seed, 0.5f);
            owned_tensors.push_back(to_device<__nv_bfloat16>(h));
            return Tensor(owned_tensors.back().span(), DType::BF16, shape);
        };
        (void)batch_cap;

        weights.embedding                  = add_w(vocab, 2048, 100, QType::BF16);
        weights.feature_projection         = add_w(2048, 10240, 101, quant);
        weights.context_norm               = add_t({2048}, 102);
        weights.final_norm                 = add_t({2048}, 103);
        weights.selector_hidden_projection = add_w(256, 2048, 104, QType::BF16);
        weights.predecessor_codebook       = add_w(vocab, 256, 105, QType::Q8_G32_FP16);
        weights.successor_codebook         = add_w(vocab, 256, 106, QType::Q8_G32_FP16);
        weights.public_tokens              = static_cast<std::uint32_t>(vocab);

        weights.layers.resize(5);
        for (int l = 0; l < 5; ++l) {
            auto& L               = weights.layers[l];
            const std::uint64_t s = 200 + std::uint64_t(l) * 32;
            L.input_norm          = add_t({2048}, s + 0);
            L.post_attention_norm = add_t({2048}, s + 1);
            L.query_norm          = add_t({128}, s + 2);
            L.key_norm            = add_t({128}, s + 3);
            L.qkv_weight          = add_w(2560, 2048, s + 4, quant);
            L.context_key         = add_w(256, 2048, s + 5, quant);
            L.context_value       = add_w(256, 2048, s + 6, quant);
            L.output_weight       = add_w(2048, 2048, s + 7, quant);
            L.gate_up_weight      = add_w(12288, 2048, s + 8, quant);
            L.down_weight         = add_w(2048, 6144, s + 9, quant);
            L.attention_conv      = {add_t({2048, 2, 2}, s + 10), add_w(512, 2048, s + 11, QType::BF16)};
            L.mlp_conv            = {add_t({2048, 2, 2}, s + 12), add_w(512, 2048, s + 13, QType::BF16)};
        }
    }
};

int run_full_5layer_drafter_test(int batch, QType quant, bool benchmark) {
    constexpr int V = 2048, W = 8, K = 7;
    OwnedDrafterFixture fx(V, quant, batch);
    Qwen4DFlash2Drafter drafter(fx.prof, fx.weights);
    MockHead mock_head(V, K * batch);

    const auto& env    = cuda_environment();
    const int sm_count = env.default_execution.multiprocessor_count();
    const auto ws_bytes = std::max(
        Qwen4DFlash2Drafter::workspace_capacity_bytes(fx.prof, W, batch, 2048, sm_count, true),
        Qwen4DFlash2Drafter::context_workspace_capacity_bytes(fx.prof, batch, 64, K));
    auto ws_buf = alloc_dev(ws_bytes + 4096);
    MemoryArena arena(ws_buf.span());

    StateImageBuilder builder;
    const auto kv_layout =
        plan_cyclic_kv_cache(builder, 5, 2048, 2, 128, KvCacheStorage::BFloat16);
    const auto state_layout = builder.finish();
    auto state_buf          = alloc_dev(state_layout.image_bytes * batch);
    CUDA_CHECK(cudaMemset(state_buf.data(), 0, state_buf.size()));
    StateImageStorage state_storage(state_buf.span(), state_layout);
    CyclicKVCacheView cyclic_view(state_storage, kv_layout);

    std::vector<std::int64_t> off_h(batch);
    std::vector<std::int32_t> anchors_h(batch), frontiers_h(batch), valid_h(batch, W),
        live_h(batch, 1), ctx_counts_h(batch, 8);
    std::vector<ops::SamplingConfig> cfgs_h(batch);
    for (int b = 0; b < batch; ++b) {
        off_h[b]          = static_cast<std::int64_t>(b) * static_cast<std::int64_t>(state_layout.image_bytes);
        anchors_h[b]      = (b * 13 + 5) % (V - 1);
        frontiers_h[b]    = 8;
        cfgs_h[b].temperature = 0.0f;
        cfgs_h[b].seed    = 42 + b;
    }
    auto off_d  = to_device<std::int64_t>(off_h);
    auto anch_d = to_device<std::int32_t>(anchors_h);
    auto fron_d = to_device<std::int32_t>(frontiers_h);
    auto val_d  = to_device<std::int32_t>(valid_h);
    auto live_d = to_device<std::int32_t>(live_h);
    auto cfg_d  = to_device<ops::SamplingConfig>(cfgs_h);

    Tensor t_off(off_d.span(), DType::I64, {batch});
    std::array<CyclicKVCacheLayerView, 5> mut_ctx;
    std::array<ConstCyclicKVCacheLayerView, 5> const_ctx;
    for (std::uint32_t l = 0; l < 5; ++l) {
        mut_ctx[l]   = cyclic_view.layer_view(l, t_off);
        const_ctx[l] = ConstCyclicKVCacheLayerView(mut_ctx[l]);
    }

    // Populate initial context via append_context()
    auto feat_h = random_bf16(std::size_t(10240) * 8 * batch, 9001, 0.25f);
    std::vector<std::int32_t> cpos_h(8 * batch);
    for (int b = 0; b < batch; ++b)
        for (int i = 0; i < 8; ++i) cpos_h[b * 8 + i] = i;
    auto feat_d = to_device<__nv_bfloat16>(feat_h);
    auto cpos_d = to_device<std::int32_t>(cpos_h);
    auto ccnt_d = to_device<std::int32_t>(ctx_counts_h);

    drafter.append_context(Tensor(feat_d.span(), DType::BF16, {10240, 8, batch}),
                           Tensor(cpos_d.span(), DType::I32, {8, batch}),
                           Tensor(ccnt_d.span(), DType::I32, {batch}), mut_ctx, {8, 8}, arena,
                           env.default_execution);
    cuda_synchronize();

    // Allocate proposal outputs
    auto ids_d    = alloc_dev(std::size_t(W) * batch * sizeof(std::int32_t));
    auto pos_d    = alloc_dev(std::size_t(W) * batch * sizeof(std::int32_t));
    auto drafts_d = alloc_dev(std::size_t(K) * batch * sizeof(std::int32_t));
    auto cids_d   = alloc_dev(std::size_t(16) * K * batch * sizeof(std::int32_t));
    auto pq_d     = alloc_dev(std::size_t(16) * K * batch * sizeof(float));
    auto conf_d   = alloc_dev(std::size_t(K) * batch * sizeof(float));

    DraftStepInputs in{
        Tensor(anch_d.span(), DType::I32, {batch}),
        Tensor(fron_d.span(), DType::I32, {batch}),
        Tensor(val_d.span(), DType::I32, {batch}),
        Tensor(live_d.span(), DType::I32, {batch}),
        static_cast<const ops::SamplingConfig*>(cfg_d.data()),
        ops::ContextBucket::K2,
        const_ctx,
    };
    DraftStepOutputs out{
        Tensor(ids_d.span(), DType::I32, {W, batch}),
        Tensor(pos_d.span(), DType::I32, {W, batch}),
        Tensor(drafts_d.span(), DType::I32, {K, batch}),
        Tensor(cids_d.span(), DType::I32, {16, K, batch}),
        Tensor(pq_d.span(), DType::FP32, {16, K, batch}),
        Tensor(conf_d.span(), DType::FP32, {K, batch}),
    };

    // Eager run vs CUDA Graph replay determinism check!
    drafter.propose(in, out, nullptr, arena, env.default_execution, mock_head.callback());
    cuda_synchronize();
    const auto eager_drafts = from_device<std::int32_t>(drafts_d, K * batch);

    CUDA_CHECK(cudaMemset(drafts_d.data(), 0, drafts_d.size()));
    capture_and_replay([&](CudaExecutionView exec) {
        drafter.propose(in, out, nullptr, arena, exec, mock_head.callback());
    });
    const auto graph_drafts = from_device<std::int32_t>(drafts_d, K * batch);

    int failures = 0;
    if (eager_drafts != graph_drafts) {
        std::cerr << "FAIL: eager vs CUDA Graph DFlash2 drafts differ at B=" << batch << '\n';
        ++failures;
    }

    if (benchmark) {
        // Cold-L2 benchmark (256 MB sweep between replays) matching Perence's cold-L2 protocol.
        auto l2_flush = alloc_dev(256ULL * 1024ULL * 1024ULL);
        CudaStream stream(env.context);
        auto exec = env.context.execution_view(stream.stream());
        cudaGraph_t graph        = nullptr;
        cudaGraphExec_t instance = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream.stream(), cudaStreamCaptureModeRelaxed));
        drafter.propose(in, out, nullptr, arena, exec, mock_head.callback());
        CUDA_CHECK(cudaStreamEndCapture(stream.stream(), &graph));
        CUDA_CHECK(cudaGraphInstantiate(&instance, graph, nullptr, nullptr, 0));

        for (int i = 0; i < 5; ++i) CUDA_CHECK(cudaGraphLaunch(instance, stream.stream()));
        CUDA_CHECK(cudaStreamSynchronize(stream.stream()));

        cudaEvent_t t0{}, t1{};
        CUDA_CHECK(cudaEventCreate(&t0));
        CUDA_CHECK(cudaEventCreate(&t1));
        constexpr int kIters = 20;
        double total_us      = 0.0;
        for (int i = 0; i < kIters; ++i) {
            CUDA_CHECK(cudaMemsetAsync(l2_flush.data(), i & 0xff, l2_flush.size(), stream.stream()));
            CUDA_CHECK(cudaEventRecord(t0, stream.stream()));
            CUDA_CHECK(cudaGraphLaunch(instance, stream.stream()));
            CUDA_CHECK(cudaEventRecord(t1, stream.stream()));
            CUDA_CHECK(cudaEventSynchronize(t1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
            total_us += double(ms) * 1000.0;
        }
        std::cout << "[BENCH] Qwen4 5L DFlash2 K=7 B=" << batch
                  << " quant=" << (quant == QType::Q8_G32_FP16 ? "Q8" : "FP8")
                  << " cold-L2 mean=" << (total_us / kIters) << " us" << std::endl;

        // Per-stage cold-L2 breakdown (1 layer x5 scaled + selector) for surgical attribution
        if (batch == 1 || batch == 8) {
            const auto& L    = fx.weights.layers[0];
            const int tokens = W * batch;
            const auto g     = fx.cfg.attention_geometry();
            const float sc   = 1.0f / std::sqrt(float(g.head_dim));
            auto time_stage  = [&](const char* name, auto&& body) {
                cudaGraph_t sg        = nullptr;
                cudaGraphExec_t sinst = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(stream.stream(), cudaStreamCaptureModeRelaxed));
                body(exec);
                CUDA_CHECK(cudaStreamEndCapture(stream.stream(), &sg));
                CUDA_CHECK(cudaGraphInstantiate(&sinst, sg, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(sinst, stream.stream()));
                CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
                double us = 0.0;
                for (int i = 0; i < 10; ++i) {
                    CUDA_CHECK(cudaMemsetAsync(l2_flush.data(), i & 0xff, l2_flush.size(),
                                               stream.stream()));
                    CUDA_CHECK(cudaEventRecord(t0, stream.stream()));
                    CUDA_CHECK(cudaGraphLaunch(sinst, stream.stream()));
                    CUDA_CHECK(cudaEventRecord(t1, stream.stream()));
                    CUDA_CHECK(cudaEventSynchronize(t1));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
                    us += double(ms) * 1000.0;
                }
                CUDA_CHECK(cudaGraphExecDestroy(sinst));
                CUDA_CHECK(cudaGraphDestroy(sg));
                std::cout << "  stage " << name << ": " << (us / 10.0) << " us" << std::endl;
            };
            auto stage_buf = alloc_dev(32ull * 1024 * 1024);
            MemoryArena stage_arena(stage_buf.span());
            auto scope = stage_arena.scope();
            Tensor res = stage_arena.alloc(DType::BF16, {2048, W, batch});
            Tensor prp = stage_arena.alloc(DType::BF16, {2048, W, batch});
            Tensor del = stage_arena.alloc(DType::BF16, {128, 2, W, batch});
            Tensor q   = stage_arena.alloc(DType::BF16, {128, 16, W, batch});
            Tensor k   = stage_arena.alloc(DType::BF16, {128, 2, W, batch});
            Tensor v   = stage_arena.alloc(DType::BF16, {128, 2, W, batch});
            Tensor ao  = stage_arena.alloc(DType::BF16, {128, 16, W, batch});
            Tensor mid = stage_arena.alloc(DType::BF16, {6144, W, batch});
            Tensor th  = stage_arena.alloc(DType::BF16, {2048, K * batch});
            Tensor ph  = stage_arena.alloc(DType::BF16, {256, K, batch});
            Tensor scb = stage_arena.alloc(DType::FP32, {16, K, batch});
            CUDA_CHECK(cudaMemsetAsync(res.data, 0, res.bytes(), stream.stream()));
            CUDA_CHECK(cudaMemsetAsync(scb.data, 0, scb.bytes(), stream.stream()));
            CUDA_CHECK(cudaStreamSynchronize(stream.stream()));

            time_stage("conv_prepare(1x)", [&](CudaExecutionView e) {
                ops::dflash2::rmsnorm_conv_prepare(res, L.input_norm, 1e-6f,
                                                   L.attention_conv.base_kernel,
                                                   L.attention_conv.kernel_projection, prp, del,
                                                   arena, e);
            });
            time_stage("qkv_split(1x)", [&](CudaExecutionView e) {
                auto qf = q.view({2048, tokens});
                auto kf = k.view({256, tokens});
                auto vf = v.view({256, tokens});
                ops::dflash2::linear_qkv_split(prp.view({2048, tokens}), L.qkv_weight, qf, kf, vf,
                                               e);
            });
            time_stage("rope_qk(1x)", [&](CudaExecutionView e) {
                ops::dflash2::rmsnorm_rope_qk(out.positions, L.query_norm, L.key_norm, 1e-6f, 1e7f,
                                              q, k, e);
            });
            time_stage("causal_swa(1x)", [&](CudaExecutionView e) {
                ops::dflash2::causal_sliding_window_attention(
                    q, k, v, out.positions, in.valid_columns, g, 2048, sc, in.context_layers[0],
                    in.bucket, arena, ao, e, true);
            });
            time_stage("o_proj+conv(1x)", [&](CudaExecutionView e) {
                ops::dflash2::linear_conv_finish_residual_add(
                    ao.view({2048, W, batch}), L.output_weight, L.attention_conv.base_kernel, del,
                    res, arena, e);
            });
            time_stage("swiglu(1x)", [&](CudaExecutionView e) {
                auto mf = mid.view({6144, tokens});
                ops::dflash2::linear_swiglu(prp.view({2048, tokens}), L.gate_up_weight, mf, e);
            });
            time_stage("down+conv(1x)", [&](CudaExecutionView e) {
                ops::dflash2::linear_conv_finish_residual_add(mid, L.down_weight,
                                                              L.mlp_conv.base_kernel, del, res,
                                                              arena, e);
            });
            time_stage("selector_proj+walk", [&](CudaExecutionView e) {
                auto pf = ph.view({256, K * batch});
                ops::dflash2::rmsnorm_pack_tail(res, fx.weights.final_norm, 1e-6f, th, e);
                ops::dflash2::linear_proj(th, fx.weights.selector_hidden_projection, pf, e);
                ops::dflash2::candidate_selector(
                    out.candidate_ids, scb, ph, in.anchors, fx.weights.predecessor_codebook,
                    fx.weights.successor_codebook, V, in.frontiers, in.sampling, out.drafts,
                    out.proposal_q, out.confidences, in.live_rows, arena, e);
            });
        }
        CUDA_CHECK(cudaEventDestroy(t0));
        CUDA_CHECK(cudaEventDestroy(t1));
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }

    return failures;
}

} // namespace

int main(int argc, char** argv) try {
    bool host_only = false;
    bool benchmark = false;
    std::string companion_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--host-only") == 0) host_only = true;
        if (std::strcmp(argv[i], "--bench") == 0) benchmark = true;
        if (std::strcmp(argv[i], "--inspect-companion") == 0 && i + 1 < argc) {
            companion_path = argv[++i];
        }
    }

    int failures = 0;
    failures += test_config_and_planning_host_only();
    if (!companion_path.empty()) {
        artifact::Reader reader(companion_path);
        models::qwen4_exp::TextConfig text_cfg{};
        text_cfg.hidden      = 2048;
        text_cfg.vocabulary  = 248320;
        text_cfg.layers.resize(40);
        const auto manifest = inspect_companion(reader, text_cfg, companion_path, Device::cuda(0));
        std::cout << "[COMPANION] " << companion_path << ": params=" << manifest.parameters.size()
                  << " layers=" << manifest.layers.size()
                  << " device_bytes=" << manifest.device_bytes
                  << " context_qtype=" << static_cast<int>(manifest.context_weight_qtype)
                  << " mask_token=" << manifest.config.mask_token_id << std::endl;
        if (manifest.parameters.size() != 91 || manifest.layers.size() != 5 ||
            manifest.device_bytes == 0) {
            std::cerr << "FAIL: unexpected companion manifest stats\n";
            ++failures;
        }
    }
    if (!host_only) {
        failures += run_full_5layer_drafter_test(1, QType::Q8_G32_FP16, benchmark);
        failures += run_full_5layer_drafter_test(8, QType::FP8_E4M3FN_ROW_BF16, benchmark);
        if (benchmark) {
            failures += run_full_5layer_drafter_test(1, QType::FP8_E4M3FN_ROW_BF16, true);
            failures += run_full_5layer_drafter_test(32, QType::Q8_G32_FP16, true);
        }
    }

    if (failures == 0) std::cout << "PASS: ninfer_dflash2_drafter_test" << std::endl;
    return failures == 0 ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << "FAIL: ninfer_dflash2_drafter_test uncaught exception: " << e.what() << std::endl;
    return 1;
}
