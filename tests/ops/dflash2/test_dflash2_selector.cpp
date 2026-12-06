#include "ninfer/ops/dflash2_selector.h"
#include "ops/dflash2/test_dflash2_helpers.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <iostream>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::dflash2_test;

namespace {

int test_selector_case(int batch, int steps, bool use_q8, bool stochastic, bool graph) {
    constexpr int V = 1024, R = 256, K = 16;
    auto pred_w = use_q8 ? make_q8_weight(V, R, 5001, 0.25f) : make_bf16_weight(V, R, 5001, 0.25f);
    auto succ_w = use_q8 ? make_q8_weight(V, R, 5002, 0.25f) : make_bf16_weight(V, R, 5002, 0.25f);

    const int cols = steps * batch;
    std::vector<std::int32_t> cand_ids_h(std::size_t(K) * cols);
    std::mt19937_64 rng(6001 + batch * 17 + steps);
    for (int c = 0; c < cols; ++c) {
        std::vector<std::int32_t> pool(V);
        for (int v = 0; v < V; ++v) pool[v] = v;
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int k = 0; k < K; ++k) cand_ids_h[std::size_t(c) * K + k] = pool[k];
    }
    auto unary_h  = random_f32(std::size_t(K) * cols, 6002, 2.0f);
    auto hidden_h = random_bf16(std::size_t(R) * cols, 6003, 0.5f);

    std::vector<std::int32_t> anchors_h(batch), base_pos_h(batch), live_h(batch);
    std::vector<ops::SamplingConfig> cfgs_h(batch);
    for (int b = 0; b < batch; ++b) {
        anchors_h[b]          = (b * 73 + 11) % V;
        base_pos_h[b]         = 50 + b * 31;
        live_h[b]             = (batch > 2 && b == batch - 1) ? 0 : 1;
        cfgs_h[b].temperature = stochastic ? 0.7f : 0.0f;
        cfgs_h[b].seed        = 0x12345678ULL + static_cast<unsigned long long>(b);
    }

    auto cand_d   = to_device<std::int32_t>(cand_ids_h);
    auto unary_d  = to_device<float>(unary_h);
    auto hidden_d = to_device<__nv_bfloat16>(hidden_h);
    auto anch_d   = to_device<std::int32_t>(anchors_h);
    auto bpos_d   = to_device<std::int32_t>(base_pos_h);
    auto live_d   = to_device<std::int32_t>(live_h);
    auto cfg_d    = to_device<ops::SamplingConfig>(cfgs_h);

    auto drafts_d = alloc_dev(std::size_t(cols) * sizeof(std::int32_t));
    auto q_d      = alloc_dev(std::size_t(K) * cols * sizeof(float));
    auto conf_d   = alloc_dev(std::size_t(cols) * sizeof(float));
    auto ws_buf   = alloc_dev(256);
    MemoryArena arena(ws_buf.span());

    Tensor t_cand(cand_d.span(), DType::I32, {K, steps, batch});
    Tensor t_unary(unary_d.span(), DType::FP32, {K, steps, batch});
    Tensor t_hid(hidden_d.span(), DType::BF16, {R, steps, batch});
    Tensor t_anch(anch_d.span(), DType::I32, {batch});
    Tensor t_bpos(bpos_d.span(), DType::I32, {batch});
    Tensor t_live(live_d.span(), DType::I32, {batch});
    Tensor t_drafts(drafts_d.span(), DType::I32, {steps, batch});
    Tensor t_q(q_d.span(), DType::FP32, {K, steps, batch});
    Tensor t_conf(conf_d.span(), DType::FP32, {steps, batch});

    auto run = [&](CudaExecutionView exec) {
        ops::dflash2::candidate_selector(
            t_cand, t_unary, t_hid, t_anch, pred_w.weight, succ_w.weight, V, t_bpos,
            static_cast<const ops::SamplingConfig*>(cfg_d.data()), t_drafts, t_q, t_conf, t_live,
            arena, exec);
    };
    if (graph) {
        capture_and_replay(run);
    } else {
        run(cuda_environment().default_execution);
        cuda_synchronize();
    }

    auto drafts_got = from_device<std::int32_t>(drafts_d, cols);
    auto q_got      = from_device<float>(q_d, std::size_t(K) * cols);
    auto conf_got   = from_device<float>(conf_d, cols);

    // Independent FP64 oracle check
    int failures = 0;
    for (int b = 0; b < batch; ++b) {
        if (live_h[b] == 0) {
            for (int s = 0; s < steps; ++s) {
                const int col = b * steps + s;
                if (drafts_got[col] != 0 || conf_got[col] != 0.0f) ++failures;
                for (int k = 0; k < K; ++k)
                    if (q_got[std::size_t(col) * K + k] != 0.0f) ++failures;
            }
            continue;
        }
        int pred = anchors_h[b];
        for (int s = 0; s < steps; ++s) {
            const int col = b * steps + s;
            double edges[K];
            double max_e = -1e300;
            for (int k = 0; k < K; ++k) {
                const int cid = cand_ids_h[std::size_t(col) * K + k];
                double dot    = 0.0;
                for (int r = 0; r < R; ++r) {
                    dot += pred_w.decoded[std::size_t(pred) * R + r] *
                           double(bf16_to_f32(hidden_h[std::size_t(col) * R + r])) *
                           succ_w.decoded[std::size_t(cid) * R + r];
                }
                edges[k] = double(unary_h[std::size_t(col) * K + k]) + dot;
                max_e    = std::max(max_e, edges[k]);
            }
            if (!stochastic) {
                int best = 0;
                for (int k = 1; k < K; ++k) {
                    if (edges[k] > edges[best]) best = k;
                }
                double mass = 0.0;
                for (int k = 0; k < K; ++k) mass += std::exp(edges[k] - max_e);
                const double ref_conf = 1.0 / mass;
                if (drafts_got[col] != cand_ids_h[std::size_t(col) * K + best]) {
                    std::cerr << "FAIL greedy draft mismatch b=" << b << " s=" << s << '\n';
                    ++failures;
                }
                if (std::fabs(double(conf_got[col]) - ref_conf) > 2e-3) {
                    std::cerr << "FAIL greedy conf mismatch\n";
                    ++failures;
                }
                for (int k = 0; k < K; ++k) {
                    const float expected_q = (k == best) ? 1.0f : 0.0f;
                    if (q_got[std::size_t(col) * K + k] != expected_q) ++failures;
                }
                pred = drafts_got[col];
            } else {
                const double tau = double(cfgs_h[b].temperature);
                double mass      = 0.0;
                double probs[K];
                for (int k = 0; k < K; ++k) {
                    probs[k] = std::exp((edges[k] - max_e) / tau);
                    mass += probs[k];
                }
                for (int k = 0; k < K; ++k) {
                    probs[k] /= mass;
                    if (std::fabs(double(q_got[std::size_t(col) * K + k]) - probs[k]) > 2e-3) {
                        std::cerr << "FAIL stochastic q mismatch\n";
                        ++failures;
                    }
                }
                // Verify drafted token is one of the 16 candidates with positive probability
                int chosen_rank = -1;
                for (int k = 0; k < K; ++k) {
                    if (cand_ids_h[std::size_t(col) * K + k] == drafts_got[col]) chosen_rank = k;
                }
                if (chosen_rank < 0 || q_got[std::size_t(col) * K + chosen_rank] <= 0.0f) {
                    std::cerr << "FAIL stochastic draft not in candidate support\n";
                    ++failures;
                }
                pred = drafts_got[col];
            }
        }
    }
    return failures;
}

int test_lookup_assist_hybrid() {
    constexpr int B = 2, K = 7, C = 16;
    std::vector<std::int32_t> cand_h(std::size_t(C) * K * B, 100);
    std::vector<std::int32_t> drafts_h(K * B, 100);
    std::vector<float> q_h(std::size_t(C) * K * B, 1.0f / float(C));
    // Row 0 has high confidence on steps 0..2, low on 3..6; Row 1 has low on 0..6.
    std::vector<float> conf_h = {0.9f, 0.8f, 0.7f, 0.2f, 0.9f, 0.1f, 0.1f,
                                 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
    std::vector<std::int32_t> lookup_ids_h(K * B);
    for (int i = 0; i < K * B; ++i) lookup_ids_h[i] = 500 + i;
    std::vector<std::int32_t> lookup_len_h = {6, 4};
    std::vector<std::int32_t> live_h       = {1, 1};

    auto cand_d   = to_device<std::int32_t>(cand_h);
    auto drafts_d = to_device<std::int32_t>(drafts_h);
    auto q_d      = to_device<float>(q_h);
    auto conf_d   = to_device<float>(conf_h);
    auto lids_d   = to_device<std::int32_t>(lookup_ids_h);
    auto llen_d   = to_device<std::int32_t>(lookup_len_h);
    auto live_d   = to_device<std::int32_t>(live_h);

    Tensor t_cand(cand_d.span(), DType::I32, {C, K, B});
    Tensor t_drafts(drafts_d.span(), DType::I32, {K, B});
    Tensor t_q(q_d.span(), DType::FP32, {C, K, B});
    Tensor t_conf(conf_d.span(), DType::FP32, {K, B});
    Tensor t_lids(lids_d.span(), DType::I32, {K, B});
    Tensor t_llen(llen_d.span(), DType::I32, {B});
    Tensor t_live(live_d.span(), DType::I32, {B});

    ops::dflash2::merge_lookup_proposals(
        t_lids, t_llen, t_live, ops::dflash2::LookupAssistMode::FallbackWhenLowConfidence, 0.5f,
        t_cand, t_drafts, t_q, t_conf, cuda_environment().default_execution);
    cuda_synchronize();

    auto d_got = from_device<std::int32_t>(drafts_d, K * B);
    auto c_got = from_device<std::int32_t>(cand_d, std::size_t(C) * K * B);
    auto q_got = from_device<float>(q_d, std::size_t(C) * K * B);

    int failures = 0;
    // Row 0: steps 0..2 untouched (100), steps 3..5 replaced with lookup (503..505), step 6 untouched (100)
    for (int s = 0; s < K; ++s) {
        const bool replaced = (s >= 3 && s < 6);
        if (d_got[s] != (replaced ? (500 + s) : 100)) ++failures;
        if (replaced) {
            if (c_got[std::size_t(s) * C + 0] != 500 + s ||
                c_got[std::size_t(s) * C + 1] != INT_MAX ||
                q_got[std::size_t(s) * C + 0] != 1.0f || q_got[std::size_t(s) * C + 1] != 0.0f) {
                ++failures;
            }
        }
    }
    // Row 1: steps 0..3 replaced with lookup (507..510), steps 4..6 untouched (100)
    for (int s = 0; s < K; ++s) {
        const bool replaced = (s < 4);
        if (d_got[K + s] != (replaced ? (500 + K + s) : 100)) ++failures;
    }
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += test_selector_case(1, 7, false, false, false); // BF16 greedy
    failures += test_selector_case(4, 7, true, false, false);  // Q8 greedy + inactive row
    failures += test_selector_case(4, 7, true, true, false);   // Q8 stochastic
    failures += test_selector_case(8, 7, true, true, true);    // Q8 stochastic CUDA Graph replay
    failures += test_selector_case(2, 15, false, true, false); // Max K=15
    failures += test_lookup_assist_hybrid();

    if (failures == 0) std::cout << "PASS: ninfer_dflash2_selector_test\n";
    return failures == 0 ? 0 : 1;
}
