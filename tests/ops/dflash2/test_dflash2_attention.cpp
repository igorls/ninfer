#include "ninfer/ops/dflash2_attention.h"
#include "ops/dflash2/test_dflash2_helpers.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::dflash2_test;

namespace {

int run_attention_case(int batch, int width, std::uint32_t window,
                       const std::vector<int>& frontiers, const std::vector<int>& valid_cols,
                       bool causal, bool graph) {
    constexpr int D = 128, Hq = 16, Hkv = 2, G = Hq / Hkv;
    const ops::AttentionHeadGeometry geom{D, Hq, Hkv};
    const float scale = 1.0f / std::sqrt(float(D));

    const std::size_t q_elems  = std::size_t(D) * Hq * width * batch;
    const std::size_t kv_elems = std::size_t(D) * Hkv * width * batch;
    auto q_h                   = random_bf16(q_elems, 2001 + width * 17 + batch);
    auto qk_h                  = random_bf16(kv_elems, 2002 + width * 19 + batch);
    auto qv_h                  = random_bf16(kv_elems, 2003 + width * 23 + batch);

    std::vector<std::int32_t> pos_h(std::size_t(width) * batch, 0);
    for (int b = 0; b < batch; ++b) {
        for (int i = 0; i < width; ++i) {
            pos_h[std::size_t(b) * width + i] = frontiers[b] + i;
        }
    }

    // Build real CyclicKVCache storage with one state record per batch row.
    StateImageBuilder builder;
    const auto kv_layout =
        plan_cyclic_kv_cache(builder, 1, window, Hkv, D, KvCacheStorage::BFloat16);
    const auto state_layout = builder.finish();
    auto state_buf = alloc_dev(state_layout.image_bytes * batch);
    StateImageStorage state_storage(state_buf.span(), state_layout);
    CyclicKVCacheView cyclic_view(state_storage, kv_layout);

    std::vector<std::int64_t> offsets_h(batch);
    std::vector<std::vector<__nv_bfloat16>> ctx_k_host(batch);
    std::vector<std::vector<__half>> ctx_v_host(batch);
    const std::size_t field_elems = std::size_t(D) * kv_layout.padded_capacity * Hkv;
    for (int b = 0; b < batch; ++b) {
        offsets_h[b] = static_cast<std::int64_t>(b) * static_cast<std::int64_t>(state_layout.image_bytes);
        ctx_k_host[b] = random_bf16(field_elems, 3000 + b * 31);
        ctx_v_host[b].resize(field_elems);
        auto v_tmp = random_bf16(field_elems, 4000 + b * 37);
        for (std::size_t i = 0; i < field_elems; ++i)
            ctx_v_host[b][i] = f32_to_fp16(bf16_to_f32(v_tmp[i]));

        auto k_t = state_storage.tensor(kv_layout.k, offsets_h[b], 0);
        auto v_t = state_storage.tensor(kv_layout.v, offsets_h[b], 0);
        CUDA_CHECK(cudaMemcpy(k_t.data, ctx_k_host[b].data(),
                              field_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(v_t.data, ctx_v_host[b].data(), field_elems * sizeof(__half),
                              cudaMemcpyHostToDevice));
    }

    // Independent FP64 oracle
    std::vector<double> out_ref(q_elems, 0.0);
    for (int b = 0; b < batch; ++b) {
        const int vc    = valid_cols[b];
        const int pos_l = frontiers[b];
        const int ctx_lo = std::max(0, pos_l - int(window) + 1);
        for (int i = 0; i < vc; ++i) {
            const int p_i = pos_l + i;
            for (int qh = 0; qh < Hq; ++qh) {
                const int kvh = qh / G;
                const std::size_t q_off = ((std::size_t(b) * width + i) * Hq + qh) * D;
                std::vector<double> scores;
                std::vector<std::vector<double>> vals;

                // Context keys in [ctx_lo, pos_l)
                for (int p_j = ctx_lo; p_j < pos_l; ++p_j) {
                    const int diff = p_i - p_j;
                    const bool ok  = causal ? (diff >= 0 && diff < int(window))
                                            : (std::abs(diff) < int(window));
                    if (!ok) continue;
                    const std::uint32_t slot = static_cast<std::uint32_t>(p_j) % window;
                    const std::size_t c_off =
                        (std::size_t(kvh) * kv_layout.padded_capacity + slot) * D;
                    double dot = 0.0;
                    std::vector<double> vv(D);
                    for (int d = 0; d < D; ++d) {
                        dot += double(bf16_to_f32(q_h[q_off + d])) *
                               double(bf16_to_f32(ctx_k_host[b][c_off + d]));
                        vv[d] = double(fp16_to_f32(ctx_v_host[b][c_off + d]));
                    }
                    scores.push_back(dot * double(scale));
                    vals.push_back(std::move(vv));
                }
                // Temporary query keys j in [0, vc)
                for (int j = 0; j < vc; ++j) {
                    const int p_j  = pos_l + j;
                    const int diff = p_i - p_j;
                    const bool ok  = causal ? (j <= i && diff >= 0 && diff < int(window))
                                            : (std::abs(diff) < int(window));
                    if (!ok) continue;
                    const std::size_t tk_off = ((std::size_t(b) * width + j) * Hkv + kvh) * D;
                    double dot               = 0.0;
                    std::vector<double> vv(D);
                    for (int d = 0; d < D; ++d) {
                        dot += double(bf16_to_f32(q_h[q_off + d])) *
                               double(bf16_to_f32(qk_h[tk_off + d]));
                        vv[d] = double(bf16_to_f32(qv_h[tk_off + d]));
                    }
                    scores.push_back(dot * double(scale));
                    vals.push_back(std::move(vv));
                }

                if (scores.empty()) continue;
                double m = -std::numeric_limits<double>::infinity();
                for (double s : scores) m = std::max(m, s);
                double denom = 0.0;
                std::vector<double> probs(scores.size());
                for (std::size_t idx = 0; idx < scores.size(); ++idx) {
                    probs[idx] = std::exp(scores[idx] - m);
                    denom += probs[idx];
                }
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (std::size_t idx = 0; idx < scores.size(); ++idx) {
                        acc += (probs[idx] / denom) * vals[idx][d];
                    }
                    out_ref[q_off + d] = acc;
                }
            }
        }
    }

    auto q_d    = to_device<__nv_bfloat16>(q_h);
    auto qk_d   = to_device<__nv_bfloat16>(qk_h);
    auto qv_d   = to_device<__nv_bfloat16>(qv_h);
    auto pos_d  = to_device<std::int32_t>(pos_h);
    auto vc_d   = to_device<std::int32_t>(valid_cols);
    auto off_d  = to_device<std::int64_t>(offsets_h);
    auto out_d = alloc_dev(q_d.size());
    CUDA_CHECK(cudaMemset(out_d.data(), 0x7f, out_d.size()));

    Tensor t_q(q_d.span(), DType::BF16, {D, Hq, width, batch});
    Tensor t_qk(qk_d.span(), DType::BF16, {D, Hkv, width, batch});
    Tensor t_qv(qv_d.span(), DType::BF16, {D, Hkv, width, batch});
    Tensor t_pos(pos_d.span(), DType::I32, {width, batch});
    Tensor t_vc(vc_d.span(), DType::I32, {batch});
    Tensor t_off(off_d.span(), DType::I64, {batch});
    Tensor t_out(out_d.span(), DType::BF16, {D, Hq, width, batch});

    const auto ctx_layer = ConstCyclicKVCacheLayerView(cyclic_view.layer_view(0, t_off));
    const auto sm_count  = cuda_environment().default_execution.multiprocessor_count();
    const auto bucket    = ops::ContextBucket::K2;
    const auto ws_bytes  = ops::dflash2::causal_sliding_window_attention_workspace_capacity_bytes(
        geom, window, ops::ContextBucketRange{bucket}, batch, width, width, causal, sm_count);
    auto ws_buf = alloc_dev(std::max<std::size_t>(ws_bytes, 256));
    MemoryArena arena(ws_buf.span());

    auto run = [&](CudaExecutionView exec) {
        ops::dflash2::causal_sliding_window_attention(t_q, t_qk, t_qv, t_pos, t_vc, geom, window,
                                                      scale, ctx_layer, bucket, arena, t_out, exec,
                                                      causal);
    };
    if (graph) {
        capture_and_replay(run);
    } else {
        run(cuda_environment().default_execution);
        cuda_synchronize();
    }

    const std::string tag = std::string(causal ? "causal" : "symmetric") +
                            "_swa B=" + std::to_string(batch) + " W=" + std::to_string(width) +
                            " L0=" + std::to_string(frontiers[0]) + (graph ? " [graph]" : "");
    return check_close_bf16(tag, from_device<__nv_bfloat16>(out_d, out_ref.size()), out_ref, 2e-2,
                            2e-2);
}

} // namespace

int main() {
    int failures = 0;
    // Empty context (L=0, pure causal query block)
    failures += run_attention_case(1, 8, 2048, {0}, {8}, true, false);
    // Short context + exact window boundary + cyclic wrap-around
    failures += run_attention_case(1, 8, 2048, {17}, {8}, true, false);
    failures += run_attention_case(1, 8, 2048, {2048}, {8}, true, false);
    failures += run_attention_case(1, 8, 2048, {4097}, {8}, true, false);
    // Multi-batch ragged with inactive row (valid_cols = 0) & W=16
    failures += run_attention_case(4, 8, 2048, {0, 65, 2048, 3111}, {8, 5, 0, 8}, true, false);
    failures += run_attention_case(2, 16, 2048, {512, 2500}, {16, 11}, true, false);
    // Symmetric mode check
    failures += run_attention_case(1, 8, 2048, {128}, {8}, false, false);
    // CUDA Graph capture & replay
    failures += run_attention_case(2, 8, 2048, {2048, 4097}, {8, 6}, true, true);
    // Adaptive narrow W=4 + short-prompt Split-K empty-split skip coverage
    failures += run_attention_case(1, 4, 2048, {10}, {4}, true, true);
    failures += run_attention_case(8, 4, 2048, {0, 15, 16, 65, 256, 1024, 2048, 3000},
                                   {4, 4, 3, 4, 0, 4, 4, 2}, true, true);

    if (failures == 0) std::cout << "PASS: ninfer_dflash2_attention_test\n";
    return failures == 0 ? 0 : 1;
}
