#include "ninfer/ops/dflash2_context.h"
#include "ops/dflash2/test_dflash2_helpers.h"

#include <array>
#include <cmath>
#include <exception>
#include <iostream>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::dflash2_test;

namespace {

int test_context_materialize_batched(int batch, int width, QType qtype, bool graph) {
    constexpr int H = 2048, D = 128, Hkv = 2;
    constexpr std::uint32_t Cap = 2048;
    constexpr float eps = 1e-6f, theta = 1e7f;

    ops::dflash2::ContextMaterializeProfile prof{H, D, Hkv, Cap, qtype, eps, theta};
    const int kv_rows = Hkv * D;
    const int tokens  = width * batch;

    auto ctx_h = random_bf16(std::size_t(H) * tokens, 7001 + batch * 13);
    std::vector<std::int32_t> pos_h(tokens), counts_h(batch);
    for (int b = 0; b < batch; ++b) {
        counts_h[b] = (batch > 1 && b == batch - 1) ? 0 : std::min(width, width - (b % 2));
        const int base_pos = 2045 + b * 37; // Forces cyclic wrap-around across 2048!
        for (int i = 0; i < width; ++i) pos_h[b * width + i] = base_pos + i;
    }

    std::vector<EncodedWeight> k_weights, v_weights;
    std::vector<std::vector<__nv_bfloat16>> k_norms_h(ops::dflash2::kContextLayers);
    std::vector<DeviceBuffer> k_norms_d;
    for (std::size_t l = 0; l < ops::dflash2::kContextLayers; ++l) {
        if (qtype == QType::Q8_G32_FP16) {
            k_weights.push_back(make_q8_weight(kv_rows, H, 7100 + l * 2, 0.1f));
            v_weights.push_back(make_q8_weight(kv_rows, H, 7101 + l * 2, 0.1f));
        } else if (qtype == QType::FP8_E4M3FN_ROW_BF16) {
            k_weights.push_back(make_fp8_weight(kv_rows, H, 7100 + l * 2, false, 0.1f));
            v_weights.push_back(make_fp8_weight(kv_rows, H, 7101 + l * 2, false, 0.1f));
        } else {
            k_weights.push_back(make_bf16_weight(kv_rows, H, 7100 + l * 2, 0.1f));
            v_weights.push_back(make_bf16_weight(kv_rows, H, 7101 + l * 2, 0.1f));
        }
        k_norms_h[l] = random_bf16(D, 7200 + l, 1.0f);
        k_norms_d.push_back(to_device<__nv_bfloat16>(k_norms_h[l]));
    }

    StateImageBuilder builder;
    const auto kv_layout = plan_cyclic_kv_cache(builder, ops::dflash2::kContextLayers, Cap, Hkv, D,
                                                KvCacheStorage::BFloat16);
    const auto state_layout = builder.finish();
    auto state_buf = alloc_dev(state_layout.image_bytes * batch);
    CUDA_CHECK(cudaMemset(state_buf.data(), 0, state_buf.size()));
    StateImageStorage state_storage(state_buf.span(), state_layout);
    CyclicKVCacheView cyclic_view(state_storage, kv_layout);

    std::vector<std::int64_t> off_h(batch);
    for (int b = 0; b < batch; ++b)
        off_h[b] = static_cast<std::int64_t>(b) * static_cast<std::int64_t>(state_layout.image_bytes);

    auto ctx_d    = to_device<__nv_bfloat16>(ctx_h);
    auto pos_d    = to_device<std::int32_t>(pos_h);
    auto counts_d = to_device<std::int32_t>(counts_h);
    auto off_d    = to_device<std::int64_t>(off_h);
    auto ws_buf = alloc_dev(256);
    MemoryArena arena(ws_buf.span());

    Tensor t_ctx(ctx_d.span(), DType::BF16, {H, width, batch});
    Tensor t_pos(pos_d.span(), DType::I32, {width, batch});
    Tensor t_cnt(counts_d.span(), DType::I32, {batch});
    Tensor t_off(off_d.span(), DType::I64, {batch});

    std::array<ops::dflash2::ContextLayerView, ops::dflash2::kContextLayers> layers;
    for (std::size_t l = 0; l < ops::dflash2::kContextLayers; ++l) {
        layers[l] = {k_weights[l].weight, v_weights[l].weight,
                     Tensor(k_norms_d[l].span(), DType::BF16, {D}),
                     cyclic_view.layer_view(static_cast<std::uint32_t>(l), t_off)};
    }

    auto run = [&](CudaExecutionView exec) {
        ops::dflash2::context_kv_materialize(
            t_ctx, t_pos, t_cnt, layers, prof,
            ops::ContextKVMaterializeExecutionEnvelope{0, static_cast<std::uint32_t>(width)}, arena,
            exec);
    };
    if (graph) {
        capture_and_replay(run);
    } else {
        run(cuda_environment().default_execution);
        cuda_synchronize();
    }

    // Verify all written slots in layer 0 and layer 4 against independent FP64 oracle!
    int failures = 0;
    const std::size_t field_elems = std::size_t(D) * kv_layout.padded_capacity * Hkv;
    for (std::size_t l : {std::size_t{0}, std::size_t{4}}) {
        for (int b = 0; b < batch; ++b) {
            auto k_t   = state_storage.tensor(kv_layout.k, off_h[b], static_cast<std::uint32_t>(l));
            auto v_t   = state_storage.tensor(kv_layout.v, off_h[b], static_cast<std::uint32_t>(l));
            auto k_got = from_device<__nv_bfloat16>(k_t.data, field_elems);
            auto v_got = from_device<__half>(v_t.data, field_elems);
            if (counts_h[b] == 0) {
                for (std::size_t i = 0; i < field_elems; ++i) {
                    if (bf16_to_f32(k_got[i]) != 0.0f || fp16_to_f32(v_got[i]) != 0.0f) {
                        ++failures;
                        break;
                    }
                }
                continue;
            }
            for (int c = 0; c < counts_h[b]; ++c) {
                const int col            = b * width + c;
                const int pos            = pos_h[col];
                const std::uint32_t slot = static_cast<std::uint32_t>(pos) % Cap;
                for (int kvh = 0; kvh < Hkv; ++kvh) {
                    double k_raw[D], v_raw[D];
                    double sq = 0.0;
                    for (int d = 0; d < D; ++d) {
                        const int row = kvh * D + d;
                        double ka = 0.0, va = 0.0;
                        for (int h = 0; h < H; ++h) {
                            const double x = double(bf16_to_f32(ctx_h[std::size_t(col) * H + h]));
                            ka += k_weights[l].decoded[std::size_t(row) * H + h] * x;
                            va += v_weights[l].decoded[std::size_t(row) * H + h] * x;
                        }
                        k_raw[d] = ka;
                        v_raw[d] = va;
                        sq += ka * ka;
                    }
                    const double inv = 1.0 / std::sqrt(sq / double(D) + double(eps));
                    std::vector<double> k_ref(D), v_ref(D);
                    for (int i = 0; i < D / 2; ++i) {
                        const double n0  = k_raw[i] * inv * double(bf16_to_f32(k_norms_h[l][i]));
                        const double n1  = k_raw[i + D / 2] * inv *
                                          double(bf16_to_f32(k_norms_h[l][i + D / 2]));
                        const double ang = double(pos) * std::pow(double(theta), -2.0 * i / double(D));
                        k_ref[i]         = n0 * std::cos(ang) - n1 * std::sin(ang);
                        k_ref[i + D / 2] = n1 * std::cos(ang) + n0 * std::sin(ang);
                    }
                    for (int d = 0; d < D; ++d) {
                        v_ref[d] = double(fp16_to_f32(f32_to_fp16(
                            bf16_to_f32(dflash2_test::f32_to_bf16(float(v_raw[d]))))));
                    }
                    const std::size_t base = (std::size_t(kvh) * kv_layout.padded_capacity + slot) * D;
                    std::vector<__nv_bfloat16> k_slice(k_got.begin() + base, k_got.begin() + base + D);
                    failures += check_close_bf16("ctx_materialize K", k_slice, k_ref, 4e-2, 2e-2);
                    std::vector<float> v_slice(D);
                    for (int d = 0; d < D; ++d) v_slice[d] = fp16_to_f32(v_got[base + d]);
                    failures += check_close_f32("ctx_materialize V", v_slice, v_ref, 4e-2, 2e-2);
                }
            }
        }
    }
    return failures;
}

int test_feature_projection_and_hc_mean() {
    int failures = 0;
    const auto exec = cuda_environment().default_execution;

    // 1. hc_stream_mean [H=256, 4, M=8] -> [H=256, M=8]
    {
        const int H = 256, M = 8;
        auto res_h = random_bf16(std::size_t(H) * 4 * M, 8001);
        auto res_d = to_device<__nv_bfloat16>(res_h);
        auto out_d = alloc_dev(std::size_t(H) * M * sizeof(__nv_bfloat16));
        Tensor tres(res_d.span(), DType::BF16, {H, 4, M});
        Tensor tout(out_d.span(), DType::BF16, {H, M});
        ops::dflash2::hc_stream_mean(tres, tout, exec);
        cuda_synchronize();

        std::vector<double> ref(std::size_t(H) * M);
        for (int m = 0; m < M; ++m) {
            for (int h = 0; h < H; ++h) {
                double s = 0.0;
                for (int k = 0; k < 4; ++k)
                    s += double(bf16_to_f32(res_h[(std::size_t(m) * 4 + k) * H + h]));
                ref[std::size_t(m) * H + h] = s * 0.25;
            }
        }
        failures += check_close_bf16("hc_stream_mean", from_device<__nv_bfloat16>(out_d, ref.size()),
                                     ref, 1e-2, 1e-2);
    }

    // 2. capture_target_feature_slot + project_and_norm_features
    {
        const int H = 256, slots = 5, M = 8;
        auto feat_d = alloc_dev(std::size_t(H) * slots * M * sizeof(__nv_bfloat16));
        Tensor t_feat(feat_d.span(), DType::BF16, {H * slots, M});
        std::vector<__nv_bfloat16> full_h(std::size_t(H) * slots * M);
        for (int s = 0; s < slots; ++s) {
            auto h_s = random_bf16(std::size_t(H) * M, 8100 + s);
            auto d_s = to_device<__nv_bfloat16>(h_s);
            Tensor t_s(d_s.span(), DType::BF16, {H, M});
            ops::dflash2::capture_target_feature_slot(t_s, s, t_feat, exec);
            for (int m = 0; m < M; ++m)
                for (int i = 0; i < H; ++i)
                    full_h[std::size_t(m) * (H * slots) + s * H + i] = h_s[std::size_t(m) * H + i];
        }
        auto fc_w   = make_q8_weight(H, H * slots, 8200, 0.1f);
        auto norm_h = random_bf16(H, 8201, 1.0f);
        auto norm_d = to_device<__nv_bfloat16>(norm_h);
        auto out_d = alloc_dev(std::size_t(H) * M * sizeof(__nv_bfloat16));
        auto ws_d  = alloc_dev(std::size_t(H) * M * sizeof(__nv_bfloat16) * 2 + 256);
        MemoryArena arena(ws_d.span());
        Tensor t_norm(norm_d.span(), DType::BF16, {H});
        Tensor t_out(out_d.span(), DType::BF16, {H, M});
        ops::dflash2::project_and_norm_features(t_feat, fc_w.weight, t_norm, 1e-6f, t_out, arena,
                                                exec);
        cuda_synchronize();

        std::vector<double> ref(std::size_t(H) * M, 0.0);
        for (int m = 0; m < M; ++m) {
            std::vector<double> p(H, 0.0);
            double sq = 0.0;
            for (int r = 0; r < H; ++r) {
                double acc = 0.0;
                for (int k = 0; k < H * slots; ++k)
                    acc += fc_w.decoded[std::size_t(r) * (H * slots) + k] *
                           double(bf16_to_f32(full_h[std::size_t(m) * (H * slots) + k]));
                p[r] = acc;
                sq += acc * acc;
            }
            const double inv = 1.0 / std::sqrt(sq / double(H) + 1e-6);
            for (int r = 0; r < H; ++r)
                ref[std::size_t(m) * H + r] = p[r] * inv * double(bf16_to_f32(norm_h[r]));
        }
        failures += check_close_bf16("project_and_norm_features",
                                     from_device<__nv_bfloat16>(out_d, ref.size()), ref, 5e-2,
                                     2e-2);
    }

    return failures;
}

int test_context_materialize_ragged(int total_tokens, int num_seqs, QType qtype) {
    constexpr int H = 2048, D = 128, Hkv = 2;
    constexpr std::uint32_t Cap = 2048;
    constexpr float eps = 1e-6f, theta = 1e7f;

    ops::dflash2::ContextMaterializeProfile prof{H, D, Hkv, Cap, qtype, eps, theta};
    const int kv_rows = Hkv * D;

    auto ctx_h = random_bf16(std::size_t(H) * total_tokens, 7501 + total_tokens);
    std::vector<std::int32_t> pos_h(total_tokens), tok2seq_h(total_tokens);
    std::vector<std::int32_t> seq_offsets(num_seqs + 1, 0);
    std::vector<int> seq_pos_cursor(num_seqs, 0);
    for (int s = 0; s < num_seqs; ++s) seq_pos_cursor[s] = 2040 + s * 41;
    const int base_len = total_tokens / num_seqs;
    for (int s = 0; s < num_seqs; ++s) {
        seq_offsets[s + 1] = (s + 1 == num_seqs) ? total_tokens : (s + 1) * base_len;
        for (int i = seq_offsets[s]; i < seq_offsets[s + 1]; ++i) {
            tok2seq_h[i] = s;
            pos_h[i]     = seq_pos_cursor[s]++;
        }
    }

    std::vector<EncodedWeight> k_weights, v_weights;
    std::vector<std::vector<__nv_bfloat16>> k_norms_h(ops::dflash2::kContextLayers);
    std::vector<DeviceBuffer> k_norms_d;
    for (std::size_t l = 0; l < ops::dflash2::kContextLayers; ++l) {
        k_weights.push_back(make_fp8_weight(kv_rows, H, 7600 + l * 2, false, 0.1f));
        v_weights.push_back(make_fp8_weight(kv_rows, H, 7601 + l * 2, false, 0.1f));
        k_norms_h[l] = random_bf16(D, 7700 + l, 1.0f);
        k_norms_d.push_back(to_device<__nv_bfloat16>(k_norms_h[l]));
    }

    StateImageBuilder builder;
    const auto kv_layout    = plan_cyclic_kv_cache(builder, ops::dflash2::kContextLayers, Cap, Hkv,
                                                   D, KvCacheStorage::BFloat16);
    const auto state_layout = builder.finish();
    auto state_buf          = alloc_dev(state_layout.image_bytes * num_seqs);
    CUDA_CHECK(cudaMemset(state_buf.data(), 0, state_buf.size()));
    StateImageStorage state_storage(state_buf.span(), state_layout);
    CyclicKVCacheView cyclic_view(state_storage, kv_layout);

    std::vector<std::int64_t> off_h(num_seqs);
    for (int s = 0; s < num_seqs; ++s)
        off_h[s] = static_cast<std::int64_t>(s) * static_cast<std::int64_t>(state_layout.image_bytes);

    auto ctx_d     = to_device<__nv_bfloat16>(ctx_h);
    auto pos_d     = to_device<std::int32_t>(pos_h);
    auto tok2seq_d = to_device<std::int32_t>(tok2seq_h);
    auto cu_d      = to_device<std::int32_t>(seq_offsets);
    auto off_d     = to_device<std::int64_t>(off_h);
    auto ws_buf    = alloc_dev(256);
    MemoryArena arena(ws_buf.span());

    Tensor t_ctx(ctx_d.span(), DType::BF16, {H, total_tokens});
    Tensor t_pos(pos_d.span(), DType::I32, {total_tokens});
    Tensor t_tok2seq(tok2seq_d.span(), DType::I32, {total_tokens});
    Tensor t_cu(cu_d.span(), DType::I32, {num_seqs + 1});
    Tensor t_off(off_d.span(), DType::I64, {num_seqs});
    std::vector<std::int32_t> seq_lengths_h(num_seqs);
    for (int s = 0; s < num_seqs; ++s) {
        seq_lengths_h[s] = seq_offsets[s + 1] - seq_offsets[s];
    }
    auto seq_len_d = to_device<std::int32_t>(seq_lengths_h);
    Tensor t_seq_len(seq_len_d.span(), DType::I32, {num_seqs});
    ops::RaggedSequenceView ragged{t_cu, t_seq_len, t_tok2seq, seq_offsets};

    std::array<ops::dflash2::ContextLayerView, ops::dflash2::kContextLayers> layers;
    for (std::size_t l = 0; l < ops::dflash2::kContextLayers; ++l) {
        layers[l] = {k_weights[l].weight, v_weights[l].weight,
                     Tensor(k_norms_d[l].span(), DType::BF16, {D}),
                     cyclic_view.layer_view(static_cast<std::uint32_t>(l), t_off)};
    }

    ops::dflash2::context_kv_materialize(t_ctx, ragged, t_pos, layers, prof, arena,
                                         cuda_environment().default_execution);
    cuda_synchronize();

    int failures                  = 0;
    const std::size_t field_elems = std::size_t(D) * kv_layout.padded_capacity * Hkv;
    for (std::size_t l : {std::size_t{0}, std::size_t{4}}) {
        std::vector<std::vector<__nv_bfloat16>> k_gots(num_seqs);
        std::vector<std::vector<__half>> v_gots(num_seqs);
        for (int s = 0; s < num_seqs; ++s) {
            auto k_t = state_storage.tensor(kv_layout.k, off_h[s], static_cast<std::uint32_t>(l));
            auto v_t = state_storage.tensor(kv_layout.v, off_h[s], static_cast<std::uint32_t>(l));
            k_gots[s] = from_device<__nv_bfloat16>(k_t.data, field_elems);
            v_gots[s] = from_device<__half>(v_t.data, field_elems);
        }
        // Check first, middle, and last tokens across chunks!
        for (int tok : {0, 1, 63, 64, 65, total_tokens - 1}) {
            if (tok >= total_tokens) continue;
            const int s              = tok2seq_h[tok];
            const int pos            = pos_h[tok];
            const std::uint32_t slot = static_cast<std::uint32_t>(pos) % Cap;
            for (int kvh = 0; kvh < Hkv; ++kvh) {
                double k_raw[D], v_raw[D];
                double sq = 0.0;
                for (int d = 0; d < D; ++d) {
                    const int row = kvh * D + d;
                    double ka = 0.0, va = 0.0;
                    for (int h = 0; h < H; ++h) {
                        const double x = double(bf16_to_f32(ctx_h[std::size_t(tok) * H + h]));
                        ka += k_weights[l].decoded[std::size_t(row) * H + h] * x;
                        va += v_weights[l].decoded[std::size_t(row) * H + h] * x;
                    }
                    k_raw[d] = ka;
                    v_raw[d] = va;
                    sq += ka * ka;
                }
                const double inv = 1.0 / std::sqrt(sq / double(D) + double(eps));
                std::vector<double> k_ref(D), v_ref(D);
                for (int i = 0; i < D / 2; ++i) {
                    const double n0 = k_raw[i] * inv * double(bf16_to_f32(k_norms_h[l][i]));
                    const double n1 =
                        k_raw[i + D / 2] * inv * double(bf16_to_f32(k_norms_h[l][i + D / 2]));
                    const double ang = double(pos) * std::pow(double(theta), -2.0 * i / double(D));
                    k_ref[i]         = n0 * std::cos(ang) - n1 * std::sin(ang);
                    k_ref[i + D / 2] = n1 * std::cos(ang) + n0 * std::sin(ang);
                }
                for (int d = 0; d < D; ++d) {
                    v_ref[d] = double(fp16_to_f32(f32_to_fp16(
                        bf16_to_f32(dflash2_test::f32_to_bf16(float(v_raw[d]))))));
                }
                const std::size_t base = (std::size_t(kvh) * kv_layout.padded_capacity + slot) * D;
                std::vector<__nv_bfloat16> k_slice(k_gots[s].begin() + base,
                                                   k_gots[s].begin() + base + D);
                failures += check_close_bf16("ctx_materialize_ragged K", k_slice, k_ref, 4e-2, 2e-2);
                std::vector<float> v_slice(D);
                for (int d = 0; d < D; ++d) v_slice[d] = fp16_to_f32(v_gots[s][base + d]);
                failures += check_close_f32("ctx_materialize_ragged V", v_slice, v_ref, 4e-2, 2e-2);
            }
        }
    }
    return failures;
}

} // namespace

int main() {
    try {
        int failures = 0;
        failures += test_context_materialize_batched(1, 8, QType::Q8_G32_FP16, false);
        failures += test_context_materialize_batched(3, 8, QType::FP8_E4M3FN_ROW_BF16, false);
        failures += test_context_materialize_batched(2, 8, QType::BF16, true);
        failures += test_context_materialize_batched(8, 8, QType::FP8_E4M3FN_ROW_BF16, true);
        failures += test_context_materialize_batched(8, 16, QType::FP8_E4M3FN_ROW_BF16, false);
        failures += test_context_materialize_ragged(137, 3, QType::FP8_E4M3FN_ROW_BF16);
        failures += test_feature_projection_and_hc_mean();

        if (failures == 0) std::cout << "PASS: ninfer_dflash2_context_test\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: uncaught exception: " << e.what() << '\n';
        return 1;
    }
}
