#include "ninfer/ops/dflash2_conv.h"
#include "ops/dflash2/test_dflash2_helpers.h"

#include <cmath>
#include <iostream>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::dflash2_test;

namespace {

int test_rmsnorm_conv_prepare(int hidden, int width, int batch, bool graph) {
    const int groups = hidden / 16;
    const int tokens = width * batch;
    const float eps  = 1e-6f;

    auto res_h  = random_bf16(std::size_t(hidden) * tokens, 101 + width * 7 + batch);
    auto norm_h = random_bf16(hidden, 202, 1.0f);
    auto base_h = random_bf16(std::size_t(hidden) * 4, 303, 0.5f);
    auto proj_w = make_bf16_weight(4 * groups, hidden, 404, 0.1f);

    // Independent FP64 oracle
    std::vector<double> n_ref(std::size_t(hidden) * tokens);
    for (int col = 0; col < tokens; ++col) {
        double sq = 0.0;
        for (int h = 0; h < hidden; ++h) {
            const double v = double(bf16_to_f32(res_h[std::size_t(col) * hidden + h]));
            sq += v * v;
        }
        const double inv = 1.0 / std::sqrt(sq / double(hidden) + double(eps));
        for (int h = 0; h < hidden; ++h) {
            const double v = double(bf16_to_f32(res_h[std::size_t(col) * hidden + h]));
            const double w = double(bf16_to_f32(norm_h[h]));
            n_ref[std::size_t(col) * hidden + h] = v * inv * w;
        }
    }
    std::vector<double> delta_ref(std::size_t(4 * groups) * tokens, 0.0);
    for (int col = 0; col < tokens; ++col) {
        for (int r = 0; r < 4 * groups; ++r) {
            double acc = 0.0;
            for (int h = 0; h < hidden; ++h) {
                acc += proj_w.decoded[std::size_t(r) * hidden + h] *
                       n_ref[std::size_t(col) * hidden + h];
            }
            delta_ref[std::size_t(col) * (4 * groups) + r] = acc;
        }
    }
    std::vector<double> prep_ref(std::size_t(hidden) * tokens, 0.0);
    std::vector<double> fdelta_ref(std::size_t(2 * groups) * tokens, 0.0);
    for (int b = 0; b < batch; ++b) {
        for (int i = 0; i < width; ++i) {
            const int col = b * width + i;
            for (int g = 0; g < groups; ++g) {
                fdelta_ref[std::size_t(col) * (2 * groups) + g] =
                    delta_ref[std::size_t(col) * (4 * groups) + 2 * groups + g];
                fdelta_ref[std::size_t(col) * (2 * groups) + groups + g] =
                    delta_ref[std::size_t(col) * (4 * groups) + 3 * groups + g];
                const double d0 = delta_ref[std::size_t(col) * (4 * groups) + g];
                const double d1 = delta_ref[std::size_t(col) * (4 * groups) + groups + g];
                for (int j = 0; j < 16; ++j) {
                    const int h = 16 * g + j;
                    const double b0 = double(bf16_to_f32(base_h[h]));
                    const double b1 = double(bf16_to_f32(base_h[hidden + h]));
                    double y = (b0 + d0) * n_ref[std::size_t(col) * hidden + h];
                    if (i > 0) y += (b1 + d1) * n_ref[std::size_t(col - 1) * hidden + h];
                    prep_ref[std::size_t(col) * hidden + h] = y;
                }
            }
        }
    }

    auto res_d    = to_device<__nv_bfloat16>(res_h);
    auto norm_d   = to_device<__nv_bfloat16>(norm_h);
    auto base_d   = to_device<__nv_bfloat16>(base_h);
    auto prep_d   = alloc_dev(res_d.size());
    auto fdelta_d = alloc_dev(std::size_t(2 * groups) * tokens * sizeof(__nv_bfloat16));
    const auto ws_bytes = ops::dflash2::rmsnorm_conv_prepare_workspace_capacity_bytes(
        hidden, width, width, batch, batch);
    auto ws_buf = alloc_dev(std::max<std::size_t>(ws_bytes, 256));
    MemoryArena arena(ws_buf.span());

    Tensor t_res(res_d.span(), DType::BF16, {hidden, width, batch});
    Tensor t_norm(norm_d.span(), DType::BF16, {hidden});
    Tensor t_base(base_d.span(), DType::BF16, {hidden, 2, 2});
    Tensor t_prep(prep_d.span(), DType::BF16, {hidden, width, batch});
    Tensor t_fd(fdelta_d.span(), DType::BF16, {groups, 2, width, batch});

    auto run = [&](CudaExecutionView exec) {
        ops::dflash2::rmsnorm_conv_prepare(t_res, t_norm, eps, t_base, proj_w.weight, t_prep, t_fd,
                                           arena, exec);
    };
    if (graph) {
        capture_and_replay(run);
    } else {
        run(cuda_environment().default_execution);
        cuda_synchronize();
    }

    const std::string tag = "rmsnorm_conv_prepare H=" + std::to_string(hidden) +
                            " W=" + std::to_string(width) + " B=" + std::to_string(batch) +
                            (graph ? " [graph]" : "");
    int failures = 0;
    failures += check_close_bf16(tag + " prepared",
                                 from_device<__nv_bfloat16>(prep_d, prep_ref.size()), prep_ref,
                                 4e-2, 2e-2);
    failures += check_close_bf16(tag + " finish_delta",
                                 from_device<__nv_bfloat16>(fdelta_d, fdelta_ref.size()),
                                 fdelta_ref, 4e-2, 2e-2);
    return failures;
}

int test_linear_conv_finish_add(int hidden, int cols_k, int width, int batch, QType qtype,
                                bool graph) {
    const int groups = hidden / 16;
    const int tokens = width * batch;

    auto x_h    = random_bf16(std::size_t(cols_k) * tokens, 501 + width + batch * 13);
    auto base_h = random_bf16(std::size_t(hidden) * 4, 601, 0.5f);
    auto fd_h   = random_bf16(std::size_t(2 * groups) * tokens, 701, 0.25f);
    auto res_h  = random_bf16(std::size_t(hidden) * tokens, 801, 0.5f);

    EncodedWeight w = (qtype == QType::Q8_G32_FP16)
                          ? make_q8_weight(hidden, cols_k, 901, 0.1f)
                          : (qtype == QType::FP8_E4M3FN_ROW_BF16
                                 ? make_fp8_weight(hidden, cols_k, 901, false, 0.1f)
                                 : make_bf16_weight(hidden, cols_k, 901, 0.1f));

    // Independent FP64 oracle
    std::vector<double> z_ref(std::size_t(hidden) * tokens, 0.0);
    for (int col = 0; col < tokens; ++col) {
        for (int r = 0; r < hidden; ++r) {
            double acc = 0.0;
            for (int k = 0; k < cols_k; ++k) {
                acc += w.decoded[std::size_t(r) * cols_k + k] *
                       double(bf16_to_f32(x_h[std::size_t(col) * cols_k + k]));
            }
            z_ref[std::size_t(col) * hidden + r] = acc;
        }
    }
    std::vector<double> out_ref(std::size_t(hidden) * tokens, 0.0);
    for (int b = 0; b < batch; ++b) {
        for (int i = 0; i < width; ++i) {
            const int col = b * width + i;
            for (int h = 0; h < hidden; ++h) {
                const int g     = h / 16;
                const double b0 = double(bf16_to_f32(base_h[2 * hidden + h]));
                const double b1 = double(bf16_to_f32(base_h[3 * hidden + h]));
                const double d0 = double(bf16_to_f32(fd_h[std::size_t(col) * (2 * groups) + g]));
                const double d1 =
                    double(bf16_to_f32(fd_h[std::size_t(col) * (2 * groups) + groups + g]));
                double acc = double(bf16_to_f32(res_h[std::size_t(col) * hidden + h])) +
                             (b0 + d0) * z_ref[std::size_t(col) * hidden + h];
                if (i > 0) acc += (b1 + d1) * z_ref[std::size_t(col - 1) * hidden + h];
                out_ref[std::size_t(col) * hidden + h] = acc;
            }
        }
    }

    auto x_d    = to_device<__nv_bfloat16>(x_h);
    auto base_d = to_device<__nv_bfloat16>(base_h);
    auto fd_d   = to_device<__nv_bfloat16>(fd_h);
    auto res_d  = to_device<__nv_bfloat16>(res_h);
    auto ws_buf = alloc_dev(256);
    MemoryArena arena(ws_buf.span());

    Tensor t_x(x_d.span(), DType::BF16, {cols_k, width, batch});
    Tensor t_base(base_d.span(), DType::BF16, {hidden, 2, 2});
    Tensor t_fd(fd_d.span(), DType::BF16, {groups, 2, width, batch});
    Tensor t_res(res_d.span(), DType::BF16, {hidden, width, batch});

    auto run = [&](CudaExecutionView exec) {
        ops::dflash2::linear_conv_finish_residual_add(t_x, w.weight, t_base, t_fd, t_res, arena,
                                                      exec);
    };
    if (graph) {
        // Re-upload initial residual before replay so in-place add runs cleanly once.
        CUDA_CHECK(cudaMemcpy(res_d.data(), res_h.data(), res_d.size(), cudaMemcpyHostToDevice));
        capture_and_replay(run);
    } else {
        run(cuda_environment().default_execution);
        cuda_synchronize();
    }

    const std::string tag = "linear_conv_finish_add H=" + std::to_string(hidden) +
                            " C=" + std::to_string(cols_k) + " W=" + std::to_string(width) +
                            " B=" + std::to_string(batch) +
                            " Q=" + std::to_string(static_cast<int>(qtype));
    return check_close_bf16(tag, from_device<__nv_bfloat16>(res_d, out_ref.size()), out_ref, 5e-2,
                            2e-2);
}

int test_qkv_swiglu_rope_and_pack_tail() {
    int failures = 0;
    const int h = 256, hq = 16, hkv = 2, d = 128, inter = 128, w = 8, b = 2;
    const int tokens = w * b;
    const auto exec  = cuda_environment().default_execution;

    // 1. linear_qkv_split (Q8)
    {
        const int q_rows = hq * d, kv_rows = hkv * d;
        auto x_h = random_bf16(std::size_t(h) * tokens, 1111);
        auto w_q = make_q8_weight(q_rows + 2 * kv_rows, h, 1112, 0.15f);
        auto x_d = to_device<__nv_bfloat16>(x_h);
        auto q_d = alloc_dev(std::size_t(q_rows) * tokens * sizeof(__nv_bfloat16));
        auto k_d = alloc_dev(std::size_t(kv_rows) * tokens * sizeof(__nv_bfloat16));
        auto v_d = alloc_dev(std::size_t(kv_rows) * tokens * sizeof(__nv_bfloat16));
        Tensor tx(x_d.span(), DType::BF16, {h, tokens});
        Tensor tq(q_d.span(), DType::BF16, {q_rows, tokens});
        Tensor tk(k_d.span(), DType::BF16, {kv_rows, tokens});
        Tensor tv(v_d.span(), DType::BF16, {kv_rows, tokens});
        ops::dflash2::linear_qkv_split(tx, w_q.weight, tq, tk, tv, exec);
        cuda_synchronize();

        std::vector<double> q_ref(std::size_t(q_rows) * tokens, 0.0);
        for (int col = 0; col < tokens; ++col) {
            for (int r = 0; r < q_rows; ++r) {
                double acc = 0.0;
                for (int k = 0; k < h; ++k)
                    acc += w_q.decoded[std::size_t(r) * h + k] *
                           double(bf16_to_f32(x_h[std::size_t(col) * h + k]));
                q_ref[std::size_t(col) * q_rows + r] = acc;
            }
        }
        failures += check_close_bf16("linear_qkv_split Q",
                                     from_device<__nv_bfloat16>(q_d, q_ref.size()), q_ref, 4e-2,
                                     2e-2);
    }

    // 2. linear_swiglu (FP8)
    {
        auto x_h = random_bf16(std::size_t(h) * tokens, 1211);
        auto w_f = make_fp8_weight(2 * inter, h, 1212, false, 0.15f);
        auto x_d = to_device<__nv_bfloat16>(x_h);
        auto out_d = alloc_dev(std::size_t(inter) * tokens * sizeof(__nv_bfloat16));
        Tensor tx(x_d.span(), DType::BF16, {h, tokens});
        Tensor to(out_d.span(), DType::BF16, {inter, tokens});
        ops::dflash2::linear_swiglu(tx, w_f.weight, to, exec);
        cuda_synchronize();

        std::vector<double> out_ref(std::size_t(inter) * tokens, 0.0);
        for (int col = 0; col < tokens; ++col) {
            for (int r = 0; r < inter; ++r) {
                double g = 0.0, u = 0.0;
                for (int k = 0; k < h; ++k) {
                    const double xv = double(bf16_to_f32(x_h[std::size_t(col) * h + k]));
                    g += w_f.decoded[std::size_t(r) * h + k] * xv;
                    u += w_f.decoded[std::size_t(inter + r) * h + k] * xv;
                }
                out_ref[std::size_t(col) * inter + r] = (g / (1.0 + std::exp(-g))) * u;
            }
        }
        failures += check_close_bf16("linear_swiglu FP8",
                                     from_device<__nv_bfloat16>(out_d, out_ref.size()), out_ref,
                                     4e-2, 2e-2);
    }

    // 3. rmsnorm_rope_qk (Hq=16, Hkv=2, D=128)
    {
        auto q_h  = random_bf16(std::size_t(d) * hq * tokens, 1311);
        auto k_h  = random_bf16(std::size_t(d) * hkv * tokens, 1312);
        auto qn_h = random_bf16(d, 1313, 1.0f);
        auto kn_h = random_bf16(d, 1314, 1.0f);
        std::vector<std::int32_t> pos_h(tokens);
        for (int i = 0; i < tokens; ++i) pos_h[i] = 100 + i;

        auto q_d   = to_device<__nv_bfloat16>(q_h);
        auto k_d   = to_device<__nv_bfloat16>(k_h);
        auto qn_d  = to_device<__nv_bfloat16>(qn_h);
        auto kn_d  = to_device<__nv_bfloat16>(kn_h);
        auto pos_d = to_device<std::int32_t>(pos_h);

        Tensor tq(q_d.span(), DType::BF16, {d, hq, w, b});
        Tensor tk(k_d.span(), DType::BF16, {d, hkv, w, b});
        Tensor tqn(qn_d.span(), DType::BF16, {d});
        Tensor tkn(kn_d.span(), DType::BF16, {d});
        Tensor tp(pos_d.span(), DType::I32, {w, b});
        ops::dflash2::rmsnorm_rope_qk(tp, tqn, tkn, 1e-6f, 1e7f, tq, tk, exec);
        cuda_synchronize();

        std::vector<double> k_ref(k_h.size(), 0.0);
        for (int col = 0; col < tokens; ++col) {
            for (int head = 0; head < hkv; ++head) {
                const std::size_t base = (std::size_t(col) * hkv + head) * d;
                double sq              = 0.0;
                for (int i = 0; i < d; ++i) {
                    const double v = double(bf16_to_f32(k_h[base + i]));
                    sq += v * v;
                }
                const double inv = 1.0 / std::sqrt(sq / double(d) + 1e-6);
                for (int i = 0; i < d / 2; ++i) {
                    const double n0 =
                        double(bf16_to_f32(k_h[base + i])) * inv * double(bf16_to_f32(kn_h[i]));
                    const double n1 = double(bf16_to_f32(k_h[base + i + d / 2])) * inv *
                                      double(bf16_to_f32(kn_h[i + d / 2]));
                    const double ang = double(pos_h[col]) * std::pow(1e7, -2.0 * i / double(d));
                    k_ref[base + i]         = n0 * std::cos(ang) - n1 * std::sin(ang);
                    k_ref[base + i + d / 2] = n1 * std::cos(ang) + n0 * std::sin(ang);
                }
            }
        }
        failures += check_close_bf16("rmsnorm_rope_qk K",
                                     from_device<__nv_bfloat16>(k_d, k_ref.size()), k_ref, 3e-2,
                                     2e-2);
    }

    // 4. rmsnorm_pack_tail
    {
        auto res_h  = random_bf16(std::size_t(h) * tokens, 1411);
        auto norm_h = random_bf16(h, 1412, 1.0f);
        auto res_d  = to_device<__nv_bfloat16>(res_h);
        auto norm_d = to_device<__nv_bfloat16>(norm_h);
        auto out_d = alloc_dev(std::size_t(h) * (w - 1) * b * sizeof(__nv_bfloat16));
        Tensor tres(res_d.span(), DType::BF16, {h, w, b});
        Tensor tnorm(norm_d.span(), DType::BF16, {h});
        Tensor tout(out_d.span(), DType::BF16, {h, (w - 1) * b});
        ops::dflash2::rmsnorm_pack_tail(tres, tnorm, 1e-6f, tout, exec);
        cuda_synchronize();

        std::vector<double> out_ref(std::size_t(h) * (w - 1) * b, 0.0);
        for (int bi = 0; bi < b; ++bi) {
            for (int s = 0; s < w - 1; ++s) {
                const int in_col  = bi * w + (s + 1);
                const int out_col = bi * (w - 1) + s;
                double sq         = 0.0;
                for (int i = 0; i < h; ++i) {
                    const double v = double(bf16_to_f32(res_h[std::size_t(in_col) * h + i]));
                    sq += v * v;
                }
                const double inv = 1.0 / std::sqrt(sq / double(h) + 1e-6);
                for (int i = 0; i < h; ++i) {
                    out_ref[std::size_t(out_col) * h + i] =
                        double(bf16_to_f32(res_h[std::size_t(in_col) * h + i])) * inv *
                        double(bf16_to_f32(norm_h[i]));
                }
            }
        }
        failures += check_close_bf16("rmsnorm_pack_tail",
                                     from_device<__nv_bfloat16>(out_d, out_ref.size()), out_ref,
                                     2e-2, 2e-2);
    }

    return failures;
}

} // namespace

int main() {
    int failures = 0;
    // Production Qwen4-35B-A3B-Dflash2 geometry (H=2048, W=8, B=1/8, W=16)
    failures += test_rmsnorm_conv_prepare(2048, 8, 1, false);
    failures += test_rmsnorm_conv_prepare(2048, 8, 8, false);
    failures += test_rmsnorm_conv_prepare(2048, 16, 2, false);
    failures += test_rmsnorm_conv_prepare(2048, 8, 1, true); // CUDA Graph replay

    // Fused linear + output conv + residual add across Q8, FP8, BF16 and W<=8 & W=16
    failures += test_linear_conv_finish_add(2048, 2048, 8, 1, QType::Q8_G32_FP16, false);
    failures += test_linear_conv_finish_add(2048, 6144, 8, 1, QType::Q8_G32_FP16, false);
    failures += test_linear_conv_finish_add(2048, 2048, 8, 8, QType::FP8_E4M3FN_ROW_BF16, false);
    failures += test_linear_conv_finish_add(256, 512, 8, 3, QType::Q8_G32_FP16, false);
    failures += test_linear_conv_finish_add(256, 512, 8, 10, QType::FP8_E4M3FN_ROW_BF16, false);
    failures += test_linear_conv_finish_add(2048, 2048, 16, 2, QType::BF16, false);
    failures += test_linear_conv_finish_add(2048, 2048, 8, 1, QType::Q8_G32_FP16, true);

    failures += test_qkv_swiglu_rope_and_pack_tail();

    // Production sliced-K / ColTiles=8 oracle check for linear_qkv_split & linear_swiglu (B=8, cols_k=512)
    {
        const int h = 512, hq = 8, hkv = 2, d = 64, inter = 128, w = 8, b = 8;
        const int tokens = w * b;
        const auto exec  = cuda_environment().default_execution;

        const int q_rows = hq * d, kv_rows = hkv * d;
        auto x_h = random_bf16(std::size_t(h) * tokens, 2111);
        auto w_q = make_fp8_weight(q_rows + 2 * kv_rows, h, 2112, false, 0.1f);
        auto x_d = to_device<__nv_bfloat16>(x_h);
        auto q_d = alloc_dev(std::size_t(q_rows) * tokens * sizeof(__nv_bfloat16));
        auto k_d = alloc_dev(std::size_t(kv_rows) * tokens * sizeof(__nv_bfloat16));
        auto v_d = alloc_dev(std::size_t(kv_rows) * tokens * sizeof(__nv_bfloat16));
        Tensor tx(x_d.span(), DType::BF16, {h, tokens});
        Tensor tq(q_d.span(), DType::BF16, {q_rows, tokens});
        Tensor tk(k_d.span(), DType::BF16, {kv_rows, tokens});
        Tensor tv(v_d.span(), DType::BF16, {kv_rows, tokens});
        ops::dflash2::linear_qkv_split(tx, w_q.weight, tq, tk, tv, exec);
        cuda_synchronize();

        std::vector<double> v_ref(std::size_t(kv_rows) * tokens, 0.0);
        for (int col = 0; col < tokens; ++col) {
            for (int r = 0; r < kv_rows; ++r) {
                double acc = 0.0;
                for (int k = 0; k < h; ++k)
                    acc += w_q.decoded[std::size_t(q_rows + kv_rows + r) * h + k] *
                           double(bf16_to_f32(x_h[std::size_t(col) * h + k]));
                v_ref[std::size_t(col) * kv_rows + r] = acc;
            }
        }
        failures += check_close_bf16("linear_qkv_split B=8 FP8 V",
                                     from_device<__nv_bfloat16>(v_d, v_ref.size()), v_ref, 4e-2,
                                     2e-2);

        auto w_s   = make_q8_weight(2 * inter, h, 2212, 0.1f);
        auto out_d = alloc_dev(std::size_t(inter) * tokens * sizeof(__nv_bfloat16));
        Tensor to(out_d.span(), DType::BF16, {inter, tokens});
        ops::dflash2::linear_swiglu(tx, w_s.weight, to, exec);
        cuda_synchronize();

        std::vector<double> s_ref(std::size_t(inter) * tokens, 0.0);
        for (int col = 0; col < tokens; ++col) {
            for (int r = 0; r < inter; ++r) {
                double g = 0.0, u = 0.0;
                for (int k = 0; k < h; ++k) {
                    const double xv = double(bf16_to_f32(x_h[std::size_t(col) * h + k]));
                    g += w_s.decoded[std::size_t(r) * h + k] * xv;
                    u += w_s.decoded[std::size_t(inter + r) * h + k] * xv;
                }
                s_ref[std::size_t(col) * inter + r] = (g / (1.0 + std::exp(-g))) * u;
            }
        }
        failures += check_close_bf16("linear_swiglu B=8 Q8",
                                     from_device<__nv_bfloat16>(out_d, s_ref.size()), s_ref, 4e-2,
                                     2e-2);
    }

    // Regression tests for non-multiple-of-8 tokens (tokens=7, selector_proj geometry) + odd-group Q8 scale alignment
    {
        const auto exec = cuda_environment().default_execution;
        for (int qi = 0; qi < 3; ++qi) {
            const int rows = 256, cols_k = 576, tokens = 7; // cols_k/32 = 18 (odd per-warp slices + tokens%8!=0)
            auto x_h = random_bf16(std::size_t(cols_k) * tokens, 3100 + qi);
            auto w   = (qi == 0) ? make_fp8_weight(rows, cols_k, 3200 + qi, false, 0.1f)
                       : (qi == 1) ? make_q8_weight(rows, cols_k, 3200 + qi, 0.1f)
                                   : make_bf16_weight(rows, cols_k, 3200 + qi, 0.1f);
            auto x_d = to_device<__nv_bfloat16>(x_h);
            auto y_d = alloc_dev(std::size_t(rows) * tokens * sizeof(__nv_bfloat16));
            Tensor tx(x_d.span(), DType::BF16, {cols_k, tokens});
            Tensor ty(y_d.span(), DType::BF16, {rows, tokens});
            ops::dflash2::linear_proj(tx, w.weight, ty, exec);
            cuda_synchronize();

            std::vector<double> ref(std::size_t(rows) * tokens, 0.0);
            for (int col = 0; col < tokens; ++col) {
                for (int r = 0; r < rows; ++r) {
                    double acc = 0.0;
                    for (int k = 0; k < cols_k; ++k)
                        acc += w.decoded[std::size_t(r) * cols_k + k] *
                               double(bf16_to_f32(x_h[std::size_t(col) * cols_k + k]));
                    ref[std::size_t(col) * rows + r] = acc;
                }
            }
            failures += check_close_bf16("linear_proj tokens=7 q=" + std::to_string(qi),
                                         from_device<__nv_bfloat16>(y_d, ref.size()), ref, 4e-2,
                                         2e-2);
        }
    }

    // Adaptive W=4 and 256-CTA Cluster=2 conv_finish + split-warp SwiGLU (M=32/64) FP64 oracle tests
    failures += test_linear_conv_finish_add(2048, 2048, 8, 1, QType::FP8_E4M3FN_ROW_BF16, false);
    failures += test_linear_conv_finish_add(2048, 2048, 8, 8, QType::FP8_E4M3FN_ROW_BF16, true);
    failures += test_linear_conv_finish_add(2048, 2048, 4, 8, QType::FP8_E4M3FN_ROW_BF16, true);
    failures += test_linear_conv_finish_add(2048, 2048, 4, 3, QType::Q8_G32_FP16, false);

    if (failures == 0) std::cout << "PASS: ninfer_dflash2_conv_test\n";
    return failures == 0 ? 0 : 1;
}
