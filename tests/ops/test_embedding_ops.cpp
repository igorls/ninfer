#include "ninfer/ops/bidirectional_attention.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/gelu.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_geglu.h"
#include "ninfer/ops/pooling.h"
#include "ninfer/ops/ragged.h"
#include "ninfer/ops/residual_add_rmsnorm.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rmsnorm_rope.h"

#include "core/buffer.h"
#include "core/weight.h"
#include "cuda_fixture.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr double kSqrt512    = 22.627416997969522;
constexpr double kInvSqrt512 = 0.04419417382415922;
constexpr float kRmsEps      = 1.0e-6f;
constexpr float kL2Eps       = 1.0e-12f;

struct ErrorSummary {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double rel_l2  = 0.0;
};

ErrorSummary compute_summary(const std::vector<double>& got, const std::vector<double>& ref) {
    ErrorSummary s{};
    double err_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double diff = std::abs(got[i] - ref[i]);
        s.max_abs         = std::max(s.max_abs, diff);
        if (std::abs(ref[i]) > 1e-6) {
            s.max_rel = std::max(s.max_rel, diff / std::abs(ref[i]));
        }
        err_sq += diff * diff;
        ref_sq += ref[i] * ref[i];
    }
    s.rel_l2 = ref_sq > 0.0 ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
    return s;
}

Weight make_bf16_weight(const DeviceBuffer& buf, std::int32_t rows, std::int32_t cols) {
    Weight w{};
    w.qtype          = QType::BF16;
    w.layout         = QuantLayout::Contiguous;
    w.ndim           = 2;
    w.shape[0]       = rows;
    w.shape[1]       = cols;
    w.padded_shape[0]= rows;
    w.padded_shape[1]= cols;
    w.n              = rows;
    w.k              = cols;
    w.device         = buf.device();
    w.payload        = buf.data();
    w.payload_bytes  = buf.size();
    w.qdata          = buf.data();
    return w;
}

double gelu_oracle(double z, ops::GeluMode mode) {
    if (mode == ops::GeluMode::Exact) {
        return 0.5 * z * (1.0 + std::erf(z / std::sqrt(2.0)));
    }
    constexpr double kSqrt2OverPi = 0.79788456080286535587989211986876;
    return 0.5 * z * (1.0 + std::tanh(kSqrt2OverPi * (z + 0.044715 * z * z * z)));
}

// ============================================================================
// 1. Scaled Embedding
// ============================================================================
int test_scaled_embedding() {
    int failures      = 0;
    auto exec         = cuda_environment().default_execution;
    auto dev          = exec.device();
    double worst_rel  = 0.0;
    double worst_abs  = 0.0;

    auto run = [&](const char* label, std::int32_t vocab, std::int32_t d, std::int32_t t,
                   float scale, std::uint32_t seed) {
        std::vector<float> table_h(static_cast<std::size_t>(vocab) * d);
        fill_uniform(table_h, seed, -0.25f, 0.25f);
        round_to_bf16(table_h);

        std::mt19937 rng(seed + 17);
        std::uniform_int_distribution<std::int32_t> id_dist(0, vocab - 1);
        std::vector<std::int32_t> ids_h(t);
        for (auto& id : ids_h) id = id_dist(rng);

        std::vector<double> ref(static_cast<std::size_t>(t) * d);
        for (std::int32_t ti = 0; ti < t; ++ti) {
            for (std::int32_t di = 0; di < d; ++di) {
                ref[static_cast<std::size_t>(ti) * d + di] =
                    static_cast<double>(table_h[static_cast<std::size_t>(ids_h[ti]) * d + di]) *
                    static_cast<double>(scale);
            }
        }

        DeviceBuffer d_table = to_device_bf16(table_h);
        DeviceBuffer d_ids   = to_device(ids_h);
        GuardedDeviceBuffer d_out(static_cast<std::size_t>(t) * d * 2);

        Weight w = make_bf16_weight(d_table, vocab, d);
        Tensor ids_t(d_ids.span(), DType::I32, {t});
        Tensor out_t(d_out.span(), DType::BF16, {d, t});

        ops::embedding(ids_t, w, scale, out_t, exec);
        cuda_synchronize();

        const auto got = from_device_bf16(d_out.data(), ref.size());
        const auto s   = compute_summary(got, ref);
        worst_rel      = std::max(worst_rel, s.max_rel);
        worst_abs      = std::max(worst_abs, s.max_abs);
        failures += verify_pointwise(label, got, ref, {1e-5, 4.1e-3});
        failures += d_out.verify_guards(label);
    };

    run("scaled_embedding D=512 T=1", 1024, 512, 1, static_cast<float>(kSqrt512), 101u);
    run("scaled_embedding D=512 T=32", 1024, 512, 32, static_cast<float>(kSqrt512), 102u);
    run("scaled_embedding D=512 T=64", 1024, 512, 64, static_cast<float>(kSqrt512), 103u);
    run("scaled_embedding D=512 T=513", 1024, 512, 513, static_cast<float>(kSqrt512), 104u);
    run("scaled_embedding D=509 T=17 scalar", 256, 509, 17, static_cast<float>(kSqrt512), 105u);

    std::cout << "[scaled_embedding] failures=" << failures << " worst_abs=" << worst_abs
              << " worst_rel=" << worst_rel << "\n";
    return failures;
}

// ============================================================================
// 2. Pre-scaled RMSNorm (in-place + disjoint) & Fast D=512 Plain RMSNorm
// ============================================================================
int test_rmsnorm_variants() {
    int failures     = 0;
    auto exec        = cuda_environment().default_execution;
    double worst_l2  = 0.0;
    double worst_rel = 0.0;

    auto run_prescaled = [&](const char* label, std::int32_t d, std::int32_t rows, float scale,
                             bool unit_offset, bool inplace, float w_max, std::uint32_t seed) {
        const std::size_t n = static_cast<std::size_t>(d) * rows;
        std::vector<float> x_h(n), w_h(d);
        fill_uniform(x_h, seed, -3.0f, 3.0f);
        fill_uniform(w_h, seed + 1, -w_max, w_max);
        // Inject exact large GemmaEmbedding2 weights (87.5 and 52.75) to test FP32 accumulation
        if (d >= 4) {
            w_h[0] = 87.5f;
            w_h[1] = -87.5f;
            w_h[2] = 52.75f;
            w_h[3] = 0.0625f;
        }
        round_to_bf16(x_h);
        round_to_bf16(w_h);

        std::vector<double> ref(n);
        for (std::int32_t r = 0; r < rows; ++r) {
            double sq = 0.0;
            for (std::int32_t i = 0; i < d; ++i) {
                const double s =
                    static_cast<double>(x_h[static_cast<std::size_t>(r) * d + i]) *
                    static_cast<double>(scale);
                sq += s * s;
            }
            const double inv = 1.0 / std::sqrt(sq / static_cast<double>(d) + kRmsEps);
            for (std::int32_t i = 0; i < d; ++i) {
                const double s =
                    static_cast<double>(x_h[static_cast<std::size_t>(r) * d + i]) *
                    static_cast<double>(scale);
                const double g =
                    unit_offset ? (1.0 + static_cast<double>(w_h[i])) : static_cast<double>(w_h[i]);
                ref[static_cast<std::size_t>(r) * d + i] = s * inv * g;
            }
        }

        const auto x_bits = bf16_words(x_h);
        GuardedDeviceBuffer d_x(x_bits.size() * 2);
        d_x.copy_from_host(x_bits.data(), d_x.bytes());
        DeviceBuffer d_w = to_device_bf16(w_h);
        GuardedDeviceBuffer d_out(inplace ? 16 : x_bits.size() * 2);

        Tensor x_t(d_x.span(), DType::BF16, {d, rows});
        Tensor w_t(d_w.span(), DType::BF16, {d});
        Tensor out_t = inplace ? Tensor(d_x.span(), DType::BF16, {d, rows})
                               : Tensor(d_out.span(), DType::BF16, {d, rows});

        ops::rmsnorm(x_t, w_t, kRmsEps, unit_offset, scale, out_t, exec);
        cuda_synchronize();

        const auto got = from_device_bf16(out_t.data, n);
        const auto s   = compute_summary(got, ref);
        worst_l2       = std::max(worst_l2, s.rel_l2);
        worst_rel      = std::max(worst_rel, s.max_rel);
        failures += verify_pointwise(label, got, ref, {1e-4, 4.5e-3});
        failures += d_x.verify_guards(label);
        if (!inplace) failures += d_out.verify_guards(label);
    };

    run_prescaled("prescaled_rmsnorm D=512 PLE inplace", 512, 24 * 64,
                  static_cast<float>(kInvSqrt512), false, true, 52.75f, 201u);
    run_prescaled("prescaled_rmsnorm D=512 disjoint w=87.5", 512, 513,
                  static_cast<float>(kInvSqrt512), false, false, 87.5f, 202u);
    run_prescaled("prescaled_rmsnorm D=512 unit_offset inplace", 512, 32, 0.25f, true, true, 10.0f,
                  203u);
    run_prescaled("prescaled_rmsnorm D=333 generic inplace", 333, 19,
                  static_cast<float>(kInvSqrt512), false, true, 87.5f, 204u);

    // Also test plain rmsnorm D=512 fast warp path with large norm weights up to 87.5
    {
        const std::int32_t d = 512, rows = 1629;
        const std::size_t n = static_cast<std::size_t>(d) * rows;
        std::vector<float> x_h(n), w_h(d);
        fill_uniform(x_h, 205u, -4.0f, 4.0f);
        fill_uniform(w_h, 206u, -87.5f, 87.5f);
        w_h[0] = 87.5f;
        round_to_bf16(x_h);
        round_to_bf16(w_h);
        std::vector<double> ref(n);
        for (std::int32_t r = 0; r < rows; ++r) {
            double sq = 0.0;
            for (std::int32_t i = 0; i < d; ++i) {
                const double v = x_h[static_cast<std::size_t>(r) * d + i];
                sq += v * v;
            }
            const double inv = 1.0 / std::sqrt(sq / static_cast<double>(d) + kRmsEps);
            for (std::int32_t i = 0; i < d; ++i) {
                ref[static_cast<std::size_t>(r) * d + i] =
                    static_cast<double>(x_h[static_cast<std::size_t>(r) * d + i]) * inv *
                    static_cast<double>(w_h[i]);
            }
        }
        DeviceBuffer d_x = to_device_bf16(x_h);
        DeviceBuffer d_w = to_device_bf16(w_h);
        GuardedDeviceBuffer d_out(n * 2);
        Tensor x_t(d_x.span(), DType::BF16, {d, rows});
        Tensor w_t(d_w.span(), DType::BF16, {d});
        Tensor out_t(d_out.span(), DType::BF16, {d, rows});
        ops::rmsnorm(x_t, w_t, kRmsEps, false, out_t, exec);
        cuda_synchronize();
        const auto got = from_device_bf16(d_out.data(), n);
        const auto s   = compute_summary(got, ref);
        worst_l2       = std::max(worst_l2, s.rel_l2);
        worst_rel      = std::max(worst_rel, s.max_rel);
        failures += verify_pointwise("plain_rmsnorm D=512 T=1629 w=87.5", got, ref, {1e-4, 4.5e-3});
        failures += d_out.verify_guards("plain_rmsnorm D=512");
    }

    std::cout << "[rmsnorm_variants] failures=" << failures << " worst_rel=" << worst_rel
              << " worst_rel_l2=" << worst_l2 << "\n";
    return failures;
}

// ============================================================================
// 3. post_rmsnorm_residual_add & post_rmsnorm_residual_add_rmsnorm
// ============================================================================
int test_post_rmsnorm_residual() {
    int failures     = 0;
    auto exec        = cuda_environment().default_execution;
    double worst_rel = 0.0;
    double worst_l2  = 0.0;

    auto run = [&](const char* label, std::int32_t d, std::int32_t m, float output_scale,
                   bool fused_next, bool inplace_res, std::uint32_t seed) {
        const std::size_t n = static_cast<std::size_t>(d) * m;
        std::vector<float> res_h(n), br_h(n), pw_h(d), nw_h(d);
        fill_uniform(res_h, seed, -2.0f, 2.0f);
        fill_uniform(br_h, seed + 1, -2.0f, 2.0f);
        fill_uniform(pw_h, seed + 2, -20.0f, 20.0f);
        fill_uniform(nw_h, seed + 3, -87.5f, 87.5f);
        if (d >= 2) {
            pw_h[0] = 52.75f;
            nw_h[0] = 87.5f;
        }
        round_to_bf16(res_h);
        round_to_bf16(br_h);
        round_to_bf16(pw_h);
        round_to_bf16(nw_h);

        std::vector<double> ref_res(n), ref_norm(n);
        for (std::int32_t col = 0; col < m; ++col) {
            double b_sq = 0.0;
            for (std::int32_t i = 0; i < d; ++i) {
                const double b = br_h[static_cast<std::size_t>(col) * d + i];
                b_sq += b * b;
            }
            const double inv_b = 1.0 / std::sqrt(b_sq / static_cast<double>(d) + kRmsEps);
            double r_sq        = 0.0;
            std::vector<double> pub_r(d);
            for (std::int32_t i = 0; i < d; ++i) {
                const std::size_t idx = static_cast<std::size_t>(col) * d + i;
                const double norm_b   = static_cast<double>(br_h[idx]) * inv_b * pw_h[i];
                const double r_val =
                    (static_cast<double>(res_h[idx]) + norm_b) * static_cast<double>(output_scale);
                ref_res[idx] = r_val;
                // Contract: second norm consumes the published BF16 word of residual_out!
                const double r_bf16 = bf16_to_f32(f32_to_bf16(static_cast<float>(r_val)));
                pub_r[i]            = r_bf16;
                r_sq += r_bf16 * r_bf16;
            }
            if (fused_next) {
                const double inv_r = 1.0 / std::sqrt(r_sq / static_cast<double>(d) + kRmsEps);
                for (std::int32_t i = 0; i < d; ++i) {
                    const std::size_t idx = static_cast<std::size_t>(col) * d + i;
                    ref_norm[idx]         = pub_r[i] * inv_r * static_cast<double>(nw_h[i]);
                }
            }
        }

        const auto res_bits = bf16_words(res_h);
        GuardedDeviceBuffer d_res(res_bits.size() * 2);
        d_res.copy_from_host(res_bits.data(), d_res.bytes());
        DeviceBuffer d_br = to_device_bf16(br_h);
        DeviceBuffer d_pw = to_device_bf16(pw_h);
        DeviceBuffer d_nw = to_device_bf16(nw_h);
        GuardedDeviceBuffer d_rout(inplace_res ? 16 : n * 2);
        GuardedDeviceBuffer d_nout(fused_next ? n * 2 : 16);

        Tensor res_t(d_res.span(), DType::BF16, {d, m});
        Tensor br_t(d_br.span(), DType::BF16, {d, m});
        Tensor pw_t(d_pw.span(), DType::BF16, {d});
        Tensor nw_t(d_nw.span(), DType::BF16, {d});
        Tensor rout_t = inplace_res ? Tensor(d_res.span(), DType::BF16, {d, m})
                                    : Tensor(d_rout.span(), DType::BF16, {d, m});
        Tensor nout_t = fused_next ? Tensor(d_nout.span(), DType::BF16, {d, m}) : Tensor{};

        if (fused_next) {
            ops::post_rmsnorm_residual_add_rmsnorm(res_t, br_t, pw_t, nw_t, kRmsEps, output_scale,
                                                   rout_t, nout_t, exec);
        } else {
            ops::post_rmsnorm_residual_add(res_t, br_t, pw_t, kRmsEps, output_scale, rout_t, exec);
        }
        cuda_synchronize();

        const auto got_res = from_device_bf16(rout_t.data, n);
        const auto sr      = compute_summary(got_res, ref_res);
        worst_rel          = std::max(worst_rel, sr.max_rel);
        worst_l2           = std::max(worst_l2, sr.rel_l2);
        failures += verify_pointwise(std::string(label) + " [res]", got_res, ref_res, {2e-4, 5e-3});

        if (fused_next) {
            const auto got_norm = from_device_bf16(nout_t.data, n);
            const auto sn       = compute_summary(got_norm, ref_norm);
            worst_rel           = std::max(worst_rel, sn.max_rel);
            worst_l2            = std::max(worst_l2, sn.rel_l2);
            // Allow 1-ULP boundary amplification through the published BF16 intermediate
            failures +=
                verify_pointwise(std::string(label) + " [norm]", got_norm, ref_norm, {2e-3, 1.5e-2});
            failures += d_nout.verify_guards(label);
        }
        failures += d_res.verify_guards(label);
        if (!inplace_res) failures += d_rout.verify_guards(label);
    };

    run("post_res D=512 M=1 scale=1", 512, 1, 1.0f, false, true, 301u);
    run("post_res D=512 M=513 scale=0.1147", 512, 513, 0.1147f, false, false, 302u);
    run("post_res_norm D=512 M=64 scale=0.9688 inplace", 512, 64, 0.9688f, true, true, 303u);
    run("post_res_norm D=512 M=513 scale=1.0 disjoint", 512, 513, 1.0f, true, false, 304u);
    run("post_res_norm D=300 M=17 generic", 300, 17, 0.5f, true, true, 305u);

    std::cout << "[post_rmsnorm_residual] failures=" << failures << " worst_rel=" << worst_rel
              << " worst_rel_l2=" << worst_l2 << "\n";
    return failures;
}

// ============================================================================
// 4. gelu_mul (contiguous, strided PLE slice, in-place out == gate)
// ============================================================================
int test_gelu_mul() {
    int failures     = 0;
    auto exec        = cuda_environment().default_execution;
    double worst_abs = 0.0;
    double worst_rel = 0.0;

    // Case A: Strided PLE slice: up is layer il=7 of [512, 24, T], gate is [512, T], out == gate
    {
        constexpr std::int32_t H = 512, L = 24, T = 513, il = 7;
        std::vector<float> gate_h(static_cast<std::size_t>(H) * T);
        std::vector<float> ple_h(static_cast<std::size_t>(H) * L * T);
        fill_uniform(gate_h, 401u, -6.0f, 6.0f);
        fill_uniform(ple_h, 402u, -3.0f, 3.0f);
        round_to_bf16(gate_h);
        round_to_bf16(ple_h);

        std::vector<double> ref(static_cast<std::size_t>(H) * T);
        for (std::int32_t t = 0; t < T; ++t) {
            for (std::int32_t h = 0; h < H; ++h) {
                const double g = gate_h[static_cast<std::size_t>(t) * H + h];
                const double u =
                    ple_h[(static_cast<std::size_t>(t) * L + il) * H + h];
                ref[static_cast<std::size_t>(t) * H + h] =
                    gelu_oracle(g, ops::GeluMode::Tanh) * u;
            }
        }

        const auto g_bits = bf16_words(gate_h);
        GuardedDeviceBuffer d_gate(g_bits.size() * 2);
        d_gate.copy_from_host(g_bits.data(), d_gate.bytes());
        DeviceBuffer d_ple = to_device_bf16(ple_h);

        Tensor gate_t(d_gate.span(), DType::BF16, {H, T});
        // Construct strided slice up[:, t] = ple[:, il, t]
        Tensor up_t = Tensor::metadata(DType::BF16, {H, T});
        up_t.device = d_ple.device();
        up_t.data =
            static_cast<std::byte*>(d_ple.data()) + static_cast<std::size_t>(il) * H * 2;
        up_t.nb[0] = 2;
        up_t.nb[1] = static_cast<std::int64_t>(H) * L * 2;
        up_t.nb[2] = up_t.nb[1] * T;
        up_t.nb[3] = up_t.nb[2];

        ops::gelu_mul(gate_t, up_t, ops::GeluMode::Tanh, gate_t, exec);
        cuda_synchronize();

        const auto got = from_device_bf16(d_gate.data(), ref.size());
        const auto s   = compute_summary(got, ref);
        worst_abs      = std::max(worst_abs, s.max_abs);
        worst_rel      = std::max(worst_rel, s.max_rel);
        failures += verify_pointwise("gelu_mul PLE strided inplace T=513", got, ref, {2e-5, 4.5e-3});
        failures += d_gate.verify_guards("gelu_mul PLE inplace");
    }

    // Case B: Contiguous Exact + Tanh disjoint & odd-width fallback
    for (auto mode : {ops::GeluMode::Tanh, ops::GeluMode::Exact}) {
        const std::int32_t H = 509, T = 33;
        const std::size_t n = static_cast<std::size_t>(H) * T;
        std::vector<float> g_h(n), u_h(n);
        fill_uniform(g_h, mode == ops::GeluMode::Tanh ? 403u : 404u, -5.0f, 5.0f);
        fill_uniform(u_h, 405u, -2.0f, 2.0f);
        round_to_bf16(g_h);
        round_to_bf16(u_h);
        std::vector<double> ref(n);
        for (std::size_t i = 0; i < n; ++i) {
            ref[i] = gelu_oracle(g_h[i], mode) * static_cast<double>(u_h[i]);
        }
        DeviceBuffer d_g = to_device_bf16(g_h);
        DeviceBuffer d_u = to_device_bf16(u_h);
        GuardedDeviceBuffer d_o(n * 2);
        Tensor g_t(d_g.span(), DType::BF16, {H, T});
        Tensor u_t(d_u.span(), DType::BF16, {H, T});
        Tensor o_t(d_o.span(), DType::BF16, {H, T});
        ops::gelu_mul(g_t, u_t, mode, o_t, exec);
        cuda_synchronize();
        const auto got = from_device_bf16(d_o.data(), n);
        const auto s   = compute_summary(got, ref);
        worst_abs      = std::max(worst_abs, s.max_abs);
        worst_rel      = std::max(worst_rel, s.max_rel);
        failures += verify_pointwise("gelu_mul odd-D disjoint", got, ref, {2e-5, 4.5e-3});
        failures += d_o.verify_guards("gelu_mul odd-D");
    }

    std::cout << "[gelu_mul] failures=" << failures << " worst_abs=" << worst_abs
              << " worst_rel=" << worst_rel << "\n";
    return failures;
}

// ============================================================================
// 5. qkv_rmsnorm_rope_split (D=256 SWA & D=512 Full, v_norm true/false)
// ============================================================================
int test_qkv_rmsnorm_rope_split() {
    int failures     = 0;
    auto exec        = cuda_environment().default_execution;
    double worst_l2  = 0.0;
    double worst_abs = 0.0;

    auto run = [&](const char* label, std::int32_t d, std::int32_t hq, std::int32_t hkv,
                   std::int32_t t, float theta, bool v_norm, std::uint32_t seed) {
        const std::int32_t total_rows = (hq + 2 * hkv) * d;
        std::vector<float> proj_h(static_cast<std::size_t>(total_rows) * t);
        std::vector<float> qw_h(d), kw_h(d);
        fill_uniform(proj_h, seed, -2.0f, 2.0f);
        fill_uniform(qw_h, seed + 1, 0.90f, 1.10f);
        fill_uniform(kw_h, seed + 2, 0.05f, 0.15f);
        round_to_bf16(proj_h);
        round_to_bf16(qw_h);
        round_to_bf16(kw_h);

        std::vector<std::int32_t> pos_h(t);
        for (std::int32_t ti = 0; ti < t; ++ti) {
            // Mix small positions and large positions near max_position_embeddings = 262144
            pos_h[ti] = (ti % 7 == 0) ? (260000 + ti) : (ti % 513);
        }

        std::vector<double> ref_q(static_cast<std::size_t>(d) * hq * t);
        std::vector<double> ref_k(static_cast<std::size_t>(d) * hkv * t);
        std::vector<double> ref_v(static_cast<std::size_t>(d) * hkv * t);
        std::vector<std::uint16_t> ref_v_bits(static_cast<std::size_t>(d) * hkv * t);

        const std::int32_t half_d = d / 2;
        std::vector<double> inv_freq(half_d);
        for (std::int32_t i = 0; i < half_d; ++i) {
            inv_freq[i] = std::pow(static_cast<double>(theta), -2.0 * i / static_cast<double>(d));
        }

        auto norm_and_rope = [&](const float* src, const std::vector<float>& w, std::int32_t pos,
                                 double* dst) {
            double sq = 0.0;
            for (std::int32_t i = 0; i < d; ++i) sq += static_cast<double>(src[i]) * src[i];
            const double inv = 1.0 / std::sqrt(sq / static_cast<double>(d) + kRmsEps);
            std::vector<double> nvec(d);
            for (std::int32_t i = 0; i < d; ++i) {
                nvec[i] = static_cast<double>(src[i]) * inv * static_cast<double>(w[i]);
            }
            for (std::int32_t i = 0; i < half_d; ++i) {
                const double phi = static_cast<double>(pos) * inv_freq[i];
                const double c   = std::cos(phi);
                const double s   = std::sin(phi);
                dst[i]           = nvec[i] * c - nvec[i + half_d] * s;
                dst[i + half_d]  = nvec[i + half_d] * c + nvec[i] * s;
            }
        };

        for (std::int32_t ti = 0; ti < t; ++ti) {
            const float* col = proj_h.data() + static_cast<std::size_t>(ti) * total_rows;
            for (std::int32_t h = 0; h < hq; ++h) {
                norm_and_rope(col + h * d, qw_h, pos_h[ti],
                              ref_q.data() + (static_cast<std::size_t>(ti) * hq + h) * d);
            }
            for (std::int32_t g = 0; g < hkv; ++g) {
                norm_and_rope(col + (hq + g) * d, kw_h, pos_h[ti],
                              ref_k.data() + (static_cast<std::size_t>(ti) * hkv + g) * d);
                const float* vsrc = col + (hq + hkv + g) * d;
                double* vdst      = ref_v.data() + (static_cast<std::size_t>(ti) * hkv + g) * d;
                if (v_norm) {
                    double sq = 0.0;
                    for (std::int32_t i = 0; i < d; ++i) {
                        sq += static_cast<double>(vsrc[i]) * vsrc[i];
                    }
                    const double inv = 1.0 / std::sqrt(sq / static_cast<double>(d) + kRmsEps);
                    for (std::int32_t i = 0; i < d; ++i) vdst[i] = vsrc[i] * inv;
                } else {
                    for (std::int32_t i = 0; i < d; ++i) {
                        vdst[i] = vsrc[i];
                        ref_v_bits[(static_cast<std::size_t>(ti) * hkv + g) * d + i] =
                            f32_to_bf16(vsrc[i]);
                    }
                }
            }
        }

        DeviceBuffer d_proj = to_device_bf16(proj_h);
        DeviceBuffer d_pos  = to_device(pos_h);
        DeviceBuffer d_qw   = to_device_bf16(qw_h);
        DeviceBuffer d_kw   = to_device_bf16(kw_h);
        GuardedDeviceBuffer d_q(ref_q.size() * 2);
        GuardedDeviceBuffer d_k(ref_k.size() * 2);
        GuardedDeviceBuffer d_v(ref_v.size() * 2);

        Tensor proj_t(d_proj.span(), DType::BF16, {total_rows, t});
        Tensor pos_t(d_pos.span(), DType::I32, {t});
        Tensor qw_t(d_qw.span(), DType::BF16, {d});
        Tensor kw_t(d_kw.span(), DType::BF16, {d});
        Tensor q_t(d_q.span(), DType::BF16, {d, hq, t});
        Tensor k_t(d_k.span(), DType::BF16, {d, hkv, t});
        Tensor v_t(d_v.span(), DType::BF16, {d, hkv, t});

        ops::qkv_rmsnorm_rope_split(proj_t, pos_t, qw_t, kw_t, kRmsEps, theta, v_norm, q_t, k_t,
                                    v_t, exec);
        cuda_synchronize();

        const auto got_q = from_device_bf16(d_q.data(), ref_q.size());
        const auto got_k = from_device_bf16(d_k.data(), ref_k.size());
        const auto sq    = compute_summary(got_q, ref_q);
        const auto sk    = compute_summary(got_k, ref_k);
        worst_l2         = std::max({worst_l2, sq.rel_l2, sk.rel_l2});
        worst_abs        = std::max({worst_abs, sq.max_abs, sk.max_abs});

        failures += verify_pointwise(std::string(label) + " [Q]", got_q, ref_q, {2e-4, 5e-3});
        failures += verify_pointwise(std::string(label) + " [K]", got_k, ref_k, {2e-4, 5e-3});
        if (v_norm) {
            const auto got_v = from_device_bf16(d_v.data(), ref_v.size());
            const auto sv    = compute_summary(got_v, ref_v);
            worst_l2         = std::max(worst_l2, sv.rel_l2);
            worst_abs        = std::max(worst_abs, sv.max_abs);
            failures += verify_pointwise(std::string(label) + " [V]", got_v, ref_v, {2e-4, 5e-3});
        } else {
            const auto got_vb = from_device<std::uint16_t>(d_v.data(), ref_v_bits.size());
            failures += verify_exact((std::string(label) + " [V exact]").c_str(), got_vb,
                                     ref_v_bits);
        }
        failures += d_q.verify_guards(label);
        failures += d_k.verify_guards(label);
        failures += d_v.verify_guards(label);
    };

    run("qkv_split SWA D=256 T=1 v_norm=true", 256, 4, 2, 1, 10000.0f, true, 501u);
    run("qkv_split SWA D=256 T=513 v_norm=true", 256, 4, 2, 513, 10000.0f, true, 502u);
    run("qkv_split SWA D=256 T=64 v_norm=false", 256, 4, 2, 64, 10000.0f, false, 503u);
    run("qkv_split Full D=512 T=1 v_norm=true", 512, 4, 1, 1, 1000000.0f, true, 504u);
    run("qkv_split Full D=512 T=513 v_norm=true", 512, 4, 1, 513, 1000000.0f, true, 505u);
    run("qkv_split Full D=512 T=64 v_norm=false", 512, 4, 1, 64, 1000000.0f, false, 506u);

    std::cout << "[qkv_rmsnorm_rope_split] failures=" << failures << " worst_abs=" << worst_abs
              << " worst_rel_l2=" << worst_l2 << "\n";
    return failures;
}

// ============================================================================
// 6. All 7 GemmaEmbedding2 BF16 Linear Shapes
// ============================================================================
int test_bf16_linear_shapes() {
    int failures     = 0;
    auto exec        = cuda_environment().default_execution;
    double worst_l2  = 0.0;
    double worst_abs = 0.0;

    struct Shape {
        std::int32_t n;
        std::int32_t k;
    };
    const std::array<Shape, 7> shapes{{
        {12288, 512},
        {2048, 512},
        {3072, 512},
        {512, 1024},
        {512, 2048},
        {512, 512},
        {768, 512},
    }};
    // Cover GEMV (1), MMA (16), TMA64 (64), TMA64/128 boundary (256), and non-multiple tail (513)
    const std::array<std::int32_t, 5> ts{1, 16, 64, 256, 513};

    std::uint32_t seed = 600u;
    for (const auto sh : shapes) {
        std::vector<float> w_h(static_cast<std::size_t>(sh.n) * sh.k);
        fill_uniform(w_h, seed++, -0.25f, 0.25f);
        round_to_bf16(w_h);
        DeviceBuffer d_w = to_device_bf16(w_h);
        Weight w         = make_bf16_weight(d_w, sh.n, sh.k);

        for (const std::int32_t t : ts) {
            std::vector<float> x_h(static_cast<std::size_t>(sh.k) * t);
            fill_uniform(x_h, seed++, -0.5f, 0.5f);
            round_to_bf16(x_h);

            std::vector<double> ref(static_cast<std::size_t>(sh.n) * t, 0.0);
            parallel_rows(t, static_cast<std::size_t>(sh.n) * sh.k * t, [&](int first, int last) {
                for (int ti = first; ti < last; ++ti) {
                    const float* xcol = x_h.data() + static_cast<std::size_t>(ti) * sh.k;
                    double* ycol      = ref.data() + static_cast<std::size_t>(ti) * sh.n;
                    for (std::int32_t r = 0; r < sh.n; ++r) {
                        const float* wrow = w_h.data() + static_cast<std::size_t>(r) * sh.k;
                        double acc        = 0.0;
                        for (std::int32_t k = 0; k < sh.k; ++k) {
                            acc += static_cast<double>(wrow[k]) * static_cast<double>(xcol[k]);
                        }
                        ycol[r] = acc;
                    }
                }
            });

            DeviceBuffer d_x = to_device_bf16(x_h);
            GuardedDeviceBuffer d_y(ref.size() * 2);
            Tensor x_t(d_x.span(), DType::BF16, {sh.k, t});
            Tensor y_t(d_y.span(), DType::BF16, {sh.n, t});

            ops::linear(x_t, w, y_t, exec);
            cuda_synchronize();

            const auto got = from_device_bf16(d_y.data(), ref.size());
            const auto s   = compute_summary(got, ref);
            worst_l2       = std::max(worst_l2, s.rel_l2);
            worst_abs      = std::max(worst_abs, s.max_abs);

            const std::string label = "linear [" + std::to_string(sh.n) + "," +
                                      std::to_string(sh.k) + "] T=" + std::to_string(t);
            failures += verify_reduction(label, got, ref, {2.5e-3, 1.5e-2, 5.0e-2});
            failures += d_y.verify_guards(label);
        }
    }

    std::cout << "[bf16_linear_7_shapes] failures=" << failures << " worst_abs=" << worst_abs
              << " worst_rel_l2=" << worst_l2 << "\n";
    return failures;
}

// ============================================================================
// 7. Fused linear_geglu [4096, 512] -> [2048, T]
// ============================================================================
int test_linear_geglu() {
    int failures     = 0;
    auto exec        = cuda_environment().default_execution;
    double worst_l2  = 0.0;
    double worst_abs = 0.0;

    constexpr std::int32_t M = 2048, K = 512, N = 4096;
    if (ops::linear_geglu_workspace_capacity_bytes(QType::BF16, N, K, ops::LinearPolicy::A16Only, 1,
                                                   8192) != 0) {
        std::cerr << "linear_geglu: expected zero workspace capacity for BF16\n";
        return 1;
    }

    std::vector<float> w_h(static_cast<std::size_t>(N) * K);
    fill_uniform(w_h, 701u, -0.25f, 0.25f);
    round_to_bf16(w_h);
    DeviceBuffer d_w = to_device_bf16(w_h);
    Weight w         = make_bf16_weight(d_w, N, K);

    // Hit GEMV (1), Sliced32 (7, 16), Tma16 (32), Tma32 (64), Tma64 (128, 256), Tma128 (513)
    const std::array<std::int32_t, 8> ts{1, 7, 16, 32, 64, 128, 256, 513};
    std::uint32_t seed = 710u;
    for (const std::int32_t t : ts) {
        std::vector<float> x_h(static_cast<std::size_t>(K) * t);
        fill_uniform(x_h, seed++, -0.5f, 0.5f);
        round_to_bf16(x_h);

        std::vector<double> ref(static_cast<std::size_t>(M) * t, 0.0);
        parallel_rows(t, static_cast<std::size_t>(N) * K * t, [&](int first, int last) {
            for (int ti = first; ti < last; ++ti) {
                const float* xcol = x_h.data() + static_cast<std::size_t>(ti) * K;
                double* ycol      = ref.data() + static_cast<std::size_t>(ti) * M;
                for (std::int32_t r = 0; r < M; ++r) {
                    const float* grow = w_h.data() + static_cast<std::size_t>(r) * K;
                    const float* urow = w_h.data() + static_cast<std::size_t>(r + M) * K;
                    double g = 0.0, u = 0.0;
                    for (std::int32_t k = 0; k < K; ++k) {
                        const double xv = static_cast<double>(xcol[k]);
                        g += static_cast<double>(grow[k]) * xv;
                        u += static_cast<double>(urow[k]) * xv;
                    }
                    ycol[r] = gelu_oracle(g, ops::GeluMode::Tanh) * u;
                }
            }
        });

        DeviceBuffer d_x = to_device_bf16(x_h);
        GuardedDeviceBuffer d_y(ref.size() * 2);
        Tensor x_t(d_x.span(), DType::BF16, {K, t});
        Tensor y_t(d_y.span(), DType::BF16, {M, t});

        ops::linear_geglu(x_t, w, y_t, exec);
        cuda_synchronize();

        const auto got = from_device_bf16(d_y.data(), ref.size());
        const auto s   = compute_summary(got, ref);
        worst_l2       = std::max(worst_l2, s.rel_l2);
        worst_abs      = std::max(worst_abs, s.max_abs);

        const std::string label = "linear_geglu [4096,512] T=" + std::to_string(t);
        failures += verify_reduction(label, got, ref, {3.0e-3, 2.0e-2, 6.0e-2});
        failures += d_y.verify_guards(label);
    }

    std::cout << "[linear_geglu] failures=" << failures << " worst_abs=" << worst_abs
              << " worst_rel_l2=" << worst_l2 << "\n";
    return failures;
}

// ============================================================================
// 8. ragged_mean_pool & l2_normalize_fp32 (Matryoshka 128/256/512/768)
// ============================================================================
int test_pooling_and_l2norm() {
    int failures     = 0;
    auto exec        = cuda_environment().default_execution;
    double worst_l2  = 0.0;
    double worst_abs = 0.0;

    // Ragged mean pool (D=512 fast path & D=300 generic)
    for (const std::int32_t d : {512, 300}) {
        const std::int32_t t_cap = 512, s_cap = 16;
        const std::vector<std::int32_t> lens{1, 15, 33, 129, 7};
        const std::int32_t s_real = static_cast<std::int32_t>(lens.size());
        std::vector<std::int32_t> cu(s_cap + 1, 0);
        for (std::int32_t s = 0; s < s_real; ++s) cu[s + 1] = cu[s] + lens[s];
        const std::int32_t t_real = cu[s_real];

        std::vector<float> hid_h(static_cast<std::size_t>(d) * t_cap);
        fill_uniform(hid_h, static_cast<std::uint32_t>(800 + d), -2.0f, 2.0f);
        round_to_bf16(hid_h);

        std::vector<double> ref(static_cast<std::size_t>(d) * s_real, 0.0);
        for (std::int32_t s = 0; s < s_real; ++s) {
            for (std::int32_t i = 0; i < d; ++i) {
                double sum = 0.0;
                for (std::int32_t t = cu[s]; t < cu[s + 1]; ++t) {
                    sum += static_cast<double>(hid_h[static_cast<std::size_t>(t) * d + i]);
                }
                ref[static_cast<std::size_t>(s) * d + i] = sum / static_cast<double>(lens[s]);
            }
        }

        DeviceBuffer d_hid = to_device_bf16(hid_h);
        DeviceBuffer d_cu  = to_device(cu);
        DeviceBuffer d_ns  = to_device(std::vector<std::int32_t>{s_real});
        DeviceBuffer d_tt  = to_device(std::vector<std::int32_t>{t_real});
        GuardedDeviceBuffer d_out(static_cast<std::size_t>(d) * s_cap * 2);
        d_out.fill(0x55); // non-zero poison to verify inert slots are zeroed!

        ops::DeviceRaggedBatch batch{
            Tensor(d_cu.span(), DType::I32, {s_cap + 1}),
            Tensor(d_ns.span(), DType::I32, {1}),
            Tensor(d_tt.span(), DType::I32, {1}),
        };
        Tensor hid_t(d_hid.span(), DType::BF16, {d, t_cap});
        Tensor out_t(d_out.span(), DType::BF16, {d, s_cap});

        ops::ragged_mean_pool(hid_t, batch, out_t, exec);
        cuda_synchronize();

        const auto all_words =
            from_device<std::uint16_t>(d_out.data(), static_cast<std::size_t>(d) * s_cap);
        std::vector<double> got_live(ref.size());
        for (std::size_t i = 0; i < ref.size(); ++i) got_live[i] = bf16_to_f32(all_words[i]);
        const auto st = compute_summary(got_live, ref);
        worst_l2      = std::max(worst_l2, st.rel_l2);
        worst_abs     = std::max(worst_abs, st.max_abs);
        failures += verify_pointwise("ragged_mean_pool live", got_live, ref, {2e-4, 4.5e-3});

        // Inert slots [s_real, s_cap) must be exact BF16 +0 (0x0000)
        for (std::size_t i = ref.size(); i < all_words.size(); ++i) {
            if (all_words[i] != 0u) {
                std::cerr << "ragged_mean_pool: inert slot word " << i << " != 0\n";
                failures++;
                break;
            }
        }
        failures += d_out.verify_guards("ragged_mean_pool");
    }

    // L2 normalize FP32 with Matryoshka dims {128, 256, 512, 768} + zero vector eps clamp + inert tail
    {
        const std::int32_t d_in = 768, s_cap = 12, s_real = 5;
        std::vector<float> x_h(static_cast<std::size_t>(d_in) * s_cap);
        fill_uniform(x_h, 850u, -3.0f, 3.0f);
        // Make slot 3 an exact zero vector to verify eps floor
        for (std::int32_t i = 0; i < d_in; ++i) x_h[static_cast<std::size_t>(3) * d_in + i] = 0.0f;
        round_to_bf16(x_h);

        DeviceBuffer d_x_bf16 = to_device_bf16(x_h);
        DeviceBuffer d_x_fp32 = to_device(x_h);
        DeviceBuffer d_ns     = to_device(std::vector<std::int32_t>{s_real});

        for (const std::int32_t d_out : {128, 256, 512, 768}) {
            std::vector<double> ref(static_cast<std::size_t>(d_out) * s_cap, 0.0);
            for (std::int32_t s = 0; s < s_real; ++s) {
                double sq = 0.0;
                for (std::int32_t i = 0; i < d_out; ++i) {
                    const double v = x_h[static_cast<std::size_t>(s) * d_in + i];
                    sq += v * v;
                }
                const double denom = std::max(std::sqrt(sq), static_cast<double>(kL2Eps));
                for (std::int32_t i = 0; i < d_out; ++i) {
                    ref[static_cast<std::size_t>(s) * d_out + i] =
                        static_cast<double>(x_h[static_cast<std::size_t>(s) * d_in + i]) / denom;
                }
            }

            for (const bool use_fp32 : {false, true}) {
                GuardedDeviceBuffer d_out_buf(static_cast<std::size_t>(d_out) * s_cap * 4);
                d_out_buf.fill(0x77);
                Tensor x_t(use_fp32 ? d_x_fp32.span() : d_x_bf16.span(),
                           use_fp32 ? DType::FP32 : DType::BF16, {d_in, s_cap});
                Tensor ns_t(d_ns.span(), DType::I32, {1});
                Tensor out_t(d_out_buf.span(), DType::FP32, {d_out, s_cap});

                ops::l2_normalize_fp32(x_t, ns_t, kL2Eps, out_t, exec);
                cuda_synchronize();

                const auto got_f =
                    from_device<float>(d_out_buf.data(), static_cast<std::size_t>(d_out) * s_cap);
                std::vector<double> got(got_f.begin(), got_f.end());
                const auto st = compute_summary(got, ref);
                worst_l2      = std::max(worst_l2, st.rel_l2);
                worst_abs     = std::max(worst_abs, st.max_abs);
                const std::string lbl = "l2_normalize D_out=" + std::to_string(d_out) +
                                        (use_fp32 ? " FP32" : " BF16");
                failures += verify_pointwise(lbl, got, ref, {1e-6, 1e-5});
                // Check exact +0.0f on inert slots
                for (std::size_t i = static_cast<std::size_t>(s_real) * d_out; i < got_f.size();
                     ++i) {
                    std::uint32_t bits = 0;
                    std::memcpy(&bits, &got_f[i], 4);
                    if (bits != 0u) {
                        std::cerr << lbl << ": inert slot " << i << " != +0.0f\n";
                        failures++;
                        break;
                    }
                }
                failures += d_out_buf.verify_guards(lbl);
            }
        }
    }

    std::cout << "[pooling_and_l2norm] failures=" << failures << " worst_abs=" << worst_abs
              << " worst_rel_l2=" << worst_l2 << "\n";
    return failures;
}

// ============================================================================
// 9. Bidirectional Varlen FlashAttention (SWA D=256 & Full D=512)
// ============================================================================
void bidirectional_attention_fp64_oracle(const std::vector<float>& q, const std::vector<float>& k,
                                         const std::vector<float>& v,
                                         const std::vector<std::int32_t>& cu_seqlens,
                                         std::int32_t s_real, std::int32_t d, std::int32_t hq,
                                         std::int32_t hkv, float scale, std::int32_t half_window,
                                         std::vector<double>& out_live) {
    const std::int32_t t_real = cu_seqlens[s_real];
    const std::int32_t group  = hq / hkv;
    out_live.assign(static_cast<std::size_t>(t_real) * hq * d, 0.0);

    for (std::int32_t s = 0; s < s_real; ++s) {
        const std::int32_t seg_begin = cu_seqlens[s];
        const std::int32_t seg_end   = cu_seqlens[s + 1];
        const std::int32_t seg_len   = seg_end - seg_begin;
        parallel_rows(seg_len, static_cast<std::size_t>(seg_len) * seg_len * hq * d,
                      [&](int first, int last) {
                          std::vector<double> scores(seg_len);
                          for (int off = first; off < last; ++off) {
                              const std::int32_t qi = seg_begin + off;
                              const std::int32_t kb =
                                  half_window < 0 ? seg_begin : std::max(seg_begin, qi - half_window);
                              const std::int32_t ke =
                                  half_window < 0 ? seg_end : std::min(seg_end, qi + half_window + 1);
                              for (std::int32_t h = 0; h < hq; ++h) {
                                  const std::int32_t kvh = h / group;
                                  const float* qptr =
                                      q.data() + (static_cast<std::size_t>(qi) * hq + h) * d;
                                  double mx = -std::numeric_limits<double>::infinity();
                                  for (std::int32_t ki = kb; ki < ke; ++ki) {
                                      const float* kptr =
                                          k.data() + (static_cast<std::size_t>(ki) * hkv + kvh) * d;
                                      double dot = 0.0;
                                      for (std::int32_t di = 0; di < d; ++di) {
                                          dot += static_cast<double>(qptr[di]) *
                                                 static_cast<double>(kptr[di]);
                                      }
                                      const double sc       = dot * static_cast<double>(scale);
                                      scores[ki - seg_begin] = sc;
                                      mx                     = std::max(mx, sc);
                                  }
                                  double sum_exp = 0.0;
                                  for (std::int32_t ki = kb; ki < ke; ++ki) {
                                      const double e         = std::exp(scores[ki - seg_begin] - mx);
                                      scores[ki - seg_begin] = e;
                                      sum_exp += e;
                                  }
                                  double* optr =
                                      out_live.data() + (static_cast<std::size_t>(qi) * hq + h) * d;
                                  for (std::int32_t di = 0; di < d; ++di) optr[di] = 0.0;
                                  for (std::int32_t ki = kb; ki < ke; ++ki) {
                                      const double p = scores[ki - seg_begin] / sum_exp;
                                      const float* vptr =
                                          v.data() + (static_cast<std::size_t>(ki) * hkv + kvh) * d;
                                      for (std::int32_t di = 0; di < d; ++di) {
                                          optr[di] += p * static_cast<double>(vptr[di]);
                                      }
                                  }
                              }
                          }
                      });
    }
}

int test_bidirectional_attention() {
    int failures     = 0;
    auto exec        = cuda_environment().default_execution;
    auto dev         = exec.device();
    double worst_l2  = 0.0;
    double worst_abs = 0.0;

    auto run_case = [&](const char* label, ops::AttentionHeadGeometry g, std::int32_t t_cap,
                        std::int32_t s_cap, const std::vector<std::int32_t>& lens, float scale,
                        std::int32_t half_window, std::uint32_t seed) {
        const std::int32_t s_real = static_cast<std::int32_t>(lens.size());
        std::vector<std::int32_t> cu(s_cap + 1, 0);
        for (std::int32_t s = 0; s < s_real; ++s) cu[s + 1] = cu[s] + lens[s];
        const std::int32_t t_real = cu[s_real];

        // Scale Q/K gently (~1/sqrt(D)) so scores stay realistic for scale=1.0 (as after Q/K RMSNorm!)
        const float qk_range = (g.head_dim == 256) ? 0.25f : 0.18f;
        std::vector<float> q_h(static_cast<std::size_t>(g.head_dim) * g.query_heads * t_cap);
        std::vector<float> k_h(static_cast<std::size_t>(g.head_dim) * g.kv_heads * t_cap);
        std::vector<float> v_h(static_cast<std::size_t>(g.head_dim) * g.kv_heads * t_cap);
        fill_uniform(q_h, seed, -qk_range, qk_range);
        fill_uniform(k_h, seed + 1, -qk_range, qk_range);
        fill_uniform(v_h, seed + 2, -1.0f, 1.0f);
        // Poison inert tail [t_real, t_cap) in Q/K/V with huge values to catch any OOB read!
        for (std::size_t i = static_cast<std::size_t>(t_real) * g.query_heads * g.head_dim;
             i < q_h.size(); ++i) {
            q_h[i] = 1000.0f;
        }
        for (std::size_t i = static_cast<std::size_t>(t_real) * g.kv_heads * g.head_dim;
             i < k_h.size(); ++i) {
            k_h[i] = 1000.0f;
            v_h[i] = 1000.0f;
        }
        round_to_bf16(q_h);
        round_to_bf16(k_h);
        round_to_bf16(v_h);

        std::vector<double> ref_live;
        bidirectional_attention_fp64_oracle(q_h, k_h, v_h, cu, s_real, g.head_dim, g.query_heads,
                                            g.kv_heads, scale, half_window, ref_live);

        DeviceBuffer d_q  = to_device_bf16(q_h);
        DeviceBuffer d_k  = to_device_bf16(k_h);
        DeviceBuffer d_v  = to_device_bf16(v_h);
        DeviceBuffer d_cu = to_device(cu);
        DeviceBuffer d_ns = to_device(std::vector<std::int32_t>{s_real});
        DeviceBuffer d_tt = to_device(std::vector<std::int32_t>{t_real});

        const std::size_t plan_bytes =
            ops::bidirectional_attention_plan_bytes(g, t_cap, s_cap);
        DeviceBuffer d_plan(dev, plan_bytes);
        ops::BidirectionalAttentionPlan plan{g, t_cap, s_cap, d_plan.span()};
        ops::DeviceRaggedBatch batch{
            Tensor(d_cu.span(), DType::I32, {s_cap + 1}),
            Tensor(d_ns.span(), DType::I32, {1}),
            Tensor(d_tt.span(), DType::I32, {1}),
        };

        // Pre-fill out with canary pattern to prove inert tail [t_real, t_cap) is untouched!
        const std::uint16_t kTailCanary = 0x3f81u;
        const std::size_t total_out_elems =
            static_cast<std::size_t>(g.head_dim) * g.query_heads * t_cap;
        std::vector<std::uint16_t> init_out(total_out_elems, kTailCanary);
        GuardedDeviceBuffer d_out(total_out_elems * 2);
        d_out.copy_from_host(init_out.data(), d_out.bytes());

        Tensor q_t(d_q.span(), DType::BF16, {g.head_dim, g.query_heads, t_cap});
        Tensor k_t(d_k.span(), DType::BF16, {g.head_dim, g.kv_heads, t_cap});
        Tensor v_t(d_v.span(), DType::BF16, {g.head_dim, g.kv_heads, t_cap});
        Tensor out_t(d_out.span(), DType::BF16, {g.head_dim, g.query_heads, t_cap});

        ops::prepare_bidirectional_attention_plan(batch, plan, exec);
        ops::bidirectional_attention(q_t, k_t, v_t, plan, scale, half_window, out_t, exec);
        cuda_synchronize();

        const auto out_words = from_device<std::uint16_t>(d_out.data(), total_out_elems);
        const std::size_t live_elems = ref_live.size();
        std::vector<double> got_live(live_elems);
        for (std::size_t i = 0; i < live_elems; ++i) got_live[i] = bf16_to_f32(out_words[i]);

        if (live_elems > 0) {
            const auto st = compute_summary(got_live, ref_live);
            worst_l2      = std::max(worst_l2, st.rel_l2);
            worst_abs     = std::max(worst_abs, st.max_abs);
            failures += verify_reduction(label, got_live, ref_live, {3.0e-3, 1.5e-2, 4.0e-2});
        }

        // Verify inert tail [t_real, t_cap) is bit-exact untouched!
        for (std::size_t i = live_elems; i < total_out_elems; ++i) {
            if (out_words[i] != kTailCanary) {
                std::cerr << label << ": inert tail overwritten at elem " << i << " (got 0x"
                          << std::hex << out_words[i] << std::dec << ")\n";
                failures++;
                break;
            }
        }
        failures += d_out.verify_guards(label);
    };

    const ops::AttentionHeadGeometry swa_g{256, 4, 2};
    const ops::AttentionHeadGeometry full_g{512, 4, 1};

    // SWA exact boundary |q-k| <= 512 at L=1629 (matches #508 long_swa_doc!)
    run_case("bidir_attn SWA D=256 L=1629 hw=512 tail", swa_g, 2048, 16, {1629}, 1.0f, 512, 901u);

    // Explicit exact SWA boundary sensitivity test: for q=512 with L=1026,
    // k=1024 (|512-1024|=512) MUST be visible while k=1025 (|512-1025|=513) MUST be masked out!
    {
        const std::int32_t L = 1026, D = 256, Hq = 4, Hkv = 2;
        std::vector<float> q_h(static_cast<std::size_t>(D) * Hq * L, 0.0f);
        std::vector<float> k_h(static_cast<std::size_t>(D) * Hkv * L, 0.0f);
        std::vector<float> v_h(static_cast<std::size_t>(D) * Hkv * L, 0.0f);
        // Set Q[q=512] = [1, 0, ...], K[k=1024] = [10, 0, ...] (v=+1), K[k=1025] = [50, 0, ...] (v=-99)
        for (int h = 0; h < Hq; ++h) q_h[(512 * Hq + h) * D + 0] = 1.0f;
        for (int g = 0; g < Hkv; ++g) {
            k_h[(1024 * Hkv + g) * D + 0] = 20.0f;
            v_h[(1024 * Hkv + g) * D + 0] = 1.0f;
            k_h[(1025 * Hkv + g) * D + 0] = 80.0f; // huge score, MUST be masked out!
            v_h[(1025 * Hkv + g) * D + 0] = -99.0f;
        }
        DeviceBuffer d_q = to_device_bf16(q_h);
        DeviceBuffer d_k = to_device_bf16(k_h);
        DeviceBuffer d_v = to_device_bf16(v_h);
        DeviceBuffer d_cu = to_device(std::vector<std::int32_t>{0, L, 0});
        DeviceBuffer d_ns = to_device(std::vector<std::int32_t>{1});
        DeviceBuffer d_tt = to_device(std::vector<std::int32_t>{L});
        DeviceBuffer d_p(dev, ops::bidirectional_attention_plan_bytes(swa_g, L, 2));
        GuardedDeviceBuffer d_out(static_cast<std::size_t>(D) * Hq * L * 2);
        ops::BidirectionalAttentionPlan plan{swa_g, L, 2, d_p.span()};
        ops::DeviceRaggedBatch batch{Tensor(d_cu.span(), DType::I32, {3}),
                                     Tensor(d_ns.span(), DType::I32, {1}),
                                     Tensor(d_tt.span(), DType::I32, {1})};
        Tensor qt(d_q.span(), DType::BF16, {D, Hq, L});
        Tensor kt(d_k.span(), DType::BF16, {D, Hkv, L});
        Tensor vt(d_v.span(), DType::BF16, {D, Hkv, L});
        Tensor ot(d_out.span(), DType::BF16, {D, Hq, L});
        ops::prepare_bidirectional_attention_plan(batch, plan, exec);
        ops::bidirectional_attention(qt, kt, vt, plan, 1.0f, 512, ot, exec);
        cuda_synchronize();
        const auto got = from_device_bf16(d_out.data(), static_cast<std::size_t>(D) * Hq * L);
        // Since exp(20) >> 1024*exp(0), out[0, h, q=512] must be ~+1.0 (not -99.0 and not 0.0!)
        for (int h = 0; h < Hq; ++h) {
            const double val = got[(512 * Hq + h) * D + 0];
            if (std::abs(val - 1.0) > 1e-2) {
                std::cerr << "SWA exact boundary |512-1024|<=512 vs 513 failed: head " << h
                          << " got=" << val << " expected=1.0\n";
                failures++;
            }
        }
    }
    // SWA mixed ragged batch with boundary segments (1, 17, 64, 513, 33, 200)
    run_case("bidir_attn SWA D=256 ragged hw=512", swa_g, 1024, 16, {1, 17, 64, 513, 33, 200}, 1.0f,
             512, 902u);
    // SWA edge cases: half_window = 0 (identity), half_window = 7, full (-1) on D=256
    run_case("bidir_attn SWA D=256 hw=0", swa_g, 64, 8, {33, 15}, 1.0f, 0, 903u);
    run_case("bidir_attn SWA D=256 hw=7", swa_g, 128, 8, {45, 50}, 1.0f, 7, 904u);
    run_case("bidir_attn SWA D=256 full (-1)", swa_g, 128, 8, {64, 33}, 1.0f,
             ops::kBidirectionalFullWindow, 905u);

    // Full D=512 Hq=4 Hkv=1: T=1, 32, 64, 513, mixed ragged with inert tail, and SWA on D=512
    run_case("bidir_attn Full D=512 L=1", full_g, 32, 4, {1}, 1.0f, ops::kBidirectionalFullWindow,
             910u);
    run_case("bidir_attn Full D=512 L=513", full_g, 513, 4, {513}, 1.0f,
             ops::kBidirectionalFullWindow, 911u);
    run_case("bidir_attn Full D=512 ragged tail", full_g, 512, 16, {1, 31, 65, 200, 33}, 1.0f,
             ops::kBidirectionalFullWindow, 912u);
    run_case("bidir_attn Full D=512 hw=64", full_g, 256, 8, {180, 40}, 1.0f, 64, 913u);

    std::cout << "[bidirectional_attention] failures=" << failures << " worst_abs=" << worst_abs
              << " worst_rel_l2=" << worst_l2 << "\n";
    return failures;
}

// ============================================================================
// 10. CUDA Graph Capture + Replay with Varying DeviceRaggedBatch (ZERO recapture)
// ============================================================================
int test_cuda_graph_replay() {
    int failures = 0;
    auto dev     = cuda_environment().context.device();

    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
    CudaExecutionView exec = cuda_environment().context.execution_view(stream);

    const std::int32_t t_cap = 256;
    const std::int32_t s_cap = 16;
    const ops::AttentionHeadGeometry swa_g{256, 4, 2};
    const ops::AttentionHeadGeometry full_g{512, 4, 1};

    // Fixed device buffers for graph capture
    DeviceBuffer d_cu(dev, static_cast<std::size_t>(s_cap + 1) * 4);
    DeviceBuffer d_ns(dev, 4);
    DeviceBuffer d_tt(dev, 4);

    DeviceBuffer d_q_swa(dev, static_cast<std::size_t>(256) * 4 * t_cap * 2);
    DeviceBuffer d_k_swa(dev, static_cast<std::size_t>(256) * 2 * t_cap * 2);
    DeviceBuffer d_v_swa(dev, static_cast<std::size_t>(256) * 2 * t_cap * 2);
    DeviceBuffer d_o_swa(dev, static_cast<std::size_t>(256) * 4 * t_cap * 2);

    DeviceBuffer d_q_full(dev, static_cast<std::size_t>(512) * 4 * t_cap * 2);
    DeviceBuffer d_k_full(dev, static_cast<std::size_t>(512) * 1 * t_cap * 2);
    DeviceBuffer d_v_full(dev, static_cast<std::size_t>(512) * 1 * t_cap * 2);
    DeviceBuffer d_o_full(dev, static_cast<std::size_t>(512) * 4 * t_cap * 2);

    DeviceBuffer d_plan_swa(dev, ops::bidirectional_attention_plan_bytes(swa_g, t_cap, s_cap));
    DeviceBuffer d_plan_full(dev, ops::bidirectional_attention_plan_bytes(full_g, t_cap, s_cap));

    DeviceBuffer d_hid(dev, static_cast<std::size_t>(512) * t_cap * 2);
    DeviceBuffer d_pooled(dev, static_cast<std::size_t>(512) * s_cap * 2);

    std::vector<float> wout_h(static_cast<std::size_t>(768) * 512);
    fill_uniform(wout_h, 1001u, -0.15f, 0.15f);
    round_to_bf16(wout_h);
    DeviceBuffer d_wout = to_device_bf16(wout_h);
    Weight wout         = make_bf16_weight(d_wout, 768, 512);

    DeviceBuffer d_proj(dev, static_cast<std::size_t>(768) * s_cap * 2);
    DeviceBuffer d_emb(dev, static_cast<std::size_t>(256) * s_cap * 4); // Matryoshka D_out=256

    ops::DeviceRaggedBatch batch{
        Tensor(d_cu.span(), DType::I32, {s_cap + 1}),
        Tensor(d_ns.span(), DType::I32, {1}),
        Tensor(d_tt.span(), DType::I32, {1}),
    };
    ops::BidirectionalAttentionPlan plan_swa{swa_g, t_cap, s_cap, d_plan_swa.span()};
    ops::BidirectionalAttentionPlan plan_full{full_g, t_cap, s_cap, d_plan_full.span()};

    Tensor q_swa_t(d_q_swa.span(), DType::BF16, {256, 4, t_cap});
    Tensor k_swa_t(d_k_swa.span(), DType::BF16, {256, 2, t_cap});
    Tensor v_swa_t(d_v_swa.span(), DType::BF16, {256, 2, t_cap});
    Tensor o_swa_t(d_o_swa.span(), DType::BF16, {256, 4, t_cap});

    Tensor q_full_t(d_q_full.span(), DType::BF16, {512, 4, t_cap});
    Tensor k_full_t(d_k_full.span(), DType::BF16, {512, 1, t_cap});
    Tensor v_full_t(d_v_full.span(), DType::BF16, {512, 1, t_cap});
    Tensor o_full_t(d_o_full.span(), DType::BF16, {512, 4, t_cap});

    Tensor hid_t(d_hid.span(), DType::BF16, {512, t_cap});
    Tensor pooled_t(d_pooled.span(), DType::BF16, {512, s_cap});
    Tensor proj_t(d_proj.span(), DType::BF16, {768, s_cap});
    Tensor emb_t(d_emb.span(), DType::FP32, {256, s_cap});

    // Warmup once outside capture so static cudaFuncSetAttribute runs before capture
    {
        std::vector<std::int32_t> cu0(s_cap + 1, 0);
        cu0[1] = 1;
        std::int32_t one = 1;
        cuda_check(cudaMemcpyAsync(d_cu.data(), cu0.data(), cu0.size() * 4, cudaMemcpyHostToDevice,
                                   stream),
                   "warmup cu");
        cuda_check(cudaMemcpyAsync(d_ns.data(), &one, 4, cudaMemcpyHostToDevice, stream),
                   "warmup ns");
        cuda_check(cudaMemcpyAsync(d_tt.data(), &one, 4, cudaMemcpyHostToDevice, stream),
                   "warmup tt");
        ops::prepare_bidirectional_attention_plan(batch, plan_swa, exec);
        ops::bidirectional_attention(q_swa_t, k_swa_t, v_swa_t, plan_swa, 1.0f, 512, o_swa_t, exec);
        ops::prepare_bidirectional_attention_plan(batch, plan_full, exec);
        ops::bidirectional_attention(q_full_t, k_full_t, v_full_t, plan_full, 1.0f,
                                     ops::kBidirectionalFullWindow, o_full_t, exec);
        ops::ragged_mean_pool(hid_t, batch, pooled_t, exec);
        ops::linear(pooled_t, wout, proj_t, exec);
        ops::l2_normalize_fp32(proj_t, batch.num_seqs, kL2Eps, emb_t, exec);
        cuda_synchronize(stream);
    }

    // Capture the graph ONCE!
    cudaGraph_t graph         = nullptr;
    cudaGraphExec_t graphExec = nullptr;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin capture");
    ops::prepare_bidirectional_attention_plan(batch, plan_swa, exec);
    ops::bidirectional_attention(q_swa_t, k_swa_t, v_swa_t, plan_swa, 1.0f, 512, o_swa_t, exec);
    ops::prepare_bidirectional_attention_plan(batch, plan_full, exec);
    ops::bidirectional_attention(q_full_t, k_full_t, v_full_t, plan_full, 1.0f,
                                 ops::kBidirectionalFullWindow, o_full_t, exec);
    ops::ragged_mean_pool(hid_t, batch, pooled_t, exec);
    ops::linear(pooled_t, wout, proj_t, exec);
    ops::l2_normalize_fp32(proj_t, batch.num_seqs, kL2Eps, emb_t, exec);
    cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
    cuda_check(cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0), "instantiate graph");

    // Replay the EXACT SAME graphExec across 3 completely different ragged batches!
    const std::vector<std::vector<std::int32_t>> replay_batches{
        {33},
        {1, 64, 17, 100},
        {}, // 0 live sequences (all inert!)
    };

    const std::uint16_t kCanary = 0x3f81u;
    std::uint32_t seed          = 1100u;

    for (std::size_t b_idx = 0; b_idx < replay_batches.size(); ++b_idx) {
        const auto& lens          = replay_batches[b_idx];
        const std::int32_t s_real = static_cast<std::int32_t>(lens.size());
        std::vector<std::int32_t> cu(s_cap + 1, 0);
        for (std::int32_t s = 0; s < s_real; ++s) cu[s + 1] = cu[s] + lens[s];
        const std::int32_t t_real = cu[s_real];

        std::vector<float> qs_h(256 * 4 * t_cap), ks_h(256 * 2 * t_cap), vs_h(256 * 2 * t_cap);
        std::vector<float> qf_h(512 * 4 * t_cap), kf_h(512 * 1 * t_cap), vf_h(512 * 1 * t_cap);
        std::vector<float> hid_h(512 * t_cap);
        fill_uniform(qs_h, seed++, -0.25f, 0.25f);
        fill_uniform(ks_h, seed++, -0.25f, 0.25f);
        fill_uniform(vs_h, seed++, -1.0f, 1.0f);
        fill_uniform(qf_h, seed++, -0.18f, 0.18f);
        fill_uniform(kf_h, seed++, -0.18f, 0.18f);
        fill_uniform(vf_h, seed++, -1.0f, 1.0f);
        fill_uniform(hid_h, seed++, -1.5f, 1.5f);
        round_to_bf16(qs_h);
        round_to_bf16(ks_h);
        round_to_bf16(vs_h);
        round_to_bf16(qf_h);
        round_to_bf16(kf_h);
        round_to_bf16(vf_h);
        round_to_bf16(hid_h);

        const auto qs_b  = bf16_words(qs_h);
        const auto ks_b  = bf16_words(ks_h);
        const auto vs_b  = bf16_words(vs_h);
        const auto qf_b  = bf16_words(qf_h);
        const auto kf_b  = bf16_words(kf_h);
        const auto vf_b  = bf16_words(vf_h);
        const auto hid_b = bf16_words(hid_h);
        std::vector<std::uint16_t> swa_canary(256 * 4 * t_cap, kCanary);
        std::vector<std::uint16_t> full_canary(512 * 4 * t_cap, kCanary);

        cuda_check(cudaMemcpyAsync(d_cu.data(), cu.data(), cu.size() * 4, cudaMemcpyHostToDevice,
                                   stream),
                   "copy cu");
        cuda_check(cudaMemcpyAsync(d_ns.data(), &s_real, 4, cudaMemcpyHostToDevice, stream),
                   "copy ns");
        cuda_check(cudaMemcpyAsync(d_tt.data(), &t_real, 4, cudaMemcpyHostToDevice, stream),
                   "copy tt");
        cuda_check(cudaMemcpyAsync(d_q_swa.data(), qs_b.data(), qs_b.size() * 2,
                                   cudaMemcpyHostToDevice, stream),
                   "copy qs");
        cuda_check(cudaMemcpyAsync(d_k_swa.data(), ks_b.data(), ks_b.size() * 2,
                                   cudaMemcpyHostToDevice, stream),
                   "copy ks");
        cuda_check(cudaMemcpyAsync(d_v_swa.data(), vs_b.data(), vs_b.size() * 2,
                                   cudaMemcpyHostToDevice, stream),
                   "copy vs");
        cuda_check(cudaMemcpyAsync(d_q_full.data(), qf_b.data(), qf_b.size() * 2,
                                   cudaMemcpyHostToDevice, stream),
                   "copy qf");
        cuda_check(cudaMemcpyAsync(d_k_full.data(), kf_b.data(), kf_b.size() * 2,
                                   cudaMemcpyHostToDevice, stream),
                   "copy kf");
        cuda_check(cudaMemcpyAsync(d_v_full.data(), vf_b.data(), vf_b.size() * 2,
                                   cudaMemcpyHostToDevice, stream),
                   "copy vf");
        cuda_check(cudaMemcpyAsync(d_hid.data(), hid_b.data(), hid_b.size() * 2,
                                   cudaMemcpyHostToDevice, stream),
                   "copy hid");
        cuda_check(cudaMemcpyAsync(d_o_swa.data(), swa_canary.data(), swa_canary.size() * 2,
                                   cudaMemcpyHostToDevice, stream),
                   "init swa canary");
        cuda_check(cudaMemcpyAsync(d_o_full.data(), full_canary.data(), full_canary.size() * 2,
                                   cudaMemcpyHostToDevice, stream),
                   "init full canary");

        // Launch the EXACT SAME captured graph without recapture!
        cuda_check(cudaGraphLaunch(graphExec, stream), "graph launch");
        cuda_synchronize(stream);

        // Verify SWA attention
        std::vector<double> ref_swa;
        bidirectional_attention_fp64_oracle(qs_h, ks_h, vs_h, cu, s_real, 256, 4, 2, 1.0f, 512,
                                            ref_swa);
        const auto got_swa_w = from_device<std::uint16_t>(d_o_swa.data(), swa_canary.size());
        if (!ref_swa.empty()) {
            std::vector<double> got_swa(ref_swa.size());
            for (std::size_t i = 0; i < ref_swa.size(); ++i) got_swa[i] = bf16_to_f32(got_swa_w[i]);
            failures += verify_reduction("graph_replay SWA #" + std::to_string(b_idx), got_swa,
                                         ref_swa, {3e-3, 1.5e-2, 4e-2});
        }
        for (std::size_t i = ref_swa.size(); i < got_swa_w.size(); ++i) {
            if (got_swa_w[i] != kCanary) {
                std::cerr << "graph_replay SWA #" << b_idx << ": inert tail overwritten!\n";
                failures++;
                break;
            }
        }

        // Verify Full attention
        std::vector<double> ref_full;
        bidirectional_attention_fp64_oracle(qf_h, kf_h, vf_h, cu, s_real, 512, 4, 1, 1.0f,
                                            ops::kBidirectionalFullWindow, ref_full);
        const auto got_full_w = from_device<std::uint16_t>(d_o_full.data(), full_canary.size());
        if (!ref_full.empty()) {
            std::vector<double> got_full(ref_full.size());
            for (std::size_t i = 0; i < ref_full.size(); ++i)
                got_full[i] = bf16_to_f32(got_full_w[i]);
            failures += verify_reduction("graph_replay Full #" + std::to_string(b_idx), got_full,
                                         ref_full, {3e-3, 1.5e-2, 4e-2});
        }
        for (std::size_t i = ref_full.size(); i < got_full_w.size(); ++i) {
            if (got_full_w[i] != kCanary) {
                std::cerr << "graph_replay Full #" << b_idx << ": inert tail overwritten!\n";
                failures++;
                break;
            }
        }

        // Verify pooled -> linear -> Matryoshka L2 norm pipeline
        std::vector<double> ref_emb(static_cast<std::size_t>(256) * s_cap, 0.0);
        for (std::int32_t s = 0; s < s_real; ++s) {
            std::vector<double> pool(512, 0.0);
            for (std::int32_t i = 0; i < 512; ++i) {
                double sum = 0.0;
                for (std::int32_t t = cu[s]; t < cu[s + 1]; ++t) {
                    sum += static_cast<double>(hid_h[static_cast<std::size_t>(t) * 512 + i]);
                }
                pool[i] = bf16_to_f32(f32_to_bf16(static_cast<float>(sum / lens[s])));
            }
            std::vector<double> proj(256, 0.0);
            double sq = 0.0;
            for (std::int32_t r = 0; r < 256; ++r) {
                double acc = 0.0;
                for (std::int32_t k = 0; k < 512; ++k) {
                    acc += static_cast<double>(wout_h[static_cast<std::size_t>(r) * 512 + k]) *
                           pool[k];
                }
                const double p_bf16 = bf16_to_f32(f32_to_bf16(static_cast<float>(acc)));
                proj[r]             = p_bf16;
                sq += p_bf16 * p_bf16;
            }
            const double denom = std::max(std::sqrt(sq), static_cast<double>(kL2Eps));
            for (std::int32_t r = 0; r < 256; ++r) {
                ref_emb[static_cast<std::size_t>(s) * 256 + r] = proj[r] / denom;
            }
        }

        const auto got_emb_f = from_device<float>(d_emb.data(), ref_emb.size());
        std::vector<double> got_emb(got_emb_f.begin(), got_emb_f.end());
        if (s_real > 0) {
            std::vector<double> got_live(got_emb.begin(), got_emb.begin() + s_real * 256);
            std::vector<double> ref_live(ref_emb.begin(), ref_emb.begin() + s_real * 256);
            failures += verify_reduction("graph_replay pool+proj+l2 #" + std::to_string(b_idx),
                                         got_live, ref_live, {5e-3, 2e-2, 5e-2});
        }
        for (std::size_t i = static_cast<std::size_t>(s_real) * 256; i < got_emb_f.size(); ++i) {
            if (got_emb_f[i] != 0.0f) {
                std::cerr << "graph_replay emb #" << b_idx << ": inert slot non-zero!\n";
                failures++;
                break;
            }
        }
    }

    cudaGraphExecDestroy(graphExec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);

    std::cout << "[cuda_graph_replay] failures=" << failures
              << " (3 varying DeviceRaggedBatch replays, 0 recaptures)\n";
    return failures;
}

// ============================================================================
// Optional Microbenchmark (--bench)
// ============================================================================
void run_microbenchmarks() {
    auto exec = cuda_environment().default_execution;
    auto dev  = exec.device();
    cudaEvent_t ev0, ev1;
    cuda_check(cudaEventCreate(&ev0), "ev0");
    cuda_check(cudaEventCreate(&ev1), "ev1");

    auto bench_us = [&](const char* name, int iters, auto&& fn) {
        for (int i = 0; i < 40; ++i) fn();
        cuda_synchronize();
        cuda_check(cudaEventRecord(ev0, exec.stream()), "ev0");
        for (int i = 0; i < iters; ++i) fn();
        cuda_check(cudaEventRecord(ev1, exec.stream()), "ev1");
        cuda_check(cudaEventSynchronize(ev1), "sync");
        float ms = 0.0f;
        cuda_check(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
        std::printf("BENCH %-44s : %8.2f us\n", name, (ms * 1000.0f) / iters);
    };

    std::cout << "\n--- Microbenchmarks (RTX PRO 6000 Blackwell) ---\n";
    for (const std::int32_t t : {64, 512, 8192}) {
        // SWA D=256 (16 segments of T/16, or 1 segment of 64)
        const std::int32_t s_real = (t <= 64) ? 1 : (t / 256);
        const std::int32_t s_cap  = std::max(16, s_real);
        std::vector<std::int32_t> cu(s_cap + 1, 0);
        for (std::int32_t s = 0; s < s_real; ++s) cu[s + 1] = cu[s] + (t / s_real);
        DeviceBuffer d_cu = to_device(cu);
        DeviceBuffer d_ns = to_device(std::vector<std::int32_t>{s_real});
        DeviceBuffer d_tt = to_device(std::vector<std::int32_t>{cu[s_real]});
        ops::DeviceRaggedBatch batch{
            Tensor(d_cu.span(), DType::I32, {s_cap + 1}),
            Tensor(d_ns.span(), DType::I32, {1}),
            Tensor(d_tt.span(), DType::I32, {1}),
        };

        // SWA D=256
        {
            ops::AttentionHeadGeometry g{256, 4, 2};
            DeviceBuffer d_q(dev, static_cast<std::size_t>(256) * 4 * t * 2);
            DeviceBuffer d_k(dev, static_cast<std::size_t>(256) * 2 * t * 2);
            DeviceBuffer d_v(dev, static_cast<std::size_t>(256) * 2 * t * 2);
            DeviceBuffer d_o(dev, static_cast<std::size_t>(256) * 4 * t * 2);
            DeviceBuffer d_p(dev, ops::bidirectional_attention_plan_bytes(g, t, s_cap));
            ops::BidirectionalAttentionPlan plan{g, t, s_cap, d_p.span()};
            Tensor qt(d_q.span(), DType::BF16, {256, 4, t});
            Tensor kt(d_k.span(), DType::BF16, {256, 2, t});
            Tensor vt(d_v.span(), DType::BF16, {256, 2, t});
            Tensor ot(d_o.span(), DType::BF16, {256, 4, t});
            ops::prepare_bidirectional_attention_plan(batch, plan, exec);
            const std::string lbl = "bidir_attn SWA D=256 T=" + std::to_string(t) +
                                    " S=" + std::to_string(s_real);
            bench_us(lbl.c_str(), t == 8192 ? 50 : 200, [&]() {
                ops::bidirectional_attention(qt, kt, vt, plan, 1.0f, 512, ot, exec);
            });
        }
        // Full D=512
        {
            ops::AttentionHeadGeometry g{512, 4, 1};
            DeviceBuffer d_q(dev, static_cast<std::size_t>(512) * 4 * t * 2);
            DeviceBuffer d_k(dev, static_cast<std::size_t>(512) * 1 * t * 2);
            DeviceBuffer d_v(dev, static_cast<std::size_t>(512) * 1 * t * 2);
            DeviceBuffer d_o(dev, static_cast<std::size_t>(512) * 4 * t * 2);
            DeviceBuffer d_p(dev, ops::bidirectional_attention_plan_bytes(g, t, s_cap));
            ops::BidirectionalAttentionPlan plan{g, t, s_cap, d_p.span()};
            Tensor qt(d_q.span(), DType::BF16, {512, 4, t});
            Tensor kt(d_k.span(), DType::BF16, {512, 1, t});
            Tensor vt(d_v.span(), DType::BF16, {512, 1, t});
            Tensor ot(d_o.span(), DType::BF16, {512, 4, t});
            ops::prepare_bidirectional_attention_plan(batch, plan, exec);
            const std::string lbl = "bidir_attn Full D=512 T=" + std::to_string(t) +
                                    " S=" + std::to_string(s_real);
            bench_us(lbl.c_str(), t == 8192 ? 50 : 200, [&]() {
                ops::bidirectional_attention(qt, kt, vt, plan, 1.0f, ops::kBidirectionalFullWindow,
                                             ot, exec);
            });
        }
        // Fused GeGLU [4096, 512]
        {
            DeviceBuffer d_w(dev, static_cast<std::size_t>(4096) * 512 * 2);
            DeviceBuffer d_x(dev, static_cast<std::size_t>(512) * t * 2);
            DeviceBuffer d_y(dev, static_cast<std::size_t>(2048) * t * 2);
            Weight w = make_bf16_weight(d_w, 4096, 512);
            Tensor xt(d_x.span(), DType::BF16, {512, t});
            Tensor yt(d_y.span(), DType::BF16, {2048, t});
            const std::string lbl = "linear_geglu [4096,512] T=" + std::to_string(t);
            bench_us(lbl.c_str(), t == 8192 ? 50 : 200,
                     [&]() { ops::linear_geglu(xt, w, yt, exec); });
        }
        // Linear [12288, 512]
        {
            DeviceBuffer d_w(dev, static_cast<std::size_t>(12288) * 512 * 2);
            DeviceBuffer d_x(dev, static_cast<std::size_t>(512) * t * 2);
            DeviceBuffer d_y(dev, static_cast<std::size_t>(12288) * t * 2);
            Weight w = make_bf16_weight(d_w, 12288, 512);
            Tensor xt(d_x.span(), DType::BF16, {512, t});
            Tensor yt(d_y.span(), DType::BF16, {12288, t});
            const std::string lbl = "linear [12288,512] T=" + std::to_string(t);
            bench_us(lbl.c_str(), t == 8192 ? 50 : 200, [&]() { ops::linear(xt, w, yt, exec); });
        }
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (cuda_unavailable()) {
            std::cout << "SKIP: no usable CUDA device\n";
            return 77;
        }

        bool do_bench = false;
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--bench") do_bench = true;
        }

        int failures = 0;
        failures += test_scaled_embedding();
        std::cout << std::flush;
        failures += test_rmsnorm_variants();
        std::cout << std::flush;
        failures += test_post_rmsnorm_residual();
        std::cout << std::flush;
        failures += test_gelu_mul();
        std::cout << std::flush;
        failures += test_qkv_rmsnorm_rope_split();
        std::cout << std::flush;
        failures += test_bf16_linear_shapes();
        std::cout << std::flush;
        failures += test_linear_geglu();
        std::cout << std::flush;
        failures += test_pooling_and_l2norm();
        std::cout << std::flush;
        failures += test_bidirectional_attention();
        std::cout << std::flush;
        failures += test_cuda_graph_replay();
        std::cout << std::flush;

        if (do_bench && failures == 0) { run_microbenchmarks(); }

        std::cout << (failures == 0 ? "OK" : "FAIL")
                  << " embedding_ops (total_failures=" << failures << ")\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& ex) {
        std::cerr << "UNCAUGHT EXCEPTION: " << ex.what() << "\n";
        return 1;
    }
}
