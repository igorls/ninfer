#include "core/decode_graph.h"
#include "core/device.h"
#include "core/weight.h"
#include "cuda_fixture.h"
#include "ninfer/ops/gated_rmsnorm_linear.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/rmsnorm.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;

constexpr int kHeadDim = 128;
constexpr int kHeads   = 32;
constexpr int kK       = kHeadDim * kHeads; // 4096
constexpr int kN       = 2048;

double sigmoid_f64(double v) { return 1.0 / (1.0 + std::exp(-v)); }
double silu_f64(double v) { return v * sigmoid_f64(v); }

double decode_e4m3fn(std::uint8_t code) {
    const int sign = (code >> 7) & 1;
    const int exp  = (code >> 3) & 0xf;
    const int mant = code & 0x7;
    double val     = 0.0;
    if (exp == 0)
        val = std::ldexp(static_cast<double>(mant), -9);
    else
        val = std::ldexp(static_cast<double>(8 + mant), exp - 10);
    return sign ? -val : val;
}

struct Fp8WeightFixture {
    DeviceBuffer payload;
    Weight weight;
    std::vector<double> decoded;
};

Fp8WeightFixture make_weight(QType qtype, std::uint32_t seed) {
    const bool f32               = qtype == QType::FP8_E4M3FN_ROW_FP32;
    const std::size_t code_bytes = std::size_t(kN) * kK;
    const std::size_t scale_off  = (code_bytes + 255) & ~std::size_t(255);
    const std::size_t elem_bytes = f32 ? 4 : 2;
    const std::size_t scale_bytes = std::size_t(kN) * elem_bytes;

    std::vector<std::uint8_t> codes(code_bytes);
    std::vector<double> scales(kN);
    std::vector<float> scales_f32(kN);
    std::vector<std::uint16_t> scales_bf16(kN);
    std::vector<double> decoded(code_bytes);

    constexpr std::uint8_t palette[]{0x28, 0x30, 0x32, 0x34, 0x38, 0x3c};
    for (int r = 0; r < kN; ++r) {
        const float raw_s = 0.02F + 0.003F * float((r * 13 + seed) % 17);
        if (f32) {
            scales_f32[r] = raw_s;
            scales[r]     = double(raw_s);
        } else {
            scales_bf16[r] = f32_to_bf16(raw_s);
            scales[r]      = double(bf16_to_f32(scales_bf16[r]));
        }
        for (int k = 0; k < kK; ++k) {
            const std::uint8_t c = palette[(r * 7 + k * 3 + seed) % 6] |
                                   (((r + k * 5) % 3 == 0) ? 0x80 : 0x00);
            codes[std::size_t(r) * kK + k]   = c;
            decoded[std::size_t(r) * kK + k] = decode_e4m3fn(c) * scales[r];
        }
    }

    auto dev = cuda_environment().context.device();
    DeviceBuffer payload(dev, scale_off + scale_bytes);
    payload.fill(0);
    CUDA_CHECK(cudaMemcpy(payload.data(), codes.data(), code_bytes, cudaMemcpyHostToDevice));
    if (f32) {
        CUDA_CHECK(cudaMemcpy(static_cast<std::uint8_t*>(payload.data()) + scale_off,
                              scales_f32.data(), scale_bytes, cudaMemcpyHostToDevice));
    } else {
        CUDA_CHECK(cudaMemcpy(static_cast<std::uint8_t*>(payload.data()) + scale_off,
                              scales_bf16.data(), scale_bytes, cudaMemcpyHostToDevice));
    }

    Weight w{};
    w.device           = dev;
    w.payload          = payload.data();
    w.payload_bytes    = payload.size();
    w.qtype            = qtype;
    w.group_size       = kK;
    w.shape[0]         = kN;
    w.shape[1]         = kK;
    w.shape[2]         = 1;
    w.shape[3]         = 1;
    w.padded_shape[0]  = kN;
    w.padded_shape[1]  = kK;
    w.padded_shape[2]  = 1;
    w.padded_shape[3]  = 1;
    w.ndim             = 2;
    w.qdata            = payload.data();
    w.qhigh            = nullptr;
    w.high_plane_bytes = 0;
    w.scales           = static_cast<std::uint8_t*>(payload.data()) + scale_off;
    w.n                = kN;
    w.k                = kK;
    w.group            = kK;
    w.layout           = f32 ? QuantLayout::RowScaleFp32 : QuantLayout::RowScale;
    w.scale_dtype      = f32 ? DType::FP32 : DType::BF16;
    w.scale_ne[0]      = kN;
    w.scale_ne[1]      = 1;
    w.scale_ne[2]      = 1;
    w.scale_ne[3]      = 1;
    w.scale_nb[0]      = static_cast<std::int64_t>(elem_bytes);
    w.scale_nb[1]      = static_cast<std::int64_t>(scale_bytes);
    w.scale_nb[2]      = w.scale_nb[1];
    w.scale_nb[3]      = w.scale_nb[1];

    return {std::move(payload), w, std::move(decoded)};
}

std::vector<double> reference_oracle(const std::vector<float>& x, const std::vector<float>& nw,
                                     const std::vector<float>& gate, float eps,
                                     ops::GatedRmsNormGate gtype,
                                     const std::vector<double>& decoded_w, int m) {
    std::vector<double> norm_x(std::size_t(kK) * m);
    for (int t = 0; t < m; ++t) {
        for (int h = 0; h < kHeads; ++h) {
            double sq = 0.0;
            for (int d = 0; d < kHeadDim; ++d) {
                const double xv = double(x[std::size_t(t) * kK + h * kHeadDim + d]);
                sq += xv * xv;
            }
            const double inv = 1.0 / std::sqrt(sq / double(kHeadDim) + double(eps));
            for (int d = 0; d < kHeadDim; ++d) {
                const std::size_t idx = std::size_t(t) * kK + h * kHeadDim + d;
                const double gv       = double(gate[idx]);
                const double act =
                    gtype == ops::GatedRmsNormGate::SiLU ? silu_f64(gv) : sigmoid_f64(gv);
                norm_x[idx] = double(x[idx]) * inv * double(nw[d]) * act;
            }
        }
    }
    std::vector<double> out(std::size_t(kN) * m, 0.0);
    for (int t = 0; t < m; ++t) {
        for (int r = 0; r < kN; ++r) {
            double sum = 0.0;
            for (int k = 0; k < kK; ++k) {
                sum += decoded_w[std::size_t(r) * kK + k] * norm_x[std::size_t(t) * kK + k];
            }
            out[std::size_t(t) * kN + r] = sum;
        }
    }
    return out;
}

int run_suite(QType qtype, ops::GatedRmsNormGate gtype, ops::LinearPolicy policy) {
    auto exec    = cuda_environment().context.execution_view();
    auto fixture = make_weight(qtype, qtype == QType::FP8_E4M3FN_ROW_FP32 ? 17u : 53u);
    const float eps = 1e-6F;
    int failed      = 0;

    for (int m : {1, 2, 3, 4, 8, 9, 16, 24, 33, 48, 49, 64, 129, 155}) {
        std::vector<float> x(std::size_t(kK) * m);
        std::vector<float> gate(std::size_t(kK) * m);
        std::vector<float> nw(kHeadDim);
        fill_uniform(x, 1001u + m * 19u, -2.0F, 2.0F);
        fill_uniform(gate, 2003u + m * 23u, -3.0F, 3.0F);
        fill_uniform(nw, 3007u, 0.25F, 1.75F);
        round_to_bf16(x);
        round_to_bf16(gate);
        round_to_bf16(nw);

        const auto ref = reference_oracle(x, nw, gate, eps, gtype, fixture.decoded, m);

        auto x_bits  = bf16_words(x);
        auto g_bits  = bf16_words(gate);
        auto nw_bits = bf16_words(nw);

        GuardedDeviceBuffer d_x(x_bits.size() * 2);
        GuardedDeviceBuffer d_g(g_bits.size() * 2);
        GuardedDeviceBuffer d_nw(nw_bits.size() * 2);
        GuardedDeviceBuffer d_out(std::size_t(kN) * m * 2);
        d_x.copy_from_host(x_bits.data(), x_bits.size() * 2);
        d_g.copy_from_host(g_bits.data(), g_bits.size() * 2);
        d_nw.copy_from_host(nw_bits.data(), nw_bits.size() * 2);

        const std::size_t ws_bytes = ops::gated_rmsnorm_linear_workspace_capacity_bytes(
            qtype, kN, kK, kHeadDim, policy, 1, m);
        if (m <= 3 && ws_bytes != 0) {
            std::cerr << "Expected zero workspace for fused M<=3 decode, got " << ws_bytes << "\n";
            ++failed;
        }
        GuardedDeviceBuffer d_ws(std::max<std::size_t>(ws_bytes, 256));
        MemoryArena arena(d_ws.span());

        Tensor t_x(d_x.data(), exec.device(), DType::BF16, {kHeadDim, kHeads, m});
        Tensor t_nw(d_nw.data(), exec.device(), DType::BF16, {kHeadDim});
        Tensor t_g(d_g.data(), exec.device(), DType::BF16, {kHeadDim, kHeads, m});
        Tensor t_out(d_out.data(), exec.device(), DType::BF16, {kN, m});

        const bool use_graph = (m == 1 || m == 8 || m == 24);
        if (use_graph) {
            DecodeGraphDefinition def;
            DecodeGraphExecutable graph;
            def.capture(exec.stream(), [&] {
                ops::gated_rmsnorm_linear(t_x, t_nw, t_g, eps, gtype, fixture.weight, t_out, policy,
                                          arena, exec);
            });
            graph.instantiate(def);
            graph.launch(exec.stream());
        } else {
            ops::gated_rmsnorm_linear(t_x, t_nw, t_g, eps, gtype, fixture.weight, t_out, policy,
                                      arena, exec);
        }
        cuda_synchronize(exec.stream());

        auto got = from_device_bf16(d_out.data(), ref.size());
        const bool uses_a8 = (policy == ops::LinearPolicy::AllowA8 && m > 48);
        // Repo-standard FP8 A8 criterion (matches kFp8GdnInputProjA8Tolerance).
        const ReductionCriterion crit =
            uses_a8 ? ReductionCriterion{0.04, 1.0 / 256.0, 0.06}
                    : ReductionCriterion{1.0 / 128.0, 1.0 / 128.0, 2.0 / 128.0};
        const std::string tag =
            std::string("gated_rmsnorm_linear ") +
            (qtype == QType::FP8_E4M3FN_ROW_FP32 ? "FP8_F32 " : "FP8_BF16 ") +
            (gtype == ops::GatedRmsNormGate::SiLU ? "SiLU " : "Sigmoid ") +
            (policy == ops::LinearPolicy::AllowA8 ? "A8 " : "A16 ") + "M=" + std::to_string(m);
        failed += verify_reduction(tag, got, ref, crit);

        // Verify BF16 semantic boundary parity against unfused gated_rmsnorm + linear at
        // M=48 (A16 boundary) and M=155 (rerank A8 TMA width).
        if (qtype == QType::FP8_E4M3FN_ROW_FP32 && gtype == ops::GatedRmsNormGate::Sigmoid &&
            policy == ops::LinearPolicy::AllowA8 && (m == 48 || m == 155)) {
            const std::size_t lin_ws = ops::linear_workspace_capacity_bytes(
                qtype, kN, kK, policy, m, m);
            GuardedDeviceBuffer d_norm(std::size_t(kK) * m * 2);
            GuardedDeviceBuffer d_unfused(std::size_t(kN) * m * 2);
            GuardedDeviceBuffer d_lin_ws(std::max<std::size_t>(lin_ws, 256));
            MemoryArena lin_arena(d_lin_ws.span());
            Tensor t_norm(d_norm.data(), exec.device(), DType::BF16, {kHeadDim, kHeads, m});
            Tensor t_unfused(d_unfused.data(), exec.device(), DType::BF16, {kN, m});
            ops::sigmoid_gated_rmsnorm(t_x, t_nw, t_g, eps, t_norm, exec);
            ops::linear(t_norm.view({kK, m}), fixture.weight, t_unfused, policy, lin_arena, exec);
            cuda_synchronize(exec.stream());
            const auto fused_bits   = from_device<std::uint16_t>(d_out.data(), ref.size());
            const auto unfused_bits = from_device<std::uint16_t>(d_unfused.data(), ref.size());
            std::size_t diffs       = 0;
            double max_abs_diff     = 0.0;
            for (std::size_t i = 0; i < ref.size(); ++i) {
                if (fused_bits[i] != unfused_bits[i]) {
                    ++diffs;
                    const double d = std::abs(bf16_to_f32(fused_bits[i]) -
                                              bf16_to_f32(unfused_bits[i]));
                    if (d > max_abs_diff) max_abs_diff = d;
                }
            }
            std::cout << tag << " vs unfused: " << diffs << "/" << ref.size()
                      << " words differ (max |d|=" << max_abs_diff << ")\n";
            if (diffs != 0) {
                std::cerr << tag << ": expected bit-exact parity with unfused BF16->FP8 boundary ("
                          << diffs << "/" << ref.size() << ")\n";
                ++failed;
            }
        }
        failed += d_x.verify_guards("x") + d_g.verify_guards("g") + d_nw.verify_guards("nw") +
                  d_out.verify_guards("out") + d_ws.verify_guards("ws");
    }
    return failed;
}

} // namespace

int main() {
    try {
        int failed = 0;
        failed += run_suite(QType::FP8_E4M3FN_ROW_FP32, ops::GatedRmsNormGate::Sigmoid,
                            ops::LinearPolicy::AllowA8);
        failed += run_suite(QType::FP8_E4M3FN_ROW_BF16, ops::GatedRmsNormGate::Sigmoid,
                            ops::LinearPolicy::AllowA8);
        failed += run_suite(QType::FP8_E4M3FN_ROW_BF16, ops::GatedRmsNormGate::SiLU,
                            ops::LinearPolicy::AllowA8);
        failed += run_suite(QType::FP8_E4M3FN_ROW_FP32, ops::GatedRmsNormGate::Sigmoid,
                            ops::LinearPolicy::A16Only);
        if (failed != 0) {
            std::cerr << "gated_rmsnorm_linear test failed with " << failed << " errors\n";
            return 1;
        }
        std::cout << "gated_rmsnorm_linear FP8 oracle tests PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Unhandled exception: " << e.what() << "\n";
        return 1;
    }
}
