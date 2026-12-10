#include "core/decode_graph.h"
#include "core/platform.h"
#include "ops/graph_patch_check.h"
#include "mix/fp8/support.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::test;
namespace f = ninfer::test::hc::mix::fp8;

double sigmoid_f64(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double silu_f64(double x) { return x * sigmoid_f64(x); }

// Quantize FP64 directly to BF16 without intermediate FP32 double-rounding near midpoints
// (matches tests/ops/gated_residual/oracle.cpp and hc::update<Form::CombineNorm>).
std::uint16_t rounded_bf16_word(double value) {
    if (value == 0.0) return std::signbit(value) ? 0x8000 : 0;
    const auto bits               = std::bit_cast<std::uint64_t>(value);
    const int exponent            = int((bits >> 52) & 0x7ff) - 1023;
    const auto quantized_exponent = std::uint64_t(std::max(exponent - 7, -133) + 1023);
    const double quantum          = std::bit_cast<double>(quantized_exponent << 52);
    const double rounded          = std::nearbyint(value / quantum) * quantum;
    return f32_to_bf16(static_cast<float>(rounded));
}

struct FusedRef {
    std::vector<std::uint16_t> updated_bits;
    std::vector<double> output;
    std::vector<double> next_injection;
};

FusedRef compute_fused_oracle(const f::Weights& w, const std::vector<float>& residual,
                              const std::vector<float>& block_out,
                              const std::vector<float>* prev_inj,
                              const std::vector<float>& norm_weight, float eps, int m) {
    const int H = w.geometry.H;
    const int R = w.geometry.R;
    const int K = 4 * H;
    FusedRef ref;
    ref.updated_bits.resize(std::size_t(K) * m);
    ref.output.resize(std::size_t(H) * m);
    ref.next_injection.resize(std::size_t(4) * m);

    parallel_rows(m, std::uint64_t(m) * K * R, [&](int first, int last) {
        std::vector<double> z(K);
        std::vector<double> u_stream(H);
        std::vector<double> u_low(R);
        for (int col = first; col < last; ++col) {
            for (int s = 0; s < 4; ++s) {
                const double j = prev_inj ? double((*prev_inj)[col * 4 + s]) : 1.0;
                double sq_sum  = 0.0;
                for (int d = 0; d < H; ++d) {
                    const std::size_t idx = std::size_t(col) * K + s * H + d;
                    const double exact =
                        double(residual[idx]) + j * double(block_out[std::size_t(col) * H + d]);
                    const std::uint16_t bf = rounded_bf16_word(exact);
                    ref.updated_bits[idx]  = bf;
                    const double u         = double(bf16_to_f32(bf));
                    u_stream[d]            = u;
                    sq_sum += u * u;
                }
                const double inv = 1.0 / std::sqrt(sq_sum / double(H) + double(eps));
                for (int d = 0; d < H; ++d) {
                    z[s * H + d] = u_stream[d] * inv * (1.0 + double(norm_weight[s * H + d]));
                }
            }
            for (int r = 0; r < R; ++r) {
                double dot = 0.0;
                for (int k = 0; k < K; ++k) dot += double(w.wd[std::size_t(r) * K + k]) * z[k];
                u_low[r] = silu_f64(dot * 0.25);
            }
            for (int s = 0; s < 4; ++s) {
                double dot = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double iw = double(bf16_to_f32(w.inject.bits[std::size_t(s) * K + k]));
                    dot += iw * z[k];
                }
                ref.next_injection[col * 4 + s] = 2.0 * sigmoid_f64(dot * 0.25);
            }
            for (int d = 0; d < H; ++d) {
                double acc = 0.0;
                for (int s = 0; s < 4; ++s) {
                    const int row = s * H + d;
                    double dot    = 0.0;
                    for (int r = 0; r < R; ++r) dot += double(w.wu[std::size_t(row) * R + r]) * u_low[r];
                    acc += sigmoid_f64(dot) * z[row];
                }
                ref.output[std::size_t(col) * H + d] = acc * 0.25;
            }
        }
    });
    return ref;
}

int run_case(const f::Weights& w, int m, bool unit, bool final_mix, bool in_place,
             ops::LinearPolicy policy, bool graph, int repeats = 1) {
    auto exec    = cuda_environment().context.execution_view();
    const int H  = w.geometry.H;
    const int K  = 4 * H;
    const float eps = 1e-6F;

    std::vector<float> res(std::size_t(K) * m);
    std::vector<float> blk(std::size_t(H) * m);
    std::vector<float> prev_j(std::size_t(4) * m);
    std::vector<float> nw(K);
    fill_uniform(res, 101u + m * 7u, -2.0F, 2.0F);
    fill_uniform(blk, 203u + m * 11u, -1.5F, 1.5F);
    fill_uniform(prev_j, 307u + m * 13u, 0.05F, 1.95F);
    fill_uniform(nw, 409u, -0.5F, 0.5F);
    round_to_bf16(res);
    round_to_bf16(blk);
    round_to_bf16(nw);

    const auto ref = compute_fused_oracle(w, res, blk, unit ? nullptr : &prev_j, nw, eps, m);

    auto res_bits = bf16_words(res);
    auto blk_bits = bf16_words(blk);
    auto nw_bits  = bf16_words(nw);

    GuardedDeviceBuffer d_res(res_bits.size() * 2);
    GuardedDeviceBuffer d_blk(blk_bits.size() * 2);
    GuardedDeviceBuffer d_pj(prev_j.size() * sizeof(float));
    GuardedDeviceBuffer d_nw(nw_bits.size() * 2);
    GuardedDeviceBuffer d_upd(res_bits.size() * 2);
    GuardedDeviceBuffer d_out(std::size_t(H) * m * 2);
    GuardedDeviceBuffer d_nj(std::size_t(4) * m * sizeof(float));

    d_res.copy_from_host(res_bits.data(), res_bits.size() * 2);
    d_blk.copy_from_host(blk_bits.data(), blk_bits.size() * 2);
    d_pj.copy_from_host(prev_j.data(), prev_j.size() * sizeof(float));
    d_nw.copy_from_host(nw_bits.data(), nw_bits.size() * 2);

    auto bound = w.bound;
    bound.down.policy = policy;
    bound.up.policy   = policy;
    ops::HcFp8FinalMixWeights final_bound{bound.down, bound.up};

    const std::size_t ws_bytes =
        final_mix ? ops::hc_combine_norm_mix_workspace_capacity_bytes(final_bound, 1, m)
                  : ops::hc_combine_norm_mix_workspace_capacity_bytes(bound, 1, m);
    GuardedDeviceBuffer d_ws(std::max<std::size_t>(ws_bytes, 256));
    MemoryArena arena(d_ws.span());

    Tensor t_res(d_res.data(), exec.device(), DType::BF16, {H, 4, m});
    Tensor t_blk(d_blk.data(), exec.device(), DType::BF16, {H, m});
    Tensor t_pj(d_pj.data(), exec.device(), DType::FP32, {4, m});
    Tensor t_nw(d_nw.data(), exec.device(), DType::BF16, {H, 4});
    Tensor t_upd(in_place ? d_res.data() : d_upd.data(), exec.device(), DType::BF16, {H, 4, m});
    Tensor t_out(d_out.data(), exec.device(), DType::BF16, {H, m});
    Tensor t_nj(d_nj.data(), exec.device(), DType::FP32, {4, m});

    auto invoke = [&] {
        if (final_mix) {
            if (unit)
                ops::hc_combine_norm_mix(t_res, t_blk, t_nw, eps, final_bound, arena, t_upd, t_out,
                                         exec);
            else
                ops::hc_combine_norm_mix(t_res, t_blk, t_pj, t_nw, eps, final_bound, arena, t_upd,
                                         t_out, exec);
        } else {
            if (unit)
                ops::hc_combine_norm_mix(t_res, t_blk, t_nw, eps, bound, arena, t_upd, t_out, t_nj,
                                         exec);
            else
                ops::hc_combine_norm_mix(t_res, t_blk, t_pj, t_nw, eps, bound, arena, t_upd, t_out,
                                         t_nj, exec);
        }
    };

    DecodeGraphDefinition def;
    DecodeGraphExecutable g;
    if (graph) {
        def.capture(exec.stream(), invoke);
        g.instantiate(def);
    }

    int failed = 0;
    const std::string tag = "hc_combine_norm_mix FP8 H=" + std::to_string(H) +
                            " M=" + std::to_string(m) + (unit ? " unit" : " inj") +
                            (final_mix ? " final" : " block") + (in_place ? " inplace" : " oop") +
                            (policy == ops::LinearPolicy::AllowA8 ? " A8" : " A16") +
                            (graph ? " graph" : "");
    const ReductionCriterion out_crit =
        (policy == ops::LinearPolicy::AllowA8 && m > 8)
            ? ReductionCriterion{2.5 / 100.0, 2.5 / 100.0, 6.0 / 100.0}
            : ReductionCriterion{1.0 / 128.0, 1.0 / 128.0, 2.0 / 128.0};

    std::vector<std::uint16_t> base_upd;
    std::vector<std::uint16_t> base_out_bits;
    std::vector<std::uint32_t> base_nj_bits;
    for (int repeat = 0; repeat < repeats; ++repeat) {
        if (repeat > 0) {
            if (in_place) { d_res.copy_from_host(res_bits.data(), res_bits.size() * 2); }
            d_upd.fill(static_cast<std::uint8_t>(0x5a ^ repeat));
            d_out.fill(static_cast<std::uint8_t>(0xa5 ^ repeat));
            d_nj.fill(static_cast<std::uint8_t>(0x3c ^ repeat));
            d_ws.fill(static_cast<std::uint8_t>(0xc3 ^ repeat));
        }
        if (graph) {
            g.launch(exec.stream());
        } else {
            invoke();
        }
        cuda_synchronize(exec.stream());

        auto got_upd = from_device<std::uint16_t>(in_place ? d_res.data() : d_upd.data(),
                                                  ref.updated_bits.size());
        auto got_out_bits = from_device<std::uint16_t>(d_out.data(), ref.output.size());
        auto got_nj_bits =
            final_mix ? std::vector<std::uint32_t>{}
                      : from_device<std::uint32_t>(d_nj.data(), ref.next_injection.size());

        if (repeat == 0) {
            const std::string upd_label = tag + " updated_residual";
            failed += verify_exact(upd_label.c_str(), got_upd, ref.updated_bits);

            auto got_out = from_device_bf16(d_out.data(), ref.output.size());
            failed += verify_reduction(tag + " output", got_out, ref.output, out_crit);

            if (!final_mix) {
                auto got_nj_f = from_device<float>(d_nj.data(), ref.next_injection.size());
                std::vector<double> got_nj(got_nj_f.begin(), got_nj_f.end());
                failed += verify_reduction(tag + " next_injection", got_nj, ref.next_injection,
                                           ReductionCriterion{1.0 / 128.0, 1.0 / 128.0, 2.0 / 128.0});
            }
            if (repeats > 1) {
                base_upd      = std::move(got_upd);
                base_out_bits = std::move(got_out_bits);
                base_nj_bits  = std::move(got_nj_bits);
            }
        } else {
            const std::string rtag = tag + " iter=" + std::to_string(repeat);
            const int diff =
                verify_exact((rtag + " updated_residual").c_str(), got_upd, base_upd) +
                verify_exact((rtag + " output_bits").c_str(), got_out_bits, base_out_bits) +
                (final_mix
                     ? 0
                     : verify_exact((rtag + " next_injection_bits").c_str(), got_nj_bits,
                                    base_nj_bits));
            failed += diff;
            if (diff != 0) break;
        }
        failed += d_res.verify_guards("res") + d_blk.verify_guards("blk") +
                  d_upd.verify_guards("upd") + d_out.verify_guards("out") +
                  d_nj.verify_guards("nj") + d_ws.verify_guards("ws");
    }
    return failed;
}

int verify_width_invariance(const f::Weights& w, bool unit) {
    auto exec       = cuda_environment().context.execution_view();
    const int H     = w.geometry.H;
    const int K     = 4 * H;
    const float eps = 1e-6F;
    const int base_m = 140;
    const int max_m  = 562;

    std::vector<float> res(std::size_t(K) * max_m);
    std::vector<float> blk(std::size_t(H) * max_m);
    std::vector<float> prev_j(std::size_t(4) * max_m);
    std::vector<float> nw(K);
    fill_uniform(res, 701u, -2.0F, 2.0F);
    fill_uniform(blk, 809u, -1.5F, 1.5F);
    fill_uniform(prev_j, 907u, 0.05F, 1.95F);
    fill_uniform(nw, 409u, -0.5F, 0.5F);
    round_to_bf16(res);
    round_to_bf16(blk);
    round_to_bf16(nw);

    const auto res_bits = bf16_words(res);
    const auto blk_bits = bf16_words(blk);
    const auto nw_bits  = bf16_words(nw);

    auto bound        = w.bound;
    bound.down.policy = ops::LinearPolicy::AllowA8;
    bound.up.policy   = ops::LinearPolicy::AllowA8;

    auto run_m = [&](int m) {
        GuardedDeviceBuffer d_res(std::size_t(K) * m * 2);
        GuardedDeviceBuffer d_blk(std::size_t(H) * m * 2);
        GuardedDeviceBuffer d_pj(std::size_t(4) * m * sizeof(float));
        GuardedDeviceBuffer d_nw(nw_bits.size() * 2);
        GuardedDeviceBuffer d_upd(std::size_t(K) * m * 2);
        GuardedDeviceBuffer d_out(std::size_t(H) * m * 2);
        GuardedDeviceBuffer d_nj(std::size_t(4) * m * sizeof(float));

        d_res.copy_from_host(res_bits.data(), std::size_t(K) * m * 2);
        d_blk.copy_from_host(blk_bits.data(), std::size_t(H) * m * 2);
        d_pj.copy_from_host(prev_j.data(), std::size_t(4) * m * sizeof(float));
        d_nw.copy_from_host(nw_bits.data(), nw_bits.size() * 2);

        const std::size_t ws_bytes = ops::hc_combine_norm_mix_workspace_capacity_bytes(bound, 1, m);
        GuardedDeviceBuffer d_ws(std::max<std::size_t>(ws_bytes, 256));
        MemoryArena arena(d_ws.span());

        Tensor t_res(d_res.data(), exec.device(), DType::BF16, {H, 4, m});
        Tensor t_blk(d_blk.data(), exec.device(), DType::BF16, {H, m});
        Tensor t_pj(d_pj.data(), exec.device(), DType::FP32, {4, m});
        Tensor t_nw(d_nw.data(), exec.device(), DType::BF16, {H, 4});
        Tensor t_upd(d_upd.data(), exec.device(), DType::BF16, {H, 4, m});
        Tensor t_out(d_out.data(), exec.device(), DType::BF16, {H, m});
        Tensor t_nj(d_nj.data(), exec.device(), DType::FP32, {4, m});

        if (unit)
            ops::hc_combine_norm_mix(t_res, t_blk, t_nw, eps, bound, arena, t_upd, t_out, t_nj,
                                     exec);
        else
            ops::hc_combine_norm_mix(t_res, t_blk, t_pj, t_nw, eps, bound, arena, t_upd, t_out,
                                     t_nj, exec);
        cuda_synchronize(exec.stream());

        return std::tuple{from_device<std::uint16_t>(d_upd.data(), std::size_t(K) * base_m),
                          from_device<std::uint16_t>(d_out.data(), std::size_t(H) * base_m),
                          from_device<std::uint32_t>(d_nj.data(), std::size_t(4) * base_m)};
    };

    const auto [ref_upd, ref_out, ref_nj] = run_m(base_m);
    int failed                            = 0;
    for (int m : {280, max_m}) {
        const auto [got_upd, got_out, got_nj] = run_m(m);
        const std::string tag = "width_invariance M=" + std::to_string(m) +
                                (unit ? " unit" : " inj");
        failed += verify_exact((tag + " updated_residual").c_str(), got_upd, ref_upd);
        failed += verify_exact((tag + " output").c_str(), got_out, ref_out);
        failed += verify_exact((tag + " next_injection").c_str(), got_nj, ref_nj);
    }
    return failed;
}

int verify_fused_launch_count(const f::Weights& w) {
    auto exec       = cuda_environment().context.execution_view();
    const int H     = w.geometry.H;
    const int K     = 4 * H;
    const float eps = 1e-6F;
    auto bound      = w.bound;
    bound.down.policy = ops::LinearPolicy::AllowA8;
    bound.up.policy   = ops::LinearPolicy::AllowA8;

    int failed = 0;
    for (int m : {128, 512, 2048, 4096}) {
        GuardedDeviceBuffer d_res(std::size_t(K) * m * 2);
        GuardedDeviceBuffer d_blk(std::size_t(H) * m * 2);
        GuardedDeviceBuffer d_pj(std::size_t(4) * m * sizeof(float));
        GuardedDeviceBuffer d_nw(std::size_t(K) * 2);
        GuardedDeviceBuffer d_upd(std::size_t(K) * m * 2);
        GuardedDeviceBuffer d_out(std::size_t(H) * m * 2);
        GuardedDeviceBuffer d_nj(std::size_t(4) * m * sizeof(float));
        const std::size_t ws_bytes = ops::hc_combine_norm_mix_workspace_capacity_bytes(bound, 1, m);
        GuardedDeviceBuffer d_ws(std::max<std::size_t>(ws_bytes, 256));
        MemoryArena arena(d_ws.span());

        Tensor t_res(d_res.data(), exec.device(), DType::BF16, {H, 4, m});
        Tensor t_blk(d_blk.data(), exec.device(), DType::BF16, {H, m});
        Tensor t_pj(d_pj.data(), exec.device(), DType::FP32, {4, m});
        Tensor t_nw(d_nw.data(), exec.device(), DType::BF16, {H, 4});
        Tensor t_upd(d_upd.data(), exec.device(), DType::BF16, {H, 4, m});
        Tensor t_out(d_out.data(), exec.device(), DType::BF16, {H, m});
        Tensor t_nj(d_nj.data(), exec.device(), DType::FP32, {4, m});

        CapturedKernelSequence capture(exec, [&](auto view) {
            ops::hc_combine_norm_mix(t_res, t_blk, t_pj, t_nw, eps, bound, arena, t_upd, t_out,
                                     t_nj, view);
        });
        if (capture.params().size() != 4) {
            std::cerr << "hc_combine_norm_mix M=" << m << " expected 4 kernel nodes, got "
                      << capture.params().size() << "\n";
            ++failed;
        }
    }
    return failed;
}

} // namespace

int main() {
#if !NINFER_TARGET_RTX5090
    return 77;
#else
    try {
        f::Weights w2048(f::Pattern::Dense, f::kH2048);
        int failed = 0;
        for (int m :
             {1, 2, 3, 4, 5, 8, 16, 17, 24, 32, 33, 64, 128, 257, 321, 512, 615, 2048, 4096}) {
            failed += run_case(w2048, m, false, false, true, ops::LinearPolicy::AllowA8,
                               m == 1 || m == 8 || m == 33 || m == 64 || m == 2048,
                               (m == 257 || m == 615) ? 20 : 1);
            if (m == 1 || m == 3 || m == 8 || m == 24 || m == 64 || m == 257) {
                failed += run_case(w2048, m, true, false, false, ops::LinearPolicy::AllowA8, false);
                failed += run_case(w2048, m, false, true, true, ops::LinearPolicy::AllowA8, false);
                failed += run_case(w2048, m, false, false, true, ops::LinearPolicy::A16Only, false);
            }
        }
        failed += verify_width_invariance(w2048, false);
        failed += verify_width_invariance(w2048, true);
        failed += verify_fused_launch_count(w2048);
        if (failed != 0) {
            std::cerr << "hc_combine_norm_mix FP8 test failed with " << failed << " errors\n";
            return 1;
        }
        std::cout << "hc_combine_norm_mix FP8 H=2048 oracle tests PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Unhandled exception: " << e.what() << "\n";
        return 1;
    }
#endif
}
