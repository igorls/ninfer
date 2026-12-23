#include "ninfer/ops/embedding.h"
#include "ninfer/ops/gelu.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/layer_norm.h"
#include "ninfer/ops/logit_softcap.h"
#include "ninfer/ops/packed_swiglu.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/residual_add_rmsnorm.h"
#include "ninfer/ops/rmsnorm.h"

#include "cuda_fixture.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"
#include "ops/state_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr ReductionCriterion kBf16ReductionCriterion{
    /*relative_l2*/ 2.5e-3,
    /*gross_absolute*/ 2.0e-4,
    /*gross_relative_to_max_reference*/ 4.05e-3,
};

constexpr PointwiseCriterion kBf16PointwiseCriterion{
    /*absolute*/ 2.0e-5,
    /*relative*/ 4.05e-3,
};

std::vector<std::uint16_t> random_bf16(std::size_t n, std::uint32_t seed, float lo = -4.0f,
                                       float hi = 4.0f) {
    std::vector<float> f(n);
    fill_uniform(f, seed, lo, hi);
    return bf16_words(f);
}

int test_nvfp4_and_scaled_embedding() {
    auto& ctx       = cuda_environment().context;
    const auto exec = ctx.execution_view();
    int failures    = 0;

    // 1) Muse Glimmer NVFP4_MUL embedding [512, 6656] + scaled overload (independent FP64 oracle).
    constexpr int rows = 512, d = 6656;
    quantized_weight::PatternedWeightOptions opts;
    opts.weight_scale = 0.003713f;
    auto host_w       = quantized_weight::make_patterned_weight(QType::NVFP4_MUL, rows, d, 441u, opts);
    DeviceBuffer d_w  = to_device(host_w.payload);
    const Weight w    = host_w.device_weight(d_w.span());

    const std::vector<std::int32_t> ids{0, 1, 7, 127, 128, 255, 511, 17, 0};
    const int t = static_cast<int>(ids.size());
    DeviceBuffer d_ids = to_device(ids);
    GuardedDeviceBuffer d_out(static_cast<std::size_t>(d) * t * 2);

    for (const float scale : {1.0f, 22.627417f}) {
        d_out.fill(0x7d);
        Tensor id_t(d_ids.span(), DType::I32, {t});
        Tensor out_t(d_out.span(), DType::BF16, {d, t});
        if (scale == 1.0f) {
            ops::embedding(id_t, w, out_t, exec);
        } else {
            ops::embedding(id_t, w, scale, out_t, exec);
        }
        ctx.synchronize();

        std::vector<double> ref(static_cast<std::size_t>(d) * t);
        for (int col = 0; col < t; ++col) {
            for (int k = 0; k < d; ++k) {
                ref[static_cast<std::size_t>(col) * d + k] =
                    quantized_weight::detail::native_value(host_w.payload, host_w.geometry, 0,
                                                           ids[col], k) *
                    static_cast<double>(scale);
            }
        }
        const std::string lbl = "embedding NVFP4_MUL D=6656 scale=" + std::to_string(scale);
        failures += verify_pointwise(lbl, from_device_bf16(d_out.data(), ref.size()), ref,
                                     kBf16PointwiseCriterion);
        failures += d_out.verify_guards(lbl);
    }

    // 2) Scaled dense BF16 embedding at D=6656 (Muse Glimmer width).
    const auto tbl_bits = random_bf16(static_cast<std::size_t>(rows) * d, 501u, -2.0f, 2.0f);
    DeviceBuffer d_tbl  = to_device(tbl_bits);
    Weight dense_w{};
    dense_w.qtype           = QType::BF16;
    dense_w.layout          = QuantLayout::Contiguous;
    dense_w.device          = d_tbl.device();
    dense_w.payload         = d_tbl.data();
    dense_w.payload_bytes   = d_tbl.size();
    dense_w.qdata           = d_tbl.data();
    dense_w.ndim            = 2;
    dense_w.shape[0]        = rows;
    dense_w.shape[1]        = d;
    dense_w.padded_shape[0] = rows;
    dense_w.padded_shape[1] = d;
    dense_w.n               = rows;
    dense_w.k               = d;
    const float emb_scale   = std::sqrt(512.0f);
    Tensor id_t(d_ids.span(), DType::I32, {t});
    Tensor out_t(d_out.span(), DType::BF16, {d, t});
    ops::embedding(id_t, dense_w, emb_scale, out_t, exec);
    ctx.synchronize();
    std::vector<double> dense_ref(static_cast<std::size_t>(d) * t);
    for (int col = 0; col < t; ++col) {
        for (int k = 0; k < d; ++k) {
            dense_ref[static_cast<std::size_t>(col) * d + k] =
                static_cast<double>(bf16_to_f32(
                    tbl_bits[static_cast<std::size_t>(ids[col]) * d + k])) *
                static_cast<double>(emb_scale);
        }
    }
    failures += verify_pointwise("embedding BF16 scaled D=6656",
                                 from_device_bf16(d_out.data(), dense_ref.size()), dense_ref,
                                 kBf16PointwiseCriterion);
    failures += d_out.verify_guards("embedding BF16 scaled D=6656");
    return failures;
}

int test_unweighted_rmsnorm_and_packed_swiglu() {
    auto& ctx       = cuda_environment().context;
    const auto exec = ctx.execution_view();
    int failures    = 0;

    // Muse Glimmer shapes: H=6656, F=19968.
    constexpr int h = 6656, f = 19968;
    for (int t : {1, 8, 17}) {
        const auto x_bits  = random_bf16(static_cast<std::size_t>(h) * t, 601u + t);
        const auto gu_bits = random_bf16(static_cast<std::size_t>(2 * f) * t, 651u + t);

        // Unweighted RMSNorm (in-place AND out-of-place).
        for (bool inplace : {false, true}) {
            GuardedDeviceBuffer dx(x_bits.size() * 2);
            GuardedDeviceBuffer dy(x_bits.size() * 2);
            dx.copy_from_host(x_bits.data(), dx.bytes());
            dy.fill(0x7d);
            Tensor tx(dx.span(), DType::BF16, {h, t});
            Tensor ty(inplace ? dx.span() : dy.span(), DType::BF16, {h, t});
            ops::unweighted_rmsnorm(tx, 1.0e-5f, ty, exec);
            ctx.synchronize();

            std::vector<double> ref(x_bits.size());
            for (int col = 0; col < t; ++col) {
                double ss = 0.0;
                for (int i = 0; i < h; ++i) {
                    const double v = bf16_to_f32(x_bits[static_cast<std::size_t>(col) * h + i]);
                    ss += v * v;
                }
                const double inv = 1.0 / std::sqrt(ss / h + 1.0e-5);
                for (int i = 0; i < h; ++i) {
                    const std::size_t idx = static_cast<std::size_t>(col) * h + i;
                    ref[idx]              = static_cast<double>(bf16_to_f32(x_bits[idx])) * inv;
                }
            }
            const std::string lbl = "unweighted_rmsnorm H=6656 T=" + std::to_string(t) +
                                    (inplace ? " inplace" : " separate");
            failures += verify_reduction(
                lbl, from_device_bf16(inplace ? dx.data() : dy.data(), ref.size()), ref,
                kBf16ReductionCriterion);
            failures += dx.verify_guards(lbl) + dy.verify_guards(lbl);
        }

        // Packed SwiGLU [2*19968, T] -> [19968, T], verifying BF16 intermediate SiLU rounding.
        GuardedDeviceBuffer dgu(gu_bits.size() * 2);
        GuardedDeviceBuffer dact(static_cast<std::size_t>(f) * t * 2);
        dgu.copy_from_host(gu_bits.data(), dgu.bytes());
        dact.fill(0x7d);
        Tensor tgu(dgu.span(), DType::BF16, {2 * f, t});
        Tensor tact(dact.span(), DType::BF16, {f, t});
        ops::packed_swiglu(tgu, tact, exec);
        ctx.synchronize();

        std::vector<double> sref(static_cast<std::size_t>(f) * t);
        for (int col = 0; col < t; ++col) {
            for (int i = 0; i < f; ++i) {
                const std::size_t idx = static_cast<std::size_t>(col) * (2 * f) + i;
                const double g        = bf16_to_f32(gu_bits[idx]);
                const double u        = bf16_to_f32(gu_bits[idx + f]);
                const double silu_q   = bf16_to_f32(f32_to_bf16(static_cast<float>(g / (1.0 + std::exp(-g)))));
                sref[static_cast<std::size_t>(col) * f + i] = silu_q * u;
            }
        }
        const std::string slbl = "packed_swiglu F=19968 T=" + std::to_string(t);
        failures += verify_pointwise(slbl, from_device_bf16(dact.data(), sref.size()), sref,
                                     kBf16PointwiseCriterion);
        failures += dgu.verify_guards(slbl) + dact.verify_guards(slbl);
    }
    return failures;
}

int test_fused_post_rmsnorm_0bit_exact() {
    auto& ctx       = cuda_environment().context;
    const auto exec = ctx.execution_view();
    int failures    = 0;

    // CRITICAL contract (test_muse_projections.cpp:252): 0-bit exact equality with
    // unfused ops::rmsnorm + ops::residual_add + ops::rmsnorm across Muse Glimmer H=6656 and
    // smaller / larger widths + aligned & unaligned storage.
    for (int d : {128, 512, 6656, 10240}) {
        const auto w1_h = random_bf16(d, 701u + d, -1.5f, 1.5f);
        const auto w2_h = random_bf16(d, 702u + d, -1.5f, 1.5f);
        const std::vector<int> ts = (d == 6656) ? std::vector<int>{1, 8, 17, 129} : std::vector<int>{1, 17};
        for (int t : ts) {
            const auto res_h = random_bf16(static_cast<std::size_t>(d) * t, 710u + d + t);
            const auto br_h  = random_bf16(static_cast<std::size_t>(d) * t, 730u + d + t);
            for (const std::size_t lead : {std::size_t{0}, std::size_t{2}}) {
                if (lead != 0 && (d != 6656 || t != 17)) { continue; }
                for (bool post_off : {true, false}) {
                    for (bool next_off : {true, false}) {
                        if (!post_off && d != 6656) { continue; }
                        DeviceBuffer dw1(ctx.device(), lead + w1_h.size() * 2);
                        DeviceBuffer dw2(ctx.device(), lead + w2_h.size() * 2);
                        DeviceBuffer dr_ref(ctx.device(), lead + res_h.size() * 2);
                        DeviceBuffer db_ref(ctx.device(), lead + br_h.size() * 2);
                        DeviceBuffer dr_fus(ctx.device(), lead + res_h.size() * 2);
                        DeviceBuffer db_fus(ctx.device(), lead + br_h.size() * 2);
                        DeviceBuffer dt(ctx.device(), lead + res_h.size() * 2);
                        DeviceBuffer do_ref(ctx.device(), lead + res_h.size() * 2);
                        DeviceBuffer do_fus(ctx.device(), lead + res_h.size() * 2);

                        dw1.copy_from_host(w1_h.data(), w1_h.size() * 2, lead);
                        dw2.copy_from_host(w2_h.data(), w2_h.size() * 2, lead);
                        dr_ref.copy_from_host(res_h.data(), res_h.size() * 2, lead);
                        db_ref.copy_from_host(br_h.data(), br_h.size() * 2, lead);
                        dr_fus.copy_from_host(res_h.data(), res_h.size() * 2, lead);
                        db_fus.copy_from_host(br_h.data(), br_h.size() * 2, lead);

                        Tensor w1(dw1.span().subspan(lead), DType::BF16, {d});
                        Tensor w2(dw2.span().subspan(lead), DType::BF16, {d});
                        Tensor r_ref(dr_ref.span().subspan(lead), DType::BF16, {d, t});
                        Tensor b_ref(db_ref.span().subspan(lead), DType::BF16, {d, t});
                        Tensor tmp(dt.span().subspan(lead), DType::BF16, {d, t});
                        Tensor o_ref(do_ref.span().subspan(lead), DType::BF16, {d, t});
                        Tensor r_fus(dr_fus.span().subspan(lead), DType::BF16, {d, t});
                        Tensor b_fus(db_fus.span().subspan(lead), DType::BF16, {d, t});
                        Tensor o_fus(do_fus.span().subspan(lead), DType::BF16, {d, t});

                        ops::rmsnorm(b_ref, w1, 1.0e-8f, post_off, tmp, exec);
                        ops::residual_add(tmp, r_ref, exec);
                        ops::rmsnorm(r_ref, w2, 1.0e-5f, next_off, o_ref, exec);

                        ops::post_rmsnorm_residual_add_rmsnorm(r_fus, b_fus, w1, 1.0e-8f, post_off,
                                                               w2, 1.0e-5f, next_off, r_fus, o_fus,
                                                               exec);
                        ctx.synchronize();

                        const auto hr1 = from_device<std::uint16_t>(r_ref.data, res_h.size());
                        const auto hr2 = from_device<std::uint16_t>(r_fus.data, res_h.size());
                        const auto ho1 = from_device<std::uint16_t>(o_ref.data, res_h.size());
                        const auto ho2 = from_device<std::uint16_t>(o_fus.data, res_h.size());
                        const std::string lbl = "post_rmsnorm_residual_add_rmsnorm D=" +
                                                std::to_string(d) + " T=" + std::to_string(t) +
                                                " lead=" + std::to_string(lead);
                        failures += verify_exact((lbl + " residual").c_str(), hr2, hr1);
                        failures += verify_exact((lbl + " normalized").c_str(), ho2, ho1);
                    }
                }
            }
        }
    }

    // Also test Overload 1 (direct gains + output_scale), post_rmsnorm_residual_add,
    // residual_add_rmsnorm, and prescaled rmsnorm against independent FP64 oracles.
    for (int d : {512, 6656}) {
        const int t          = 9;
        const auto res_h     = random_bf16(static_cast<std::size_t>(d) * t, 811u + d);
        const auto br_h      = random_bf16(static_cast<std::size_t>(d) * t, 812u + d);
        const auto pw_h      = random_bf16(d, 813u + d, -1.5f, 1.5f);
        const auto nw_h      = random_bf16(d, 814u + d, -1.5f, 1.5f);
        const float eps      = 1.0e-6f;
        const float oscale   = 0.70710678f;

        DeviceBuffer dres = to_device(res_h), dbr = to_device(br_h);
        DeviceBuffer dpw = to_device(pw_h), dnw = to_device(nw_h);
        GuardedDeviceBuffer drout(res_h.size() * 2), dnout(res_h.size() * 2);
        Tensor tr(dres.span(), DType::BF16, {d, t}), tb(dbr.span(), DType::BF16, {d, t});
        Tensor tpw(dpw.span(), DType::BF16, {d}), tnw(dnw.span(), DType::BF16, {d});
        Tensor tro(drout.span(), DType::BF16, {d, t}), tno(dnout.span(), DType::BF16, {d, t});

        ops::post_rmsnorm_residual_add_rmsnorm(tr, tb, tpw, tnw, eps, oscale, tro, tno, exec);
        ctx.synchronize();

        std::vector<double> r_ref(res_h.size()), n_ref(res_h.size());
        for (int col = 0; col < t; ++col) {
            double bss = 0.0;
            for (int i = 0; i < d; ++i) {
                const double bv = bf16_to_f32(br_h[static_cast<std::size_t>(col) * d + i]);
                bss += bv * bv;
            }
            const double inv_b = 1.0 / std::sqrt(bss / d + eps);
            double rss         = 0.0;
            std::vector<double> r_pub(d);
            for (int i = 0; i < d; ++i) {
                const std::size_t idx = static_cast<std::size_t>(col) * d + i;
                const double r_val =
                    (static_cast<double>(bf16_to_f32(res_h[idx])) +
                     static_cast<double>(bf16_to_f32(br_h[idx])) * inv_b *
                         static_cast<double>(bf16_to_f32(pw_h[i]))) *
                    static_cast<double>(oscale);
                r_ref[idx] = r_val;
                r_pub[i]   = bf16_to_f32(f32_to_bf16(static_cast<float>(r_val)));
                rss += r_pub[i] * r_pub[i];
            }
            const double inv_r = 1.0 / std::sqrt(rss / d + eps);
            for (int i = 0; i < d; ++i) {
                const std::size_t idx = static_cast<std::size_t>(col) * d + i;
                n_ref[idx]            = r_pub[i] * inv_r * static_cast<double>(bf16_to_f32(nw_h[i]));
            }
        }
        failures += verify_reduction("post_rmsnorm_residual_add_rmsnorm direct r",
                                     from_device_bf16(drout.data(), r_ref.size()), r_ref,
                                     kBf16ReductionCriterion);
        failures += verify_reduction("post_rmsnorm_residual_add_rmsnorm direct n",
                                     from_device_bf16(dnout.data(), n_ref.size()), n_ref,
                                     kBf16ReductionCriterion);

        // Prescaled rmsnorm in-place.
        GuardedDeviceBuffer dpre(res_h.size() * 2);
        dpre.copy_from_host(res_h.data(), dpre.bytes());
        Tensor tpre(dpre.span(), DType::BF16, {d, t});
        ops::rmsnorm(tpre, tpw, eps, true, 0.25f, tpre, exec);
        ctx.synchronize();
        std::vector<double> pre_ref(res_h.size());
        for (int col = 0; col < t; ++col) {
            double ss = 0.0;
            for (int i = 0; i < d; ++i) {
                const double sv = bf16_to_f32(res_h[static_cast<std::size_t>(col) * d + i]) * 0.25;
                ss += sv * sv;
            }
            const double inv = 1.0 / std::sqrt(ss / d + eps);
            for (int i = 0; i < d; ++i) {
                const std::size_t idx = static_cast<std::size_t>(col) * d + i;
                pre_ref[idx] = (bf16_to_f32(res_h[idx]) * 0.25) * inv *
                               (1.0 + static_cast<double>(bf16_to_f32(pw_h[i])));
            }
        }
        failures += verify_reduction("rmsnorm prescaled inplace",
                                     from_device_bf16(dpre.data(), pre_ref.size()), pre_ref,
                                     kBf16ReductionCriterion);
    }
    return failures;
}

int test_vision_and_elementwise_and_indexing() {
    auto& ctx       = cuda_environment().context;
    const auto exec = ctx.execution_view();
    int failures    = 0;

    // 1) Muse Glimmer Vision layer_norm (D=1536) + embedding_interpolate_add (D=1536).
    {
        constexpr int d = 1536, patches = 64, rows = 1024;
        const auto x_h   = random_bf16(static_cast<std::size_t>(d) * patches, 901u);
        const auto w_h   = random_bf16(d, 902u, -1.5f, 1.5f);
        const auto b_h   = random_bf16(d, 903u, -1.0f, 1.0f);
        DeviceBuffer dx  = to_device(x_h), dw = to_device(w_h), db = to_device(b_h);
        GuardedDeviceBuffer dout(x_h.size() * 2);
        Tensor tx(dx.span(), DType::BF16, {d, patches}), tw(dw.span(), DType::BF16, {d}),
            tb(db.span(), DType::BF16, {d}), to(dout.span(), DType::BF16, {d, patches});
        ops::layer_norm(tx, tw, tb, 1.0e-6f, to, exec);
        ctx.synchronize();
        std::vector<double> ref(x_h.size());
        for (int p = 0; p < patches; ++p) {
            double mean = 0.0;
            for (int i = 0; i < d; ++i) mean += bf16_to_f32(x_h[static_cast<std::size_t>(p) * d + i]);
            mean /= d;
            double var = 0.0;
            for (int i = 0; i < d; ++i) {
                const double c = bf16_to_f32(x_h[static_cast<std::size_t>(p) * d + i]) - mean;
                var += c * c;
            }
            const double inv = 1.0 / std::sqrt(var / d + 1.0e-6);
            for (int i = 0; i < d; ++i) {
                const std::size_t idx = static_cast<std::size_t>(p) * d + i;
                ref[idx] = (bf16_to_f32(x_h[idx]) - mean) * inv * bf16_to_f32(w_h[i]) +
                           bf16_to_f32(b_h[i]);
            }
        }
        failures += verify_reduction("layer_norm Muse Vision D=1536",
                                     from_device_bf16(dout.data(), ref.size()), ref,
                                     kBf16ReductionCriterion);

        const auto tbl_h = random_bf16(static_cast<std::size_t>(d) * rows, 904u, -2.0f, 2.0f);
        std::vector<std::int32_t> idx_h(4 * patches);
        std::vector<float> wgt_h(4 * patches, 0.25f);
        for (int p = 0; p < patches; ++p) {
            for (int c = 0; c < 4; ++c) idx_h[p * 4 + c] = (p * 17 + c * 31) % rows;
        }
        DeviceBuffer dtbl = to_device(tbl_h), didx = to_device(idx_h), dwgt = to_device(wgt_h);
        GuardedDeviceBuffer dx_in(x_h.size() * 2);
        dx_in.copy_from_host(x_h.data(), dx_in.bytes());
        Tensor ttbl(dtbl.span(), DType::BF16, {d, rows}), tidx(didx.span(), DType::I32, {4, patches}),
            twgt(dwgt.span(), DType::FP32, {4, patches}), tx_in(dx_in.span(), DType::BF16, {d, patches});
        ops::embedding_interpolate_add(ttbl, tidx, twgt, tx_in, exec);
        ctx.synchronize();
        std::vector<double> iref(x_h.size());
        for (int p = 0; p < patches; ++p) {
            for (int i = 0; i < d; ++i) {
                double sum = 0.0;
                for (int c = 0; c < 4; ++c) {
                    sum += static_cast<double>(
                               bf16_to_f32(tbl_h[static_cast<std::size_t>(idx_h[p * 4 + c]) * d + i])) *
                           wgt_h[p * 4 + c];
                }
                const std::size_t pos = static_cast<std::size_t>(p) * d + i;
                iref[pos]             = static_cast<double>(bf16_to_f32(x_h[pos])) + sum;
            }
        }
        failures += verify_pointwise("embedding_interpolate_add Muse Vision D=1536",
                                     from_device_bf16(dx_in.data(), iref.size()), iref,
                                     kBf16PointwiseCriterion);
    }

    // 2) Muse Glimmer logit_softcap with multiplier != 1.0f at V=202112.
    {
        constexpr int v      = 202112;
        const float softcap  = 20.0f;
        const float mult     = 0.35355339f;
        const auto in_bits   = random_bf16(v, 951u, -60.0f, 60.0f);
        GuardedDeviceBuffer dx(static_cast<std::size_t>(v) * 2);
        dx.copy_from_host(in_bits.data(), dx.bytes());
        Tensor tx(dx.span(), DType::BF16, {v});
        ops::logit_softcap(tx, softcap, tx, exec, mult);
        ctx.synchronize();
        std::vector<double> ref(v);
        for (int i = 0; i < v; ++i) {
            ref[i] = static_cast<double>(softcap) *
                     std::tanh(static_cast<double>(bf16_to_f32(in_bits[i])) *
                               static_cast<double>(mult) / static_cast<double>(softcap));
        }
        failures += verify_pointwise("logit_softcap Muse V=202112 mult!=1",
                                     from_device_bf16(dx.data(), v), ref, kBf16PointwiseCriterion);
    }

    // 3) gelu_mul (contiguous + 2D strided in-place).
    {
        constexpr int d = 512, cols = 17;
        const auto g_h = random_bf16(static_cast<std::size_t>(d) * cols, 961u);
        const auto u_h = random_bf16(static_cast<std::size_t>(d) * cols, 962u);
        GuardedDeviceBuffer dg(g_h.size() * 2), du(u_h.size() * 2);
        dg.copy_from_host(g_h.data(), dg.bytes());
        du.copy_from_host(u_h.data(), du.bytes());
        Tensor tg(dg.span(), DType::BF16, {d, cols}), tu(du.span(), DType::BF16, {d, cols});
        ops::gelu_mul(tg, tu, ops::GeluMode::Exact, tg, exec);
        ctx.synchronize();
        std::vector<double> ref(g_h.size());
        for (std::size_t i = 0; i < ref.size(); ++i) {
            const double gv = bf16_to_f32(g_h[i]);
            ref[i]          = 0.5 * gv * (1.0 + std::erf(gv / std::sqrt(2.0))) * bf16_to_f32(u_h[i]);
        }
        failures += verify_pointwise("gelu_mul Exact inplace",
                                     from_device_bf16(dg.data(), ref.size()), ref,
                                     kBf16PointwiseCriterion);
    }

    // 4) gather(ConstStateFieldView) at D=6656 with active & inactive rows + gather_batch_rows +
    //    remap_ids_inplace + concat_bf16_features.
    {
        constexpr int d = 6656, slots = 5, batch = 4;
        const auto state_h = random_bf16(static_cast<std::size_t>(d) * slots, 971u);
        DeviceBuffer d_st  = to_device(state_h);
        Tensor dense_st(d_st.span(), DType::BF16, {d, slots});
        RecordStateFixture records(dense_st, 1);

        const std::vector<std::int32_t> active_h{1, 0, 2, 0};
        const std::vector<std::int64_t> off_h{records.byte_offset(3), kInvalidRecordOffset,
                                              records.byte_offset(1), kInvalidRecordOffset};
        DeviceBuffer d_act = to_device(active_h), d_off = to_device(off_h);
        GuardedDeviceBuffer d_out(static_cast<std::size_t>(d) * batch * 2);
        d_out.fill(0xcd);
        Tensor act_t(d_act.span(), DType::I32, {batch});
        Tensor off_t(d_off.span(), DType::I64, {batch});
        Tensor out_t(d_out.span(), DType::BF16, {d, batch});
        ops::gather(records.view(off_t), act_t, out_t, exec);
        ctx.synchronize();

        std::vector<std::uint16_t> expected(static_cast<std::size_t>(d) * batch, 0u);
        std::copy_n(state_h.begin() + 3 * d, d, expected.begin() + 0 * d);
        std::copy_n(state_h.begin() + 1 * d, d, expected.begin() + 2 * d);
        failures += verify_exact("gather ConstStateFieldView D=6656",
                                 from_device<std::uint16_t>(d_out.data(), expected.size()), expected);
        failures += d_out.verify_guards("gather ConstStateFieldView D=6656");

        // gather_batch_rows
        const std::vector<std::int32_t> row_sel{2, -1, 0, 4};
        DeviceBuffer d_rsel = to_device(row_sel);
        GuardedDeviceBuffer d_gbr(static_cast<std::size_t>(d) * batch * 2);
        Tensor gbr_src(d_st.span(), DType::BF16, {d, 1, slots});
        Tensor gbr_rows(d_rsel.span(), DType::I32, {batch});
        Tensor gbr_out(d_gbr.span(), DType::BF16, {d, 1, batch});
        ops::gather_batch_rows(gbr_src, gbr_rows, gbr_out, exec);
        ctx.synchronize();
        std::vector<std::uint16_t> gbr_exp(static_cast<std::size_t>(d) * batch, 0u);
        std::copy_n(state_h.begin() + 2 * d, d, gbr_exp.begin() + 0 * d);
        std::copy_n(state_h.begin() + 0 * d, d, gbr_exp.begin() + 2 * d);
        std::copy_n(state_h.begin() + 4 * d, d, gbr_exp.begin() + 3 * d);
        failures += verify_exact("gather_batch_rows D=6656",
                                 from_device<std::uint16_t>(d_gbr.data(), gbr_exp.size()), gbr_exp);

        // remap_ids_inplace
        const std::vector<std::int32_t> ids0{3, 0, 2, 1, 3};
        const std::vector<std::int32_t> map0{10, 20, 30, 40};
        DeviceBuffer dids = to_device(ids0), dmap = to_device(map0);
        Tensor tids(dids.span(), DType::I32, {5});
        ops::remap_ids_inplace(tids, static_cast<const std::int32_t*>(dmap.data()), 4, exec);
        ctx.synchronize();
        failures += verify_exact("remap_ids_inplace", from_device<std::int32_t>(dids, 5),
                                 std::vector<std::int32_t>{40, 10, 30, 20, 40});

        // concat_bf16_features
        const auto c1 = random_bf16(256 * 3, 981u), c2 = random_bf16(256 * 3, 982u);
        DeviceBuffer dc1 = to_device(c1), dc2 = to_device(c2);
        GuardedDeviceBuffer dco(512 * 3 * 2);
        Tensor tc1(dc1.span(), DType::BF16, {256, 3}), tc2(dc2.span(), DType::BF16, {256, 3}),
            tco(dco.span(), DType::BF16, {512, 3});
        ops::concat_bf16_features(tc1, tc2, tco, exec);
        ctx.synchronize();
        std::vector<std::uint16_t> cexp(512 * 3);
        for (int tok = 0; tok < 3; ++tok) {
            std::copy_n(c1.begin() + tok * 256, 256, cexp.begin() + tok * 512);
            std::copy_n(c2.begin() + tok * 256, 256, cexp.begin() + tok * 512 + 256);
        }
        failures += verify_exact("concat_bf16_features",
                                 from_device<std::uint16_t>(dco.data(), cexp.size()), cexp);
    }

    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable GPU device\n";
        return 77;
    }
    int failures = 0;
    try {
        failures += test_nvfp4_and_scaled_embedding();
        failures += test_unweighted_rmsnorm_and_packed_swiglu();
        failures += test_fused_post_rmsnorm_0bit_exact();
        failures += test_vision_and_elementwise_and_indexing();
    } catch (const std::exception& err) {
        std::cerr << "muse_elem_norm exception: " << err.what() << '\n';
        return 1;
    }
    std::cout << (failures ? "FAIL" : "OK") << " muse_elem_norm (Muse Glimmer B70 ops)\n";
    return failures ? 1 : 0;
}
