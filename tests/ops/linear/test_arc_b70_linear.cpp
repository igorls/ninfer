#include "core/arena.h"
#include "core/buffer.h"
#include "core/device.h"
#include "core/platform.h"
#include "core/weight_view.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/packed_swiglu.h"
#include "ninfer/ops/weight_input.h"
#include "ops/direct_bf16_weight.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
namespace oracle = ninfer::test::quantized_weight;

namespace {

using Word = std::uint16_t;

Word bf16_bits(float f) { return test::f32_to_bf16(f); }
float bf16_val(Word w) { return test::bf16_to_f32(w); }

template <class T>
DeviceBuffer upload_vec(DeviceContext& ctx, const std::vector<T>& v) {
    DeviceBuffer buf(ctx.device(), v.size() * sizeof(T));
    buf.copy_from_host(v.data(), buf.size());
    return buf;
}

oracle::PackedWeight make_weight(QType qtype, int n, int k, std::uint32_t seed,
                                 bool allow_a4 = false) {
    if (qtype == QType::BF16) {
        const auto host = test::direct_bf16_weight::make_patterned(n, k, seed);
        oracle::PackedWeight result;
        result.payload.resize(host.bits.size() * sizeof(std::uint16_t));
        std::memcpy(result.payload.data(), host.bits.data(), result.payload.size());
        result.weight =
            host.device_weight({result.payload.data(), result.payload.size(), Device::cpu()});
        result.code_plane_bytes = result.payload.size();
        return result;
    }
    oracle::PatternedWeightOptions opt;
    if (qtype == QType::NVFP4_MUL) {
        opt.weight_scale = 0.003713f;
        opt.input_scale  = allow_a4 ? 0.001931f : 0.0f;
    } else if (qtype == QType::Q4_G64_FP16 || qtype == QType::Q8_G32_FP16) {
        opt.row_split_scale = oracle::RowSplitScalePattern::Small;
        opt.row_split_codes = oracle::RowSplitCodePattern::Hashed;
    }
    return oracle::make_patterned_weight(qtype, n, k, seed, opt);
}

std::vector<Word> make_activations(int k, int max_t, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.8f, 1.8f);
    std::vector<Word> x(static_cast<std::size_t>(k) * static_cast<std::size_t>(max_t));
    for (auto& w : x) w = bf16_bits(dist(rng));
    if (k >= 22) {
        std::fill_n(x.begin(), 16, bf16_bits(0.0f));
        x[21] = bf16_bits(10.0f);
    }
    return x;
}

const char* qtype_name(QType q) {
    switch (q) {
    case QType::Q4_G64_FP16:
        return "Q4_G64_FP16";
    case QType::Q8_G32_FP16:
        return "Q8_G32_FP16";
    case QType::BF16:
        return "BF16";
    case QType::NVFP4_MUL:
        return "NVFP4_MUL";
    case QType::MXFP8:
        return "MXFP8";
    default:
        return "UNKNOWN";
    }
}

const char* policy_name(ops::LinearPolicy p) {
    switch (p) {
    case ops::LinearPolicy::A16Only:
        return "A16Only";
    case ops::LinearPolicy::AllowA8:
        return "AllowA8";
    case ops::LinearPolicy::AllowA4:
        return "AllowA4";
    }
    return "UNKNOWN";
}

void verify_workspace_envelope(QType qtype, int n, int k, ops::LinearPolicy policy) {
    for (auto [lo, hi] :
         {std::pair{1, 4}, std::pair{5, 8}, std::pair{5, 16}, std::pair{1, 16}, std::pair{5, 64},
          std::pair{1, 512}, std::pair{1, 2050}}) {
        const auto cap = ops::linear_workspace_capacity_bytes(qtype, n, k, policy, lo, hi);
        for (int t : {lo, (lo + hi) / 2, hi}) {
            const auto pt = ops::linear_workspace_capacity_bytes(qtype, n, k, policy, t, t);
            if (pt > cap) {
                throw std::runtime_error(std::string("workspace envelope violated for ") +
                                         qtype_name(qtype) + " [" + std::to_string(n) + "," +
                                         std::to_string(k) + "] T=" + std::to_string(t));
            }
        }
    }
}

std::vector<double> quantize_group_i8_fp64(const std::vector<Word>& h_x, int col, int k,
                                           int group_size) {
    std::vector<double> qx(static_cast<std::size_t>(k), 0.0);
    const std::size_t base = static_cast<std::size_t>(col) * static_cast<std::size_t>(k);
    for (int g0 = 0; g0 < k; g0 += group_size) {
        const int g1 = std::min(g0 + group_size, k);
        float amax   = 0.0f;
        for (int i = g0; i < g1; ++i) {
            amax = std::max(amax, std::fabs(bf16_val(h_x[base + static_cast<std::size_t>(i)])));
        }
        const float scale     = amax / 127.0f;
        const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        for (int i = g0; i < g1; ++i) {
            const float v  = bf16_val(h_x[base + static_cast<std::size_t>(i)]);
            const float qf = std::clamp(std::nearbyint(v * inv_scale), -127.0f, 127.0f);
            qx[static_cast<std::size_t>(i)] = static_cast<double>(qf) * static_cast<double>(scale);
        }
    }
    return qx;
}

void verify_shape(DeviceContext& ctx, QType qtype, int n, int k, ops::LinearPolicy policy,
                  std::span<const int> token_counts, bool check_convenience_a16 = false,
                  bool unaligned_qdata_64 = false) {
    const int max_t = *std::max_element(token_counts.begin(), token_counts.end());
    auto host       = make_weight(qtype, n, k, static_cast<std::uint32_t>(n * 7 + k * 3 + 41),
                                  ops::allows_a4(policy));

    // Optionally shift weight backing by +16 bytes (16B aligned, NOT 64B aligned) to exercise
    // non-ESIMD SYCL fallback routes.
    const std::size_t pad_prefix = unaligned_qdata_64 ? 16U : 0U;
    std::vector<std::uint8_t> shifted_payload(pad_prefix + host.payload.size(), 0);
    std::memcpy(shifted_payload.data() + pad_prefix, host.payload.data(), host.payload.size());
    auto d_weight_buf = upload_vec(ctx, shifted_payload);
    const Weight w    = host.device_weight(d_weight_buf.span().subspan(pad_prefix));

    const auto h_x = make_activations(k, max_t, static_cast<std::uint32_t>(n + k + 17));
    auto d_x       = upload_vec(ctx, h_x);

    const std::size_t ws_cap = ops::linear_workspace_capacity_bytes(qtype, n, k, policy, 1, max_t);
    verify_workspace_envelope(qtype, n, k, policy);
    DeviceBuffer ws_buf(ctx.device(), std::max<std::size_t>(256, ws_cap));
    MemoryArena scratch(ws_buf.span());

    std::vector<Word> col0_ref;
    double worst_rel_l2  = 0.0;
    double worst_qrel_l2 = 0.0;
    std::mt19937 row_rng(static_cast<std::uint32_t>(n * 13 + k));

    for (int t : token_counts) {
        const std::size_t out_elems = static_cast<std::size_t>(n) * static_cast<std::size_t>(t);
        test::GuardedDeviceBuffer d_out(out_elems * sizeof(Word));
        d_out.fill(0xff);
        Tensor x(d_x.span(), DType::BF16, {k, t});
        Tensor y(d_out.span(), DType::BF16, {n, t});

        ops::linear(x, w, y, policy, scratch, ctx.execution_view());
        ctx.synchronize();

        if (scratch.used() != 0 || scratch.peak_used() > ws_cap) {
            throw std::runtime_error(std::string("workspace leak/overflow on ") + qtype_name(qtype));
        }
        if (d_out.verify_guards(qtype_name(qtype)) != 0) {
            throw std::runtime_error(std::string("guard overwrite on ") + qtype_name(qtype));
        }

        // Check col-0 0-bit invariance + independent FP64 oracle on col 0 and col t-1.
        std::vector<Word> observed(static_cast<std::size_t>(n));
        double err2 = 0.0, ref2 = 0.0;
        double qerr2 = 0.0, qref2 = 0.0;
        const bool is_a8_active =
            ops::allows_a8(policy) &&
            (qtype == QType::Q4_G64_FP16 || qtype == QType::Q8_G32_FP16);
        const int a8_group = (qtype == QType::Q4_G64_FP16) ? 64 : 32;
        std::vector<int> cols{0};
        if (t > 1) cols.push_back(t - 1);
        for (int col : cols) {
            d_out.copy_to_host(observed.data(), static_cast<std::size_t>(n) * sizeof(Word),
                               static_cast<std::size_t>(col) * static_cast<std::size_t>(n) *
                                   sizeof(Word));
            for (int r = 0; r < n; ++r) {
                if ((observed[static_cast<std::size_t>(r)] & 0x7f80u) == 0x7f80u) {
                    throw std::runtime_error(std::string("non-finite output on ") +
                                             qtype_name(qtype) + " T=" + std::to_string(t));
                }
            }
            if (col == 0) {
                if (col0_ref.empty()) {
                    col0_ref = observed;
                } else if (observed != col0_ref) {
                    std::size_t diffs = 0;
                    for (int r = 0; r < n; ++r) {
                        if (observed[r] != col0_ref[r]) ++diffs;
                    }
                    throw std::runtime_error(
                        std::string("col-0 invariance drift on ") + qtype_name(qtype) + " [" +
                        std::to_string(n) + "," + std::to_string(k) + "] " + policy_name(policy) +
                        " T=" + std::to_string(t) + " diffs=" + std::to_string(diffs));
                }
            }
            std::vector<double> qx;
            if (is_a8_active) { qx = quantize_group_i8_fp64(h_x, col, k, a8_group); }
            std::vector<int> sample_rows;
            if (n <= 128) {
                sample_rows.resize(static_cast<std::size_t>(n));
                for (int r = 0; r < n; ++r) sample_rows[static_cast<std::size_t>(r)] = r;
            } else {
                const int fixed[] = {0, 1, 7, 15, 31, 32, 63, 64, 127, 128, n / 2 - 1, n / 2,
                                     n - 2, n - 1};
                for (int r : fixed) {
                    if (r >= 0 && r < n) sample_rows.push_back(r);
                }
                for (int j = 0; j < 24; ++j) sample_rows.push_back(static_cast<int>(row_rng() % n));
            }
            for (int row : sample_rows) {
                double ref  = 0.0;
                double qref = 0.0;
                const std::size_t x_off =
                    static_cast<std::size_t>(col) * static_cast<std::size_t>(k);
                for (int kk = 0; kk < k; ++kk) {
                    const double wval = oracle::logical_weight_fp64(host, row, kk);
                    ref += static_cast<double>(bf16_val(h_x[x_off + static_cast<std::size_t>(kk)])) *
                           wval;
                    if (is_a8_active) { qref += qx[static_cast<std::size_t>(kk)] * wval; }
                }
                const double obs  = static_cast<double>(bf16_val(observed[static_cast<std::size_t>(row)]));
                const double diff = ref - obs;
                err2 += diff * diff;
                ref2 += ref * ref;
                if (is_a8_active) {
                    const double qdiff = qref - obs;
                    qerr2 += qdiff * qdiff;
                    qref2 += qref * qref;
                }
            }
        }
        const double rel_l2    = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
        // For synthetic small-K shapes (k < 1024), the injected 10.0f outlier in col 0 occupies
        // >= 1/8 of all G64 groups, raising exact INT8 quantization error vs unquantized FP64 to
        // ~0.0065-0.009; the semantic quantized-activation FP64 oracle below still requires <0.0025.
        const double raw_bound = (is_a8_active && k < 1024) ? 0.015 : 0.006;
        if (!std::isfinite(rel_l2) || !(rel_l2 < raw_bound)) {
            throw std::runtime_error(std::string("FP64 oracle failed on ") + qtype_name(qtype) +
                                     " [" + std::to_string(n) + "," + std::to_string(k) + "] " +
                                     policy_name(policy) + " T=" + std::to_string(t) +
                                     " rel_l2=" + std::to_string(rel_l2));
        }
        if (is_a8_active) {
            const double qrel_l2 = (qref2 > 0.0) ? std::sqrt(qerr2 / qref2) : std::sqrt(qerr2);
            if (!std::isfinite(qrel_l2) || !(qrel_l2 < 0.0025)) {
                throw std::runtime_error(std::string("A8 quantized FP64 oracle failed on ") +
                                         qtype_name(qtype) + " [" + std::to_string(n) + "," +
                                         std::to_string(k) + "] " + policy_name(policy) +
                                         " T=" + std::to_string(t) +
                                         " qrel_l2=" + std::to_string(qrel_l2));
            }
            worst_qrel_l2 = std::max(worst_qrel_l2, qrel_l2);
        }
        worst_rel_l2 = std::max(worst_rel_l2, rel_l2);

        // Also test 4-arg no-workspace A16 convenience overload when requested.
        if (check_convenience_a16 && policy == ops::LinearPolicy::A16Only &&
            (t == 1 || t == 8 || t == 64)) {
            test::GuardedDeviceBuffer d_out_conv(out_elems * sizeof(Word));
            d_out_conv.fill(0xff);
            Tensor y_conv(d_out_conv.span(), DType::BF16, {n, t});
            ops::linear(x, w, y_conv, ctx.execution_view());
            ctx.synchronize();
            if (d_out_conv.verify_guards("convenience A16") != 0) {
                throw std::runtime_error("guard overwrite in 4-arg ops::linear");
            }
            std::vector<Word> conv_col0(static_cast<std::size_t>(n));
            d_out_conv.copy_to_host(conv_col0.data(), static_cast<std::size_t>(n) * sizeof(Word));
            if (conv_col0 != col0_ref) {
                throw std::runtime_error(std::string("4-arg convenience col-0 mismatch on ") +
                                         qtype_name(qtype) + " T=" + std::to_string(t));
            }
        }
    }

    std::cout << "[PASS] " << qtype_name(qtype) << " [" << n << "," << k << "] "
              << policy_name(policy) << (unaligned_qdata_64 ? " (16B-aligned fallback)" : "")
              << " max_rel_l2=" << worst_rel_l2;
    if (worst_qrel_l2 > 0.0) std::cout << " max_qrel_l2=" << worst_qrel_l2;
    std::cout << " col0_inv=0-bit\n";
}

void verify_nan_quieting(DeviceContext& ctx) {
    constexpr int n = 128, k = 256;
    const std::array<std::pair<QType, ops::LinearPolicy>, 7> configs{{
        {QType::Q4_G64_FP16, ops::LinearPolicy::AllowA8},
        {QType::Q4_G64_FP16, ops::LinearPolicy::A16Only},
        {QType::Q8_G32_FP16, ops::LinearPolicy::AllowA8},
        {QType::Q8_G32_FP16, ops::LinearPolicy::A16Only},
        {QType::BF16, ops::LinearPolicy::A16Only},
        {QType::NVFP4_MUL, ops::LinearPolicy::A16Only},
        {QType::MXFP8, ops::LinearPolicy::A16Only},
    }};
    for (int t : {4, 16, 65}) {
        for (const auto& [qtype, policy] : configs) {
            auto host    = make_weight(qtype, n, k, 901U);
            auto dw      = upload_vec(ctx, host.payload);
            const auto w = host.device_weight(dw.span());
            auto h_x     = make_activations(k, t, 902U);
            // Col 0: quiet NaN; Col 1: signaling NaN; Col 2: finite control column.
            h_x[0 * k + 5] = 0x7fc1u; // qNaN
            h_x[1 * k + 7] = 0x7f81u; // sNaN
            auto dx        = upload_vec(ctx, h_x);
            const auto cap = ops::linear_workspace_capacity_bytes(qtype, n, k, policy, 1, t);
            DeviceBuffer ws_buf(ctx.device(), std::max<std::size_t>(256, cap));
            MemoryArena ws(ws_buf.span());
            DeviceBuffer dy(ctx.device(), std::size_t(n) * t * sizeof(Word));
            dy.fill(0xaa);
            Tensor x(dx.span(), DType::BF16, {k, t});
            Tensor y(dy.span(), DType::BF16, {n, t});
            ops::linear(x, w, y, policy, ws, ctx.execution_view());
            ctx.synchronize();
            std::vector<Word> out(std::size_t(n) * t);
            dy.copy_to_host(out.data(), dy.size());
            for (int col : {0, 1}) {
                for (int r = 0; r < n; ++r) {
                    const Word bits = out[static_cast<std::size_t>(col) * n + r];
                    if ((bits & 0x7fc0u) != 0x7fc0u) {
                        throw std::runtime_error(std::string("NaN-quieting failed for ") +
                                                 qtype_name(qtype) + " " + policy_name(policy) +
                                                 " T=" + std::to_string(t) +
                                                 " col=" + std::to_string(col) +
                                                 " row=" + std::to_string(r) +
                                                 " bits=" + std::to_string(bits));
                    }
                }
            }
            for (int r = 0; r < n; ++r) {
                const Word bits = out[2 * n + r];
                if ((bits & 0x7f80u) == 0x7f80u) {
                    throw std::runtime_error(std::string("NaN leaked into finite col 2 for ") +
                                             qtype_name(qtype) + " T=" + std::to_string(t));
                }
            }
        }
    }
    std::cout << "[PASS] NaN-quieting & isolation verified across all 7 format/policy routes (T=4,16,65)\n";
}

void verify_contracts_and_preparation(DeviceContext& ctx) {
    // 1. Verify prepare_linear_weight & describe_linear_weight on Q4_G64, Q8_G32, BF16.
    for (const auto qtype : {QType::Q4_G64_FP16, QType::Q8_G32_FP16, QType::BF16}) {
        const auto layout =
            (qtype == QType::BF16) ? QuantLayout::Contiguous : QuantLayout::RowSplit;
        const std::array<std::uint64_t, 2> shape{128, 256};
        const auto geom = weight_geometry(qtype, layout, shape);
        DeviceBuffer buf(ctx.device(), geom.bytes);
        buf.fill(0);
        const WeightParent parent{geom, ctx.device(), static_cast<const std::byte*>(buf.data())};
        const WeightView view{{128, 256}, {{&parent, 0, geom.elements}}};
        const ops::WeightInput input{view, ops::LinearPolicy::AllowA8};
        const auto prof = ops::describe_linear_weight({&input, 1});
        const auto prep = ops::prepare_linear_weight(input);
        if (prof != ops::linear_profile(prep) || prof.qtype != qtype || prof.n != 128 ||
            prof.k != 256 || prof.policy != ops::LinearPolicy::AllowA8) {
            throw std::runtime_error("prepare_linear_weight / describe_linear_weight mismatch");
        }
    }

    // 2. Verify gate_up_swiglu_down_workspace_bytes bounds.
    const std::size_t mlp_ws = ops::gate_up_swiglu_down_workspace_bytes(1024, 6656, 19968);
    if (mlp_ws == 0 || mlp_ws > 64ULL * 1024ULL * 1024ULL) {
        throw std::runtime_error("gate_up_swiglu_down_workspace_bytes out of expected range");
    }

    // 3. Verify invalid inputs throw std::invalid_argument.
    const auto expect_throw = [](const char* label, auto&& fn) {
        try {
            fn();
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error(std::string("expected std::invalid_argument for ") + label);
    };
    expect_throw("T=0 workspace", [] {
        (void)ops::linear_workspace_capacity_bytes(QType::Q4_G64_FP16, 128, 256,
                                                   ops::LinearPolicy::AllowA8, 0, 8);
    });
    expect_throw("max < min workspace", [] {
        (void)ops::linear_workspace_capacity_bytes(QType::Q8_G32_FP16, 128, 256,
                                                   ops::LinearPolicy::AllowA8, 16, 8);
    });
    expect_throw("unsupported qtype", [] {
        (void)ops::linear_workspace_capacity_bytes(QType::FP32, 128, 256,
                                                   ops::LinearPolicy::A16Only, 1, 8);
    });

    auto host    = make_weight(QType::BF16, 128, 256, 55U);
    auto dw      = upload_vec(ctx, host.payload);
    const auto w = host.device_weight(dw.span());
    DeviceBuffer io(ctx.device(), 256 * 8 * sizeof(Word));
    DeviceBuffer ws_buf(ctx.device(), 1024);
    MemoryArena ws(ws_buf.span());
    Tensor x_overlap(io.span(), DType::BF16, {256, 4});
    Tensor y_overlap(io.span(), DType::BF16, {128, 4});
    expect_throw("overlapping x and out", [&] {
        ops::linear(x_overlap, w, y_overlap, ops::LinearPolicy::A16Only, ws, ctx.execution_view());
    });
    Tensor wrong_dtype(io.span(), DType::FP16, {256, 4});
    DeviceBuffer dy(ctx.device(), 128 * 4 * sizeof(Word));
    Tensor y_ok(dy.span(), DType::BF16, {128, 4});
    expect_throw("wrong input dtype", [&] {
        ops::linear(wrong_dtype, w, y_ok, ops::LinearPolicy::A16Only, ws, ctx.execution_view());
    });

    std::cout << "[PASS] Contract, weight preparation & error-rejection checks passed\n";
}

void verify_fused_packed_swiglu_linear(DeviceContext& ctx) {
    struct SwiGluCase {
        QType qtype;
        int n;
        int k;
    };
    const std::array<SwiGluCase, 4> cases{{
        {QType::Q4_G64_FP16, 6656, 19968},
        {QType::Q8_G32_FP16, 6656, 19968},
        {QType::Q4_G64_FP16, 128, 320},
        {QType::Q8_G32_FP16, 256, 512},
    }};
    const std::vector<int> token_counts{1, 4, 5, 7, 8, 9, 14, 16, 17, 64, 128};
    const int max_t = token_counts.back();

    for (const auto& tc : cases) {
        auto host = make_weight(tc.qtype, tc.n, tc.k,
                                static_cast<std::uint32_t>(tc.n * 11 + tc.k * 5 + 7));
        auto dw   = upload_vec(ctx, host.payload);
        const Weight w = host.device_weight(dw.span());

        const auto h_gu =
            make_activations(2 * tc.k, max_t, static_cast<std::uint32_t>(tc.n + tc.k + 99));
        auto d_gu = upload_vec(ctx, h_gu);

        const std::size_t ws_cap = ops::linear_workspace_capacity_bytes(
            tc.qtype, tc.n, tc.k, ops::LinearPolicy::AllowA8, 1, max_t);
        DeviceBuffer ws_buf(ctx.device(), std::max<std::size_t>(256, ws_cap));
        MemoryArena scratch(ws_buf.span());
        DeviceBuffer d_act_ref(ctx.device(), std::size_t(tc.k) * max_t * sizeof(Word));
        DeviceBuffer d_act_fus(ctx.device(), std::size_t(tc.k) * max_t * sizeof(Word));

        std::vector<Word> col0_xmx_ref;
        for (int t : token_counts) {
            const std::size_t out_elems = static_cast<std::size_t>(tc.n) * static_cast<std::size_t>(t);
            test::GuardedDeviceBuffer d_out_ref(out_elems * sizeof(Word));
            test::GuardedDeviceBuffer d_out_fus(out_elems * sizeof(Word));
            d_out_ref.fill(0xee);
            d_out_fus.fill(0xdd);
            d_act_fus.fill(0x5a);

            Tensor gu(d_gu.span(), DType::BF16, {2 * tc.k, t});
            Tensor act_ref(d_act_ref.span(), DType::BF16, {tc.k, t});
            Tensor act_fus(d_act_fus.span(), DType::BF16, {tc.k, t});
            Tensor y_ref(d_out_ref.span(), DType::BF16, {tc.n, t});
            Tensor y_fus(d_out_fus.span(), DType::BF16, {tc.n, t});

            ops::packed_swiglu(gu, act_ref, ctx.execution_view());
            ops::linear(act_ref, w, y_ref, ops::LinearPolicy::AllowA8, scratch,
                        ctx.execution_view());
            ops::packed_swiglu_linear(gu, act_fus, w, y_fus, ops::LinearPolicy::AllowA8, scratch,
                                      ctx.execution_view());
            ctx.synchronize();

            if (scratch.used() != 0 || scratch.peak_used() > ws_cap) {
                throw std::runtime_error("packed_swiglu_linear workspace leak/overflow");
            }
            if (d_out_fus.verify_guards("packed_swiglu_linear") != 0) {
                throw std::runtime_error("packed_swiglu_linear guard overwrite");
            }
            std::vector<Word> h_ref(out_elems), h_fus(out_elems);
            d_out_ref.copy_to_host(h_ref.data(), out_elems * sizeof(Word));
            d_out_fus.copy_to_host(h_fus.data(), out_elems * sizeof(Word));
            if (h_ref != h_fus) {
                throw std::runtime_error(std::string("fused packed_swiglu_linear 0-bit mismatch on ") +
                                         qtype_name(tc.qtype) + " [" + std::to_string(tc.n) + "," +
                                         std::to_string(tc.k) + "] T=" + std::to_string(t));
            }
            // Fused AllowA8 path must not touch activated_scratch for any T >= 1.
            std::vector<Word> sentinel(std::size_t(tc.k));
            d_act_fus.copy_to_host(sentinel.data(), sentinel.size() * sizeof(Word));
            for (Word w_s : sentinel) {
                if (w_s != 0x5a5au) {
                    throw std::runtime_error("fused packed_swiglu_linear modified activated_scratch");
                }
            }
            std::vector<Word> col0(h_fus.begin(), h_fus.begin() + tc.n);
            if (col0_xmx_ref.empty()) {
                col0_xmx_ref = std::move(col0);
            } else if (col0 != col0_xmx_ref) {
                throw std::runtime_error(
                    std::string("fused packed_swiglu_linear col-0 drift on ") +
                    qtype_name(tc.qtype) + " T=" + std::to_string(t));
            }
        }
        std::cout << "[PASS] fused packed_swiglu_linear " << qtype_name(tc.qtype) << " [" << tc.n
                  << "," << tc.k << "] exact=0-bit col0_inv=0-bit\n";
    }
}

} // namespace

int main() {
    try {
        DeviceContext ctx;
        verify_contracts_and_preparation(ctx);
        verify_nan_quieting(ctx);
        verify_fused_packed_swiglu_linear(ctx);

        const std::vector<int> full_t{1, 2, 4, 5, 7, 8, 9, 14, 15, 16, 17, 64, 65, 128, 256, 512};
        const std::vector<int> med_t{1, 2, 4, 7, 8, 9, 14, 16, 64, 65, 256, 512};
        const std::vector<int> head_t{1, 4, 7, 8, 14, 16, 64, 256};

        // 1. Q4_G64_FP16 (Primary Text + DFlash2 + Vision + General + Chunked >2048 + Unaligned)
        verify_shape(ctx, QType::Q4_G64_FP16, 8704, 6656, ops::LinearPolicy::AllowA8, full_t);
        verify_shape(ctx, QType::Q4_G64_FP16, 8704, 6656, ops::LinearPolicy::A16Only, med_t, true);
        verify_shape(ctx, QType::Q4_G64_FP16, 6656, 4096, ops::LinearPolicy::AllowA8, med_t);
        verify_shape(ctx, QType::Q4_G64_FP16, 39936, 6656, ops::LinearPolicy::AllowA8, med_t);
        verify_shape(ctx, QType::Q4_G64_FP16, 6656, 19968, ops::LinearPolicy::AllowA8, med_t);
        verify_shape(ctx, QType::Q4_G64_FP16, 202112, 6656, ops::LinearPolicy::AllowA8, head_t);
        // Non-512 K (K=8960) & DFlash2 kernel_projection [1664, 6656] & odd/padded general shapes
        verify_shape(ctx, QType::Q4_G64_FP16, 1536, 8960, ops::LinearPolicy::AllowA8, med_t);
        verify_shape(ctx, QType::Q4_G64_FP16, 1664, 6656, ops::LinearPolicy::AllowA8, med_t);
        verify_shape(ctx, QType::Q4_G64_FP16, 80, 320, ops::LinearPolicy::AllowA8, full_t);
        verify_shape(ctx, QType::Q4_G64_FP16, 37, 131, ops::LinearPolicy::AllowA8, med_t);
        verify_shape(ctx, QType::Q4_G64_FP16, 37, 131, ops::LinearPolicy::A16Only, med_t, true);
        // 16B-aligned (non-64B) weight fallback -> SYCL W4A8 route
        verify_shape(ctx, QType::Q4_G64_FP16, 128, 512, ops::LinearPolicy::AllowA8, med_t, false,
                     true);
        // >2048 token chunking + tail-split (2050 = 1024 + 1026, both >= 5)
        const std::vector<int> chunk_t{8, 256, 2048, 2050};
        verify_shape(ctx, QType::Q4_G64_FP16, 128, 512, ops::LinearPolicy::AllowA8, chunk_t);

        // 2. Q8_G32_FP16 (Primary Vision + DFlash2 + lm_head + General)
        verify_shape(ctx, QType::Q8_G32_FP16, 4608, 1536, ops::LinearPolicy::AllowA8, full_t);
        verify_shape(ctx, QType::Q8_G32_FP16, 4608, 1536, ops::LinearPolicy::A16Only, med_t, true);
        verify_shape(ctx, QType::Q8_G32_FP16, 1536, 1536, ops::LinearPolicy::AllowA8, med_t);
        verify_shape(ctx, QType::Q8_G32_FP16, 8960, 1536, ops::LinearPolicy::AllowA8, med_t);
        verify_shape(ctx, QType::Q8_G32_FP16, 1536, 8960, ops::LinearPolicy::AllowA8, med_t);
        verify_shape(ctx, QType::Q8_G32_FP16, 4096, 6144, ops::LinearPolicy::AllowA8, med_t);
        verify_shape(ctx, QType::Q8_G32_FP16, 4096, 4096, ops::LinearPolicy::AllowA8, med_t);
        verify_shape(ctx, QType::Q8_G32_FP16, 6656, 4096, ops::LinearPolicy::AllowA8, med_t);
        verify_shape(ctx, QType::Q8_G32_FP16, 6144, 6656, ops::LinearPolicy::AllowA8, med_t);
        verify_shape(ctx, QType::Q8_G32_FP16, 2048, 6656, ops::LinearPolicy::AllowA8, med_t);
        verify_shape(ctx, QType::Q8_G32_FP16, 39936, 6656, ops::LinearPolicy::AllowA8, head_t);
        verify_shape(ctx, QType::Q8_G32_FP16, 6656, 19968, ops::LinearPolicy::AllowA8, med_t);
        verify_shape(ctx, QType::Q8_G32_FP16, 6656, 33280, ops::LinearPolicy::AllowA8, head_t);
        verify_shape(ctx, QType::Q8_G32_FP16, 202112, 6656, ops::LinearPolicy::AllowA8, head_t);
        verify_shape(ctx, QType::Q8_G32_FP16, 37, 131, ops::LinearPolicy::AllowA8, med_t);
        verify_shape(ctx, QType::Q8_G32_FP16, 80, 160, ops::LinearPolicy::AllowA8, med_t, false,
                     true);
        verify_shape(ctx, QType::Q8_G32_FP16, 128, 512, ops::LinearPolicy::AllowA8, chunk_t);

        // 3. BF16 (Direct: Vision patch [1536,1176], DFlash2 selector [256,6656], adapters, text)
        verify_shape(ctx, QType::BF16, 1536, 1176, ops::LinearPolicy::A16Only, full_t, true);
        verify_shape(ctx, QType::BF16, 256, 6656, ops::LinearPolicy::A16Only, full_t, true);
        verify_shape(ctx, QType::BF16, 4096, 6144, ops::LinearPolicy::A16Only, med_t);
        verify_shape(ctx, QType::BF16, 4096, 4096, ops::LinearPolicy::A16Only, med_t);
        verify_shape(ctx, QType::BF16, 6656, 4096, ops::LinearPolicy::A16Only, med_t);
        verify_shape(ctx, QType::BF16, 8704, 6656, ops::LinearPolicy::A16Only, med_t);
        verify_shape(ctx, QType::BF16, 202112, 6656, ops::LinearPolicy::A16Only, head_t);
        verify_shape(ctx, QType::BF16, 37, 131, ops::LinearPolicy::A16Only, med_t, true);

        // 4. NVFP4_MUL compatibility (full T=1..256 0-bit col-0 invariance)
        const std::vector<int> nvfp4_t{1, 2, 4, 8, 16, 17, 64, 129, 256};
        verify_shape(ctx, QType::NVFP4_MUL, 8704, 6656, ops::LinearPolicy::A16Only, nvfp4_t, true);
        verify_shape(ctx, QType::NVFP4_MUL, 39936, 6656, ops::LinearPolicy::AllowA4, nvfp4_t);
        verify_shape(ctx, QType::NVFP4_MUL, 6656, 19968, ops::LinearPolicy::AllowA4, nvfp4_t);

        // 5. MXFP8 compatibility (full T=1..256 0-bit col-0 invariance)
        const std::vector<int> mxfp8_t{1, 4, 8, 16, 17, 64, 256};
        verify_shape(ctx, QType::MXFP8, 4608, 1536, ops::LinearPolicy::A16Only, mxfp8_t, true);
        verify_shape(ctx, QType::MXFP8, 1536, 1536, ops::LinearPolicy::A16Only, mxfp8_t);
        verify_shape(ctx, QType::MXFP8, 1536, 8960, ops::LinearPolicy::A16Only, mxfp8_t);
        verify_shape(ctx, QType::MXFP8, 64, 96, ops::LinearPolicy::A16Only, mxfp8_t);

        std::cout << "ALL ARC PRO B70 LINEAR QUALIFICATION TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "FAIL: " << err.what() << '\n';
        return 1;
    }
}
