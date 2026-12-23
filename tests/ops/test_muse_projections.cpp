#include "core/buffer.h"
#include "core/device.h"
#include "core/platform.h"
#include "ninfer/ops/dynamic_grouped_conv.h"
#include "ninfer/ops/vision_patch.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_topk.h"
#include "ninfer/ops/logit_softcap.h"
#include "ninfer/ops/packed_swiglu.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/residual_add_rmsnorm.h"
#include "ninfer/ops/rmsnorm.h"
#include "ops/linear/weights.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

using namespace ninfer;

namespace {
namespace oracle = ninfer::test::quantized_weight;
using Word       = std::uint16_t;

Word bits(float f) {
    const auto u = std::bit_cast<std::uint32_t>(f);
    return Word((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

float value(Word w) { return std::bit_cast<float>(std::uint32_t(w) << 16); }

template <class T>
DeviceBuffer upload(DeviceContext& ctx, const std::vector<T>& v) {
    DeviceBuffer buffer(ctx.device(), v.size() * sizeof(T));
    buffer.copy_from_host(v.data(), buffer.size());
    return buffer;
}

template <typename Decode>
float nearest(float x, int maximum, Decode decode) {
    double distance = std::numeric_limits<double>::infinity(), best = 0;
    for (int i = 0; i <= maximum; ++i) {
        const double d = std::abs(decode(i) - std::abs(double(x)));
        if (d < distance || (d == distance && i % 2 == 0)) {
            distance = d;
            best     = decode(i);
        }
    }
    return std::copysign(float(best), x);
}

// Brute-force nearest-even quantization of the represented input. Scales and
// codes are rounded separately. The matrix multiplier is applied to the dot.
void calibrate(std::vector<double>& input, float multiplier) {
    for (std::size_t j = 0; j < input.size(); j += 16) {
        float maximum = 0;
        for (int d = 0; d < 16; ++d) maximum = std::max(maximum, std::abs(float(input[j + d])));
        const float scale = nearest(maximum / multiplier / 6.f, 126, oracle::detail::decode_e4m3fn);
        for (int d = 0; d < 16; ++d) {
            const float x    = float(input[j + d]) / multiplier;
            const float code = scale ? nearest(x / scale, 7, oracle::detail::decode_e2m1) : 0.f;
            input[j + d]     = double(code) * scale * multiplier;
        }
    }
}

void embedding(DeviceContext& ctx, const oracle::PackedWeight& host, const Weight& w) {
    const std::vector<int> ids{0, 31, 32, 127, 128, 200000, 202047, 1};
    auto table = upload(ctx, ids);
    Tensor input(table.span(), DType::I32, {int(ids.size())});
    std::vector<Word> result(ids.size() * w.k);
    DeviceBuffer out(ctx.device(), result.size() * 2);
    Tensor y(out.span(), DType::BF16, {w.k, int(ids.size())});
    ops::embedding(input, w, y, ctx.execution_view());
    ctx.synchronize();
    out.copy_to_host(result.data(), out.size());
    for (std::size_t i = 0; i < result.size(); ++i) {
        const auto expected = bits(float(oracle::logical_weight_fp64(host, ids[i / w.k], i % w.k)));
        if (value(result[i]) != value(expected)) throw std::runtime_error("NVFP4 embedding");
    }
}

void projection(DeviceContext& ctx, QType type, int n, int k,
                ops::LinearPolicy policy = ops::LinearPolicy::A16Only) {
    const bool a4 = ops::allows_a4(policy);
    oracle::PatternedWeightOptions options;
    if (type == QType::NVFP4_MUL) {
        options.weight_scale = .003713f;
        options.input_scale  = a4 ? .001931f : 0.f;
    } else if (type == QType::Q4_G64_FP16 || type == QType::Q8_G32_FP16) {
        options.row_split_scale = oracle::RowSplitScalePattern::Small;
        options.row_split_codes = oracle::RowSplitCodePattern::Hashed;
    }
    auto host    = type == QType::BF16 ? test::linear_weights::make_bf16_weight(n, k, 441U)
                                       : oracle::make_patterned_weight(type, n, k, 441U, options);
    auto data    = upload(ctx, host.payload);
    const auto w = host.device_weight(data.span());
    if (n == 202112 && type == QType::NVFP4_MUL) embedding(ctx, host, w);
    std::mt19937 random(n + k);
    std::vector<Word> input(std::size_t(k) * 257);
    for (auto& word : input)
        word = bits(std::uniform_real_distribution<float>(-1.8f, 1.8f)(random));
    std::fill_n(input.begin(), 16, bits(0.f));
    input[21]        = bits(10.f);
    auto dx          = upload(ctx, input);
    const auto bytes = ops::linear_workspace_capacity_bytes(type, n, k, policy, 1, 257);
    DeviceBuffer backing(ctx.device(), std::max<std::size_t>(256, bytes));
    MemoryArena scratch(backing.span());
    double worst_relative = 0;
    std::vector<Word> first;
#if NINFER_TARGET_ARC_B70
    // On Arc Pro B70, Q4_G64 / Q8_G32 / BF16 switch from ALU GEMV (T <= 4) to XMX (T >= 5).
    // Enforce 0-bit col-0 invariance within each compute regime while NVFP4_MUL & MXFP8 remain
    // 0-bit invariant across every T >= 1.
    const bool split_regime =
        (type == QType::Q4_G64_FP16 || type == QType::Q8_G32_FP16 || type == QType::BF16);
    std::vector<Word> first_xmx;
#endif
    for (int columns : {1, 2, 7, 8, 9, 15, 16, 17, 32, 33, 64, 128, 129, 257}) {
        Tensor x(dx.span(), DType::BF16, {k, columns});
        DeviceBuffer dy(ctx.device(), std::size_t(n) * columns * 2);
        Tensor y(dy.span(), DType::BF16, {n, columns});
        ops::linear(x, w, y, policy, scratch, ctx.execution_view());
        ctx.synchronize();
        if (scratch.used() || scratch.peak_used() > bytes)
            throw std::runtime_error("Linear workspace");
        double error = 0, power = 0;
        std::vector<Word> observed(n);
        // The sampled rows include the ends of 32/128-row scale tiles and the final
        // physical row. Every dot covers the full K, including all scale groups.
        for (int col : {0, columns - 1}) {
            dy.copy_to_host(observed.data(), n * 2, std::size_t(col) * n * 2);
            if (!col) {
#if NINFER_TARGET_ARC_B70
                auto& ref_col = (split_regime && columns >= 5) ? first_xmx : first;
                if (ref_col.empty()) ref_col = observed;
                if (observed != ref_col)
                    throw std::runtime_error("projection changed with active column count");
#else
                if (first.empty()) first = observed;
                if (observed != first)
                    throw std::runtime_error("projection changed with active column count");
#endif
            }
            std::vector<double> represented(k);
            for (int j = 0; j < k; ++j) represented[j] = value(input[std::size_t(col) * k + j]);
#if NINFER_TARGET_RTX5090
            if (a4) calibrate(represented, w.input_scale);
#endif
            for (int j = 0; j < 37; ++j) {
                const int rows[]{0, 31, 32, 127, 128, n / 2 - 1, n / 2, n - 1};
                const int row = j < 8 ? rows[j] : int(random() % n);
                double ref    = 0;
                for (int i = 0; i < k; ++i)
                    ref += represented[i] * oracle::logical_weight_fp64(host, row, i);
                const auto diff = ref - value(observed[row]);
                error += diff * diff;
                power += ref * ref;
            }
        }
        const double relative = std::sqrt(error / power);
        if (!(relative < .006)) {
            std::cerr << "linear " << n << 'x' << k << " t=" << columns
                      << " policy=" << int(policy) << " rel_l2=" << relative << '\n';
            throw std::runtime_error("projection oracle");
        }
        worst_relative = std::max(worst_relative, relative);
    }
    std::cout << n << 'x' << k << " format=" << int(type) << " policy=" << int(policy)
              << " max_rel_l2=" << worst_relative << std::endl;
}

std::vector<Word> random_input(std::size_t size, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> uniform(-2.f, 2.f);
    std::vector<Word> out(size);
    for (auto& v : out) v = bits(uniform(gen));
    return out;
}

struct Error {
    double energy = 0, error = 0;

    void add(Word actual, double expected) {
        const double delta = value(actual) - expected;
        energy += expected * expected;
        error += delta * delta;
    }

    void require(const char* op, double bound) const {
        const auto rel = std::sqrt(error / energy);
        std::cout << op << " rel_l2=" << rel << std::endl;
        if (!(rel <= bound)) throw std::runtime_error(op);
    }
};

void pointwise(DeviceContext& ctx) {
    constexpr int h = 6656, f = 19968, n = 17;
    auto input = random_input(h * n, 472);
    std::fill_n(input.begin(), h, bits(0.f));
    auto dx = upload(ctx, input);
    Tensor x(dx.span(), DType::BF16, {h, n});
    const auto pair = random_input(2 * f * n, 113);
    auto packed     = upload(ctx, pair);
    Tensor gate_up(packed.span(), DType::BF16, {2 * f, n});
    DeviceBuffer out(ctx.device(), 2 * f * n);
    Tensor z(out.span(), DType::BF16, {f, n});
    ops::unweighted_rmsnorm(x, 1.e-6f, x, ctx.execution_view());
    ops::packed_swiglu(gate_up, z, ctx.execution_view());
    ctx.synchronize();
    std::vector<Word> normed(h * n), activated(f * n);
    dx.copy_to_host(normed.data(), dx.size());
    out.copy_to_host(activated.data(), out.size());
    Error rms, swiglu;
    for (int row = 0; row < n; ++row) {
        double ss = 0;
        for (int i = 0; i < h; ++i) {
            const double v = value(input[row * h + i]);
            ss += v * v;
        }
        for (int i = 0; i < h; ++i) {
            const int index = row * h + i;
            rms.add(normed[index], value(input[index]) / std::sqrt(ss / h + 1.e-6));
        }
        for (int i = 0; i < f; ++i) {
            const int index = 2 * f * row + i;
            const double v  = value(pair[index]);
            const auto silu = value(bits(float(v / (1 + std::exp(-v)))));
            swiglu.add(activated[row * f + i], double(silu) * value(pair[index + f]));
        }
    }
    rms.require("unweighted rmsnorm", .003);
    swiglu.require("packed swiglu", .003);
}

void fused_post_norm_exact(DeviceContext& ctx) {
    constexpr int d = 6656;
    const auto g1_h = random_input(d, 701), g2_h = random_input(d, 702);
    auto dg1 = upload(ctx, g1_h), dg2 = upload(ctx, g2_h);
    Tensor w1(dg1.span(), DType::BF16, {d}), w2(dg2.span(), DType::BF16, {d});
    for (int t : {1, 8, 17, 129}) {
        const auto res_h = random_input(std::size_t(d) * t, 710 + t);
        const auto br_h  = random_input(std::size_t(d) * t, 730 + t);
        for (bool next_offset : {true, false}) {
            auto dr_ref = upload(ctx, res_h), db_ref = upload(ctx, br_h);
            auto dr_fus = upload(ctx, res_h), db_fus = upload(ctx, br_h);
            DeviceBuffer dt(ctx.device(), std::size_t(d) * t * 2);
            DeviceBuffer do_ref(ctx.device(), std::size_t(d) * t * 2);
            DeviceBuffer do_fus(ctx.device(), std::size_t(d) * t * 2);
            Tensor r_ref(dr_ref.span(), DType::BF16, {d, t}),
                b_ref(db_ref.span(), DType::BF16, {d, t}), tmp(dt.span(), DType::BF16, {d, t}),
                o_ref(do_ref.span(), DType::BF16, {d, t});
            Tensor r_fus(dr_fus.span(), DType::BF16, {d, t}),
                b_fus(db_fus.span(), DType::BF16, {d, t}),
                o_fus(do_fus.span(), DType::BF16, {d, t});
            ops::rmsnorm(b_ref, w1, 1.e-5f, true, tmp, ctx.execution_view());
            ops::residual_add(tmp, r_ref, ctx.execution_view());
            ops::rmsnorm(r_ref, w2, 1.e-6f, next_offset, o_ref, ctx.execution_view());
            ops::post_rmsnorm_residual_add_rmsnorm(r_fus, b_fus, w1, 1.e-5f, true, w2, 1.e-6f,
                                                   next_offset, r_fus, o_fus, ctx.execution_view());
            ctx.synchronize();
            std::vector<Word> hr1(std::size_t(d) * t), hr2(hr1.size()), ho1(hr1.size()),
                ho2(hr1.size());
            dr_ref.copy_to_host(hr1.data(), dr_ref.size());
            dr_fus.copy_to_host(hr2.data(), dr_fus.size());
            do_ref.copy_to_host(ho1.data(), do_ref.size());
            do_fus.copy_to_host(ho2.data(), do_fus.size());
            if (hr1 != hr2 || ho1 != ho2)
                throw std::runtime_error("fused post_rmsnorm_residual_add_rmsnorm mismatch");
        }
    }
    std::cout << "fused post_rmsnorm_residual_add_rmsnorm exact=0-bit" << std::endl;
}

void fused_swiglu_linear_exact(DeviceContext& ctx) {
    constexpr int n = 6656, k = 19968;
    oracle::PatternedWeightOptions options;
    options.weight_scale = .003713f;
    options.input_scale  = .001931f;
    auto host            = oracle::make_patterned_weight(QType::NVFP4_MUL, n, k, 441U, options);
    auto data            = upload(ctx, host.payload);
    const auto w         = host.device_weight(data.span());
    const auto max_t     = 257;
    const auto gu_h      = random_input(std::size_t(2 * k) * max_t, 801);
    auto dgu             = upload(ctx, gu_h);
    const auto ws_bytes =
        ops::linear_workspace_capacity_bytes(QType::NVFP4_MUL, n, k, ops::LinearPolicy::AllowA4, 1,
                                             max_t);
    DeviceBuffer backing(ctx.device(), std::max<std::size_t>(256, ws_bytes));
    MemoryArena scratch(backing.span());
    DeviceBuffer dact(ctx.device(), std::size_t(k) * max_t * 2);
    DeviceBuffer do_ref(ctx.device(), std::size_t(n) * max_t * 2);
    DeviceBuffer do_fus(ctx.device(), std::size_t(n) * max_t * 2);
    std::vector<Word> first_col;
    for (int t : {1, 8, 16, 32, 129, 257}) {
        Tensor gu(dgu.span(), DType::BF16, {2 * k, t});
        Tensor act(dact.span(), DType::BF16, {k, t});
        Tensor o_ref(do_ref.span(), DType::BF16, {n, t});
        Tensor o_fus(do_fus.span(), DType::BF16, {n, t});
        ops::packed_swiglu(gu, act, ctx.execution_view());
        ops::linear(act, w, o_ref, ops::LinearPolicy::AllowA4, scratch, ctx.execution_view());
        ops::packed_swiglu_linear(gu, act, w, o_fus, ops::LinearPolicy::AllowA4, scratch,
                                  ctx.execution_view());
        ctx.synchronize();
        std::vector<Word> h_ref(std::size_t(n) * t), h_fus(std::size_t(n) * t);
        do_ref.copy_to_host(h_ref.data(), h_ref.size() * 2);
        do_fus.copy_to_host(h_fus.data(), h_fus.size() * 2);
        if (h_ref != h_fus)
            throw std::runtime_error("fused packed_swiglu_linear mismatch at t=" +
                                     std::to_string(t));
        std::vector<Word> col0(h_fus.begin(), h_fus.begin() + n);
        if (first_col.empty()) first_col = std::move(col0);
        else if (col0 != first_col)
            throw std::runtime_error("fused packed_swiglu_linear col-0 drift at t=" +
                                     std::to_string(t));
    }
    std::cout << "fused packed_swiglu_linear exact=0-bit" << std::endl;
}

void fused_gate_up_swiglu_down_exact(DeviceContext& ctx) {
    constexpr int gu_n = 39936, gu_k = 6656, dn_n = 6656, dn_k = 19968;
    oracle::PatternedWeightOptions opt_gu, opt_dn;
    opt_gu.weight_scale = .003713f;
    opt_gu.input_scale  = .001931f;
    opt_dn.weight_scale = .002917f;
    opt_dn.input_scale  = .002113f;
    auto h_gu = oracle::make_patterned_weight(QType::NVFP4_MUL, gu_n, gu_k, 501U, opt_gu);
    auto h_dn = oracle::make_patterned_weight(QType::NVFP4_MUL, dn_n, dn_k, 502U, opt_dn);
    auto d_gu_w = upload(ctx, h_gu.payload);
    auto d_dn_w = upload(ctx, h_dn.payload);
    const auto w_gu = h_gu.device_weight(d_gu_w.span());
    const auto w_dn = h_dn.device_weight(d_dn_w.span());

    constexpr int max_t = 1024;
    const auto x_h = random_input(std::size_t(gu_k) * max_t, 901);
    auto dx = upload(ctx, x_h);
    const auto ws_bytes = std::max(
        ops::gate_up_swiglu_down_workspace_bytes(max_t, gu_k, dn_k),
        std::max(ops::linear_workspace_capacity_bytes(QType::NVFP4_MUL, gu_n, gu_k,
                                                      ops::LinearPolicy::AllowA4, 1, max_t),
                 ops::linear_workspace_capacity_bytes(QType::NVFP4_MUL, dn_n, dn_k,
                                                      ops::LinearPolicy::AllowA4, 1, max_t)));
    DeviceBuffer backing(ctx.device(), ws_bytes);
    MemoryArena scratch(backing.span());
    DeviceBuffer dgu(ctx.device(), std::size_t(gu_n) * max_t * 2);
    DeviceBuffer dact(ctx.device(), std::size_t(dn_k) * max_t * 2);
    DeviceBuffer do_ref(ctx.device(), std::size_t(dn_n) * max_t * 2);
    DeviceBuffer do_fus(ctx.device(), std::size_t(dn_n) * max_t * 2);

    std::vector<Word> first_col;
    for (int t : {129, 256, 257, 384, 512, 1024}) {
        Tensor x(dx.span(), DType::BF16, {gu_k, t});
        Tensor gu(dgu.span(), DType::BF16, {gu_n, t});
        Tensor act(dact.span(), DType::BF16, {dn_k, t});
        Tensor o_ref(do_ref.span(), DType::BF16, {dn_n, t});
        Tensor o_fus(do_fus.span(), DType::BF16, {dn_n, t});
        ops::linear(x, w_gu, gu, ops::LinearPolicy::AllowA4, scratch, ctx.execution_view());
        ops::packed_swiglu_linear(gu, act, w_dn, o_ref, ops::LinearPolicy::AllowA4, scratch,
                                  ctx.execution_view());
        ops::gate_up_swiglu_down_linear(x, w_gu, w_dn, o_fus, scratch, ctx.execution_view());
        ctx.synchronize();
        std::vector<Word> h_ref(std::size_t(dn_n) * t), h_fus(std::size_t(dn_n) * t);
        do_ref.copy_to_host(h_ref.data(), h_ref.size() * 2);
        do_fus.copy_to_host(h_fus.data(), h_fus.size() * 2);
        if (h_ref != h_fus)
            throw std::runtime_error("fused gate_up_swiglu_down_linear mismatch at t=" +
                                     std::to_string(t));
        std::vector<Word> col0(h_fus.begin(), h_fus.begin() + dn_n);
        if (first_col.empty()) first_col = std::move(col0);
        else if (col0 != first_col)
            throw std::runtime_error("fused gate_up_swiglu_down_linear col-0 drift at t=" +
                                     std::to_string(t));
    }
    std::cout << "fused gate_up_swiglu_down_linear exact=0-bit" << std::endl;
}

void finish_conv(DeviceContext& ctx, int width) {
    constexpr int h = 6656, g = h / 16, b = 3;
    const int count = width * b;
    auto projected = random_input(h * count, 81), base = random_input(h * 4, 82),
         delta = random_input(g * count * 2, 83), residual = random_input(h * count, 84);
    auto dx = upload(ctx, projected), db = upload(ctx, base), dd = upload(ctx, delta),
         dy = upload(ctx, residual);
    Tensor x(dx.span(), DType::BF16, {h, width, b}), weights(db.span(), DType::BF16, {h, 2, 2}),
        coeff(dd.span(), DType::BF16, {g, 2, width, b}), y(dy.span(), DType::BF16, {h, width, b});
    ops::dynamic_grouped_conv_finish_add(x, weights, coeff, y, ctx.execution_view());
    ctx.synchronize();
    auto actual = residual;
    dy.copy_to_host(actual.data(), dy.size());
    Error error;
    for (int t = 0; t < count; ++t) {
        for (int c = 0; c < h; ++c) {
            double expected = value(residual[t * h + c]);
            for (int tap = 0; tap < 2 && tap <= t % width; ++tap) {
                const double factor = double(value(base[(2 + tap) * h + c])) +
                                      value(delta[(t * 2 + tap) * g + c / 16]);
                expected += factor * value(projected[(t - tap) * h + c]);
            }
            error.add(actual[t * h + c], expected);
        }
    }
    error.require("dynamic grouped conv finish", .003);
}

void vision_patch(DeviceContext& ctx) {
    constexpr int h = 1536, n = 20;
    const auto packed = random_input(3 * h * n, 511);
    std::array<std::vector<Word>, 3> bias, observed;
    std::array<DeviceBuffer, 3> db, dout;
    std::vector<int> pos, index;
    for (int t = 0; t < n; ++t) {
        pos.insert(pos.end(), {t * 7 % 120 + 1, t * 11 % 108 + 1});
        index.push_back(t * 7 % n);
    }
    auto dx = upload(ctx, packed), dp = upload(ctx, pos), di = upload(ctx, index);
    for (int i = 0; i < 3; ++i) {
        bias[i] = random_input(h, 640 + i);
        db[i]   = upload(ctx, bias[i]);
        observed[i].resize(h * n);
        dout[i] = DeviceBuffer(ctx.device(), h * n * 2);
    }
    Tensor x(dx.span(), DType::BF16, {3 * h, n}), positions(dp.span(), DType::I32, {2, n}),
        qb(db[0].span(), DType::BF16, {h}), kb(db[1].span(), DType::BF16, {h}),
        vb(db[2].span(), DType::BF16, {h}), q(dout[0].span(), DType::BF16, {96, 16, n}),
        k(dout[1].span(), DType::BF16, {96, 16, n}), v(dout[2].span(), DType::BF16, {96, 16, n});
    ops::vision_qkv_bias_rope(x, qb, kb, vb, positions, q, k, v, ctx.execution_view());
    DeviceBuffer merged(ctx.device(), h * n * 2);
    Tensor patches(dout[2].span(), DType::BF16, {h, n}), rows(di.span(), DType::I32, {4, n / 4}),
        output(merged.span(), DType::BF16, {h * 4, n / 4});
    ops::vision_pixel_shuffle(patches, rows, output, ctx.execution_view());
    ctx.synchronize();
    for (int i = 0; i < 3; ++i) dout[i].copy_to_host(observed[i].data(), dout[i].size());
    std::vector<Word> result(h * n);
    merged.copy_to_host(result.data(), merged.size());
    Error error;
    for (int t = 0; t < n; ++t) {
        for (int c = 0; c < h; ++c) {
            const auto biased = [&](int plane, int channel) {
                return bits(value(packed[(3 * t + plane) * h + channel]) +
                            value(bias[plane][channel]));
            };
            const int f         = c % 48;
            const double angle  = pos[t * 2 + f / 24] * std::pow(10000., -double(f % 24) / 24);
            const double cosine = value(bits(float(std::cos(angle))));
            const double sine   = value(bits(float(std::sin(angle))));
            for (int i = 0; i < 2; ++i) {
                const double rotated =
                    (c % 96 < 48) ? -value(biased(i, c + 48)) : value(biased(i, c - 48));
                error.add(observed[i][t * h + c], cosine * value(biased(i, c)) + sine * rotated);
            }
            if (observed[2][t * h + c] != biased(2, c) ||
                result[(t / 4 * h + c) * 4 + t % 4] != observed[2][index[t] * h + c])
                throw std::runtime_error("vision value bias or pixel shuffle");
        }
    }
    error.require("vision 2D rotary", .003);
}

void selector(DeviceContext& ctx) {
    constexpr int n = 202112, valid = 202048, columns = 3;
    std::vector<Word> scores(columns * n, bits(-10.f));
    for (int i = 0; i < columns; ++i) {
        for (int r = 0; r < 16; ++r) scores[i * n + i + r * 12000] = bits(-float(r / 2));
        std::fill_n(scores.begin() + i * n + valid, n - valid, bits(100.f));
    }
    auto dx = upload(ctx, scores);
    Tensor logits(dx.span(), DType::BF16, {n, columns});
    DeviceBuffer ids(ctx.device(), 16 * columns * 4), vals(ctx.device(), ids.size());
    Tensor out(ids.span(), DType::I32, {16, columns}), top(vals.span(), DType::FP32, {16, columns});
    DeviceBuffer work(ctx.device(), ops::vocabulary_top16_workspace_bytes(columns));
    MemoryArena arena(work.span());
    ops::vocabulary_top16(logits, out, top, arena, ctx.execution_view());
    ops::logit_softcap(logits, 20.f, logits, ctx.execution_view(), .19611613513818404f);
    ctx.synchronize();
    std::array<int, 16 * columns> indices;
    std::array<float, 16 * columns> values;
    ids.copy_to_host(indices.data(), ids.size());
    vals.copy_to_host(values.data(), vals.size());
    for (int i = 0; i < columns; ++i)
        for (int r = 0; r < 16; ++r)
            if (indices[16 * i + r] != i + r * 12000 || values[16 * i + r] != -float(r / 2))
                throw std::runtime_error("selector tie or padded row");
    auto capped = scores;
    dx.copy_to_host(capped.data(), dx.size());
    for (std::size_t j = 0; j < scores.size(); ++j) {
        const double ref = 20. * std::tanh(value(scores[j]) * .19611613513818404 / 20.);
        if (std::abs(value(capped[j]) - ref) > .004 * std::abs(ref))
            throw std::runtime_error("capped logits");
    }
}
} // namespace

int main() {
    try {
        DeviceContext ctx;
        pointwise(ctx);
        fused_post_norm_exact(ctx);
        fused_swiglu_linear_exact(ctx);
        fused_gate_up_swiglu_down_exact(ctx);
        for (int w : {2, 8, 16}) finish_conv(ctx, w);
        vision_patch(ctx);
        selector(ctx);
        for (const auto [n, k] : std::array<std::pair<int, int>, 9>{{{8704, 6656},
                                                                     {6656, 4096},
                                                                     {39936, 6656},
                                                                     {6656, 19968},
                                                                     {202112, 6656},
                                                                     {6656, 33280},
                                                                     {6144, 6656},
                                                                     {2048, 6656},
                                                                     {8960, 1536}}})
            projection(ctx, QType::NVFP4_MUL, n, k);
        projection(ctx, QType::NVFP4_MUL, 39936, 6656, ops::LinearPolicy::AllowA4);
        projection(ctx, QType::NVFP4_MUL, 6656, 19968, ops::LinearPolicy::AllowA4);
        projection(ctx, QType::MXFP8, 4608, 1536);
        projection(ctx, QType::MXFP8, 1536, 1536);
        projection(ctx, QType::MXFP8, 1536, 8960);
        projection(ctx, QType::BF16, 1536, 1176);
        projection(ctx, QType::BF16, 6656, 4096);
        projection(ctx, QType::BF16, 6656, 19968);
        projection(ctx, QType::BF16, 8704, 6656);
#if NINFER_TARGET_ARC_B70
        for (const auto [n, k] : std::array<std::pair<int, int>, 5>{{{8704, 6656},
                                                                     {6656, 4096},
                                                                     {39936, 6656},
                                                                     {6656, 19968},
                                                                     {202112, 6656}}}) {
            projection(ctx, QType::Q4_G64_FP16, n, k, ops::LinearPolicy::AllowA8);
            projection(ctx, QType::Q4_G64_FP16, n, k, ops::LinearPolicy::A16Only);
        }
        for (const auto [n, k] : std::array<std::pair<int, int>, 8>{{{4608, 1536},
                                                                     {1536, 1536},
                                                                     {8960, 1536},
                                                                     {1536, 8960},
                                                                     {4096, 6144},
                                                                     {4096, 4096},
                                                                     {6656, 4096},
                                                                     {202112, 6656}}}) {
            projection(ctx, QType::Q8_G32_FP16, n, k, ops::LinearPolicy::AllowA8);
            projection(ctx, QType::Q8_G32_FP16, n, k, ops::LinearPolicy::A16Only);
        }
        projection(ctx, QType::BF16, 256, 6656);
        projection(ctx, QType::BF16, 4096, 6144);
        projection(ctx, QType::BF16, 4096, 4096);
#endif
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
