#include "ninfer/ops/dynamic_grouped_conv.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/linear_topk.h"
#include "ninfer/ops/rmsnorm_pack_tail.h"
#include "ninfer/ops/rmsnorm_rope.h"
#include "ninfer/ops/sliding_window_attention.h"

#include "core/arena.h"
#include "core/buffer.h"
#include "core/device.h"
#include "cuda_fixture.h"
#include "ops/direct_bf16_weight.h"
#include "ops/float_codec.h"
#include "ops/op_tester.h"
#include "ops/state_fixture.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr std::int32_t kVocabPadded = 202112;
constexpr std::int32_t kVocabPublic = 202048;
constexpr std::int32_t kTopK        = 16;

constexpr std::int32_t kMuseHidden = 6656;
constexpr std::int32_t kMuseGroups = kMuseHidden / 16;

constexpr ReductionCriterion kConvFinishCriterion{/*relative_l2=*/3.2e-3,
                                                  /*gross_absolute=*/4.0e-3,
                                                  /*gross_relative=*/4.5e-3};
constexpr ReductionCriterion kPackTailCriterion{/*relative_l2=*/1.85e-3,
                                                /*gross_absolute=*/1.0e-5,
                                                /*gross_relative=*/3.4e-3};

std::uint32_t mix32(std::uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    return x ^ (x >> 16);
}

float canonical_zero(float v) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
    return (bits & 0x7fffffffU) == 0U ? 0.0F : v;
}

// ---------------------------------------------------------------------------
// 1. ops::vocabulary_top16 exact oracle + contract tests
// ---------------------------------------------------------------------------

int test_vocabulary_top16_case(std::int32_t columns, int pattern_kind, std::uint32_t seed) {
    const std::size_t total_logits = static_cast<std::size_t>(kVocabPadded) * columns;
    const std::size_t total_out    = static_cast<std::size_t>(kTopK) * columns;
    std::vector<std::uint16_t> logits_bits(total_logits);

    for (std::int32_t c = 0; c < columns; ++c) {
        std::uint16_t* col = logits_bits.data() + static_cast<std::size_t>(c) * kVocabPadded;
        for (std::int32_t v = 0; v < kVocabPublic; ++v) {
            if (pattern_kind == 0) {
                // Random finite BF16 logits in [-16, 16]
                const std::uint32_t h = mix32(static_cast<std::uint32_t>(v) ^ (seed + c * 97U));
                const float val =
                    (static_cast<float>(static_cast<std::int32_t>(h & 0xffffU)) - 32768.0F) *
                    (16.0F / 32768.0F);
                col[v] = f32_to_bf16(val);
            } else if (pattern_kind == 1) {
                // All negative values with injected exact ties near the top-16 boundary
                const std::uint32_t h = mix32(static_cast<std::uint32_t>(v) ^ (seed + c * 131U));
                const float val       = -100.0F - static_cast<float>(h & 0x3fffU) * 0.0625F;
                col[v]                = f32_to_bf16(val);
            } else if (pattern_kind == 2) {
                // All-equal zero (mix of +0.0f and -0.0f) to verify canonicalization & lower-ID tiebreak
                col[v] = ((v + c) & 1) ? 0x8000U : 0x0000U;
            } else {
                // All-equal negative constant
                col[v] = f32_to_bf16(-3.5F);
            }
        }
        if (pattern_kind == 0) {
            // Inject explicit ties across different tile boundaries (tile = 2048)
            const std::array<std::int32_t, 6> tie_rows{
                17, 2047, 2048, 65535, 131072, kVocabPublic - 1};
            for (std::int32_t r : tie_rows) col[r] = f32_to_bf16(24.0F);
            // Signed zero near top on some columns if values shifted, plus exact top tie
            col[5]      = f32_to_bf16(32.0F);
            col[100000] = f32_to_bf16(32.0F);
        } else if (pattern_kind == 1) {
            // Put +/-0.0f at scattered rows so they are the highest values
            for (std::int32_t i = 0; i < 20; ++i) {
                const std::int32_t r = (i * 10007 + c * 31) % kVocabPublic;
                col[r]               = (i & 1) ? 0x8000U : 0x0000U;
            }
        }
        // Poison trailing padded rows [202048, 202112) with huge finite values (must be ignored)
        for (std::int32_t v = kVocabPublic; v < kVocabPadded; ++v) {
            col[v] = f32_to_bf16(10000.0F);
        }
    }

    // Independent exact host oracle
    std::vector<std::int32_t> expected_ids(total_out);
    std::vector<float> expected_scores(total_out);
    for (std::int32_t c = 0; c < columns; ++c) {
        const std::uint16_t* col = logits_bits.data() + static_cast<std::size_t>(c) * kVocabPadded;
        struct Entry {
            float score;
            std::int32_t id;
        };
        std::vector<Entry> entries(kVocabPublic);
        for (std::int32_t v = 0; v < kVocabPublic; ++v) {
            entries[v] = {canonical_zero(bf16_to_f32(col[v])), v};
        }
        std::partial_sort(entries.begin(), entries.begin() + kTopK, entries.end(),
                          [](const Entry& a, const Entry& b) {
                              if (a.score != b.score) return a.score > b.score;
                              return a.id < b.id;
                          });
        for (std::int32_t k = 0; k < kTopK; ++k) {
            expected_ids[static_cast<std::size_t>(c) * kTopK + k]    = entries[k].id;
            expected_scores[static_cast<std::size_t>(c) * kTopK + k] = entries[k].score;
        }
    }

    const std::size_t ws_bytes = ops::vocabulary_top16_workspace_bytes(columns);
    GuardedDeviceBuffer d_logits(total_logits * sizeof(std::uint16_t));
    GuardedDeviceBuffer d_ids(total_out * sizeof(std::int32_t));
    GuardedDeviceBuffer d_scores(total_out * sizeof(float));
    GuardedDeviceBuffer d_ws(std::max<std::size_t>(ws_bytes, 16));
    d_logits.copy_from_host(logits_bits.data(), d_logits.bytes());
    d_ids.fill(0xee);
    d_scores.fill(0xee);
    d_ws.fill(0xa7);

    Tensor logits_t(d_logits.span(), DType::BF16, {kVocabPadded, columns});
    Tensor ids_t(d_ids.span(), DType::I32, {kTopK, columns});
    Tensor scores_t(d_scores.span(), DType::FP32, {kTopK, columns});
    MemoryArena workspace(d_ws.span().subspan(0, ws_bytes));

    ops::vocabulary_top16(logits_t, ids_t, scores_t, workspace,
                          cuda_environment().default_execution);
    cuda_synchronize();

    const std::string label = "vocabulary_top16 C=" + std::to_string(columns) +
                              " kind=" + std::to_string(pattern_kind);
    int failures = 0;
    const auto got_ids    = from_device<std::int32_t>(d_ids.data(), total_out);
    const auto got_scores = from_device<float>(d_scores.data(), total_out);
    failures += verify_exact((label + " ids").c_str(), got_ids, expected_ids);
    // Bit-level score check (ensures +0.0f canonicalization, not -0.0f)
    std::vector<std::uint32_t> got_score_bits(total_out), exp_score_bits(total_out);
    std::memcpy(got_score_bits.data(), got_scores.data(), total_out * sizeof(float));
    std::memcpy(exp_score_bits.data(), expected_scores.data(), total_out * sizeof(float));
    failures += verify_exact((label + " score_bits").c_str(), got_score_bits, exp_score_bits);
    failures += verify_exact((label + " logits unchanged").c_str(),
                             from_device<std::uint16_t>(d_logits.data(), total_logits),
                             logits_bits);
    failures += d_logits.verify_guards(label + " logits");
    failures += d_ids.verify_guards(label + " ids");
    failures += d_scores.verify_guards(label + " scores");
    failures += d_ws.verify_guards(label + " ws");
    if (workspace.used() != 0 || workspace.peak_used() > ws_bytes) {
        std::cerr << label << ": workspace leak or overrun used=" << workspace.used()
                  << " peak=" << workspace.peak_used() << " cap=" << ws_bytes << '\n';
        ++failures;
    }
    return failures;
}

int test_vocabulary_top16_contract() {
    const auto exec = cuda_environment().default_execution;
    const auto dev  = exec.device();
    int failures    = 0;
    const auto reject = [&](const char* label, auto&& fn) {
        try {
            fn();
            std::cerr << "vocabulary_top16 accepted invalid: " << label << '\n';
            ++failures;
        } catch (const std::invalid_argument&) {}
    };

    reject("workspace C=0", [&] { (void)ops::vocabulary_top16_workspace_bytes(0); });
    reject("workspace C=121", [&] { (void)ops::vocabulary_top16_workspace_bytes(121); });

    const std::size_t ws_bytes = ops::vocabulary_top16_workspace_bytes(4);
    DeviceBuffer logits_buf(dev, static_cast<std::size_t>(kVocabPadded) * 4 * 2 + 16);
    DeviceBuffer ids_buf(dev, kTopK * 4 * 4 + 16);
    DeviceBuffer scores_buf(dev, kTopK * 4 * 4 + 16);
    DeviceBuffer ws_buf(dev, ws_bytes);
    MemoryArena ws(ws_buf.span());

    Tensor logits(logits_buf.span().subspan(0, static_cast<std::size_t>(kVocabPadded) * 4 * 2),
                  DType::BF16, {kVocabPadded, 4});
    Tensor ids(ids_buf.span().subspan(0, kTopK * 4 * 4), DType::I32, {kTopK, 4});
    Tensor scores(scores_buf.span().subspan(0, kTopK * 4 * 4), DType::FP32, {kTopK, 4});

    reject("wrong vocab rows", [&] {
        Tensor bad(logits_buf.span().subspan(0, static_cast<std::size_t>(kVocabPublic) * 4 * 2),
                   DType::BF16, {kVocabPublic, 4});
        ops::vocabulary_top16(bad, ids, scores, ws, exec);
    });
    reject("wrong score dtype BF16", [&] {
        Tensor bad(scores_buf.span().subspan(0, kTopK * 4 * 2), DType::BF16, {kTopK, 4});
        ops::vocabulary_top16(logits, ids, bad, ws, exec);
    });
    reject("column mismatch", [&] {
        Tensor bad(ids_buf.span().subspan(0, kTopK * 3 * 4), DType::I32, {kTopK, 3});
        ops::vocabulary_top16(logits, bad, scores, ws, exec);
    });
    reject("misaligned logits", [&] {
        Tensor bad(logits_buf.span().subspan(2, static_cast<std::size_t>(kVocabPadded) * 4 * 2),
                   DType::BF16, {kVocabPadded, 4});
        ops::vocabulary_top16(bad, ids, scores, ws, exec);
    });
    reject("ids/scores overlap", [&] {
        Tensor bad(ids_buf.span().subspan(0, kTopK * 4 * 4), DType::FP32, {kTopK, 4});
        ops::vocabulary_top16(logits, ids, bad, ws, exec);
    });
    return failures;
}

// ---------------------------------------------------------------------------
// 2. ops::dynamic_grouped_conv_finish_add FP64 oracle + contract tests
// ---------------------------------------------------------------------------

int test_conv_finish_add_case(std::int32_t width, std::int32_t batch, std::uint32_t seed) {
    const std::size_t h_elems = static_cast<std::size_t>(kMuseHidden) * width * batch;
    const std::size_t d_elems = static_cast<std::size_t>(kMuseGroups) * 2 * width * batch;
    const std::size_t b_elems = static_cast<std::size_t>(kMuseHidden) * 2 * 2;

    std::vector<float> proj(h_elems), res(h_elems), base(b_elems), delta(d_elems);
    fill_uniform(proj, seed, -1.5F, 1.5F);
    fill_uniform(res, seed + 1U, -2.0F, 2.0F);
    fill_uniform(base, seed + 2U, -0.75F, 0.75F);
    fill_uniform(delta, seed + 3U, -0.25F, 0.25F);
    round_to_bf16(proj);
    round_to_bf16(res);
    round_to_bf16(base);
    round_to_bf16(delta);

    // Independent FP64 oracle
    std::vector<double> expected(h_elems);
    for (std::int32_t b = 0; b < batch; ++b) {
        for (std::int32_t t = 0; t < width; ++t) {
            const std::size_t tok = static_cast<std::size_t>(b) * width + t;
            for (std::int32_t h = 0; h < kMuseHidden; ++h) {
                const std::int32_t g = h / 16;
                const double b0 = base[static_cast<std::size_t>(2) * kMuseHidden + h];
                const double b1 = base[static_cast<std::size_t>(3) * kMuseHidden + h];
                const double d0 = delta[(tok * 2 + 0) * kMuseGroups + g];
                const double d1 = delta[(tok * 2 + 1) * kMuseGroups + g];
                double val = static_cast<double>(res[tok * kMuseHidden + h]) +
                             (b0 + d0) * static_cast<double>(proj[tok * kMuseHidden + h]);
                if (t > 0) {
                    val += (b1 + d1) * static_cast<double>(proj[(tok - 1) * kMuseHidden + h]);
                }
                expected[tok * kMuseHidden + h] = val;
            }
        }
    }

    const auto proj_bits  = bf16_words(proj);
    const auto res_bits   = bf16_words(res);
    const auto base_bits  = bf16_words(base);
    const auto delta_bits = bf16_words(delta);

    GuardedDeviceBuffer d_proj(h_elems * 2), d_res(h_elems * 2), d_base(b_elems * 2),
        d_delta(d_elems * 2);
    d_proj.copy_from_host(proj_bits.data(), d_proj.bytes());
    d_res.copy_from_host(res_bits.data(), d_res.bytes());
    d_base.copy_from_host(base_bits.data(), d_base.bytes());
    d_delta.copy_from_host(delta_bits.data(), d_delta.bytes());

    Tensor t_proj(d_proj.span(), DType::BF16, {kMuseHidden, width, batch});
    Tensor t_base(d_base.span(), DType::BF16, {kMuseHidden, 2, 2});
    Tensor t_delta(d_delta.span(), DType::BF16, {kMuseGroups, 2, width, batch});
    Tensor t_res(d_res.span(), DType::BF16, {kMuseHidden, width, batch});

    ops::dynamic_grouped_conv_finish_add(t_proj, t_base, t_delta, t_res,
                                         cuda_environment().default_execution);
    cuda_synchronize();

    const std::string label =
        "dynamic_grouped_conv_finish_add W=" + std::to_string(width) + " B=" + std::to_string(batch);
    int failures =
        verify_reduction(label, from_device_bf16(d_res.data(), h_elems), expected, kConvFinishCriterion);
    failures += verify_exact((label + " projected unchanged").c_str(),
                             from_device<std::uint16_t>(d_proj.data(), h_elems), proj_bits);
    failures += verify_exact((label + " base unchanged").c_str(),
                             from_device<std::uint16_t>(d_base.data(), b_elems), base_bits);
    failures += verify_exact((label + " delta unchanged").c_str(),
                             from_device<std::uint16_t>(d_delta.data(), d_elems), delta_bits);
    failures += d_proj.verify_guards(label) + d_res.verify_guards(label) +
                d_base.verify_guards(label) + d_delta.verify_guards(label);
    return failures;
}

int test_conv_finish_add_contract() {
    const auto exec = cuda_environment().default_execution;
    const auto dev  = exec.device();
    int failures    = 0;
    const auto reject = [&](const char* label, auto&& fn) {
        try {
            fn();
            std::cerr << "dynamic_grouped_conv_finish_add accepted invalid: " << label << '\n';
            ++failures;
        } catch (const std::invalid_argument&) {}
    };

    DeviceBuffer p_buf(dev, static_cast<std::size_t>(kMuseHidden) * 8 * 2 + 16);
    DeviceBuffer r_buf(dev, static_cast<std::size_t>(kMuseHidden) * 8 * 2 + 16);
    DeviceBuffer b_buf(dev, static_cast<std::size_t>(kMuseHidden) * 4 * 2);
    DeviceBuffer d_buf(dev, static_cast<std::size_t>(kMuseGroups) * 2 * 8 * 2);
    Tensor proj(p_buf.span().subspan(0, static_cast<std::size_t>(kMuseHidden) * 8 * 2), DType::BF16,
                {kMuseHidden, 8, 1});
    Tensor res(r_buf.span().subspan(0, static_cast<std::size_t>(kMuseHidden) * 8 * 2), DType::BF16,
               {kMuseHidden, 8, 1});
    Tensor base(b_buf.span(), DType::BF16, {kMuseHidden, 2, 2});
    Tensor delta(d_buf.span(), DType::BF16, {kMuseGroups, 2, 8, 1});

    reject("width=1", [&] {
        Tensor p1(p_buf.span().subspan(0, kMuseHidden * 2), DType::BF16, {kMuseHidden, 1, 1});
        Tensor r1(r_buf.span().subspan(0, kMuseHidden * 2), DType::BF16, {kMuseHidden, 1, 1});
        Tensor d1(d_buf.span().subspan(0, kMuseGroups * 4), DType::BF16, {kMuseGroups, 2, 1, 1});
        ops::dynamic_grouped_conv_finish_add(p1, base, d1, r1, exec);
    });
    reject("projected/residual alias",
           [&] { ops::dynamic_grouped_conv_finish_add(res, base, delta, res, exec); });
    reject("misaligned residual", [&] {
        Tensor bad(r_buf.span().subspan(2, static_cast<std::size_t>(kMuseHidden) * 8 * 2),
                   DType::BF16, {kMuseHidden, 8, 1});
        ops::dynamic_grouped_conv_finish_add(proj, base, delta, bad, exec);
    });
    return failures;
}

// ---------------------------------------------------------------------------
// 3. ops::rmsnorm_pack_tail extended H (including Muse Glimmer H=6656 + NaN anchor)
// ---------------------------------------------------------------------------

int test_pack_tail_hidden(std::int32_t hidden, std::int32_t width, std::int32_t batch,
                          std::uint32_t seed) {
    constexpr float kEps        = 1.0e-6F;
    const std::size_t in_count  = static_cast<std::size_t>(hidden) * width * batch;
    const std::size_t out_count = static_cast<std::size_t>(hidden) * (width - 1) * batch;
    std::vector<float> input(in_count), weight(hidden);
    fill_uniform(input, seed, -2.0F, 2.0F);
    fill_uniform(weight, seed + 1U, 0.25F, 1.75F);
    round_to_bf16(input);
    round_to_bf16(weight);

    std::vector<double> expected(out_count);
    for (std::int32_t b = 0; b < batch; ++b) {
        for (std::int32_t tail = 0; tail < width - 1; ++tail) {
            const std::size_t in_base  = static_cast<std::size_t>(b * width + tail + 1) * hidden;
            const std::size_t out_base = static_cast<std::size_t>(b * (width - 1) + tail) * hidden;
            double ss                  = 0.0;
            for (std::int32_t d = 0; d < hidden; ++d) {
                const double v = input[in_base + d];
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / static_cast<double>(hidden) + kEps);
            for (std::int32_t d = 0; d < hidden; ++d) {
                expected[out_base + d] =
                    static_cast<double>(input[in_base + d]) * inv * static_cast<double>(weight[d]);
            }
        }
    }

    auto in_bits       = bf16_words(input);
    const auto wt_bits = bf16_words(weight);
    // Poison anchor column (t = 0) with NaN to ensure it is never consumed
    for (std::int32_t b = 0; b < batch; ++b) {
        std::fill_n(in_bits.begin() + static_cast<std::size_t>(b * width) * hidden, hidden,
                    std::uint16_t{0x7fc1U});
    }

    GuardedDeviceBuffer d_in(in_count * 2), d_wt(hidden * 2), d_out(out_count * 2);
    d_in.copy_from_host(in_bits.data(), d_in.bytes());
    d_wt.copy_from_host(wt_bits.data(), d_wt.bytes());
    d_out.fill(0xff);

    Tensor t_in(d_in.span(), DType::BF16, {hidden, width, batch});
    Tensor t_wt(d_wt.span(), DType::BF16, {hidden});
    Tensor t_out(d_out.span(), DType::BF16, {hidden, (width - 1) * batch});

    ops::rmsnorm_pack_tail(t_in, t_wt, kEps, t_out, cuda_environment().default_execution);
    cuda_synchronize();

    const std::string label = "rmsnorm_pack_tail H=" + std::to_string(hidden) +
                              " W=" + std::to_string(width) + " B=" + std::to_string(batch);
    int failures =
        verify_reduction(label, from_device_bf16(d_out.data(), out_count), expected, kPackTailCriterion);
    failures += verify_exact((label + " input unchanged").c_str(),
                             from_device<std::uint16_t>(d_in.data(), in_count), in_bits);
    failures += d_in.verify_guards(label) + d_wt.verify_guards(label) + d_out.verify_guards(label);
    return failures;
}

// ---------------------------------------------------------------------------
// 4. Live Arc Pro B70 latency measurement at Muse Glimmer 1.5 30B DFlash2 shapes
// ---------------------------------------------------------------------------

template <class Fn>
double measure_median_us(Fn&& fn, int warmup = 10, int trials = 9, int batch_launches = 16) {
    auto& ctx = cuda_environment().context;
    for (int i = 0; i < warmup; ++i) fn();
    ctx.synchronize();
    std::vector<double> samples_us;
    samples_us.reserve(trials);
    CudaEventTimer timer(ctx);
    for (int t = 0; t < trials; ++t) {
        timer.start();
        for (int k = 0; k < batch_launches; ++k) fn();
        samples_us.push_back(static_cast<double>(timer.stop_ms()) * 1000.0 / batch_launches);
    }
    std::sort(samples_us.begin(), samples_us.end());
    return samples_us[samples_us.size() / 2];
}

void fill_incompressible_bf16(DeviceBuffer& buf, std::size_t count, std::uint32_t seed) {
    std::vector<std::uint16_t> words(count);
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t h = mix32(static_cast<std::uint32_t>(i) ^ seed);
        const float v =
            (static_cast<float>(static_cast<std::int32_t>(h & 0xffffU)) - 32768.0F) * (1.0F / 32768.0F);
        words[i] = f32_to_bf16(v);
    }
    buf.copy_from_host(words.data(), count * sizeof(std::uint16_t));
}

void benchmark_dflash2_shapes() {
    auto& ctx       = cuda_environment().context;
    const auto exec = ctx.execution_view();
    const auto dev  = ctx.device();

    std::cout << "\n=== Arc Pro B70 DFlash2 Op Latencies (Muse Glimmer 1.5 30B, --draft-tokens 7) ===\n";
    std::cout << std::fixed << std::setprecision(1);

    for (const std::int32_t batch : {1, 4}) {
        constexpr std::int32_t W      = 8;
        constexpr std::int32_t D      = 128;
        constexpr std::int32_t Hq     = 32;
        constexpr std::int32_t Hkv    = 8;
        constexpr std::int32_t Window = 2048;
        constexpr std::int32_t Padded = Window + 8;

        // 1. Sliding window attention (L = 2048 full ring)
        {
            constexpr ops::AttentionHeadGeometry geom{D, Hq, Hkv};
            const auto bucket = ops::ContextBucket::K2;
            const auto ws_bytes = ops::sliding_window_attention_workspace_capacity_bytes(
                geom, Window, bucket, batch, W, W);
            DeviceBuffer dq(dev, static_cast<std::size_t>(D) * Hq * W * batch * 2);
            DeviceBuffer dk(dev, static_cast<std::size_t>(D) * Hkv * W * batch * 2);
            DeviceBuffer dv(dev, static_cast<std::size_t>(D) * Hkv * W * batch * 2);
            DeviceBuffer dout(dev, static_cast<std::size_t>(D) * Hq * W * batch * 2);
            DeviceBuffer dws(dev, std::max<std::size_t>(ws_bytes, 16));
            DeviceBuffer dck(dev, static_cast<std::size_t>(D) * Padded * Hkv * batch * 2);
            DeviceBuffer dcv(dev, static_cast<std::size_t>(D) * Padded * Hkv * batch * 2);
            fill_incompressible_bf16(dq, static_cast<std::size_t>(D) * Hq * W * batch, 0x1111U);
            fill_incompressible_bf16(dk, static_cast<std::size_t>(D) * Hkv * W * batch, 0x2222U);
            fill_incompressible_bf16(dv, static_cast<std::size_t>(D) * Hkv * W * batch, 0x3333U);
            fill_incompressible_bf16(dck, static_cast<std::size_t>(D) * Padded * Hkv * batch, 0x4444U);
            fill_incompressible_bf16(dcv, static_cast<std::size_t>(D) * Padded * Hkv * batch, 0x5555U);
            std::vector<std::int32_t> pos(W * batch), valid(batch, W), lanes(batch);
            for (int b = 0; b < batch; ++b) {
                lanes[b] = b;
                for (int t = 0; t < W; ++t) pos[b * W + t] = 2048 + t;
            }
            DeviceBuffer dpos = to_device(pos), dval = to_device(valid);
            Tensor tck(dck.span(), DType::BF16, {D, Padded, Hkv, batch});
            Tensor tcv(dcv.span(), DType::FP16, {D, Padded, Hkv, batch});
            RecordStateFixture ks(tck, 3), vs(tcv, 3);
            auto offsets      = ks.record_offsets(lanes);
            DeviceBuffer doff = to_device(offsets);
            Tensor toff(doff.span(), DType::I64, {batch});
            CyclicKVCacheLayerView cache{.k               = ks.view(toff),
                                         .v               = vs.view(toff),
                                         .capacity        = static_cast<std::uint32_t>(Window),
                                         .padded_capacity = static_cast<std::uint32_t>(Padded),
                                         .num_kv_heads    = Hkv,
                                         .head_dim        = D};
            Tensor tq(dq.span(), DType::BF16, {D, Hq, W, batch}),
                tk(dk.span(), DType::BF16, {D, Hkv, W, batch}),
                tv(dv.span(), DType::BF16, {D, Hkv, W, batch}),
                tp(dpos.span(), DType::I32, {W, batch}),
                tvalid(dval.span(), DType::I32, {batch}),
                to(dout.span(), DType::BF16, {D, Hq, W, batch});
            MemoryArena ws(dws.span().subspan(0, ws_bytes));
            const double us = measure_median_us([&] {
                ops::sliding_window_attention(tq, tk, tv, tp, tvalid, geom, Window,
                                              0.08838834764831844055F, cache, bucket, ws, to, exec);
            });
            const double bytes =
                static_cast<double>(batch) * (Window + W) * Hkv * D * 2.0 * 2.0; // K+V read
            std::cout << "  sliding_window_attention (B=" << batch << ", W=" << W
                      << ", L=2048): " << us << " us (" << (bytes / (us * 1e3)) << " GB/s)\n";
        }

        // 2. rmsnorm_dynamic_grouped_conv_prepare (H=6656)
        {
            const auto ws_bytes =
                ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(kMuseHidden, W,
                                                                                   W, batch, batch);
            DeviceBuffer dres(dev, static_cast<std::size_t>(kMuseHidden) * W * batch * 2);
            DeviceBuffer dnorm(dev, kMuseHidden * 2);
            DeviceBuffer dbase(dev, static_cast<std::size_t>(kMuseHidden) * 4 * 2);
            DeviceBuffer dprojw(dev, static_cast<std::size_t>(4 * kMuseGroups) * kMuseHidden * 2);
            DeviceBuffer dprep(dev, static_cast<std::size_t>(kMuseHidden) * W * batch * 2);
            DeviceBuffer dfin(dev, static_cast<std::size_t>(kMuseGroups) * 2 * W * batch * 2);
            DeviceBuffer dws(dev, ws_bytes);
            fill_incompressible_bf16(dres, static_cast<std::size_t>(kMuseHidden) * W * batch, 0x6111U);
            fill_incompressible_bf16(dnorm, kMuseHidden, 0x6222U);
            fill_incompressible_bf16(dbase, static_cast<std::size_t>(kMuseHidden) * 4, 0x6333U);
            fill_incompressible_bf16(dprojw, static_cast<std::size_t>(4 * kMuseGroups) * kMuseHidden, 0x6444U);
            const Weight w = direct_bf16_weight::device_weight(4 * kMuseGroups, kMuseHidden,
                                                               dprojw.span());
            Tensor tres(dres.span(), DType::BF16, {kMuseHidden, W, batch}),
                tnorm(dnorm.span(), DType::BF16, {kMuseHidden}),
                tbase(dbase.span(), DType::BF16, {kMuseHidden, 2, 2}),
                tprep(dprep.span(), DType::BF16, {kMuseHidden, W, batch}),
                tfin(dfin.span(), DType::BF16, {kMuseGroups, 2, W, batch});
            MemoryArena ws(dws.span());
            const double us = measure_median_us([&] {
                ops::rmsnorm_dynamic_grouped_conv_prepare(tres, tnorm, 1e-6F, tbase, w, tprep, tfin,
                                                          ws, exec);
            });
            const double bytes = static_cast<double>(4 * kMuseGroups) * kMuseHidden * 2.0;
            std::cout << "  conv_prepare (H=6656, B=" << batch << ", W=" << W << "): " << us
                      << " us (" << (bytes / (us * 1e3)) << " GB/s weight)\n";
        }

        // 3. dynamic_grouped_conv_finish_add (H=6656)
        {
            DeviceBuffer dproj(dev, static_cast<std::size_t>(kMuseHidden) * W * batch * 2);
            DeviceBuffer dbase(dev, static_cast<std::size_t>(kMuseHidden) * 4 * 2);
            DeviceBuffer ddelta(dev, static_cast<std::size_t>(kMuseGroups) * 2 * W * batch * 2);
            DeviceBuffer dres(dev, static_cast<std::size_t>(kMuseHidden) * W * batch * 2);
            fill_incompressible_bf16(dproj, static_cast<std::size_t>(kMuseHidden) * W * batch, 0x7111U);
            fill_incompressible_bf16(dbase, static_cast<std::size_t>(kMuseHidden) * 4, 0x7222U);
            fill_incompressible_bf16(ddelta, static_cast<std::size_t>(kMuseGroups) * 2 * W * batch, 0x7333U);
            fill_incompressible_bf16(dres, static_cast<std::size_t>(kMuseHidden) * W * batch, 0x7444U);
            Tensor tproj(dproj.span(), DType::BF16, {kMuseHidden, W, batch}),
                tbase(dbase.span(), DType::BF16, {kMuseHidden, 2, 2}),
                tdelta(ddelta.span(), DType::BF16, {kMuseGroups, 2, W, batch}),
                tres(dres.span(), DType::BF16, {kMuseHidden, W, batch});
            const double us = measure_median_us([&] {
                ops::dynamic_grouped_conv_finish_add(tproj, tbase, tdelta, tres, exec);
            });
            std::cout << "  conv_finish_add (H=6656, B=" << batch << ", W=" << W << "): " << us
                      << " us\n";
        }

        // 4. kv_cache_append_prefix cyclic (D=128, Hkv=8, cap=2048)
        {
            DeviceBuffer dk(dev, static_cast<std::size_t>(D) * Hkv * W * batch * 2);
            DeviceBuffer dv(dev, static_cast<std::size_t>(D) * Hkv * W * batch * 2);
            DeviceBuffer dck(dev, static_cast<std::size_t>(D) * Padded * Hkv * batch * 2);
            DeviceBuffer dcv(dev, static_cast<std::size_t>(D) * Padded * Hkv * batch * 2);
            fill_incompressible_bf16(dk, static_cast<std::size_t>(D) * Hkv * W * batch, 0x8111U);
            fill_incompressible_bf16(dv, static_cast<std::size_t>(D) * Hkv * W * batch, 0x8222U);
            std::vector<std::int32_t> pos(W * batch), cnt(batch, W), lanes(batch);
            for (int b = 0; b < batch; ++b) {
                lanes[b] = b;
                for (int t = 0; t < W; ++t) pos[b * W + t] = 2048 + t;
            }
            DeviceBuffer dpos = to_device(pos), dcnt = to_device(cnt);
            Tensor tck(dck.span(), DType::BF16, {D, Padded, Hkv, batch});
            Tensor tcv(dcv.span(), DType::FP16, {D, Padded, Hkv, batch});
            std::array<Tensor, 2> fields{tck, tcv};
            tool::StateRecordFixture packed(fields, 3);
            DeviceBuffer doff = to_device(packed.record_offsets(lanes));
            Tensor toff(doff.span(), DType::I64, {batch});
            CyclicKVCacheLayerView cache{.k               = packed.field(0, toff),
                                         .v               = packed.field(1, toff),
                                         .capacity        = static_cast<std::uint32_t>(Window),
                                         .padded_capacity = static_cast<std::uint32_t>(Padded),
                                         .num_kv_heads    = Hkv,
                                         .head_dim        = D};
            Tensor tk(dk.span(), DType::BF16, {D, Hkv, W, batch}),
                tv(dv.span(), DType::BF16, {D, Hkv, W, batch}),
                tp(dpos.span(), DType::I32, {W, batch}), tc(dcnt.span(), DType::I32, {batch});
            const double us = measure_median_us([&] {
                ops::kv_cache_append_prefix(tk, tv, tp, tc, {0, W}, cache, exec);
            });
            std::cout << "  kv_cache_append_prefix (cyclic 2048, B=" << batch << ", W=" << W
                      << "): " << us << " us\n";
        }

        // 5. rmsnorm_rope pair (D=128, Hq=32, Hkv=8)
        {
            DeviceBuffer dq(dev, static_cast<std::size_t>(D) * Hq * W * batch * 2);
            DeviceBuffer dk(dev, static_cast<std::size_t>(D) * Hkv * W * batch * 2);
            DeviceBuffer dqw(dev, D * 2), dkw(dev, D * 2);
            fill_incompressible_bf16(dq, static_cast<std::size_t>(D) * Hq * W * batch, 0x9111U);
            fill_incompressible_bf16(dk, static_cast<std::size_t>(D) * Hkv * W * batch, 0x9222U);
            fill_incompressible_bf16(dqw, D, 0x9333U);
            fill_incompressible_bf16(dkw, D, 0x9444U);
            std::vector<std::int32_t> pos(W * batch);
            std::iota(pos.begin(), pos.end(), 2048);
            DeviceBuffer dpos = to_device(pos);
            Tensor tq(dq.span(), DType::BF16, {D, Hq, W, batch}),
                tk(dk.span(), DType::BF16, {D, Hkv, W, batch}),
                tqw(dqw.span(), DType::BF16, {D}), tkw(dkw.span(), DType::BF16, {D}),
                tp(dpos.span(), DType::I32, {W, batch});
            const double us = measure_median_us([&] {
                ops::rmsnorm_rope(tp, tqw, tkw, 1e-6F, 1e7F, tq, tk, exec);
            });
            std::cout << "  rmsnorm_rope pair (B=" << batch << ", W=" << W << "): " << us << " us\n";
        }

        // 6. rmsnorm_pack_tail (H=6656)
        {
            DeviceBuffer din(dev, static_cast<std::size_t>(kMuseHidden) * W * batch * 2);
            DeviceBuffer dwt(dev, kMuseHidden * 2);
            DeviceBuffer dout(dev, static_cast<std::size_t>(kMuseHidden) * (W - 1) * batch * 2);
            fill_incompressible_bf16(din, static_cast<std::size_t>(kMuseHidden) * W * batch, 0xa111U);
            fill_incompressible_bf16(dwt, kMuseHidden, 0xa222U);
            Tensor tin(din.span(), DType::BF16, {kMuseHidden, W, batch}),
                twt(dwt.span(), DType::BF16, {kMuseHidden}),
                tout(dout.span(), DType::BF16, {kMuseHidden, (W - 1) * batch});
            const double us = measure_median_us([&] {
                ops::rmsnorm_pack_tail(tin, twt, 1e-6F, tout, exec);
            });
            std::cout << "  rmsnorm_pack_tail (H=6656, B=" << batch << ", W=" << W << "): " << us
                      << " us\n";
        }

        // 7. vocabulary_top16 (C = 7 * batch)
        {
            const std::int32_t C    = 7 * batch;
            const auto ws_bytes     = ops::vocabulary_top16_workspace_bytes(C);
            DeviceBuffer dlog(dev, static_cast<std::size_t>(kVocabPadded) * C * 2);
            DeviceBuffer dids(dev, static_cast<std::size_t>(kTopK) * C * 4);
            DeviceBuffer dsco(dev, static_cast<std::size_t>(kTopK) * C * 4);
            DeviceBuffer dws(dev, ws_bytes);
            fill_incompressible_bf16(dlog, static_cast<std::size_t>(kVocabPadded) * C, 0xb111U);
            Tensor tlog(dlog.span(), DType::BF16, {kVocabPadded, C}),
                tids(dids.span(), DType::I32, {kTopK, C}),
                tsco(dsco.span(), DType::FP32, {kTopK, C});
            MemoryArena ws(dws.span());
            const double us = measure_median_us([&] {
                ops::vocabulary_top16(tlog, tids, tsco, ws, exec);
            });
            const double bytes = static_cast<double>(kVocabPublic) * C * 2.0;
            std::cout << "  vocabulary_top16 (V=202048, C=" << C << "): " << us << " us ("
                      << (bytes / (us * 1e3)) << " GB/s)\n";
        }
    }
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: device unavailable\n";
        return 77;
    }
    try {
        int failures = 0;
        int cases    = 0;

        // 1. vocabulary_top16
        for (std::int32_t c : {1, 3, 7, 8, 16, 64, 120}) {
            failures += test_vocabulary_top16_case(c, 0, 1001U + c);
            ++cases;
        }
        for (int kind : {1, 2, 3}) {
            failures += test_vocabulary_top16_case(7, kind, 2003U + kind);
            ++cases;
        }
        failures += test_vocabulary_top16_contract();
        ++cases;

        // 2. dynamic_grouped_conv_finish_add (H=6656)
        for (std::int32_t w : {2, 3, 7, 8, 16}) {
            for (std::int32_t b : {1, 3, 8}) {
                failures += test_conv_finish_add_case(w, b, 3001U + w * 13 + b);
                ++cases;
            }
        }
        failures += test_conv_finish_add_contract();
        ++cases;

        // 3. rmsnorm_pack_tail (extended H including Muse Glimmer 6656 + NaN anchor)
        for (std::int32_t h : {2048, 2304, 4096, 6656}) {
            for (std::int32_t w : {2, 8, 16}) {
                for (std::int32_t b : {1, 4}) {
                    failures += test_pack_tail_hidden(h, w, b, 4001U + h + w * 17 + b);
                    ++cases;
                }
            }
        }

        if (failures == 0) {
            benchmark_dflash2_shapes();
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " dflash2_arc_b70 (" << cases
                  << " cases, failures=" << failures << ")\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "dflash2_arc_b70: " << e.what() << '\n';
        return 1;
    }
}
