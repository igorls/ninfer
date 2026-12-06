#include "cuda_fixture.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_topk.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;

constexpr std::int32_t kHidden    = 2048;
constexpr std::int32_t kFullRows  = 248320;
constexpr std::int32_t kValidRows = 248077;
constexpr std::int32_t kTopK      = 16;

constexpr ReductionCriterion kA16Criterion{
    /*relative_l2=*/1.0 / 256.0,
    /*gross_absolute=*/1.0 / 256.0,
    /*gross_relative_to_max_reference=*/2.0 / 256.0,
};

constexpr ReductionCriterion kA8Criterion{
    /*relative_l2=*/2.0 / 100.0,
    /*gross_absolute=*/2.0 / 100.0,
    /*gross_relative_to_max_reference=*/6.0 / 100.0,
};

struct Fp8Head {
    DeviceBuffer payload;
    Weight weight;
    std::uint64_t scale_offset = 0;
};

std::uint64_t align_up(std::uint64_t v, std::uint64_t a) { return ((v + a - 1) / a) * a; }

Fp8Head make_fp8_head(QType qtype) {
    const bool f32 = qtype == QType::FP8_E4M3FN_ROW_FP32;
    const std::uint64_t code_bytes   = static_cast<std::uint64_t>(kFullRows) * kHidden;
    const std::uint64_t scale_offset = align_up(code_bytes, 256);
    const std::uint64_t elem_bytes   = f32 ? 4U : 2U;
    const std::uint64_t scale_bytes  = static_cast<std::uint64_t>(kFullRows) * elem_bytes;
    Fp8Head result{DeviceBuffer(cuda_environment().context.device(),
                                static_cast<std::size_t>(scale_offset + scale_bytes)),
                   {},
                   scale_offset};
    result.payload.fill(0);
    result.weight.device           = result.payload.device();
    result.weight.payload          = result.payload.data();
    result.weight.payload_bytes    = result.payload.size();
    result.weight.high_plane_bytes = 0;
    result.weight.qtype            = qtype;
    result.weight.group_size       = kHidden;
    result.weight.shape[0]         = kFullRows;
    result.weight.shape[1]         = kHidden;
    result.weight.shape[2]         = 1;
    result.weight.shape[3]         = 1;
    result.weight.padded_shape[0]  = kFullRows;
    result.weight.padded_shape[1]  = kHidden;
    result.weight.padded_shape[2]  = 1;
    result.weight.padded_shape[3]  = 1;
    result.weight.ndim             = 2;
    result.weight.qdata            = result.payload.data();
    result.weight.qhigh            = nullptr;
    result.weight.scales = static_cast<std::uint8_t*>(result.payload.data()) + scale_offset;
    result.weight.n                = kFullRows;
    result.weight.k                = kHidden;
    result.weight.group            = kHidden;
    result.weight.layout           = f32 ? QuantLayout::RowScaleFp32 : QuantLayout::RowScale;
    result.weight.scale_dtype      = f32 ? DType::FP32 : DType::BF16;
    result.weight.scale_ne[0]      = kFullRows;
    result.weight.scale_ne[1]      = 1;
    result.weight.scale_ne[2]      = 1;
    result.weight.scale_ne[3]      = 1;
    result.weight.scale_nb[0]      = static_cast<std::int64_t>(elem_bytes);
    result.weight.scale_nb[1]      = static_cast<std::int64_t>(scale_bytes);
    result.weight.scale_nb[2]      = result.weight.scale_nb[1];
    result.weight.scale_nb[3]      = result.weight.scale_nb[1];
    return result;
}

const std::array<std::int32_t, 18> kActiveRows{
    0,     3,      127,    128,    511,    512,    1023,   4095,   8191,
    15872, 16383,  16384,  32767,  65535,  131071, 196607, 248076, 248077,
};

std::uint8_t fp8_pattern_code(std::int32_t k, std::int32_t row_idx) {
    constexpr std::uint8_t codes[]{0x30, 0x32, 0x34, 0x38}; // 0.5, 0.625, 0.75, 1.0
    const int sign = ((k + row_idx) % 5 == 0) ? 0x80 : 0x00;
    return static_cast<std::uint8_t>(codes[(k + row_idx) & 3] | sign);
}

struct RowData {
    std::int32_t row;
    std::vector<std::uint8_t> codes;
    double scale;
};

double decode_e4m3fn_byte(std::uint8_t code) {
    const int sign = (code >> 7) & 1;
    const int exp  = (code >> 3) & 0xf;
    const int mant = code & 0x7;
    double val = 0.0;
    if (exp == 0) {
        val = std::ldexp(static_cast<double>(mant), -9);
    } else if (exp == 15 && mant == 7) {
        val = std::numeric_limits<double>::quiet_NaN();
    } else {
        val = std::ldexp(static_cast<double>(8 + mant), exp - 10);
    }
    return sign ? -val : val;
}

std::vector<RowData> populate_head(Fp8Head& head) {
    const bool f32 = head.weight.qtype == QType::FP8_E4M3FN_ROW_FP32;
    std::vector<RowData> rows;
    rows.reserve(kActiveRows.size());
    for (std::size_t idx = 0; idx < kActiveRows.size(); ++idx) {
        const std::int32_t r = kActiveRows[idx];
        RowData data{r, std::vector<std::uint8_t>(kHidden), 0.0};
        for (std::int32_t k = 0; k < kHidden; ++k) {
            data.codes[k] = fp8_pattern_code(k, static_cast<std::int32_t>(idx));
        }
        // Row 248077 is outside valid_rows and gets huge scale to prove linear_topk excludes it.
        // Rows at idx 14 and 15 share identical codes & scale to verify deterministic tie-breaking.
        float raw_scale = 0.015F * static_cast<float>(idx + 2);
        if (idx == 15) {
            data.codes = rows[14].codes;
            raw_scale  = static_cast<float>(rows[14].scale);
        }
        if (r >= kValidRows) raw_scale = 8.0F;

        CUDA_CHECK(cudaMemcpy(static_cast<std::uint8_t*>(head.payload.data()) +
                                  static_cast<std::size_t>(r) * kHidden,
                              data.codes.data(), kHidden, cudaMemcpyHostToDevice));
        auto* scale_base =
            static_cast<std::uint8_t*>(head.payload.data()) + head.scale_offset;
        if (f32) {
            data.scale = static_cast<double>(raw_scale);
            CUDA_CHECK(cudaMemcpy(reinterpret_cast<float*>(scale_base) + r, &raw_scale,
                                  sizeof(float), cudaMemcpyHostToDevice));
        } else {
            const std::uint16_t bf = f32_to_bf16(raw_scale);
            data.scale             = static_cast<double>(bf16_to_f32(bf));
            CUDA_CHECK(cudaMemcpy(reinterpret_cast<std::uint16_t*>(scale_base) + r, &bf,
                                  sizeof(std::uint16_t), cudaMemcpyHostToDevice));
        }
        rows.push_back(std::move(data));
    }
    return rows;
}

std::vector<std::uint16_t> make_hidden_bits(int columns, int phase) {
    std::vector<std::uint16_t> bits(static_cast<std::size_t>(columns) * kHidden);
    for (int col = 0; col < columns; ++col) {
        for (int k = 0; k < kHidden; ++k) {
            const int s     = ((k * 7 + col * 13 + phase * 3) % 19) - 9;
            const float val = static_cast<float>(s) * 0.03125F + 0.015625F * ((col + 1) % 5);
            bits[static_cast<std::size_t>(col) * kHidden + k] = f32_to_bf16(val);
        }
    }
    return bits;
}

double fp64_dot(const RowData& row, const std::uint16_t* x_col) {
    double sum = 0.0;
    for (int k = 0; k < kHidden; ++k) {
        const double w = decode_e4m3fn_byte(row.codes[k]);
        const double x = static_cast<double>(bf16_to_f32(x_col[k]));
        sum += w * x;
    }
    return sum * row.scale;
}

int test_linear_fp8_n248320_k2048(QType qtype, ops::LinearPolicy policy) {
    auto exec = cuda_environment().context.execution_view();
    auto head = make_fp8_head(qtype);
    auto rows = populate_head(head);

    int failed = 0;
    const std::vector<int> extents =
        policy == ops::LinearPolicy::AllowA8 ? std::vector<int>{1, 3, 8, 16, 17, 24, 32, 64, 128, 130}
                                             : std::vector<int>{1, 2, 8, 16, 24, 32, 64, 96, 128, 130};
    const auto criterion = policy == ops::LinearPolicy::AllowA8 ? kA8Criterion : kA16Criterion;
    const std::size_t ws_bytes = ops::linear_workspace_capacity_bytes(
        qtype, kFullRows, kHidden, policy, 1, 130);
    DeviceBuffer ws_buf(exec.device(), std::max<std::size_t>(ws_bytes, 256));
    MemoryArena arena(ws_buf.span());

    for (int m : extents) {
        auto h_bits = make_hidden_bits(m, m);
        DeviceBuffer d_x(exec.device(), h_bits.size() * sizeof(std::uint16_t));
        d_x.copy_from_host(h_bits.data(), h_bits.size() * sizeof(std::uint16_t));
        DeviceBuffer d_out(exec.device(), static_cast<std::size_t>(kFullRows) * m * 2);
        d_out.fill(0x55);

        Tensor x(d_x.data(), exec.device(), DType::BF16, {kHidden, m});
        Tensor out(d_out.data(), exec.device(), DType::BF16, {kFullRows, m});

        ops::linear(x, head.weight, out, policy, arena, exec);
        cuda_synchronize(exec.stream());

        std::vector<std::uint16_t> got_bits(static_cast<std::size_t>(kFullRows) * m);
        d_out.copy_to_host(got_bits.data(), got_bits.size() * sizeof(std::uint16_t));

        std::vector<double> got_vals;
        std::vector<double> ref_vals;
        got_vals.reserve(rows.size() * m);
        ref_vals.reserve(rows.size() * m);
        for (int col = 0; col < m; ++col) {
            const auto* x_col = h_bits.data() + static_cast<std::size_t>(col) * kHidden;
            for (const auto& r : rows) {
                const double g = static_cast<double>(bf16_to_f32(
                    got_bits[static_cast<std::size_t>(col) * kFullRows + r.row]));
                const double ref = fp64_dot(r, x_col);
                got_vals.push_back(g);
                ref_vals.push_back(ref);
            }
            // Spot-check an unpopulated zero row to ensure zero leakage.
            if (got_bits[static_cast<std::size_t>(col) * kFullRows + 7] != 0) {
                std::cerr << "non-zero output on zero weight row for M=" << m << "\n";
                ++failed;
            }
        }
        const auto active_crit =
            (policy == ops::LinearPolicy::AllowA8 && m >= 17) ? kA8Criterion : kA16Criterion;
        failed += verify_reduction("linear FP8 [248320,2048] M=" + std::to_string(m), got_vals,
                                   ref_vals, active_crit);
    }
    return failed;
}

int test_linear_topk_fp8_n248320_k2048() {
    auto exec = cuda_environment().context.execution_view();
    auto head = make_fp8_head(QType::FP8_E4M3FN_ROW_BF16);
    auto rows = populate_head(head);

    int failed = 0;
    const std::size_t ws_bytes = ops::linear_topk_workspace_capacity_bytes(
        QType::FP8_E4M3FN_ROW_BF16, kFullRows, kHidden, 1, 130);
    DeviceBuffer ws_buf(exec.device(), std::max<std::size_t>(ws_bytes, 256));
    MemoryArena arena(ws_buf.span());

    for (int m : {1, 2, 3, 8, 16, 24, 32, 48, 64, 96, 128, 130}) {
        auto h_bits = make_hidden_bits(m, m + 11);
        DeviceBuffer d_x(exec.device(), h_bits.size() * sizeof(std::uint16_t));
        d_x.copy_from_host(h_bits.data(), h_bits.size() * sizeof(std::uint16_t));
        DeviceBuffer d_ids(exec.device(), static_cast<std::size_t>(kTopK) * m * sizeof(std::int32_t));
        DeviceBuffer d_scores(exec.device(), static_cast<std::size_t>(kTopK) * m * sizeof(float));

        Tensor x(d_x.data(), exec.device(), DType::BF16, {kHidden, m});
        Tensor ids(d_ids.data(), exec.device(), DType::I32, {kTopK, m});
        Tensor scores(d_scores.data(), exec.device(), DType::FP32, {kTopK, m});

        const bool use_graph = (m == 1 || m == 8 || m == 32);
        if (use_graph) {
            DecodeGraphDefinition def;
            DecodeGraphExecutable graph;
            def.capture(exec.stream(), [&] {
                ops::linear_topk(x, head.weight, kValidRows, ids, scores, arena, exec);
            });
            graph.instantiate(def);
            graph.launch(exec.stream());
        } else {
            ops::linear_topk(x, head.weight, kValidRows, ids, scores, arena, exec);
        }
        cuda_synchronize(exec.stream());

        std::vector<std::int32_t> got_ids(static_cast<std::size_t>(kTopK) * m);
        std::vector<float> got_scores(static_cast<std::size_t>(kTopK) * m);
        d_ids.copy_to_host(got_ids.data(), got_ids.size() * sizeof(std::int32_t));
        d_scores.copy_to_host(got_scores.data(), got_scores.size() * sizeof(float));

        for (int col = 0; col < m; ++col) {
            const auto* x_col = h_bits.data() + static_cast<std::size_t>(col) * kHidden;
            std::vector<std::pair<double, std::int32_t>> expected;
            for (const auto& r : rows) {
                if (r.row >= kValidRows) continue;
                expected.emplace_back(fp64_dot(r, x_col), r.row);
            }
            // Add enough zero-score rows to ensure top-16 is filled if any active row is negative.
            for (std::int32_t z = 1; z <= 32; ++z) {
                if (std::find(kActiveRows.begin(), kActiveRows.end(), z) == kActiveRows.end()) {
                    expected.emplace_back(0.0, z);
                }
            }
            std::sort(expected.begin(), expected.end(), [](const auto& a, const auto& b) {
                if (std::abs(a.first - b.first) > 1e-6) return a.first > b.first;
                return a.second < b.second;
            });
            for (int rank = 0; rank < kTopK; ++rank) {
                const std::int32_t gid = got_ids[static_cast<std::size_t>(col) * kTopK + rank];
                const float gsc        = got_scores[static_cast<std::size_t>(col) * kTopK + rank];
                if (gid >= kValidRows) {
                    std::cerr << "linear_topk returned out-of-range id=" << gid << " at M=" << m
                              << "\n";
                    ++failed;
                }
                if (rank > 0) {
                    const float prev_sc =
                        got_scores[static_cast<std::size_t>(col) * kTopK + rank - 1];
                    const std::int32_t prev_id =
                        got_ids[static_cast<std::size_t>(col) * kTopK + rank - 1];
                    if (gsc > prev_sc || (gsc == prev_sc && gid < prev_id)) {
                        std::cerr << "linear_topk order violation at M=" << m << " col=" << col
                                  << " rank=" << rank << "\n";
                        ++failed;
                    }
                }
                const float ref_sc = static_cast<float>(expected[rank].first);
                if (std::abs(gsc - ref_sc) >
                    std::max(1.0F / 256.0F, std::abs(ref_sc) * (2.0F / 256.0F))) {
                    std::cerr << "linear_topk score mismatch M=" << m << " col=" << col
                              << " rank=" << rank << " got=" << gsc << " ref=" << ref_sc << "\n";
                    ++failed;
                }
                if (gid != expected[rank].second &&
                    std::abs(expected[rank].first -
                             (rank + 1 < static_cast<int>(expected.size()) ? expected[rank + 1].first
                                                                           : -1e9)) > 1e-3 &&
                    std::abs(expected[rank].first - (rank > 0 ? expected[rank - 1].first : 1e9)) >
                        1e-3) {
                    std::cerr << "linear_topk id mismatch M=" << m << " col=" << col
                              << " rank=" << rank << " got=" << gid
                              << " ref=" << expected[rank].second << "\n";
                    ++failed;
                }
            }
        }
    }
    return failed;
}

int test_linear_split_shortlist_topk_fp8() {
    auto exec = cuda_environment().context.execution_view();
    auto head = make_fp8_head(QType::FP8_E4M3FN_ROW_BF16);
    auto rows = populate_head(head);

    constexpr std::int32_t kShortlistRows = 32768;
    constexpr std::int32_t kPrefixRows    = 28672;
    constexpr std::int32_t kTailRows      = kShortlistRows - kPrefixRows; // 4096

    int failed = 0;
    const std::size_t ws_bytes = ops::linear_split_shortlist_topk_workspace_capacity_bytes(
        QType::FP8_E4M3FN_ROW_BF16, kFullRows, kHidden, kPrefixRows, kTailRows, 1, 56);
    DeviceBuffer ws_buf(exec.device(), std::max<std::size_t>(ws_bytes, 256));
    MemoryArena arena(ws_buf.span());

    struct Case {
        int batch;
        int steps;
        bool use_graph;
    };
    const std::array<Case, 6> cases{{
        {1, 1, false},
        {1, 7, true},
        {2, 3, false},
        {4, 7, false},
        {8, 3, true},
        {8, 7, true},
    }};

    for (const auto& tc : cases) {
        const int cols = tc.batch * tc.steps;
        auto h_bits    = make_hidden_bits(cols, cols + tc.batch * 5);
        DeviceBuffer d_x(exec.device(), h_bits.size() * sizeof(std::uint16_t));
        d_x.copy_from_host(h_bits.data(), h_bits.size() * sizeof(std::uint16_t));

        // Build a strided [32768, batch] shortlist table and slice [28672..32768) zero-copy,
        // matching Qwen4DFlash2Drafter's exact production call pattern.
        std::vector<std::int32_t> h_shortlist(
            static_cast<std::size_t>(kShortlistRows) * tc.batch, -1);
        std::vector<std::vector<std::int32_t>> row_active_tails(tc.batch);
        for (int b = 0; b < tc.batch; ++b) {
            auto* dst = h_shortlist.data() + static_cast<std::size_t>(b) * kShortlistRows +
                        kPrefixRows;
            // Include control token 248076, out-of-range 248077 (must be ignored!),
            // duplicate-prefix id 128 (must be ignored!), and distinct high-vocab rows per batch.
            dst[0] = 248076;
            dst[1] = 248077; // >= valid_rows -> ignored
            dst[2] = 128;    // < prefix_rows -> ignored (no duplicate with prefix!)
            row_active_tails[b].push_back(248076);
            if ((b & 1) == 0) {
                // Place rows across different 64-slot tail groups, leaving most groups all -1
                // to exercise both sparse CTA early-out and warp early-out.
                dst[5]    = 32767;
                dst[70]   = 131071;
                dst[71]   = 196607; // tie partner of 131071
                row_active_tails[b].push_back(32767);
                row_active_tails[b].push_back(131071);
                row_active_tails[b].push_back(196607);
            } else {
                dst[300] = 65535;
                dst[301] = 196607;
                row_active_tails[b].push_back(65535);
                row_active_tails[b].push_back(196607);
            }
        }
        DeviceBuffer d_shortlist(exec.device(), h_shortlist.size() * sizeof(std::int32_t));
        d_shortlist.copy_from_host(h_shortlist.data(), h_shortlist.size() * sizeof(std::int32_t));

        DeviceBuffer d_ids(exec.device(),
                           static_cast<std::size_t>(kTopK) * cols * sizeof(std::int32_t));
        DeviceBuffer d_scores(exec.device(),
                              static_cast<std::size_t>(kTopK) * cols * sizeof(float));

        Tensor x(d_x.data(), exec.device(), DType::BF16, {kHidden, cols});
        Tensor full_shortlist(d_shortlist.data(), exec.device(), DType::I32,
                              {kShortlistRows, tc.batch});
        Tensor tail_ids = full_shortlist.slice(0, kPrefixRows, kTailRows);
        Tensor ids(d_ids.data(), exec.device(), DType::I32, {kTopK, cols});
        Tensor scores(d_scores.data(), exec.device(), DType::FP32, {kTopK, cols});

        if (tc.use_graph) {
            DecodeGraphDefinition def;
            DecodeGraphExecutable graph;
            def.capture(exec.stream(), [&] {
                ops::linear_split_shortlist_topk(x, head.weight, kPrefixRows, tail_ids, kValidRows,
                                                 tc.steps, ids, scores, arena, exec);
            });
            graph.instantiate(def);
            graph.launch(exec.stream());
        } else {
            ops::linear_split_shortlist_topk(x, head.weight, kPrefixRows, tail_ids, kValidRows,
                                             tc.steps, ids, scores, arena, exec);
        }
        cuda_synchronize(exec.stream());

        std::vector<std::int32_t> got_ids(static_cast<std::size_t>(kTopK) * cols);
        std::vector<float> got_scores(static_cast<std::size_t>(kTopK) * cols);
        d_ids.copy_to_host(got_ids.data(), got_ids.size() * sizeof(std::int32_t));
        d_scores.copy_to_host(got_scores.data(), got_scores.size() * sizeof(float));

        for (int b = 0; b < tc.batch; ++b) {
            for (int s = 0; s < tc.steps; ++s) {
                const int col     = b * tc.steps + s;
                const auto* x_col = h_bits.data() + static_cast<std::size_t>(col) * kHidden;
                std::vector<std::pair<double, std::int32_t>> expected;
                for (const auto& r : rows) {
                    const bool in_prefix = r.row < kPrefixRows;
                    const bool in_tail   = std::find(row_active_tails[b].begin(),
                                                     row_active_tails[b].end(),
                                                     r.row) != row_active_tails[b].end();
                    if (!in_prefix && !in_tail) continue;
                    expected.emplace_back(fp64_dot(r, x_col), r.row);
                }
                for (std::int32_t z = 1; z <= 32; ++z) {
                    if (std::find(kActiveRows.begin(), kActiveRows.end(), z) == kActiveRows.end()) {
                        expected.emplace_back(0.0, z);
                    }
                }
                std::sort(expected.begin(), expected.end(), [](const auto& a, const auto& b_item) {
                    if (std::abs(a.first - b_item.first) > 1e-6) return a.first > b_item.first;
                    return a.second < b_item.second;
                });

                for (int rank = 0; rank < kTopK; ++rank) {
                    const std::int32_t gid = got_ids[static_cast<std::size_t>(col) * kTopK + rank];
                    const float gsc = got_scores[static_cast<std::size_t>(col) * kTopK + rank];
                    const bool allowed =
                        (gid >= 0 && gid < kPrefixRows) ||
                        (std::find(row_active_tails[b].begin(), row_active_tails[b].end(), gid) !=
                         row_active_tails[b].end());
                    if (!allowed) {
                        std::cerr << "split_shortlist returned disallowed id=" << gid
                                  << " B=" << tc.batch << " K=" << tc.steps << " b=" << b
                                  << " s=" << s << "\n";
                        ++failed;
                    }
                    if (rank > 0) {
                        const float prev_sc =
                            got_scores[static_cast<std::size_t>(col) * kTopK + rank - 1];
                        const std::int32_t prev_id =
                            got_ids[static_cast<std::size_t>(col) * kTopK + rank - 1];
                        if (gid == prev_id || gsc > prev_sc || (gsc == prev_sc && gid < prev_id)) {
                            std::cerr << "split_shortlist order/dup violation B=" << tc.batch
                                      << " K=" << tc.steps << " col=" << col << " rank=" << rank
                                      << "\n";
                            ++failed;
                        }
                    }
                    const float ref_sc = static_cast<float>(expected[rank].first);
                    if (std::abs(gsc - ref_sc) >
                        std::max(1.0F / 256.0F, std::abs(ref_sc) * (2.0F / 256.0F))) {
                        std::cerr << "split_shortlist score mismatch B=" << tc.batch
                                  << " K=" << tc.steps << " col=" << col << " rank=" << rank
                                  << " got=" << gsc << " ref=" << ref_sc << "\n";
                        ++failed;
                    }
                    if (gid != expected[rank].second &&
                        std::abs(expected[rank].first -
                                 (rank + 1 < static_cast<int>(expected.size())
                                      ? expected[rank + 1].first
                                      : -1e9)) > 1e-3 &&
                        std::abs(expected[rank].first -
                                 (rank > 0 ? expected[rank - 1].first : 1e9)) > 1e-3) {
                        std::cerr << "split_shortlist id mismatch B=" << tc.batch
                                  << " K=" << tc.steps << " col=" << col << " rank=" << rank
                                  << " got=" << gid << " ref=" << expected[rank].second << "\n";
                        ++failed;
                    }
                }
            }
        }
    }
    return failed;
}

} // namespace

int main() {
    try {
        int failed = 0;
        failed += test_linear_fp8_n248320_k2048(QType::FP8_E4M3FN_ROW_BF16,
                                                ops::LinearPolicy::A16Only);
        failed += test_linear_fp8_n248320_k2048(QType::FP8_E4M3FN_ROW_BF16,
                                                ops::LinearPolicy::AllowA8);
        failed += test_linear_fp8_n248320_k2048(QType::FP8_E4M3FN_ROW_FP32,
                                                ops::LinearPolicy::AllowA8);
        failed += test_linear_topk_fp8_n248320_k2048();
        failed += test_linear_split_shortlist_topk_fp8();
        if (failed != 0) {
            std::cerr << "FP8 n248320_k2048 suite failed with " << failed << " errors\n";
            return 1;
        }
        std::cout << "FP8 n248320_k2048 linear + linear_topk + split_shortlist oracle tests PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Unhandled exception: " << e.what() << "\n";
        return 1;
    }
}
