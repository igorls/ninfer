#include "cuda_fixture.h"
#include "core/device.h"
#include "core/weight.h"
#include "ninfer/ops/linear_indexed_gather.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;

constexpr std::int32_t kHidden = 2048;
constexpr std::int32_t kRows   = 48;
constexpr ReductionCriterion kCriterion{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};

std::uint16_t weight_word(std::int32_t row, std::int32_t k) {
    const float value = static_cast<float>(((row * 3 + k * 5) % 17) - 8) * 0.125F;
    return f32_to_bf16(value);
}

std::uint16_t hidden_word(std::int32_t k, std::int32_t token) {
    const float value = static_cast<float>(((k + token * 9) % 11) - 5) * 0.25F;
    return f32_to_bf16(value);
}

double dot(std::int32_t row, std::int32_t token) {
    double sum = 0;
    for (std::int32_t k = 0; k < kHidden; ++k) {
        sum += static_cast<double>(bf16_to_f32(weight_word(row, k))) *
               static_cast<double>(bf16_to_f32(hidden_word(k, token)));
    }
    return sum;
}

std::uint8_t fp8_code(std::int32_t row, std::int32_t k) {
    // Deterministic valid finite E4M3 codes (sign bit + exponent 1..14 + mantissa 0..7).
    const unsigned h    = static_cast<unsigned>((row * 17 + k * 31 + 7) & 0x7f);
    const unsigned sign = ((row + k) & 1) ? 0x80u : 0x00u;
    const unsigned exp  = (h >> 3) % 13u + 1u; // 1..13 (avoid 0x7f NaN and 0x7e max overflow)
    const unsigned man  = h & 0x7u;
    return static_cast<std::uint8_t>(sign | (exp << 3) | man);
}

double decode_fp8_e4m3_host(std::uint8_t code) {
    const int sign = (code >> 7) & 1;
    const int exp  = (code >> 3) & 0xf;
    const int man  = code & 0x7;
    double value   = 0.0;
    if (exp == 0)
        value = std::ldexp(static_cast<double>(man), -9);
    else
        value = std::ldexp(1.0 + static_cast<double>(man) / 8.0, exp - 7);
    return sign ? -value : value;
}

float fp8_row_scale_f32(std::int32_t row) {
    return 0.025F + static_cast<float>((row * 7) % 13) * 0.015F;
}

double fp8_dot(std::int32_t row, std::int32_t token, bool fp32_scales) {
    const double scale =
        fp32_scales ? static_cast<double>(fp8_row_scale_f32(row))
                    : static_cast<double>(bf16_to_f32(f32_to_bf16(fp8_row_scale_f32(row))));
    double sum = 0.0;
    for (std::int32_t k = 0; k < kHidden; ++k) {
        sum += decode_fp8_e4m3_host(fp8_code(row, k)) *
               static_cast<double>(bf16_to_f32(hidden_word(k, token)));
    }
    return sum * scale;
}

struct Head {
    DeviceBuffer payload;
    DeviceBuffer scales;
    Weight weight;
};

Head make_head() {
    Head head{DeviceBuffer(cuda_environment().context.device(),
                           static_cast<std::size_t>(kRows) * kHidden * 2),
              DeviceBuffer(cuda_environment().context.device(), 16),
              {}};
    std::vector<std::uint16_t> words(static_cast<std::size_t>(kRows) * kHidden);
    for (std::int32_t row = 0; row < kRows; ++row) {
        for (std::int32_t k = 0; k < kHidden; ++k) {
            words[static_cast<std::size_t>(row) * kHidden + k] = weight_word(row, k);
        }
    }
    head.payload.copy_from_host(words.data(), words.size() * sizeof(std::uint16_t));
    head.weight.device           = head.payload.device();
    head.weight.payload          = head.payload.data();
    head.weight.payload_bytes    = head.payload.size();
    head.weight.qdata            = head.payload.data();
    head.weight.qtype            = QType::BF16;
    head.weight.layout           = QuantLayout::Contiguous;
    head.weight.n                = kRows;
    head.weight.k                = kHidden;
    head.weight.shape[0]         = kRows;
    head.weight.shape[1]         = kHidden;
    head.weight.padded_shape[0]  = kRows;
    head.weight.padded_shape[1]  = kHidden;
    head.weight.ndim             = 2;
    return head;
}

Head make_fp8_head(bool fp32_scales) {
    const std::size_t code_bytes   = static_cast<std::size_t>(kRows) * kHidden;
    const std::size_t scale_offset = (code_bytes + 255U) & ~std::size_t(255U);
    const std::size_t word         = fp32_scales ? 4U : 2U;
    const std::size_t scale_bytes  = static_cast<std::size_t>(kRows) * word;
    const std::size_t total_bytes  = scale_offset + scale_bytes;
    Head head{DeviceBuffer(cuda_environment().context.device(), total_bytes),
              DeviceBuffer(cuda_environment().context.device(), 16),
              {}};
    std::vector<std::uint8_t> packed(total_bytes, 0U);
    for (std::int32_t row = 0; row < kRows; ++row) {
        for (std::int32_t k = 0; k < kHidden; ++k) {
            packed[static_cast<std::size_t>(row) * kHidden + k] = fp8_code(row, k);
        }
    }
    if (fp32_scales) {
        auto* dst = reinterpret_cast<float*>(packed.data() + scale_offset);
        for (std::int32_t row = 0; row < kRows; ++row) dst[row] = fp8_row_scale_f32(row);
    } else {
        auto* dst = reinterpret_cast<std::uint16_t*>(packed.data() + scale_offset);
        for (std::int32_t row = 0; row < kRows; ++row) dst[row] = f32_to_bf16(fp8_row_scale_f32(row));
    }
    head.payload.copy_from_host(packed.data(), packed.size());
    const auto scale_stride      = static_cast<std::int64_t>(kRows) * static_cast<std::int64_t>(word);
    head.weight.device           = head.payload.device();
    head.weight.payload          = head.payload.data();
    head.weight.payload_bytes    = total_bytes;
    head.weight.qdata            = head.payload.data();
    head.weight.scales           = static_cast<std::uint8_t*>(head.payload.data()) + scale_offset;
    head.weight.qhigh            = nullptr;
    head.weight.high_plane_bytes = 0;
    head.weight.qtype =
        fp32_scales ? QType::FP8_E4M3FN_ROW_FP32 : QType::FP8_E4M3FN_ROW_BF16;
    head.weight.layout          = fp32_scales ? QuantLayout::RowScaleFp32 : QuantLayout::RowScale;
    head.weight.scale_dtype     = fp32_scales ? DType::FP32 : DType::BF16;
    head.weight.group_size      = static_cast<std::uint32_t>(kHidden);
    head.weight.group           = kHidden;
    head.weight.n               = kRows;
    head.weight.k               = kHidden;
    head.weight.shape[0]        = kRows;
    head.weight.shape[1]        = kHidden;
    head.weight.shape[2]        = 1;
    head.weight.shape[3]        = 1;
    head.weight.padded_shape[0] = kRows;
    head.weight.padded_shape[1] = kHidden;
    head.weight.padded_shape[2] = 1;
    head.weight.padded_shape[3] = 1;
    head.weight.scale_ne[0]     = kRows;
    head.weight.scale_ne[1]     = 1;
    head.weight.scale_ne[2]     = 1;
    head.weight.scale_ne[3]     = 1;
    head.weight.scale_nb[0]     = static_cast<std::int64_t>(word);
    head.weight.scale_nb[1]     = scale_stride;
    head.weight.scale_nb[2]     = scale_stride;
    head.weight.scale_nb[3]     = scale_stride;
    head.weight.ndim            = 2;
    return head;
}

int compare(const char* label, QType qtype, const Tensor& logits,
            const std::vector<std::int32_t>& ids, std::int32_t candidates, std::int32_t tokens,
            bool shared) {
    const std::size_t count = static_cast<std::size_t>(candidates) * tokens;
    const auto got          = from_device<float>(logits.data, count);
    std::vector<double> actual(count);
    std::vector<double> reference(count);
    for (std::int32_t token = 0; token < tokens; ++token) {
        for (std::int32_t row = 0; row < candidates; ++row) {
            const std::size_t index = static_cast<std::size_t>(row) +
                                      static_cast<std::size_t>(token) * candidates;
            const std::int32_t id = shared ? ids[static_cast<std::size_t>(row)] : ids[index];
            actual[index]         = got[index];
            if (id < 0 || id >= kRows) {
                reference[index] = 0.0;
            } else if (qtype == QType::BF16) {
                reference[index] = dot(id, token);
            } else {
                reference[index] = fp8_dot(id, token, qtype == QType::FP8_E4M3FN_ROW_FP32);
            }
        }
    }
    return verify_reduction(label, actual, reference, kCriterion);
}

int run_case(const Head& head, const std::vector<std::int32_t>& ids, std::int32_t tokens,
             bool shared, const char* label) {
    const std::int32_t candidates = static_cast<std::int32_t>(shared ? ids.size() : ids.size() / tokens);
    std::vector<std::uint16_t> hidden(static_cast<std::size_t>(kHidden) * tokens);
    for (std::int32_t token = 0; token < tokens; ++token) {
        for (std::int32_t k = 0; k < kHidden; ++k) {
            hidden[static_cast<std::size_t>(token) * kHidden + k] = hidden_word(k, token);
        }
    }
    DeviceBuffer hidden_buf(cuda_environment().context.device(), hidden.size() * sizeof(std::uint16_t));
    DeviceBuffer id_buf(cuda_environment().context.device(), ids.size() * sizeof(std::int32_t));
    DeviceBuffer logit_buf(cuda_environment().context.device(),
                           static_cast<std::size_t>(candidates) * tokens * sizeof(float));
    DeviceBuffer scratch(cuda_environment().context.device(), 256);
    hidden_buf.copy_from_host(hidden.data(), hidden_buf.size());
    id_buf.copy_from_host(ids.data(), id_buf.size());
    logit_buf.fill(0x7f);
    Tensor x(hidden_buf.span(), DType::BF16, {kHidden, tokens});
    Tensor id_tensor(id_buf.span(), DType::I32, {candidates, shared ? 1 : tokens});
    Tensor logits(logit_buf.span(), DType::FP32, {candidates, tokens});
    MemoryArena workspace(scratch.span());
    const auto capacity = ops::linear_indexed_gather_workspace_capacity_bytes(
        head.weight.qtype, kRows, kHidden, candidates, tokens);
    if (capacity != 0) {
        std::cerr << label << ": expected no workspace\n";
        return 1;
    }
    ops::linear_indexed_gather(x, head.weight, id_tensor, logits, workspace,
                               cuda_environment().default_execution);
    cuda_synchronize();
    return compare(label, head.weight.qtype, logits, ids, candidates, tokens, shared);
}

int run_epilogue(const std::vector<std::int32_t>& ids, const std::vector<float>& scores,
                 std::int32_t tokens, bool shared, const char* label, bool graph) {
    const std::int32_t candidates =
        static_cast<std::int32_t>(shared ? ids.size() : ids.size() / tokens);
    DeviceBuffer score_buf(cuda_environment().context.device(), scores.size() * sizeof(float));
    DeviceBuffer id_buf(cuda_environment().context.device(), ids.size() * sizeof(std::int32_t));
    DeviceBuffer top_ids_buf(cuda_environment().context.device(),
                             static_cast<std::size_t>(16) * tokens * sizeof(std::int32_t));
    DeviceBuffer top_scores_buf(cuda_environment().context.device(),
                                static_cast<std::size_t>(16) * tokens * sizeof(float));
    const auto capacity = ops::linear_indexed_gather_topk_workspace_capacity_bytes(candidates, tokens);
    DeviceBuffer scratch(cuda_environment().context.device(), capacity == 0 ? 256 : capacity);
    score_buf.copy_from_host(scores.data(), score_buf.size());
    id_buf.copy_from_host(ids.data(), id_buf.size());
    Tensor logits(score_buf.span(), DType::FP32, {candidates, tokens});
    Tensor id_tensor(id_buf.span(), DType::I32, {candidates, shared ? 1 : tokens});
    Tensor top_ids(top_ids_buf.span(), DType::I32, {16, tokens});
    Tensor top_scores(top_scores_buf.span(), DType::FP32, {16, tokens});
    MemoryArena workspace(scratch.span());
    const auto device = cuda_environment().context.device();
    DeviceBuffer winners(device, tokens * sizeof(std::int32_t)),
        probabilities(device, tokens * sizeof(float));
    DeviceBuffer greedy_winners(device, tokens * sizeof(std::int32_t)),
        greedy_probabilities(device, tokens * sizeof(float));
    DeviceBuffer mask(device, tokens * sizeof(std::int32_t));
    std::vector<std::int32_t> valid(tokens, 1);
    if (graph && tokens > 1) valid.back() = 0;
    mask.copy_from_host(valid.data(), mask.size());
    Tensor winner(winners.span(), DType::I32, {tokens});
    Tensor confidence(probabilities.span(), DType::FP32, {tokens});
    Tensor greedy_winner(greedy_winners.span(), DType::I32, {tokens});
    Tensor greedy_confidence(greedy_probabilities.span(), DType::FP32, {tokens});
    Tensor active(mask.span(), DType::I32, {tokens});
    const auto launch = [&](CudaExecutionView exec) {
        ops::linear_indexed_gather_topk(logits, id_tensor, top_ids, top_scores, workspace, exec);
        ops::linear_indexed_gather_confidence(logits, id_tensor, top_ids, top_scores, &active,
                                              winner, confidence, exec);
        ops::linear_indexed_gather_greedy(logits, id_tensor, &active, greedy_winner,
                                          greedy_confidence, exec);
    };
    if (graph) {
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreate(&stream), "epilogue create stream");
        const auto captured        = cuda_environment().context.execution_view(stream);
        cudaGraph_t captured_graph = nullptr;
        cudaGraphExec_t execution  = nullptr;
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                   "epilogue capture");
        launch(captured);
        cuda_check(cudaStreamEndCapture(stream, &captured_graph), "epilogue end capture");
        cuda_check(cudaGraphInstantiate(&execution, captured_graph, 0), "epilogue instantiate");
        cuda_check(cudaGraphLaunch(execution, stream), "epilogue replay 1");
        cuda_check(cudaGraphLaunch(execution, stream), "epilogue replay 2");
        cuda_synchronize(stream);
        cuda_check(cudaGraphExecDestroy(execution), "epilogue destroy exec");
        cuda_check(cudaGraphDestroy(captured_graph), "epilogue destroy graph");
        cuda_check(cudaStreamDestroy(stream), "epilogue destroy stream");
    } else {
        launch(cuda_environment().default_execution);
        cuda_synchronize();
    }
    const auto proposal        = from_device<std::int32_t>(winner.data, tokens);
    const auto probability     = from_device<float>(confidence.data, tokens);
    const auto greedy_proposal = from_device<std::int32_t>(greedy_winner.data, tokens);
    const auto greedy_prob     = from_device<float>(greedy_confidence.data, tokens);
    const auto got_ids = from_device<std::int32_t>(top_ids.data, static_cast<std::size_t>(16) * tokens);
    const auto got_scores = from_device<float>(top_scores.data, static_cast<std::size_t>(16) * tokens);
    int failures = 0;
    for (std::int32_t token = 0; token < tokens; ++token) {
        std::vector<std::pair<float, std::int32_t>> order;
        for (std::int32_t row = 0; row < candidates; ++row) {
            const std::size_t index = static_cast<std::size_t>(row) +
                                      static_cast<std::size_t>(token) * candidates;
            const std::int32_t id = shared ? ids[static_cast<std::size_t>(row)] : ids[index];
            if (id < 0) continue;
            order.emplace_back(scores[index], id);
        }
        std::sort(order.begin(), order.end(), [](const auto& lhs, const auto& rhs) {
            return lhs.first > rhs.first || (lhs.first == rhs.first && lhs.second < rhs.second);
        });
        double expected = 0.0;
        auto selected   = 0;
        if (!order.empty() && valid[token]) {
            selected           = order.front().second;
            double denominator = 0.0;
            for (const auto& item : order)
                denominator += std::exp(double(item.first) - order.front().first);
            expected = 1.0 / denominator;
        }
        if (proposal[token] != selected || !(std::abs(probability[token] - expected) <= 2e-6)) {
            std::cerr << label << " confidence mismatch at lane " << token << '\n';
            ++failures;
        }
        if (greedy_proposal[token] != selected || !(std::abs(greedy_prob[token] - expected) <= 2e-6)) {
            std::cerr << label << " greedy mismatch at lane " << token
                      << " id got=" << greedy_proposal[token] << " expected=" << selected
                      << " prob got=" << greedy_prob[token] << " expected=" << expected << '\n';
            ++failures;
        }
        for (int rank = 0; rank < 16; ++rank) {
            const std::size_t out = static_cast<std::size_t>(rank) + static_cast<std::size_t>(token) * 16;
            const std::int32_t expect_id =
                rank < static_cast<int>(order.size()) ? order[static_cast<std::size_t>(rank)].second
                                                      : std::numeric_limits<std::int32_t>::max();
            if (got_ids[out] != expect_id) {
                std::cerr << label << " token=" << token << " rank=" << rank
                          << " id got=" << got_ids[out] << " expected=" << expect_id << '\n';
                ++failures;
                break;
            }
            if (rank < static_cast<int>(order.size()) && got_scores[out] != order[static_cast<std::size_t>(rank)].first) {
                std::cerr << label << " token=" << token << " rank=" << rank
                          << " score got=" << got_scores[out]
                          << " expected=" << order[static_cast<std::size_t>(rank)].first << '\n';
                ++failures;
                break;
            }
        }
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        const Head head = make_head();
        int failures    = 0;
        failures += run_case(head, {0, 7, 47}, 1, true, "shared T=1");
        failures += run_case(head, {1, 2, 3, 4, 5, 6, 8, 16, 31, 47, -1, kRows}, 8, true,
                             "shared T=8 with bounds");
        std::vector<std::int32_t> per_token(5 * 4);
        for (int token = 0; token < 4; ++token) {
            for (int row = 0; row < 5; ++row) {
                per_token[static_cast<std::size_t>(row) + static_cast<std::size_t>(token) * 5] =
                    (row * 3 + token * 7) % kRows;
            }
        }
        failures += run_case(head, per_token, 4, false, "per-token T=4");
        // Exercise Qwen4 MTP shortlist layout: shared fixed prefix + partially-shared/distinct
        // dynamic tail + OOB/negative padding at T=8 (single 8-token tile) and T=12 (multi-tile).
        for (int tokens : {8, 12}) {
            constexpr int kC = 67;
            std::vector<std::int32_t> shortlist(static_cast<std::size_t>(kC) * tokens, -1);
            for (int token = 0; token < tokens; ++token) {
                for (int row = 0; row < 40; ++row) {
                    shortlist[static_cast<std::size_t>(row) + static_cast<std::size_t>(token) * kC] =
                        row % kRows;
                }
                for (int row = 40; row < 52; ++row) {
                    shortlist[static_cast<std::size_t>(row) + static_cast<std::size_t>(token) * kC] =
                        (row + (token & 3) * 5) % kRows;
                }
                for (int row = 52; row < 60; ++row) {
                    shortlist[static_cast<std::size_t>(row) + static_cast<std::size_t>(token) * kC] =
                        (token == 0 || token == 5) ? -1 : ((row * 3 + token * 7) % kRows);
                }
                shortlist[60 + static_cast<std::size_t>(token) * kC] = kRows;
            }
            const std::string name = "per-token shortlist T=" + std::to_string(tokens);
            failures += run_case(head, shortlist, tokens, false, name.c_str());
        }

        DeviceBuffer hidden_buf(cuda_environment().context.device(),
                                static_cast<std::size_t>(kHidden) * 3 * 2);
        DeviceBuffer id_buf(cuda_environment().context.device(), 4 * sizeof(std::int32_t));
        DeviceBuffer logit_buf(cuda_environment().context.device(), 4 * 3 * sizeof(float));
        DeviceBuffer scratch(cuda_environment().context.device(), 256);
        std::vector<std::uint16_t> hidden(static_cast<std::size_t>(kHidden) * 3);
        for (int token = 0; token < 3; ++token)
            for (int k = 0; k < kHidden; ++k)
                hidden[static_cast<std::size_t>(token) * kHidden + k] = hidden_word(k, token);
        const std::int32_t ids[]{0, 47, 9, 12};
        hidden_buf.copy_from_host(hidden.data(), hidden_buf.size());
        id_buf.copy_from_host(ids, sizeof(ids));
        Tensor x(hidden_buf.span(), DType::BF16, {kHidden, 3});
        Tensor id_tensor(id_buf.span(), DType::I32, {4, 1});
        Tensor logits(logit_buf.span(), DType::FP32, {4, 3});
        MemoryArena workspace(scratch.span());
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreate(&stream), "gather create stream");
        cudaGraph_t graph         = nullptr;
        cudaGraphExec_t execution = nullptr;
        const auto captured       = cuda_environment().context.execution_view(stream);
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "gather capture");
        ops::linear_indexed_gather(x, head.weight, id_tensor, logits, workspace, captured);
        cuda_check(cudaStreamEndCapture(stream, &graph), "gather end capture");
        cuda_check(cudaGraphInstantiate(&execution, graph, 0), "gather instantiate");
        cuda_check(cudaGraphLaunch(execution, stream), "gather replay 1");
        cuda_check(cudaGraphLaunch(execution, stream), "gather replay 2");
        cuda_synchronize(stream);
        cuda_check(cudaGraphExecDestroy(execution), "gather destroy exec");
        cuda_check(cudaGraphDestroy(graph), "gather destroy graph");
        cuda_check(cudaStreamDestroy(stream), "gather destroy stream");
        failures += compare("graph T=3", head.weight.qtype, logits, {0, 47, 9, 12}, 4, 3, true);

        for (bool fp32_scales : {false, true}) {
            const Head fp8_head   = make_fp8_head(fp32_scales);
            const std::string tag = fp32_scales ? "fp8_f32 " : "fp8_bf16 ";
            failures += run_case(fp8_head, {0, 7, 47}, 1, true, (tag + "shared T=1").c_str());
            failures += run_case(fp8_head, {1, 2, 3, 4, 5, 6, 8, 16, 31, 47, -1, kRows}, 8, true,
                                 (tag + "shared T=8 with bounds").c_str());
            failures += run_case(fp8_head, per_token, 4, false, (tag + "per-token T=4").c_str());
            for (int tokens : {8, 12}) {
                constexpr int kC = 67;
                std::vector<std::int32_t> shortlist(static_cast<std::size_t>(kC) * tokens, -1);
                for (int token = 0; token < tokens; ++token) {
                    for (int row = 0; row < 40; ++row)
                        shortlist[static_cast<std::size_t>(row) +
                                  static_cast<std::size_t>(token) * kC] = row % kRows;
                    for (int row = 40; row < 52; ++row)
                        shortlist[static_cast<std::size_t>(row) +
                                  static_cast<std::size_t>(token) * kC] =
                            (row + (token & 3) * 5) % kRows;
                    for (int row = 52; row < 60; ++row)
                        shortlist[static_cast<std::size_t>(row) +
                                  static_cast<std::size_t>(token) * kC] =
                            (token == 0 || token == 5) ? -1 : ((row * 3 + token * 7) % kRows);
                    shortlist[60 + static_cast<std::size_t>(token) * kC] = kRows;
                }
                failures += run_case(fp8_head, shortlist, tokens, false,
                                     (tag + "shortlist T=" + std::to_string(tokens)).c_str());
            }
            cudaStream_t fp8_stream = nullptr;
            cuda_check(cudaStreamCreate(&fp8_stream), "fp8 gather create stream");
            cudaGraph_t fp8_graph         = nullptr;
            cudaGraphExec_t fp8_execution = nullptr;
            const auto fp8_captured       = cuda_environment().context.execution_view(fp8_stream);
            cuda_check(cudaStreamBeginCapture(fp8_stream, cudaStreamCaptureModeThreadLocal),
                       "fp8 gather capture");
            ops::linear_indexed_gather(x, fp8_head.weight, id_tensor, logits, workspace,
                                       fp8_captured);
            cuda_check(cudaStreamEndCapture(fp8_stream, &fp8_graph), "fp8 gather end capture");
            cuda_check(cudaGraphInstantiate(&fp8_execution, fp8_graph, 0),
                       "fp8 gather instantiate");
            cuda_check(cudaGraphLaunch(fp8_execution, fp8_stream), "fp8 gather replay 1");
            cuda_check(cudaGraphLaunch(fp8_execution, fp8_stream), "fp8 gather replay 2");
            cuda_synchronize(fp8_stream);
            cuda_check(cudaGraphExecDestroy(fp8_execution), "fp8 gather destroy exec");
            cuda_check(cudaGraphDestroy(fp8_graph), "fp8 gather destroy graph");
            cuda_check(cudaStreamDestroy(fp8_stream), "fp8 gather destroy stream");
            failures += compare((tag + "graph T=3").c_str(), fp8_head.weight.qtype, logits,
                                {0, 47, 9, 12}, 4, 3, true);
        }

        bool threw = false;
        try {
            DeviceBuffer wide(cuda_environment().context.device(),
                              static_cast<std::size_t>(5120) * 3 * 2);
            Tensor bad(wide.span(), DType::BF16, {5120, 3});
            ops::linear_indexed_gather(bad, head.weight, id_tensor, logits, workspace,
                                       cuda_environment().default_execution);
        } catch (const std::invalid_argument&) { threw = true; }
        if (!threw) {
            std::cerr << "linear_indexed_gather accepted K=5120\n";
            ++failures;
        }

        constexpr int kWide = 600;
        std::vector<std::int32_t> wide_ids(kWide);
        std::vector<float> wide_scores(static_cast<std::size_t>(kWide) * 2);
        for (int row = 0; row < kWide; ++row) {
            wide_ids[static_cast<std::size_t>(row)] = row == 3 ? -1 : row;
            for (int token = 0; token < 2; ++token) {
                const float tied = (row == 4 || row == 9) ? 5000.F : 0.F;
                wide_scores[static_cast<std::size_t>(row) + static_cast<std::size_t>(token) * kWide] =
                    tied != 0.F ? tied : static_cast<float>(4000 - row + token);
            }
        }
        failures += run_epilogue(wide_ids, wide_scores, 2, true, "epilogue C=600", false);
        failures += run_epilogue(wide_ids, wide_scores, 2, true, "epilogue graph", true);
        std::vector<std::int32_t> real_ids(32768 * 3, -1);
        std::vector<float> real_scores(real_ids.size());
        for (int row = 0; row < 32768; ++row) {
            real_ids[row]             = 32767 - row;
            real_ids[2 * 32768 + row] = row;
        }
        failures +=
            run_epilogue(real_ids, real_scores, 3, false, "32K per-lane ties and padding", true);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " linear_indexed_gather bf16+fp8\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "linear_indexed_gather: " << error.what() << '\n';
        return 1;
    }
}
