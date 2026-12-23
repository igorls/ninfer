#include "ninfer/ops/sampling.h"
#include "ops/common/host/operands.h"
#include "ops/sampling/arc_b70/common.h"
#include "ops/sampling/kernels/operands.h"

#include <sycl/sycl.hpp>

#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

using namespace arc_b70_sampling;
namespace operand = common::operand;

struct Support {
    float scores[kSamplerCandidateCap];
    float probabilities[kSamplerCandidateCap];
    int ids[kSamplerCandidateCap];
    int size;
};

// One SG16 (16 lanes) builds the merged Top-K distribution for one column across R=1..16 ranks.
template <bool RelativeLse = false>
inline void build_distribution(sycl::sub_group sg, const std::uint64_t* input, int cap, int tokens,
                               int batch, int ranks, int row, int col, const SamplingConfig& cfg,
                               Support& s) noexcept {
    const int lane    = static_cast<int>(sg.get_local_linear_id());
    const int width   = cap + (RelativeLse ? 1 : 0);
    const auto* first = input + (static_cast<std::int64_t>(row) * tokens + col) * width;

    if (!(cfg.temperature > 0.0f)) {
        std::uint64_t best = 0ull;
        if (ranks == 1) {
            best = first[0];
        } else {
            const std::uint64_t key =
                lane < ranks
                    ? first[static_cast<std::int64_t>(lane) * batch * tokens * width]
                    : 0ull;
            best = sycl::reduce_over_group(sg, key, sycl::maximum<std::uint64_t>{});
        }
        if (lane == 0) {
            if (best != 0ull) {
                s.size             = 1;
                s.scores[0]        = score_from_order_key(best);
                s.ids[0]           = id_from_order_key(best);
                s.probabilities[0] = 1.0f;
            } else {
                s.size = 0;
            }
        }
        sycl::group_barrier(sg);
        return;
    }

    const int limit = sampling_candidate_cap(cfg, kSamplerCandidateCap);
    int count       = 0;
    if (ranks == 1) {
        if (lane == 0) {
            for (int j = 0; j < limit && j < cap; ++j) {
                const std::uint64_t key = first[j];
                if (key == 0ull) break;
                s.scores[count] = score_from_order_key(key);
                s.ids[count]    = id_from_order_key(key);
                ++count;
            }
            s.size = count;
        }
        sycl::group_barrier(sg);
        count = s.size;
    } else {
        const auto* list =
            lane < ranks
                ? input + ((static_cast<std::int64_t>(lane) * batch + row) * tokens + col) * width
                : nullptr;
        int cursor = 0;
        for (; count < limit; ++count) {
            const std::uint64_t key = (list && cursor < cap) ? list[cursor] : 0ull;
            const std::uint64_t best =
                sycl::reduce_over_group(sg, key, sycl::maximum<std::uint64_t>{});
            if (best == 0ull) break;
            const int owner =
                sycl::reduce_over_group(sg, key == best ? lane : kSubGroupSize, sycl::minimum<int>{});
            if (lane == owner) ++cursor;
            if (lane == 0) {
                s.scores[count] = score_from_order_key(best);
                s.ids[count]    = id_from_order_key(best);
            }
        }
        if (lane == 0) s.size = count;
        sycl::group_barrier(sg);
        count = s.size;
    }

    if (count == 0) return;

    const float inv_temp = 1.0f / cfg.temperature;
    const float max_s    = s.scores[0];
    const float m        = max_s * inv_temp;
    for (int j = lane; j < count; j += kSubGroupSize) {
        s.probabilities[j] = sycl::exp(s.scores[j] * inv_temp - m);
    }
    sycl::group_barrier(sg);
    if (lane == 0) sampling_finalize_support_weights(cfg, s.probabilities, &s.size, count);
    sycl::group_barrier(sg);
}

void check_keys(const Tensor& keys, const SamplingConfig* configs, const char* op, Device device,
                bool relative_lse = false, bool allow_null_configs = false) {
    const int cap = keys.ne[0] - (relative_lse ? 1 : 0);
    if ((cap != 1 && cap != kSamplerCandidateCap) || keys.ne[1] < 1 || keys.ne[1] > 16 ||
        keys.ne[2] < 1 || keys.ne[3] < 1 || keys.ne[3] > 16) {
        throw std::invalid_argument(std::string(op) + ": invalid candidates shape");
    }
    if (!configs) {
        if (!allow_null_configs || cap != 1) {
            throw std::invalid_argument(std::string(op) + ": invalid null configs");
        }
    } else if (!operand::aligned(configs, alignof(SamplingConfig))) {
        throw std::invalid_argument(std::string(op) + ": unaligned configs");
    }
    operand::tensor(keys, DType::I64, {keys.ne[0], keys.ne[1], keys.ne[2], keys.ne[3]}, 8, op,
                    "keys", device);
}

void check_live(const Tensor& live, int batch, const char* op, Device device) {
    if (live.data) operand::tensor(live, DType::I32, {batch}, 4, op, "live rows", device);
}

template <bool RelativeLse>
void sample_candidates(const Tensor& candidates, const SamplingConfig* configs,
                       const Tensor& logical_positions, int purpose, Tensor& output,
                       Tensor* probabilities, const Tensor& live_rows,
                       CudaExecutionView execution) {
    constexpr const char* op = "sample_vocabulary_candidates";
    check_keys(candidates, configs, op, execution.device(), RelativeLse,
               /*allow_null_configs=*/true);
    if (candidates.ne[1] != 1) {
        throw std::invalid_argument("sample_vocabulary_candidates: expected T=1");
    }
    const int batch = candidates.ne[2];
    const int ranks = candidates.ne[3];
    const int cap   = candidates.ne[0] - (RelativeLse ? 1 : 0);
    check_live(live_rows, batch, op, execution.device());
    if (configs || logical_positions.data) {
        operand::tensor(logical_positions, DType::I32, {batch}, 4, op, "positions",
                        execution.device());
    }
    operand::tensor(output, DType::I32, {batch}, 4, op, "output", execution.device());
    if constexpr (RelativeLse) {
        operand::tensor(*probabilities, DType::FP32, {batch}, 4, op, "top1 probabilities",
                        execution.device());
        sampling_detail::check_outputs({&output, probabilities},
                                       {&candidates, &logical_positions, &live_rows}, configs,
                                       batch, op);
    } else {
        sampling_detail::check_outputs({&output}, {&candidates, &logical_positions, &live_rows},
                                       configs, batch, op);
    }

    const auto* keys_ptr = static_cast<const std::uint64_t*>(candidates.data);
    const auto* pos_ptr  = static_cast<const std::int32_t*>(logical_positions.data);
    auto* out_ptr        = static_cast<std::int32_t*>(output.data);
    const auto* live_ptr = static_cast<const std::int32_t*>(live_rows.data);
    float* prob_ptr      = RelativeLse ? static_cast<float*>(probabilities->data) : nullptr;

    sycl::queue& q = sycl_detail::queue_from(execution);
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<Support, 1> slm_support(sycl::range<1>(1), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(batch) * kSubGroupSize),
                              sycl::range<1>(kSubGroupSize)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                const int row  = static_cast<int>(item.get_group_linear_id());
                const auto sg  = item.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());

                if (live_ptr && !live_ptr[row]) {
                    if (lane == 0) {
                        out_ptr[row] = 0;
                        if constexpr (RelativeLse) prob_ptr[row] = 0.0f;
                    }
                    return;
                }

                const int width   = cap + (RelativeLse ? 1 : 0);
                const bool greedy = !configs || !(configs[row].temperature > 0.0f);
                if (greedy) {
                    if (ranks == 1) {
                        if (lane == 0) {
                            const auto* rec        = keys_ptr + static_cast<std::int64_t>(row) * width;
                            const std::uint64_t best = rec[0];
                            out_ptr[row]           = best != 0ull ? id_from_order_key(best) : -1;
                            if constexpr (RelativeLse) {
                                prob_ptr[row] =
                                    best != 0ull
                                        ? 1.0f / sycl::exp(sycl::bit_cast<float>(
                                                     static_cast<std::uint32_t>(rec[cap])))
                                        : 0.0f;
                            }
                        }
                        return;
                    }
                    const auto* rec =
                        lane < ranks
                            ? keys_ptr + (static_cast<std::int64_t>(lane) * batch + row) * width
                            : nullptr;
                    const std::uint64_t rank_key = rec ? rec[0] : 0ull;
                    const std::uint64_t best =
                        sycl::reduce_over_group(sg, rank_key, sycl::maximum<std::uint64_t>{});
                    if constexpr (RelativeLse) {
                        float mass = 0.0f;
                        if (best != 0ull && rank_key != 0ull) {
                            const float offset = scaled_score_difference(
                                score_from_order_key(rank_key), score_from_order_key(best), 1.0f);
                            mass = sycl::exp(
                                offset + sycl::bit_cast<float>(static_cast<std::uint32_t>(rec[cap])));
                        }
                        mass = sycl::reduce_over_group(sg, mass, sycl::plus<float>{});
                        if (lane == 0) prob_ptr[row] = best != 0ull ? 1.0f / mass : 0.0f;
                    }
                    if (lane == 0) out_ptr[row] = best != 0ull ? id_from_order_key(best) : -1;
                    return;
                }

                Support& s     = slm_support[0];
                const auto cfg = configs[row];
                build_distribution<RelativeLse>(sg, keys_ptr, cap, 1, batch, ranks, row, 0, cfg, s);
                if constexpr (RelativeLse) {
                    float mass = 0.0f;
                    if (s.size > 0 && lane < ranks) {
                        const auto* rec =
                            keys_ptr + (static_cast<std::int64_t>(lane) * batch + row) * width;
                        if (rec[0] != 0ull) {
                            const float offset = scaled_score_difference(
                                score_from_order_key(rec[0]), s.scores[0], cfg.temperature);
                            mass = sycl::exp(
                                offset + sycl::bit_cast<float>(static_cast<std::uint32_t>(rec[cap])));
                        }
                    }
                    mass = sycl::reduce_over_group(sg, mass, sycl::plus<float>{});
                    if (lane == 0) prob_ptr[row] = s.size > 0 ? 1.0f / mass : 0.0f;
                }
                if (lane == 0) {
                    out_ptr[row] =
                        s.size > 0
                            ? sampling_pick_from_support(
                                  s.ids, s.probabilities, s.size, -1,
                                  sampling_uniform(cfg.seed, pos_ptr[row], purpose, 0u))
                            : -1;
                }
            });
    });
}

} // namespace

void sample_vocabulary_candidates(const Tensor& candidates, const SamplingConfig* configs,
                                  const Tensor& logical_positions, std::int32_t purpose,
                                  Tensor& output, Tensor top1_probabilities,
                                  const Tensor& live_rows, CudaExecutionView execution) {
    if (top1_probabilities.data) {
        sample_candidates<true>(candidates, configs, logical_positions, purpose, output,
                                &top1_probabilities, live_rows, execution);
    } else {
        sample_candidates<false>(candidates, configs, logical_positions, purpose, output, nullptr,
                                 live_rows, execution);
    }
}

void accept_vocabulary_candidates(const Tensor& keys, const SamplingConfig* configs,
                                  const Tensor& drafts, const Tensor& current_extents,
                                  const Tensor& base_positions, Tensor& licensed_tokens,
                                  Tensor& licensed_counts, const Tensor& live_rows,
                                  CudaExecutionView execution) {
    constexpr const char* op = "accept_vocabulary_candidates";
    check_keys(keys, configs, op, execution.device());
    const int d = keys.ne[1] - 1, batch = keys.ne[2], cap = keys.ne[0], ranks = keys.ne[3];
    check_live(live_rows, batch, op, execution.device());
    if (d < 1) throw std::invalid_argument("accept_vocabulary_candidates: expected D>=1");
    operand::strided_tensor(drafts, DType::I32, {drafts.ne[0], batch}, 4, op, "drafts",
                            execution.device());
    operand::tensor(current_extents, DType::I32, {batch}, 4, op, "extents", execution.device());
    operand::tensor(base_positions, DType::I32, {batch}, 4, op, "base positions",
                    execution.device());
    operand::tensor(licensed_counts, DType::I32, {batch}, 4, op, "counts", execution.device());
    operand::tensor(licensed_tokens, DType::I32, {d + 1, batch}, 4, op, "licensed tokens",
                    execution.device());
    sampling_detail::check_outputs({&licensed_tokens, &licensed_counts},
                                   {&keys, &drafts, &current_extents, &base_positions, &live_rows},
                                   configs, batch, op);

    const auto* keys_ptr = static_cast<const std::uint64_t*>(keys.data);
    const auto d_rows    = make_token_rows(drafts);
    const auto* ext_ptr  = static_cast<const std::int32_t*>(current_extents.data);
    const auto* pos_ptr  = static_cast<const std::int32_t*>(base_positions.data);
    auto* lic_ptr        = static_cast<std::int32_t*>(licensed_tokens.data);
    auto* cnt_ptr        = static_cast<std::int32_t*>(licensed_counts.data);
    const auto* live_ptr = static_cast<const std::int32_t*>(live_rows.data);
    const int local_sz   = (d + 1) * kSubGroupSize;

    sycl::queue& q = sycl_detail::queue_from(execution);
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<Support, 1> slm_supports(sycl::range<1>(16), cgh);
        sycl::local_accessor<int, 1> slm_terminals(sycl::range<1>(16), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(batch) * local_sz),
                              sycl::range<1>(local_sz)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                const int row  = static_cast<int>(item.get_group_linear_id());
                const int tid  = static_cast<int>(item.get_local_linear_id());
                const auto sg  = item.get_sub_group();
                const int col  = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());

                if (live_ptr && !live_ptr[row]) {
                    for (int c = tid; c <= d; c += local_sz) {
                        lic_ptr[static_cast<std::int64_t>(row) * (d + 1) + c] = 0;
                    }
                    if (tid == 0) cnt_ptr[row] = 0;
                    return;
                }

                const int extent     = d_rows.extent(ext_ptr[row], d);
                const int old_length = pos_ptr[row];
                const auto cfg       = configs[row];
                Support& s           = slm_supports[col];

                if (col <= extent) {
                    build_distribution(sg, keys_ptr, cap, d + 1, batch, ranks, row, col, cfg, s);
                    if (lane == 0) {
                        int terminal = -1;
                        if (s.size > 0) {
                            const int draft = col < extent ? d_rows[row][col] : -1;
                            if (!(cfg.temperature > 0.0f)) {
                                if (col == extent || draft != s.ids[0]) terminal = s.ids[0];
                            } else if (col < extent) {
                                float probability = 0.0f;
                                for (int j = 0; j < s.size; ++j) {
                                    if (s.ids[j] == draft) probability = s.probabilities[j];
                                }
                                const float u = sampling_uniform(
                                    cfg.seed, old_length + col + 1,
                                    kSamplePurposeSpeculativeAccept, 0u);
                                if (!(u < probability)) {
                                    terminal = sampling_pick_from_support(
                                        s.ids, s.probabilities, s.size, draft,
                                        sampling_uniform(cfg.seed, old_length + col + 1,
                                                         kSamplePurposeSpeculativeCorrection, 0u));
                                }
                            } else {
                                terminal = sampling_pick_from_support(
                                    s.ids, s.probabilities, s.size, -1,
                                    sampling_uniform(cfg.seed, old_length + col + 1,
                                                     kSamplePurposeSpeculativeBonus, 0u));
                            }
                        }
                        slm_terminals[col] = terminal;
                    }
                }
                sycl::group_barrier(item.get_group());
                if (tid == 0) {
                    int accepted = 0;
                    while (accepted < extent && slm_terminals[accepted] < 0) ++accepted;
                    auto* dst    = lic_ptr + static_cast<std::int64_t>(row) * (d + 1);
                    const auto dr = d_rows[row];
                    for (int i = 0; i <= d; ++i) dst[i] = 0;
                    for (int i = 0; i < accepted; ++i) dst[i] = dr[i];
                    dst[accepted] = slm_terminals[accepted];
                    cnt_ptr[row]  = accepted + 1;
                }
            });
    });
}

void accept_vocabulary_candidates_sparse(const Tensor& keys, const SamplingConfig* configs,
                                         const Tensor& drafts, const Tensor& candidate_ids,
                                         const Tensor& proposal_q, const Tensor& current_extents,
                                         const Tensor& base_positions, Tensor& licensed_tokens,
                                         Tensor& licensed_counts, const Tensor& live_rows,
                                         CudaExecutionView execution) {
    constexpr const char* op = "accept_vocabulary_candidates_sparse";
    check_keys(keys, configs, op, execution.device());
    const int d = keys.ne[1] - 1, batch = keys.ne[2], cap = keys.ne[0], ranks = keys.ne[3];
    check_live(live_rows, batch, op, execution.device());
    if (d < 1) throw std::invalid_argument(std::string(op) + ": expected D>=1");
    operand::strided_tensor(drafts, DType::I32, {drafts.ne[0], batch}, 4, op, "drafts",
                            execution.device());
    if (drafts.ne[0] > 15) {
        throw std::invalid_argument(std::string(op) + ": proposal width exceeds 15");
    }
    sampling_detail::sparse_candidate_plane(candidate_ids, DType::I32, drafts.ne[0], batch, op,
                                            "candidate IDs", execution.device());
    sampling_detail::sparse_candidate_plane(proposal_q, DType::FP32, drafts.ne[0], batch, op,
                                            "proposal q", execution.device());
    operand::tensor(current_extents, DType::I32, {batch}, 4, op, "extents", execution.device());
    operand::tensor(base_positions, DType::I32, {batch}, 4, op, "positions", execution.device());
    operand::tensor(licensed_tokens, DType::I32, {d + 1, batch}, 4, op, "tokens",
                    execution.device());
    operand::tensor(licensed_counts, DType::I32, {batch}, 4, op, "counts", execution.device());
    sampling_detail::check_outputs(
        {&licensed_tokens, &licensed_counts},
        {&keys, &drafts, &candidate_ids, &proposal_q, &current_extents, &base_positions,
         &live_rows},
        configs, batch, op);

    const auto* keys_ptr = static_cast<const std::uint64_t*>(keys.data);
    const auto d_rows    = make_token_rows(drafts);
    const auto prop      = make_sparse_proposal(candidate_ids, proposal_q);
    const auto* ext_ptr  = static_cast<const std::int32_t*>(current_extents.data);
    const auto* pos_ptr  = static_cast<const std::int32_t*>(base_positions.data);
    auto* lic_ptr        = static_cast<std::int32_t*>(licensed_tokens.data);
    auto* cnt_ptr        = static_cast<std::int32_t*>(licensed_counts.data);
    const auto* live_ptr = static_cast<const std::int32_t*>(live_rows.data);
    const int local_sz   = (d + 1) * kSubGroupSize;

    sycl::queue& q = sycl_detail::queue_from(execution);
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<Support, 1> slm_supports(sycl::range<1>(16), cgh);
        sycl::local_accessor<int, 1> slm_rejected(sycl::range<1>(16), cgh);
        sycl::local_accessor<int, 1> slm_terminal(sycl::range<1>(16), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(batch) * local_sz),
                              sycl::range<1>(local_sz)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                const int row  = static_cast<int>(item.get_group_linear_id());
                const int tid  = static_cast<int>(item.get_local_linear_id());
                const auto sg  = item.get_sub_group();
                const int col  = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());

                if (live_ptr && !live_ptr[row]) {
                    for (int i = tid; i <= d; i += local_sz) {
                        lic_ptr[static_cast<std::int64_t>(row) * (d + 1) + i] = 0;
                    }
                    if (tid == 0) cnt_ptr[row] = 0;
                    return;
                }

                const int extent   = d_rows.extent(ext_ptr[row], d);
                const int position = pos_ptr[row];
                const auto cfg     = configs[row];

                if (col <= extent) {
                    Support& s = slm_supports[col];
                    build_distribution(sg, keys_ptr, cap, d + 1, batch, ranks, row, col, cfg, s);
                    const int draft = col < extent ? d_rows[row][col] : -1;

                    if (lane == 0) {
                        bool reject  = false;
                        int selected = s.size > 0 ? s.ids[0] : -1;
                        if (s.size > 0) {
                            if (!(cfg.temperature > 0.0f)) {
                                reject = col < extent && draft != selected;
                            } else {
                                float weights[kSamplerCandidateCap];
                                for (int j = 0; j < s.size; ++j) weights[j] = s.probabilities[j];

                                if (col < extent) {
                                    const auto* q_row  = prop.q.at(row, col);
                                    const auto* id_row = prop.ids.at(row, col);
                                    float pd           = 0.0f;
                                    for (int j = 0; j < s.size; ++j) {
                                        if (s.ids[j] == draft) pd += s.probabilities[j];
                                    }
                                    float qd = 0.0f;
                                    for (int c = 0; c < kSparseSpeculativeCandidates; ++c) {
                                        const float qc = q_row[c];
                                        if (qc > 0.0f) {
                                            const int idc = id_row[c];
                                            if (idc != INT_MAX && idc == draft) qd += qc;
                                        }
                                    }
                                    const float u = sampling_uniform(
                                        cfg.seed, position + col + 1,
                                        kSamplePurposeSpeculativeAccept, 0u);
                                    reject = !(pd > 0.0f && qd > 0.0f && (pd >= qd || u * qd < pd));
                                    if (reject) {
                                        for (int j = 0; j < s.size; ++j) {
                                            const int tok = s.ids[j];
                                            float qt      = 0.0f;
                                            for (int c = 0; c < kSparseSpeculativeCandidates; ++c) {
                                                const float qc = q_row[c];
                                                if (qc > 0.0f) {
                                                    const int idc = id_row[c];
                                                    if (idc != INT_MAX && idc == tok) qt = qc;
                                                }
                                            }
                                            const float diff = weights[j] - qt;
                                            weights[j]       = diff > 0.0f ? diff : 0.0f;
                                        }
                                    }
                                }

                                if (reject || col == extent) {
                                    float mass = 0.0f;
                                    for (int j = 0; j < s.size; ++j) mass += weights[j];
                                    if (!(mass > 0.0f)) {
                                        mass = 0.0f;
                                        for (int j = 0; j < s.size; ++j) {
                                            weights[j] = s.probabilities[j];
                                            mass += weights[j];
                                        }
                                    }
                                    const int purpose = reject
                                                            ? kSamplePurposeSpeculativeCorrection
                                                            : kSamplePurposeSpeculativeBonus;
                                    const float goal =
                                        sampling_uniform(cfg.seed, position + col + 1, purpose, 0u) *
                                        mass;
                                    float cdf = 0.0f;
                                    int pick  = 0;
                                    for (int j = 0; j < s.size; ++j) {
                                        cdf += weights[j];
                                        if (weights[j] > 0.0f) {
                                            pick = j;
                                            if (goal < cdf) break;
                                        }
                                    }
                                    selected = s.ids[pick];
                                }
                            }
                        }
                        slm_rejected[col] = reject ? 1 : 0;
                        slm_terminal[col] = selected;
                    }
                }
                sycl::group_barrier(item.get_group());

                if (col == 0) {
                    const int fail_idx =
                        sycl::reduce_over_group(sg, (lane < extent && slm_rejected[lane] != 0)
                                                        ? lane
                                                        : extent,
                                                sycl::minimum<int>{});
                    const int accepted = fail_idx;
                    if (lane <= d) {
                        lic_ptr[static_cast<std::int64_t>(row) * (d + 1) + lane] =
                            lane < accepted   ? d_rows[row][lane]
                            : lane == accepted ? slm_terminal[accepted]
                                               : 0;
                    }
                    if (lane == 0) cnt_ptr[row] = accepted + 1;
                }
            });
    });
}

} // namespace ninfer::ops
