#include "core/layout.h"
#include "core/sycl_interop.h"
#include "ninfer/ops/candidate_selector.h"
#include "ops/common/host/operands.h"
#include "ops/sampling/arc_b70/common.h"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

using namespace arc_b70_sampling;
namespace operand = common::operand;

constexpr const char* kOp     = "candidate_selector_path";
constexpr int kCandidates     = 16;
constexpr int kCodebookRank   = 256;
constexpr int kCodebookGroup  = 32;
constexpr int kCodebookGroups = kCodebookRank / kCodebookGroup; // 8
constexpr int kScoreThreads   = 256;                            // 16 SG16s = 1 SG16 per candidate

enum class SelectorRoute { Direct, Lattice };

struct SelectorPlan {
    SelectorRoute route;
};

struct SelectorWorkspace {
    Tensor edges;
};

int maximum_lattice_batch(CandidateSelectorInput input, int steps) {
    switch (input) {
    case CandidateSelectorInput::Candidates:
        return steps > 4 ? 7 : 0;
    case CandidateSelectorInput::GatheredKeys:
        return steps > 5 ? 2 : 0;
    }
    throw std::invalid_argument("invalid selector input");
}

SelectorPlan select_plan(CandidateSelectorInput input, int steps, int batch) {
    if ((input != CandidateSelectorInput::Candidates &&
         input != CandidateSelectorInput::GatheredKeys) ||
        steps < 1 || steps > 15 || batch < 1 ||
        static_cast<std::int64_t>(steps) * batch > INT_MAX) {
        throw std::invalid_argument("invalid selector K/B");
    }
    if (batch > maximum_lattice_batch(input, steps)) return {SelectorRoute::Direct};
    return {SelectorRoute::Lattice};
}

template <class Allocator>
SelectorWorkspace allocate_workspace(Allocator& allocator, SelectorPlan plan, int steps,
                                     int batch) {
    SelectorWorkspace out;
    if (plan.route == SelectorRoute::Lattice) {
        out.edges = allocator.alloc(DType::FP32, {kCandidates, kCandidates, steps, batch}, 256);
    }
    return out;
}

struct CodebookPlanes {
    const void* data;
    const void* scales;
};

struct ValidatedCodebook {
    CodebookPlanes planes;
    operand::Range data, scales;
    QType type;
    int rows;
};

ValidatedCodebook validate_codebook(const Tensor& codebook, const char* name, Device device) {
    const int rows = codebook.ne[1];
    if (rows < 1) throw std::invalid_argument("candidate_selector_path: empty codebook");
    operand::tensor(codebook, DType::BF16, {kCodebookRank, rows}, 16, kOp, name, device);
    return {{codebook.data, nullptr}, operand::range(codebook, kOp), {}, QType::BF16, rows};
}

ValidatedCodebook validate_codebook(const Weight& codebook, const char* name, Device device) {
    operand::device(codebook.device, device, kOp, name);
    const int rows  = codebook.n;
    const bool q8   = codebook.qtype == QType::Q8_G32_FP16;
    const bool bf16 = codebook.qtype == QType::BF16;
    const bool valid_layout =
        (bf16 && codebook.layout == QuantLayout::Contiguous) ||
        (q8 && codebook.layout == QuantLayout::RowSplit && codebook.group == kCodebookGroup &&
         codebook.group_size == kCodebookGroup && codebook.scale_dtype == DType::FP16 &&
         operand::aligned(codebook.scales, 4));
    if (!valid_layout || rows < 1 || codebook.k != kCodebookRank || codebook.ndim != 2 ||
        codebook.shape[0] != rows || codebook.shape[1] != kCodebookRank ||
        codebook.padded_shape[0] != rows || codebook.padded_shape[1] != kCodebookRank ||
        codebook.qhigh || !operand::aligned(codebook.qdata, 16)) {
        throw std::invalid_argument(std::string(kOp) + ": invalid " + name);
    }
    const auto data_bytes = operand::bytes(rows, kCodebookRank * (q8 ? 1 : 2), kOp);
    const auto scales =
        q8 ? operand::range(codebook.scales, operand::bytes(rows, kCodebookGroups * 2, kOp), kOp)
           : operand::Range{};
    return {{codebook.qdata, q8 ? codebook.scales : nullptr},
            operand::range(codebook.qdata, data_bytes, kOp),
            scales,
            codebook.qtype,
            rows};
}

struct Bf16Codebook {
    const std::uint16_t* predecessor;
    const std::uint16_t* successor;

    float load_predecessor(int token, int r) const noexcept {
        return bf16_bits_to_f32(predecessor[static_cast<std::int64_t>(token) * kCodebookRank + r]);
    }

    // One SG16 computes dot(product[0..255], successor[token, 0..255]) with coalesced uint4 loads.
    float dot_successor(sycl::sub_group sg, const float* product, int token) const noexcept {
        const int lane       = static_cast<int>(sg.get_local_linear_id());
        const auto* row_base = successor + static_cast<std::int64_t>(token) * kCodebookRank;
        float sum            = 0.0f;
        for (int half = 0; half < 2; ++half) {
            const int r           = half * 128 + lane * 8;
            const sycl::uint4 raw = *reinterpret_cast<const sycl::uint4*>(row_base + r);
            const std::uint32_t w[4] = {raw.x(), raw.y(), raw.z(), raw.w()};
            for (int i = 0; i < 4; ++i) {
                const float s0 = bf16_bits_to_f32(static_cast<std::uint16_t>(w[i] & 0xffffu));
                const float s1 = bf16_bits_to_f32(static_cast<std::uint16_t>(w[i] >> 16));
                sum            = sycl::fma(product[r + 2 * i], s0, sum);
                sum            = sycl::fma(product[r + 2 * i + 1], s1, sum);
            }
        }
        return sycl::reduce_over_group(sg, sum, sycl::plus<float>{});
    }
};

struct Q8Codebook {
    const std::int8_t* predecessor;
    const std::int8_t* successor;
    const std::uint16_t* predecessor_scales;
    const std::uint16_t* successor_scales;

    float load_predecessor(int token, int r) const noexcept {
        const auto row = static_cast<std::int64_t>(token);
        return static_cast<float>(predecessor[row * kCodebookRank + r]) *
               fp16_bits_to_f32(predecessor_scales[row * kCodebookGroups + (r >> 5)]);
    }

    // 16 lanes x 16 int8 codes = 256 elements (1 coalesced 16B load per lane);
    // all 16 codes in a lane share 1 FP16 scale (group size 32).
    float dot_successor(sycl::sub_group sg, const float* product, int token) const noexcept {
        const int lane       = static_cast<int>(sg.get_local_linear_id());
        const auto row       = static_cast<std::int64_t>(token);
        const int r          = lane * 16;
        const float scale    = fp16_bits_to_f32(successor_scales[row * kCodebookGroups + (lane >> 1)]);
        const sycl::uint4 raw =
            *reinterpret_cast<const sycl::uint4*>(successor + row * kCodebookRank + r);
        const std::uint32_t w[4] = {raw.x(), raw.y(), raw.z(), raw.w()};
        float sum                = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const std::uint32_t packed = w[i];
            const std::int8_t c0       = static_cast<std::int8_t>(packed & 0xffu);
            const std::int8_t c1       = static_cast<std::int8_t>((packed >> 8) & 0xffu);
            const std::int8_t c2       = static_cast<std::int8_t>((packed >> 16) & 0xffu);
            const std::int8_t c3       = static_cast<std::int8_t>((packed >> 24) & 0xffu);
            sum = sycl::fma(product[r + 4 * i + 0], static_cast<float>(c0) * scale, sum);
            sum = sycl::fma(product[r + 4 * i + 1], static_cast<float>(c1) * scale, sum);
            sum = sycl::fma(product[r + 4 * i + 2], static_cast<float>(c2) * scale, sum);
            sum = sycl::fma(product[r + 4 * i + 3], static_cast<float>(c3) * scale, sum);
        }
        return sycl::reduce_over_group(sg, sum, sycl::plus<float>{});
    }
};

template <class Codebook>
struct DeviceArgs {
    const std::int32_t* ids;
    const float* unary;
    const std::uint16_t* hidden;
    const std::int32_t* anchors;
    Codebook codebook;
    const std::int32_t* positions;
    const SamplingConfig* configs;
    std::int32_t* drafts;
    float* q;
    float* confidence;
    int steps;
    int batch;
    const std::uint64_t* keys;
    std::int32_t* merged_ids;
    const std::int32_t* live_rows;
};

// One SG16 merges two descending 16-key lists into the exact global top-16 descending keys
// using Batcher's bitonic split (distance 16 compare + 4 SG16 XOR shuffles).
template <class Codebook>
inline std::uint64_t merged_key_sg16(sycl::sub_group sg, const DeviceArgs<Codebook>& a,
                                     std::int64_t column) noexcept {
    const int lane           = static_cast<int>(sg.get_local_linear_id());
    const std::int64_t stride = static_cast<std::int64_t>(a.steps) * a.batch;
    const std::uint64_t k0   = a.keys[column * kCandidates + lane];
    const std::uint64_t k1   = a.keys[(stride + column) * kCandidates + (15 - lane)];
    std::uint64_t key        = k0 > k1 ? k0 : k1;
    for (int dist = 8; dist > 0; dist >>= 1) {
        const std::uint64_t other =
            sycl::permute_group_by_xor(sg, key, static_cast<std::uint32_t>(dist));
        key = (lane & dist) == 0 ? (key > other ? key : other) : (key < other ? key : other);
    }
    return key;
}

// One SG16 (16 lanes = 16 candidates) draws the next candidate rank and writes proposal_q + confidence.
inline int draw_rank_sg16(sycl::sub_group sg, float edge, float temperature,
                          unsigned long long seed, int position, float* q,
                          float* confidence) noexcept {
    const int lane      = static_cast<int>(sg.get_local_linear_id());
    const float maximum = sycl::reduce_over_group(sg, edge, sycl::maximum<float>{});
    if (temperature <= 0.0f) {
        if (confidence) {
            const float weight = sycl::isfinite(edge) ? sycl::exp(edge - maximum) : 0.0f;
            const float mass   = sycl::reduce_over_group(sg, weight, sycl::plus<float>{});
            if (lane == 0) *confidence = 1.0f / mass;
        }
        int selected =
            sycl::reduce_over_group(sg, edge == maximum ? lane : kCandidates, sycl::minimum<int>{});
        if (selected >= kCandidates) selected = 0;
        q[lane] = (lane == selected) ? 1.0f : 0.0f;
        return selected;
    }

    const float weight =
        sycl::isfinite(edge) ? sycl::exp(scaled_score_difference(edge, maximum, temperature)) : 0.0f;
    const float mass = sycl::reduce_over_group(sg, weight, sycl::plus<float>{});
    if (confidence && lane == 0) *confidence = 1.0f / mass;
    const float probability = weight / mass;
    q[lane]                 = probability;
    const float u           = sycl::group_broadcast(
        sg, lane == 0 ? sampling_uniform(seed, position, kSamplePurposeDFlash2Proposal, 0u) : 0.0f,
        0);
    const float cumulative = sycl::inclusive_scan_over_group(sg, probability, sycl::plus<float>{});
    const int hit          = sycl::reduce_over_group(
        sg, (probability > 0.0f && u < cumulative) ? lane : kCandidates, sycl::minimum<int>{});
    const int last_pos =
        sycl::reduce_over_group(sg, probability > 0.0f ? lane : -1, sycl::maximum<int>{});
    return hit < kCandidates ? hit : (last_pos >= 0 ? last_pos : 0);
}

template <class Codebook>
inline void clear_row(const DeviceArgs<Codebook>& a, int batch, int tid, int local_sz) noexcept {
    const auto first = static_cast<std::int64_t>(batch) * a.steps;
    for (int i = tid; i < a.steps * kCandidates; i += local_sz) {
        a.q[first * kCandidates + i] = 0.0f;
        if (a.merged_ids) a.merged_ids[first * kCandidates + i] = 0;
        if (i < a.steps) {
            a.drafts[first + i] = 0;
            if (a.confidence) a.confidence[first + i] = 0.0f;
        }
    }
}

template <bool Gathered, class Codebook>
inline void score_row_256(sycl::nd_item<1> item, const DeviceArgs<Codebook>& a,
                          std::int64_t column, int predecessor, const int* ids, const float* unary,
                          float* slm_product, float* slm_edge) noexcept {
    const auto group = item.get_group();
    const auto sg    = item.get_sub_group();
    const int tid    = static_cast<int>(item.get_local_linear_id());
    const int c      = static_cast<int>(sg.get_group_linear_id());
    const int lane   = static_cast<int>(sg.get_local_linear_id());

    slm_product[tid] = a.codebook.load_predecessor(predecessor, tid) *
                       bf16_bits_to_f32(a.hidden[column * kCodebookRank + tid]);
    sycl::group_barrier(group);

    const int token = ids[c];
    if (Gathered && token == INT_MAX) {
        if (lane == 0) slm_edge[c] = -std::numeric_limits<float>::infinity();
    } else {
        const float sum = a.codebook.dot_successor(sg, slm_product, token);
        if (lane == 0) slm_edge[c] = unary[c] + sum;
    }
    sycl::group_barrier(group);
}

template <bool Gathered, class Codebook>
void launch_direct(sycl::queue& q, const DeviceArgs<Codebook>& args) {
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> slm_product(sycl::range<1>(kCodebookRank), cgh);
        sycl::local_accessor<float, 1> slm_edge(sycl::range<1>(kCandidates), cgh);
        sycl::local_accessor<int, 1> slm_all_ids(sycl::range<1>(Gathered ? 15 * kCandidates : 1),
                                                 cgh);
        sycl::local_accessor<float, 1> slm_all_unary(sycl::range<1>(Gathered ? 15 * kCandidates : 1),
                                                     cgh);
        sycl::local_accessor<int, 1> slm_pred(sycl::range<1>(1), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(args.batch) * kScoreThreads),
                              sycl::range<1>(kScoreThreads)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                const int batch  = static_cast<int>(item.get_group_linear_id());
                const int tid    = static_cast<int>(item.get_local_linear_id());
                const auto group = item.get_group();
                const auto sg    = item.get_sub_group();
                const int sg_id  = static_cast<int>(sg.get_group_linear_id());
                const int lane   = static_cast<int>(sg.get_local_linear_id());

                if (args.live_rows && !args.live_rows[batch]) {
                    clear_row(args, batch, tid, kScoreThreads);
                    return;
                }

                float* prod_ptr = slm_product.get_multi_ptr<sycl::access::decorated::no>().get();
                float* edge_ptr = slm_edge.get_multi_ptr<sycl::access::decorated::no>().get();
                int* ids_slm    = slm_all_ids.get_multi_ptr<sycl::access::decorated::no>().get();
                float* un_slm   = slm_all_unary.get_multi_ptr<sycl::access::decorated::no>().get();

                if constexpr (Gathered) {
                    if (sg_id < args.steps) {
                        const std::int64_t col  = static_cast<std::int64_t>(batch) * args.steps + sg_id;
                        const std::uint64_t key = merged_key_sg16(sg, args, col);
                        const int tok           = id_from_order_key(key);
                        ids_slm[sg_id * kCandidates + lane] = tok;
                        un_slm[sg_id * kCandidates + lane] =
                            key != 0ull ? score_from_order_key(key)
                                        : -std::numeric_limits<float>::infinity();
                        args.merged_ids[col * kCandidates + lane] = tok;
                    }
                    sycl::group_barrier(group);
                }

                const int base_position = args.positions[batch];
                const float temperature = args.configs[batch].temperature;
                const auto seed         = args.configs[batch].seed;
                if (tid == 0) slm_pred[0] = args.anchors[batch];
                sycl::group_barrier(group);

                for (int step = 0; step < args.steps; ++step) {
                    const std::int64_t col = static_cast<std::int64_t>(batch) * args.steps + step;
                    const int* ids         = Gathered ? (ids_slm + step * kCandidates)
                                                      : (args.ids + col * kCandidates);
                    const float* unary     = Gathered ? (un_slm + step * kCandidates)
                                                      : (args.unary + col * kCandidates);
                    score_row_256<Gathered>(item, args, col, slm_pred[0], ids, unary, prod_ptr,
                                            edge_ptr);
                    if (sg_id == 0) {
                        const int selected = draw_rank_sg16(
                            sg, edge_ptr[lane], temperature, seed, base_position + step,
                            args.q + col * kCandidates,
                            args.confidence ? args.confidence + col : nullptr);
                        if (lane == 0) {
                            const int chosen = ids[selected];
                            slm_pred[0]      = chosen;
                            args.drafts[col] = chosen;
                        }
                    }
                    sycl::group_barrier(group);
                }
            });
    });
}

template <bool Gathered, class Codebook>
void launch_lattice(sycl::queue& q, const DeviceArgs<Codebook>& args, float* edges) {
    const std::size_t total_cols   = static_cast<std::size_t>(args.steps) * args.batch;
    const std::size_t total_groups = total_cols * kCandidates;

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> slm_product(sycl::range<1>(kCodebookRank), cgh);
        sycl::local_accessor<float, 1> slm_edge(sycl::range<1>(kCandidates), cgh);
        sycl::local_accessor<int, 1> slm_ids(sycl::range<1>(kCandidates), cgh);
        sycl::local_accessor<float, 1> slm_unary(sycl::range<1>(kCandidates), cgh);
        sycl::local_accessor<int, 1> slm_pred(sycl::range<1>(1), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_groups * kScoreThreads),
                              sycl::range<1>(kScoreThreads)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                const std::int64_t gid = static_cast<std::int64_t>(item.get_group_linear_id());
                const std::int64_t col = gid / kCandidates;
                const int p            = static_cast<int>(gid - col * kCandidates);
                const int step         = static_cast<int>(col % args.steps);
                const int batch        = static_cast<int>(col / args.steps);
                const int tid          = static_cast<int>(item.get_local_linear_id());
                const auto group       = item.get_group();
                const auto sg          = item.get_sub_group();
                const int sg_id        = static_cast<int>(sg.get_group_linear_id());
                const int lane         = static_cast<int>(sg.get_local_linear_id());

                if (args.live_rows && !args.live_rows[batch]) return;
                if (step == 0 && p != 0) return;

                int* ids_slm    = slm_ids.get_multi_ptr<sycl::access::decorated::no>().get();
                float* un_slm   = slm_unary.get_multi_ptr<sycl::access::decorated::no>().get();
                float* prod_ptr = slm_product.get_multi_ptr<sycl::access::decorated::no>().get();
                float* edge_ptr = slm_edge.get_multi_ptr<sycl::access::decorated::no>().get();

                if constexpr (Gathered) {
                    if (sg_id == 0) {
                        const std::uint64_t key = merged_key_sg16(sg, args, col);
                        const int tok           = id_from_order_key(key);
                        ids_slm[lane]           = tok;
                        un_slm[lane]            = key != 0ull
                                                      ? score_from_order_key(key)
                                                      : -std::numeric_limits<float>::infinity();
                        if (p == 0) args.merged_ids[col * kCandidates + lane] = tok;
                    }
                    if (step > 0 && sg_id == 1) {
                        const std::uint64_t pkey =
                            sycl::select_from_group(sg, merged_key_sg16(sg, args, col - 1), p);
                        if (lane == 0) slm_pred[0] = id_from_order_key(pkey);
                    } else if (step == 0 && tid == 0) {
                        slm_pred[0] = args.anchors[batch];
                    }
                    sycl::group_barrier(group);
                    if (slm_pred[0] == INT_MAX) return;
                } else {
                    if (tid == 0) {
                        slm_pred[0] = step == 0 ? args.anchors[batch]
                                                : args.ids[(col - 1) * kCandidates + p];
                    }
                    sycl::group_barrier(group);
                }

                score_row_256<Gathered>(item, args, col, slm_pred[0],
                                        Gathered ? ids_slm : args.ids + col * kCandidates,
                                        Gathered ? un_slm : args.unary + col * kCandidates,
                                        prod_ptr, edge_ptr);
                if (tid < kCandidates) {
                    edges[(col * kCandidates + p) * kCandidates + tid] = edge_ptr[tid];
                }
            });
    });

    q.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(args.batch) * kSubGroupSize),
                          sycl::range<1>(kSubGroupSize)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
            const int batch = static_cast<int>(item.get_group_linear_id());
            const auto sg   = item.get_sub_group();
            const int lane  = static_cast<int>(sg.get_local_linear_id());
            if (args.live_rows && !args.live_rows[batch]) {
                clear_row(args, batch, lane, kSubGroupSize);
                return;
            }
            const auto seed         = args.configs[batch].seed;
            const float temperature = args.configs[batch].temperature;
            const int position      = args.positions[batch];
            int predecessor_rank    = 0;
            for (int step = 0; step < args.steps; ++step) {
                const std::int64_t col = static_cast<std::int64_t>(batch) * args.steps + step;
                const float edge =
                    edges[(col * kCandidates + predecessor_rank) * kCandidates + lane];
                const int selected = draw_rank_sg16(
                    sg, edge, temperature, seed, position + step, args.q + col * kCandidates,
                    args.confidence ? args.confidence + col : nullptr);
                predecessor_rank = selected;
                if (lane == 0) args.drafts[col] = args.ids[col * kCandidates + selected];
            }
        });
}

template <class Codebook>
void execute(CandidateSelectorInput input, const Tensor& ids, const Tensor& unary,
             const Tensor& keys, const Tensor& hidden, const Tensor& anchors,
             const Codebook& predecessor, const Codebook& successor, int token_domain,
             const Tensor& positions, const SamplingConfig* configs, Tensor& drafts, Tensor& q_out,
             const Tensor& confidence, const Tensor& live_rows, MemoryArena& workspace,
             CudaExecutionView execution) {
    const int steps = ids.ne[1], batch = ids.ne[2];
    if (steps < 1 || steps > 15 || batch < 1 ||
        static_cast<std::int64_t>(steps) * batch > INT_MAX) {
        throw std::invalid_argument("candidate_selector_path: invalid K/B geometry");
    }
    if (workspace.device() != execution.device()) {
        throw std::invalid_argument("candidate_selector_path: workspace belongs to another device");
    }
    const auto pred = validate_codebook(predecessor, "predecessor codebook", execution.device());
    const auto succ = validate_codebook(successor, "successor codebook", execution.device());
    if (pred.type != succ.type || pred.rows != succ.rows) {
        throw std::invalid_argument(
            "candidate_selector_path: codebook types and row counts must match");
    }
    if (token_domain < 1 || token_domain > pred.rows) {
        throw std::invalid_argument("candidate_selector_path: invalid token domain");
    }

    const auto check_tensor = [&](const Tensor& t, DType type, std::initializer_list<int> shape,
                                  const char* name, std::size_t alignment = 16) {
        operand::tensor(t, type, shape, alignment, kOp, name, execution.device());
    };
    check_tensor(hidden, DType::BF16, {kCodebookRank, steps, batch}, "projected hidden");
    check_tensor(anchors, DType::I32, {batch}, "anchors", alignof(std::int32_t));
    check_tensor(positions, DType::I32, {batch}, "positions", alignof(std::int32_t));
    check_tensor(drafts, DType::I32, {steps, batch}, "drafts", alignof(std::int32_t));
    check_tensor(q_out, DType::FP32, {kCandidates, steps, batch}, "proposal q");
    check_tensor(ids, DType::I32, {kCandidates, steps, batch}, "candidate IDs");
    if (input == CandidateSelectorInput::Candidates) {
        check_tensor(unary, DType::FP32, {kCandidates, steps, batch}, "unary scores");
    } else {
        check_tensor(keys, DType::I64, {kCandidates, steps, batch, 2}, "gathered keys", 8);
    }
    if (!operand::aligned(configs, alignof(SamplingConfig))) {
        throw std::invalid_argument("candidate_selector_path: invalid configs");
    }

    std::array<operand::Range, 14> ranges{};
    auto next = ranges.begin();
    *next++   = operand::range(ids, kOp);
    *next++   = operand::range(input == CandidateSelectorInput::Candidates ? unary : keys, kOp);
    *next++   = operand::range(hidden, kOp);
    *next++   = operand::range(anchors, kOp);
    *next++   = pred.data;
    *next++   = succ.data;
    *next++   = operand::range(positions, kOp);
    *next++   = operand::range(drafts, kOp);
    *next++   = operand::range(q_out, kOp);
    *next++   = operand::range(configs, batch * sizeof(SamplingConfig), kOp);
    if (pred.type == QType::Q8_G32_FP16) {
        *next++ = pred.scales;
        *next++ = succ.scales;
    }
    if (confidence.data) {
        check_tensor(confidence, DType::FP32, {steps, batch}, "confidence", alignof(float));
        *next++ = operand::range(confidence, kOp);
    }
    if (live_rows.data) {
        check_tensor(live_rows, DType::I32, {batch}, "live rows", alignof(std::int32_t));
        *next++ = operand::range(live_rows, kOp);
    }
    const std::span<const operand::Range> operands(ranges.begin(), next);
    operand::disjoint(operands, kOp);

    const auto plan = select_plan(input, steps, batch);
    auto scope      = workspace.scope();
    const auto scratch = allocate_workspace(workspace, plan, steps, batch);
    if (scratch.edges.data) {
        constexpr const char* kWorkspace = "candidate_selector_path workspace";
        const auto ws_range              = operand::range(scratch.edges, kWorkspace);
        for (const auto op_range : operands) operand::disjoint(ws_range, op_range, kWorkspace);
    }

    sycl::queue& q = sycl_detail::queue_from(execution);
    const auto dispatch_format = [&]<class CB>(CB cb) {
        const DeviceArgs<CB> args{
            static_cast<const std::int32_t*>(ids.data),
            static_cast<const float*>(unary.data),
            static_cast<const std::uint16_t*>(hidden.data),
            static_cast<const std::int32_t*>(anchors.data),
            cb,
            static_cast<const std::int32_t*>(positions.data),
            configs,
            static_cast<std::int32_t*>(drafts.data),
            static_cast<float*>(q_out.data),
            static_cast<float*>(confidence.data),
            steps,
            batch,
            static_cast<const std::uint64_t*>(keys.data),
            input == CandidateSelectorInput::GatheredKeys ? static_cast<std::int32_t*>(ids.data)
                                                          : nullptr,
            static_cast<const std::int32_t*>(live_rows.data),
        };
        if (input == CandidateSelectorInput::GatheredKeys) {
            if (plan.route == SelectorRoute::Direct) {
                launch_direct<true>(q, args);
            } else {
                launch_lattice<true>(q, args, static_cast<float*>(scratch.edges.data));
            }
        } else {
            if (plan.route == SelectorRoute::Direct) {
                launch_direct<false>(q, args);
            } else {
                launch_lattice<false>(q, args, static_cast<float*>(scratch.edges.data));
            }
        }
    };

    if (pred.type == QType::Q8_G32_FP16) {
        dispatch_format(Q8Codebook{static_cast<const std::int8_t*>(pred.planes.data),
                                   static_cast<const std::int8_t*>(succ.planes.data),
                                   static_cast<const std::uint16_t*>(pred.planes.scales),
                                   static_cast<const std::uint16_t*>(succ.planes.scales)});
    } else {
        dispatch_format(Bf16Codebook{static_cast<const std::uint16_t*>(pred.planes.data),
                                     static_cast<const std::uint16_t*>(succ.planes.data)});
    }
}

} // namespace

std::size_t candidate_selector_path_workspace_capacity_bytes(CandidateSelectorInput input,
                                                             std::int32_t min_steps,
                                                             std::int32_t max_steps,
                                                             std::int32_t min_batch,
                                                             std::int32_t max_batch) {
    if (min_steps < 1 || max_steps > 15 || max_steps < min_steps || min_batch < 1 ||
        max_batch < min_batch || static_cast<std::int64_t>(max_steps) * max_batch > INT_MAX) {
        throw std::invalid_argument("selector workspace: invalid K/B interval");
    }
    WorkspaceLayoutBuilder layout;
    for (int k = min_steps; k <= max_steps; ++k) {
        for (int b : {max_batch, std::min(max_batch, maximum_lattice_batch(input, k))}) {
            if (b < min_batch || b > max_batch) continue;
            auto scope = layout.scope();
            (void)allocate_workspace(layout, select_plan(input, k, b), k, b);
        }
    }
    return layout.peak_bytes();
}

void candidate_selector_path(const Tensor& ids, const Tensor& unary, const Tensor& hidden,
                             const Tensor& anchors, const Tensor& predecessor,
                             const Tensor& successor, std::int32_t token_domain,
                             const Tensor& positions, const SamplingConfig* configs, Tensor& drafts,
                             Tensor& q, const Tensor& live_rows, MemoryArena& workspace,
                             CudaExecutionView execution) {
    execute(CandidateSelectorInput::Candidates, ids, unary, {}, hidden, anchors, predecessor,
            successor, token_domain, positions, configs, drafts, q, {}, live_rows, workspace,
            execution);
}

void candidate_selector_path(const Tensor& keys, const Tensor& hidden, const Tensor& anchors,
                             const Tensor& predecessor, const Tensor& successor,
                             std::int32_t token_domain, const Tensor& positions,
                             const SamplingConfig* configs, Tensor& ids, Tensor& drafts, Tensor& q,
                             const Tensor& live_rows, MemoryArena& workspace,
                             CudaExecutionView execution) {
    execute(CandidateSelectorInput::GatheredKeys, ids, {}, keys, hidden, anchors, predecessor,
            successor, token_domain, positions, configs, drafts, q, {}, live_rows, workspace,
            execution);
}

void candidate_selector_path(const Tensor& ids, const Tensor& unary, const Tensor& hidden,
                             const Tensor& anchors, const Tensor& predecessor,
                             const Tensor& successor, std::int32_t token_domain,
                             const Tensor& positions, const SamplingConfig* configs, Tensor& drafts,
                             Tensor& q, Tensor& confidence, const Tensor& live_rows,
                             MemoryArena& workspace, CudaExecutionView execution) {
    operand::contiguous_nonnull(confidence, kOp, "confidence", execution.device());
    execute(CandidateSelectorInput::Candidates, ids, unary, {}, hidden, anchors, predecessor,
            successor, token_domain, positions, configs, drafts, q, confidence, live_rows,
            workspace, execution);
}

void candidate_selector_path(const Tensor& keys, const Tensor& hidden, const Tensor& anchors,
                             const Tensor& predecessor, const Tensor& successor,
                             std::int32_t token_domain, const Tensor& positions,
                             const SamplingConfig* configs, Tensor& ids, Tensor& drafts, Tensor& q,
                             Tensor& confidence, const Tensor& live_rows, MemoryArena& workspace,
                             CudaExecutionView execution) {
    operand::contiguous_nonnull(confidence, kOp, "confidence", execution.device());
    execute(CandidateSelectorInput::GatheredKeys, ids, {}, keys, hidden, anchors, predecessor,
            successor, token_domain, positions, configs, drafts, q, confidence, live_rows,
            workspace, execution);
}

void candidate_selector_path(const Tensor& ids, const Tensor& unary, const Tensor& hidden,
                             const Tensor& anchors, const Weight& predecessor,
                             const Weight& successor, std::int32_t token_domain,
                             const Tensor& positions, const SamplingConfig* configs, Tensor& drafts,
                             Tensor& q, const Tensor& live_rows, MemoryArena& workspace,
                             CudaExecutionView execution) {
    execute(CandidateSelectorInput::Candidates, ids, unary, {}, hidden, anchors, predecessor,
            successor, token_domain, positions, configs, drafts, q, {}, live_rows, workspace,
            execution);
}

void candidate_selector_path(const Tensor& keys, const Tensor& hidden, const Tensor& anchors,
                             const Weight& predecessor, const Weight& successor,
                             std::int32_t token_domain, const Tensor& positions,
                             const SamplingConfig* configs, Tensor& ids, Tensor& drafts, Tensor& q,
                             const Tensor& live_rows, MemoryArena& workspace,
                             CudaExecutionView execution) {
    execute(CandidateSelectorInput::GatheredKeys, ids, {}, keys, hidden, anchors, predecessor,
            successor, token_domain, positions, configs, drafts, q, {}, live_rows, workspace,
            execution);
}

void candidate_selector_path(const Tensor& ids, const Tensor& unary, const Tensor& hidden,
                             const Tensor& anchors, const Weight& predecessor,
                             const Weight& successor, std::int32_t token_domain,
                             const Tensor& positions, const SamplingConfig* configs, Tensor& drafts,
                             Tensor& q, Tensor& confidence, const Tensor& live_rows,
                             MemoryArena& workspace, CudaExecutionView execution) {
    operand::contiguous_nonnull(confidence, kOp, "confidence", execution.device());
    execute(CandidateSelectorInput::Candidates, ids, unary, {}, hidden, anchors, predecessor,
            successor, token_domain, positions, configs, drafts, q, confidence, live_rows,
            workspace, execution);
}

void candidate_selector_path(const Tensor& keys, const Tensor& hidden, const Tensor& anchors,
                             const Weight& predecessor, const Weight& successor,
                             std::int32_t token_domain, const Tensor& positions,
                             const SamplingConfig* configs, Tensor& ids, Tensor& drafts, Tensor& q,
                             Tensor& confidence, const Tensor& live_rows, MemoryArena& workspace,
                             CudaExecutionView execution) {
    operand::contiguous_nonnull(confidence, kOp, "confidence", execution.device());
    execute(CandidateSelectorInput::GatheredKeys, ids, {}, keys, hidden, anchors, predecessor,
            successor, token_domain, positions, configs, drafts, q, confidence, live_rows,
            workspace, execution);
}

} // namespace ninfer::ops
