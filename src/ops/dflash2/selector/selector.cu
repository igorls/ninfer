#include "ninfer/ops/dflash2_selector.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/reduction/online_softmax.cuh"
#include "ops/sampling/kernels/random.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::dflash2 {
namespace {

using namespace ninfer::ops::common;
using ninfer::ops::sampling_detail::sampling_uniform;

constexpr int kCandidates = kSelectorTopK; // 16
constexpr int kRank       = kSelectorRank; // 256
constexpr int kWarps      = 16;            // 512 threads / CTA = 1 warp per candidate (16-way parallel!)

struct SelectorArgs {
    const std::int32_t* candidate_ids;
    const float* unary_scores;
    const __nv_bfloat16* projected_hidden;
    const std::int32_t* anchors;
    const void* pred_qdata;
    const void* pred_scales;
    const void* succ_qdata;
    const void* succ_scales;
    const std::int32_t* base_positions;
    const SamplingConfig* configs;
    const std::int32_t* live_rows;
    std::int32_t* drafts;
    float* proposal_q;
    float* confidence;
    int steps;
    int batch;
};

struct alignas(16) SelectorShared {
    float product[kRank];       // W_pred[predecessor, r] * projected_hidden[r, i, b]
    float edge[kCandidates];    // unary[c] + dot(product, W_succ[cand[c]])
    int predecessor;
    int base_position;
    float temperature;
    unsigned long long seed;
};

template <bool IsQ8>
__device__ __forceinline__ void load_codebook_row_product(
    const void* pred_qdata, const void* pred_scales, int token,
    const __nv_bfloat16* __restrict__ hidden_col, float* __restrict__ product_smem) {
    const int tid = threadIdx.x;
    if (tid >= 128) return;
    if constexpr (!IsQ8) {
        const auto* pred = static_cast<const __nv_bfloat16*>(pred_qdata) + std::int64_t(token) * kRank;
        // 128 threads x 2 elements = 256 elements in 1 coalesced 32-bit pass!
        const int r0         = tid * 2;
        const auto p_pair    = *reinterpret_cast<const __nv_bfloat162*>(pred + r0);
        const auto h_pair    = *reinterpret_cast<const __nv_bfloat162*>(hidden_col + r0);
        const float2 pf      = __bfloat1622float2(p_pair);
        const float2 hf      = __bfloat1622float2(h_pair);
        product_smem[r0]     = pf.x * hf.x;
        product_smem[r0 + 1] = pf.y * hf.y;
    } else {
        const auto* codes  = static_cast<const std::int8_t*>(pred_qdata) + std::int64_t(token) * kRank;
        const auto* scales = static_cast<const __half*>(pred_scales) + std::int64_t(token) * (kRank / 32);
        const int r0       = tid * 2;
        const float sc     = __half2float(scales[r0 >> 5]);
        const auto h_pair  = *reinterpret_cast<const __nv_bfloat162*>(hidden_col + r0);
        const float2 hf    = __bfloat1622float2(h_pair);
        product_smem[r0]     = float(codes[r0]) * sc * hf.x;
        product_smem[r0 + 1] = float(codes[r0 + 1]) * sc * hf.y;
    }
}

template <bool IsQ8>
__device__ __forceinline__ float dot_successor_row(const void* succ_qdata, const void* succ_scales,
                                                   int token, const float* __restrict__ product_smem) {
    const int lane = threadIdx.x & 31;
    float sum      = 0.0f;
    if constexpr (!IsQ8) {
        const auto* succ = static_cast<const __nv_bfloat16*>(succ_qdata) + std::int64_t(token) * kRank;
        // Each lane loads 8 contiguous BF16 (uint4) -> 32 lanes * 8 = 256 elements in ONE 128-bit load!
        const int r0    = lane * 8;
        const uint4 raw = *reinterpret_cast<const uint4*>(succ + r0);
        const auto pack = load_vec<Bf16x8Pack>(&raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 sf = __bfloat1622float2(pack.pair[i]);
            sum             = fmaf(product_smem[r0 + 2 * i], sf.x, sum);
            sum             = fmaf(product_smem[r0 + 2 * i + 1], sf.y, sum);
        }
    } else {
        const auto* codes  = static_cast<const std::int8_t*>(succ_qdata) + std::int64_t(token) * kRank;
        const auto* scales = static_cast<const __half*>(succ_scales) + std::int64_t(token) * (kRank / 32);
        // Each lane loads 8 contiguous int8 codes (uint2) in the SAME 32-element group (lane >> 2)!
        const int r0    = lane * 8;
        const float sc  = __half2float(scales[lane >> 2]);
        const uint2 raw = *reinterpret_cast<const uint2*>(codes + r0);
        const auto* q   = reinterpret_cast<const std::int8_t*>(&raw);
        float gsum      = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            gsum = fmaf(product_smem[r0 + i], float(q[i]), gsum);
        }
        sum = gsum * sc;
    }
    return warp_reduce_sum(sum);
}

__device__ __forceinline__ int select_step_candidate(float edge, float temperature,
                                                     unsigned long long seed, int position,
                                                     float* __restrict__ q_out,
                                                     float* __restrict__ conf_out) {
    const int lane      = threadIdx.x & 31;
    const float maximum = warp_max(edge);
    if (temperature <= 0.0f) {
        if (conf_out) {
            const float weight = (lane < kCandidates && isfinite(edge)) ? expf(edge - maximum) : 0.0f;
            const float mass   = warp_sum(weight);
            if (lane == 0) *conf_out = mass > 0.0f ? (1.0f / mass) : 0.0f;
        }
        const unsigned winners =
            __ballot_sync(kFullWarpMask, lane < kCandidates && edge == maximum);
        const int selected = winners == 0 ? 0 : (__ffs(winners) - 1);
        if (lane < kCandidates) q_out[lane] = (lane == selected) ? 1.0f : 0.0f;
        return selected;
    }

    const float weight = (lane < kCandidates && isfinite(edge))
                             ? expf(scaled_score_difference(edge, maximum, temperature))
                             : 0.0f;
    const float mass   = warp_sum(weight);
    if (conf_out && lane == 0) *conf_out = mass > 0.0f ? (1.0f / mass) : 0.0f;
    const float prob = mass > 0.0f ? (weight / mass) : 0.0f;
    if (lane < kCandidates) q_out[lane] = prob;

    float uniform =
        lane == 0 ? sampling_uniform(seed, position, kSamplePurposeDFlash2Proposal, 0U) : 0.0f;
    uniform = __shfl_sync(kFullWarpMask, uniform, 0);

    float cumulative = prob;
#pragma unroll
    for (int offset = 1; offset < kCandidates; offset <<= 1) {
        const float prev = __shfl_up_sync(kFullWarpMask, cumulative, offset);
        if (lane >= offset) cumulative += prev;
    }
    const unsigned hits =
        __ballot_sync(kFullWarpMask, lane < kCandidates && prob > 0.0f && uniform < cumulative);
    const unsigned positive = __ballot_sync(kFullWarpMask, lane < kCandidates && prob > 0.0f);
    return hits ? (__ffs(hits) - 1) : (positive ? (31 - __clz(positive)) : 0);
}

template <bool IsQ8>
__global__ __launch_bounds__(kWarps * 32) void candidate_selector_kernel(SelectorArgs a) {
    __shared__ SelectorShared shared;
    const int b    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl::wait_for_dependencies();

    // Handle inactive row cleanly without reading any operands or sampling config.
    if (a.live_rows && a.live_rows[b] == 0) {
        const std::int64_t col_base = std::int64_t(b) * a.steps;
        for (int i = tid; i < a.steps * kCandidates; i += kWarps * 32) {
            a.proposal_q[col_base * kCandidates + i] = 0.0f;
            if (i < a.steps) {
                a.drafts[col_base + i] = 0;
                if (a.confidence) a.confidence[col_base + i] = 0.0f;
            }
        }
        if (tid == 0) pdl::trigger_dependents();
        return;
    }

    if (tid == 0) {
        shared.predecessor   = a.anchors[b];
        shared.base_position = a.base_positions[b];
        shared.temperature   = a.configs[b].temperature;
        shared.seed          = a.configs[b].seed;
    }
    __syncthreads();

    for (int step = 0; step < a.steps; ++step) {
        const std::int64_t col = std::int64_t(b) * a.steps + step;
        const auto* ids        = a.candidate_ids + col * kCandidates;
        const auto* unary      = a.unary_scores + col * kCandidates;
        const auto* hidden_col = a.projected_hidden + col * kRank;

        // 1. Compute product[r] = W_pred[predecessor, r] * hidden[r, step, b]
        load_codebook_row_product<IsQ8>(a.pred_qdata, a.pred_scales, shared.predecessor, hidden_col,
                                        shared.product);
        __syncthreads();

        // 2. Score all 16 candidates simultaneously across 16 warps (1 warp per candidate!).
        if (warp < kCandidates) {
            const int cand_id = ids[warp];
            const float dot   = dot_successor_row<IsQ8>(a.succ_qdata, a.succ_scales, cand_id,
                                                        shared.product);
            if (lane == 0) shared.edge[warp] = unary[warp] + dot;
        }
        __syncthreads();

        // 3. Warp 0 selects candidate, writes proposal_q + drafts + confidence, updates predecessor.
        if (warp == 0) {
            const float edge = lane < kCandidates ? shared.edge[lane] : -CUDART_INF_F;
            float* q_dst     = a.proposal_q + col * kCandidates;
            float* c_dst     = a.confidence ? (a.confidence + col) : nullptr;
            const int chosen = select_step_candidate(edge, shared.temperature, shared.seed,
                                                     shared.base_position + step, q_dst, c_dst);
            if (lane == 0) {
                const int next_tok = ids[chosen];
                a.drafts[col]      = next_tok;
                shared.predecessor = next_tok;
            }
        }
        __syncthreads();
    }

    if (tid == 0) pdl::trigger_dependents();
}

// ============================================================================
// GPU Hybrid Lookup-Draft Merge Kernel (zero host sync, CUDA-graph-capturable!)
// ============================================================================
__global__ __launch_bounds__(32) void merge_lookup_proposals_kernel(
    const std::int32_t* __restrict__ lookup_ids, const std::int32_t* __restrict__ lookup_lengths,
    const std::int32_t* __restrict__ live_rows, int mode, float confidence_threshold,
    std::int32_t* __restrict__ candidate_ids, std::int32_t* __restrict__ drafts,
    float* __restrict__ proposal_q, float* __restrict__ confidence, int steps) {
    const int b    = blockIdx.x;
    const int lane = threadIdx.x;

    pdl::wait_for_dependencies();

    if (live_rows && live_rows[b] == 0) {
        if (lane == 0) pdl::trigger_dependents();
        return;
    }

    const int lookup_len = min(max(lookup_lengths[b], 0), steps);
    if (lookup_len <= 0 || mode == static_cast<int>(LookupAssistMode::Disabled)) {
        if (lane == 0) pdl::trigger_dependents();
        return;
    }

    // Determine starting step for splice:
    // - PreferLookupWhenMatched: splice steps [0 .. lookup_len)
    // - FallbackWhenLowConfidence: find first step < lookup_len where confidence < threshold,
    //   and splice [first_low .. lookup_len) (prefix stays pure DFlash2, tail uses lookup!).
    int start_step = 0;
    if (mode == static_cast<int>(LookupAssistMode::FallbackWhenLowConfidence)) {
        start_step = lookup_len;
        if (confidence) {
            for (int i = 0; i < lookup_len; ++i) {
                if (confidence[std::int64_t(b) * steps + i] < confidence_threshold) {
                    start_step = i;
                    break;
                }
            }
        }
    }

    for (int i = start_step; i < lookup_len; ++i) {
        const std::int64_t col = std::int64_t(b) * steps + i;
        const int tok          = lookup_ids[col];
        if (lane == 0) {
            drafts[col] = tok;
            if (confidence) confidence[col] = 1.0f;
        }
        if (lane < kCandidates) {
            candidate_ids[col * kCandidates + lane] = (lane == 0) ? tok : INT_MAX;
            proposal_q[col * kCandidates + lane]    = (lane == 0) ? 1.0f : 0.0f;
        }
    }

    if (lane == 0) pdl::trigger_dependents();
}

void validate_selector_common(const Tensor& candidate_ids, const Tensor& unary_scores,
                              const Tensor& projected_hidden, const Tensor& anchors,
                              std::int32_t token_domain, std::int32_t vocab_rows,
                              const Tensor& base_positions, const SamplingConfig* configs,
                              const Tensor& drafts, const Tensor& proposal_q,
                              const Tensor& confidence, const Tensor& live_rows, Device dev,
                              const char* op) {
    const int steps = drafts.ne[0];
    const int batch = drafts.ne[1];
    if (steps < kMinDraftSteps || steps > kMaxDraftSteps || batch <= 0) {
        throw std::invalid_argument(std::string(op) + ": steps must be in [1,15] and batch > 0");
    }
    if (token_domain <= 0 || token_domain > vocab_rows || configs == nullptr) {
        throw std::invalid_argument(std::string(op) + ": invalid token_domain or null configs");
    }
    operand::tensor(candidate_ids, DType::I32, {kCandidates, steps, batch}, 4, op, "candidate_ids",
                    dev);
    operand::tensor(unary_scores, DType::FP32, {kCandidates, steps, batch}, 4, op, "unary_scores",
                    dev);
    operand::tensor(projected_hidden, DType::BF16, {kRank, steps, batch}, 16, op,
                    "projected_hidden", dev);
    operand::tensor(anchors, DType::I32, {batch}, 4, op, "anchors", dev);
    operand::tensor(base_positions, DType::I32, {batch}, 4, op, "base_positions", dev);
    operand::tensor(drafts, DType::I32, {steps, batch}, 4, op, "drafts", dev);
    operand::tensor(proposal_q, DType::FP32, {kCandidates, steps, batch}, 4, op, "proposal_q", dev);
    if (confidence.data != nullptr) {
        operand::tensor(confidence, DType::FP32, {steps, batch}, 4, op, "confidence", dev);
    }
    if (live_rows.data != nullptr) {
        operand::tensor(live_rows, DType::I32, {batch}, 4, op, "live_rows", dev);
    }
}

bool validate_codebook_weight(const Weight& w, Device dev, const char* op, const char* label) {
    if (w.device != dev || w.ndim != 2 || w.n <= 0 || w.k != kRank || w.shape[0] != w.n ||
        w.shape[1] != kRank || w.shape[2] != 1 || w.shape[3] != 1 || w.padded_shape[0] != w.n ||
        w.padded_shape[1] != kRank || w.qhigh != nullptr || w.high_plane_bytes != 0 ||
        !operand::aligned(w.qdata, 16)) {
        throw std::invalid_argument(std::string(op) + ": invalid codebook " + label);
    }
    if (w.qtype == QType::BF16) {
        const std::size_t bytes = std::size_t(w.n) * kRank * sizeof(__nv_bfloat16);
        if (w.layout != QuantLayout::Contiguous || w.scales != nullptr || w.payload_bytes < bytes) {
            throw std::invalid_argument(std::string(op) + ": invalid BF16 codebook " + label);
        }
        return false;
    }
    if (w.qtype == QType::Q8_G32_FP16) {
        const std::size_t qbytes = std::size_t(w.n) * kRank;
        const std::size_t sbytes = std::size_t(w.n) * (kRank / 32) * sizeof(__half);
        if (w.layout != QuantLayout::RowSplit || w.scale_dtype != DType::FP16 || w.group != 32 ||
            w.group_size != 32 || !operand::aligned(w.scales, 4) ||
            w.payload_bytes < qbytes + sbytes) {
            throw std::invalid_argument(std::string(op) + ": invalid Q8 codebook " + label);
        }
        return true;
    }
    throw std::invalid_argument(std::string(op) + ": codebook must be BF16 or Q8_G32_FP16");
}

} // namespace

std::size_t candidate_selector_workspace_capacity_bytes(std::int32_t min_steps,
                                                        std::int32_t max_steps,
                                                        std::int32_t min_batch,
                                                        std::int32_t max_batch) {
    if (min_steps < kMinDraftSteps || max_steps > kMaxDraftSteps || min_steps > max_steps ||
        min_batch <= 0 || min_batch > max_batch) {
        throw std::invalid_argument("dflash2::candidate_selector: invalid workspace query");
    }
    // Zero global workspace required: product[256] and edge[16] live entirely in shared memory!
    return 0;
}

void candidate_selector(const Tensor& candidate_ids, const Tensor& unary_scores,
                        const Tensor& projected_hidden, const Tensor& anchors,
                        const Weight& predecessor_codebook, const Weight& successor_codebook,
                        std::int32_t token_domain, const Tensor& base_positions,
                        const SamplingConfig* configs, Tensor& drafts, Tensor& proposal_q,
                        Tensor& confidence, const Tensor& live_rows, MemoryArena& /*workspace*/,
                        CudaExecutionView execution) {
    constexpr char kOp[] = "dflash2::candidate_selector";
    const auto dev       = execution.device();
    const bool pred_q8   = validate_codebook_weight(predecessor_codebook, dev, kOp, "predecessor");
    const bool succ_q8   = validate_codebook_weight(successor_codebook, dev, kOp, "successor");
    if (pred_q8 != succ_q8 || predecessor_codebook.n != successor_codebook.n) {
        throw std::invalid_argument(
            "dflash2::candidate_selector: predecessor and successor codebooks must match format/V");
    }
    validate_selector_common(candidate_ids, unary_scores, projected_hidden, anchors, token_domain,
                             predecessor_codebook.n, base_positions, configs, drafts, proposal_q,
                             confidence, live_rows, dev, kOp);

    const SelectorArgs args{
        static_cast<const std::int32_t*>(candidate_ids.data),
        static_cast<const float*>(unary_scores.data),
        static_cast<const __nv_bfloat16*>(projected_hidden.data),
        static_cast<const std::int32_t*>(anchors.data),
        predecessor_codebook.qdata,
        predecessor_codebook.scales,
        successor_codebook.qdata,
        successor_codebook.scales,
        static_cast<const std::int32_t*>(base_positions.data),
        configs,
        static_cast<const std::int32_t*>(live_rows.data),
        static_cast<std::int32_t*>(drafts.data),
        static_cast<float*>(proposal_q.data),
        static_cast<float*>(confidence.data),
        drafts.ne[0],
        drafts.ne[1],
    };
    const dim3 grid(args.batch);
    const dim3 block(kWarps * 32);
    if (pred_q8) {
        CUDA_CHECK(pdl::launch_dependent({grid, block, 0, execution.stream()},
                                         &candidate_selector_kernel<true>, args));
    } else {
        CUDA_CHECK(pdl::launch_dependent({grid, block, 0, execution.stream()},
                                         &candidate_selector_kernel<false>, args));
    }
}

void candidate_selector(const Tensor& candidate_ids, const Tensor& unary_scores,
                        const Tensor& projected_hidden, const Tensor& anchors,
                        const Tensor& predecessor_codebook, const Tensor& successor_codebook,
                        std::int32_t token_domain, const Tensor& base_positions,
                        const SamplingConfig* configs, Tensor& drafts, Tensor& proposal_q,
                        Tensor& confidence, const Tensor& live_rows, MemoryArena& workspace,
                        CudaExecutionView execution) {
    constexpr char kOp[] = "dflash2::candidate_selector(Tensor)";
    const auto dev       = execution.device();
    const int vocab      = predecessor_codebook.ne[1];
    operand::tensor(predecessor_codebook, DType::BF16, {kRank, vocab}, 16, kOp,
                    "predecessor_codebook", dev);
    operand::tensor(successor_codebook, DType::BF16, {kRank, vocab}, 16, kOp, "successor_codebook",
                    dev);
    auto make_bf16_weight = [&](const Tensor& t) {
        Weight w{};
        w.device          = dev;
        w.payload         = t.data;
        w.payload_bytes   = t.bytes();
        w.qtype           = QType::BF16;
        w.ndim            = 2;
        w.shape[0]        = vocab;
        w.shape[1]        = kRank;
        w.padded_shape[0] = vocab;
        w.padded_shape[1] = kRank;
        w.qdata           = t.data;
        w.n               = vocab;
        w.k               = kRank;
        w.layout          = QuantLayout::Contiguous;
        return w;
    };
    const Weight pred_w = make_bf16_weight(predecessor_codebook);
    const Weight succ_w = make_bf16_weight(successor_codebook);
    candidate_selector(candidate_ids, unary_scores, projected_hidden, anchors, pred_w, succ_w,
                       token_domain, base_positions, configs, drafts, proposal_q, confidence,
                       live_rows, workspace, execution);
}

void merge_lookup_proposals(const Tensor& lookup_ids, const Tensor& lookup_lengths,
                            const Tensor& live_rows, LookupAssistMode mode,
                            float confidence_threshold, Tensor& candidate_ids, Tensor& drafts,
                            Tensor& proposal_q, Tensor& confidence, CudaExecutionView execution) {
    constexpr char kOp[] = "dflash2::merge_lookup_proposals";
    if (mode == LookupAssistMode::Disabled) return;
    const auto dev  = execution.device();
    const int steps = drafts.ne[0];
    const int batch = drafts.ne[1];
    if (steps < kMinDraftSteps || steps > kMaxDraftSteps || batch <= 0) {
        throw std::invalid_argument("dflash2::merge_lookup_proposals: invalid steps/batch");
    }
    operand::tensor(lookup_ids, DType::I32, {steps, batch}, 4, kOp, "lookup_ids", dev);
    operand::tensor(lookup_lengths, DType::I32, {batch}, 4, kOp, "lookup_lengths", dev);
    operand::tensor(candidate_ids, DType::I32, {kCandidates, steps, batch}, 4, kOp, "candidate_ids",
                    dev);
    operand::tensor(drafts, DType::I32, {steps, batch}, 4, kOp, "drafts", dev);
    operand::tensor(proposal_q, DType::FP32, {kCandidates, steps, batch}, 4, kOp, "proposal_q", dev);
    if (confidence.data != nullptr) {
        operand::tensor(confidence, DType::FP32, {steps, batch}, 4, kOp, "confidence", dev);
    }
    if (live_rows.data != nullptr) {
        operand::tensor(live_rows, DType::I32, {batch}, 4, kOp, "live_rows", dev);
    }

    CUDA_CHECK(pdl::launch_dependent(
        {dim3(batch), dim3(32), 0, execution.stream()}, &merge_lookup_proposals_kernel,
        static_cast<const std::int32_t*>(lookup_ids.data),
        static_cast<const std::int32_t*>(lookup_lengths.data),
        static_cast<const std::int32_t*>(live_rows.data), static_cast<int>(mode),
        confidence_threshold, static_cast<std::int32_t*>(candidate_ids.data),
        static_cast<std::int32_t*>(drafts.data), static_cast<float*>(proposal_q.data),
        static_cast<float*>(confidence.data), steps));
}

} // namespace ninfer::ops::dflash2
