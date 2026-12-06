#include "ops/linear/gather/gather_launch.h"

#include "core/device.h"
#include "ops/common/cuda/reduce.cuh"

#include <cub/warp/warp_merge_sort.cuh>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

using PartialWarpSort = cub::WarpMergeSort<std::uint64_t, 1, 32>;

constexpr int kPartialWarpsPerCta = 8;

__global__ void linear_indexed_gather_partial_keys_kernel(const float* __restrict__ logits,
                                                          const std::int32_t* __restrict__ ids,
                                                          std::uint64_t* __restrict__ partial_keys,
                                                          std::int32_t candidates,
                                                          std::int32_t id_token_stride,
                                                          std::int32_t groups) {
    constexpr int kRows = 16;
    __shared__ typename PartialWarpSort::TempStorage storage[kPartialWarpsPerCta];
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int group = static_cast<int>(blockIdx.x) * kPartialWarpsPerCta + warp;
    const int token = static_cast<int>(blockIdx.y);
    if (group >= groups) return;
    const int row = group * kRows + lane;
    std::uint64_t key[1]{};
    if (lane < kRows && row < candidates) {
        const std::int32_t id = ids[row + static_cast<std::int64_t>(token) * id_token_stride];
        if (id >= 0) {
            const float score = logits[row + static_cast<std::int64_t>(token) * candidates];
            key[0]            = common::score_id_order_key(score, id);
        }
    }
    PartialWarpSort(storage[warp]).Sort(key, common::ScoreIdOrderGreater{});
    if (lane < kRows) {
        const std::int64_t offset =
            (static_cast<std::int64_t>(token) * groups + group) * kRows + lane;
        partial_keys[offset] = key[0];
    }
}

__device__ __forceinline__ void online_lse_add(std::uint64_t& best_key, float& max_val,
                                               float& exp_sum, float score, std::int32_t id) {
    if (id < 0) return;
    const std::uint64_t key = common::score_id_order_key(score, id);
    if (key > best_key) { best_key = key; }
    if (exp_sum == 0.0f) {
        max_val = score;
        exp_sum = 1.0f;
    } else if (score > max_val) {
        exp_sum = exp_sum * expf(max_val - score) + 1.0f;
        max_val = score;
    } else {
        exp_sum += expf(score - max_val);
    }
}

__device__ __forceinline__ void online_lse_merge(std::uint64_t& best_key, float& max_val,
                                                 float& exp_sum, std::uint64_t other_key,
                                                 float other_max, float other_sum) {
    if (other_key > best_key) { best_key = other_key; }
    if (other_sum == 0.0f) return;
    if (exp_sum == 0.0f) {
        max_val = other_max;
        exp_sum = other_sum;
        return;
    }
    if (other_max > max_val) {
        exp_sum = exp_sum * expf(max_val - other_max) + other_sum;
        max_val = other_max;
    } else {
        exp_sum = exp_sum + other_sum * expf(other_max - max_val);
    }
}

// Winner probability over the gathered rows. Negative ids are padding and are not in the sum.
// top_scores[0] is the winning logit, so the probability is 1 / sum_i exp(logit_i - max).
__global__ void linear_indexed_gather_confidence_kernel(
    const float* __restrict__ logits, const std::int32_t* __restrict__ ids,
    const std::int32_t* __restrict__ top_ids, const float* __restrict__ top_scores,
    const std::int32_t* __restrict__ valid, std::int32_t* __restrict__ draft_ids,
    float* __restrict__ confidences, std::int32_t candidates, std::int32_t id_token_stride) {
    constexpr int kThreads = 512;
    constexpr int kWarps   = kThreads / 32;
    __shared__ float warp_sums[kWarps];
    const int token = static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    if (valid && valid[token] == 0) {
        if (tid == 0) {
            draft_ids[token]   = 0;
            confidences[token] = 0.0f;
        }
        return;
    }
    const float max_logit      = top_scores[static_cast<std::int64_t>(token) * 16];
    const float* col_logits    = logits + static_cast<std::int64_t>(token) * candidates;
    const std::int32_t* col_id = ids + static_cast<std::int64_t>(token) * id_token_stride;
    float sum                  = 0.0f;
    const bool vec_aligned =
        ((reinterpret_cast<std::uintptr_t>(col_logits) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(col_id) & 15u) == 0u);
    int row_start = 0;
    if (vec_aligned) {
        const int vec_count = candidates >> 2;
        const auto* v_log   = reinterpret_cast<const float4*>(col_logits);
        const auto* v_id    = reinterpret_cast<const int4*>(col_id);
        for (int v = tid; v < vec_count; v += kThreads) {
            const int4 id4  = __ldg(v_id + v);
            const float4 l4 = __ldg(v_log + v);
            if (id4.x >= 0) sum += expf(l4.x - max_logit);
            if (id4.y >= 0) sum += expf(l4.y - max_logit);
            if (id4.z >= 0) sum += expf(l4.z - max_logit);
            if (id4.w >= 0) sum += expf(l4.w - max_logit);
        }
        row_start = vec_count << 2;
    }
    for (int row = row_start + tid; row < candidates; row += kThreads) {
        if (col_id[row] >= 0) { sum += expf(col_logits[row] - max_logit); }
    }
    const float total = common::block_reduce_sum<kThreads>(sum, warp_sums);
    if (tid == 0) {
        draft_ids[token]   = total > 0.0f ? top_ids[static_cast<std::int64_t>(token) * 16] : 0;
        confidences[token] = total > 0.0f ? 1.0f / total : 0.0f;
    }
}

// Fused single-pass top-1 + online LSE softmax probability over the shortlist rows.
__global__ void linear_indexed_gather_greedy_kernel(
    const float* __restrict__ logits, const std::int32_t* __restrict__ ids,
    const std::int32_t* __restrict__ valid, std::int32_t* __restrict__ draft_ids,
    float* __restrict__ confidences, std::int32_t candidates, std::int32_t id_token_stride) {
    constexpr int kThreads = 512;
    constexpr int kWarps   = kThreads / 32;
    __shared__ std::uint64_t warp_keys[kWarps];
    __shared__ float warp_max[kWarps];
    __shared__ float warp_sum[kWarps];

    const int token = static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;

    if (valid && valid[token] == 0) {
        if (tid == 0) {
            draft_ids[token]   = 0;
            confidences[token] = 0.0f;
        }
        return;
    }

    const float* col_logits    = logits + static_cast<std::int64_t>(token) * candidates;
    const std::int32_t* col_id = ids + static_cast<std::int64_t>(token) * id_token_stride;

    std::uint64_t best_key = 0;
    float max_val          = -CUDART_INF_F;
    float exp_sum          = 0.0f;

    const bool vec_aligned =
        ((reinterpret_cast<std::uintptr_t>(col_logits) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(col_id) & 15u) == 0u);
    int row_start = 0;
    if (vec_aligned) {
        const int vec_count = candidates >> 2;
        const auto* v_log   = reinterpret_cast<const float4*>(col_logits);
        const auto* v_id    = reinterpret_cast<const int4*>(col_id);
        for (int v = tid; v < vec_count; v += kThreads) {
            const int4 id4  = __ldg(v_id + v);
            const float4 l4 = __ldg(v_log + v);
            online_lse_add(best_key, max_val, exp_sum, l4.x, id4.x);
            online_lse_add(best_key, max_val, exp_sum, l4.y, id4.y);
            online_lse_add(best_key, max_val, exp_sum, l4.z, id4.z);
            online_lse_add(best_key, max_val, exp_sum, l4.w, id4.w);
        }
        row_start = vec_count << 2;
    }
    for (int row = row_start + tid; row < candidates; row += kThreads) {
        online_lse_add(best_key, max_val, exp_sum, col_logits[row], col_id[row]);
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const std::uint64_t o_key = __shfl_down_sync(common::kFullWarpMask, best_key, offset);
        const float o_max         = __shfl_down_sync(common::kFullWarpMask, max_val, offset);
        const float o_sum         = __shfl_down_sync(common::kFullWarpMask, exp_sum, offset);
        online_lse_merge(best_key, max_val, exp_sum, o_key, o_max, o_sum);
    }

    if (lane == 0) {
        warp_keys[warp] = best_key;
        warp_max[warp]  = max_val;
        warp_sum[warp]  = exp_sum;
    }
    __syncthreads();

    if (warp == 0) {
        best_key = lane < kWarps ? warp_keys[lane] : 0ull;
        max_val  = lane < kWarps ? warp_max[lane] : -CUDART_INF_F;
        exp_sum  = lane < kWarps ? warp_sum[lane] : 0.0f;
#pragma unroll
        for (int offset = kWarps / 2; offset > 0; offset >>= 1) {
            const std::uint64_t o_key = __shfl_down_sync(common::kFullWarpMask, best_key, offset);
            const float o_max         = __shfl_down_sync(common::kFullWarpMask, max_val, offset);
            const float o_sum         = __shfl_down_sync(common::kFullWarpMask, exp_sum, offset);
            online_lse_merge(best_key, max_val, exp_sum, o_key, o_max, o_sum);
        }
        if (lane == 0) {
            const bool has_winner = (best_key != 0ull) && (exp_sum > 0.0f);
            draft_ids[token]      = has_winner ? common::id_from_order_key(best_key) : 0;
            confidences[token]    = has_winner ? (1.0f / exp_sum) : 0.0f;
        }
    }
}

} // namespace

void linear_indexed_gather_partial_keys_launch(const float* logits, const std::int32_t* ids,
                                               std::uint64_t* partial_keys,
                                               std::int32_t candidates, std::int32_t tokens,
                                               std::int32_t id_token_stride, std::int32_t groups,
                                               cudaStream_t stream) {
    const int blocks_x = (groups + kPartialWarpsPerCta - 1) / kPartialWarpsPerCta;
    linear_indexed_gather_partial_keys_kernel<<<dim3(blocks_x, tokens), kPartialWarpsPerCta * 32, 0,
                                                stream>>>(logits, ids, partial_keys, candidates,
                                                          id_token_stride, groups);
    CUDA_CHECK(cudaGetLastError());
}

void linear_indexed_gather_confidence_launch(const float* logits, const std::int32_t* ids,
                                             const std::int32_t* top_ids, const float* top_scores,
                                             const std::int32_t* valid, std::int32_t* draft_ids,
                                             float* confidences, std::int32_t candidates,
                                             std::int32_t tokens, std::int32_t id_token_stride,
                                             cudaStream_t stream) {
    linear_indexed_gather_confidence_kernel<<<tokens, 512, 0, stream>>>(
        logits, ids, top_ids, top_scores, valid, draft_ids, confidences, candidates,
        id_token_stride);
    CUDA_CHECK(cudaGetLastError());
}

void linear_indexed_gather_greedy_launch(const float* logits, const std::int32_t* ids,
                                         const std::int32_t* valid, std::int32_t* draft_ids,
                                         float* confidences, std::int32_t candidates,
                                         std::int32_t tokens, std::int32_t id_token_stride,
                                         cudaStream_t stream) {
    linear_indexed_gather_greedy_kernel<<<tokens, 512, 0, stream>>>(
        logits, ids, valid, draft_ids, confidences, candidates, id_token_stride);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
