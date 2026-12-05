#include "ops/linear/gather/gather_launch.h"

#include "core/device.h"
#include "ops/common/cuda/reduce.cuh"

#include <cub/warp/warp_merge_sort.cuh>

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

using PartialWarpSort = cub::WarpMergeSort<std::uint64_t, 1, 32>;

__global__ void linear_indexed_gather_partial_keys_kernel(const float* __restrict__ logits,
                                                          const std::int32_t* __restrict__ ids,
                                                          std::uint64_t* __restrict__ partial_keys,
                                                          std::int32_t candidates,
                                                          std::int32_t id_token_stride,
                                                          std::int32_t groups) {
    constexpr int kRows = 16;
    __shared__ typename PartialWarpSort::TempStorage storage;
    const int group = static_cast<int>(blockIdx.x);
    const int token = static_cast<int>(blockIdx.y);
    const int lane  = static_cast<int>(threadIdx.x);
    const int row   = group * kRows + lane;
    std::uint64_t key[1]{};
    if (lane < kRows && row < candidates) {
        const std::int32_t id = ids[row + static_cast<std::int64_t>(token) * id_token_stride];
        if (id >= 0) {
            const float score = logits[row + static_cast<std::int64_t>(token) * candidates];
            key[0]            = common::score_id_order_key(score, id);
        }
    }
    PartialWarpSort(storage).Sort(key, common::ScoreIdOrderGreater{});
    if (lane < kRows) {
        const std::int64_t offset =
            (static_cast<std::int64_t>(token) * groups + group) * kRows + lane;
        partial_keys[offset] = key[0];
    }
}

// Winner probability over the gathered rows. Negative ids are padding and are not in the sum.
// top_scores[0] is the winning logit, so the probability is 1 / sum_i exp(logit_i - max).
__global__ void linear_indexed_gather_confidence_kernel(
    const float* __restrict__ logits, const std::int32_t* __restrict__ ids,
    const std::int32_t* __restrict__ top_ids, const float* __restrict__ top_scores,
    const std::int32_t* __restrict__ valid, std::int32_t* __restrict__ draft_ids,
    float* __restrict__ confidences, std::int32_t candidates, std::int32_t id_token_stride) {
    constexpr int kThreads = 256;
    __shared__ float scratch[kThreads];
    const int token = static_cast<int>(blockIdx.x);
    const int lane  = static_cast<int>(threadIdx.x);
    if (valid && valid[token] == 0) {
        if (lane == 0) {
            draft_ids[token]   = 0;
            confidences[token] = 0.0f;
        }
        return;
    }
    const float max_logit = top_scores[static_cast<std::int64_t>(token) * 16];
    float sum             = 0.0f;
    for (int row = lane; row < candidates; row += kThreads) {
        const std::int32_t id = ids[row + static_cast<std::int64_t>(token) * id_token_stride];
        if (id < 0) continue;
        const float logit = logits[row + static_cast<std::int64_t>(token) * candidates];
        sum += expf(logit - max_logit);
    }
    scratch[lane] = sum;
    __syncthreads();
    for (int span = kThreads / 2; span > 0; span >>= 1) {
        if (lane < span) scratch[lane] += scratch[lane + span];
        __syncthreads();
    }
    if (lane == 0) {
        draft_ids[token]   = scratch[0] > 0.0f ? top_ids[static_cast<std::int64_t>(token) * 16] : 0;
        confidences[token] = scratch[0] > 0.0f ? 1.0f / scratch[0] : 0.0f;
    }
}

} // namespace

void linear_indexed_gather_partial_keys_launch(const float* logits, const std::int32_t* ids,
                                               std::uint64_t* partial_keys,
                                               std::int32_t candidates, std::int32_t tokens,
                                               std::int32_t id_token_stride, std::int32_t groups,
                                               cudaStream_t stream) {
    linear_indexed_gather_partial_keys_kernel<<<dim3(groups, tokens), 32, 0, stream>>>(
        logits, ids, partial_keys, candidates, id_token_stride, groups);
    CUDA_CHECK(cudaGetLastError());
}

void linear_indexed_gather_confidence_launch(const float* logits, const std::int32_t* ids,
                                             const std::int32_t* top_ids, const float* top_scores,
                                             const std::int32_t* valid, std::int32_t* draft_ids,
                                             float* confidences, std::int32_t candidates,
                                             std::int32_t tokens, std::int32_t id_token_stride,
                                             cudaStream_t stream) {
    linear_indexed_gather_confidence_kernel<<<tokens, 256, 0, stream>>>(
        logits, ids, top_ids, top_scores, valid, draft_ids, confidences, candidates,
        id_token_stride);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
