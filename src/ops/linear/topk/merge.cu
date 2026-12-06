#include "ops/linear/topk/linear_topk_launch.h"
#include "ops/linear/topk/keys/dispatch.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/linear/topk/linear_topk_workspace.h"

#include <cub/block/block_merge_sort.cuh>

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

inline constexpr int kMergeThreads        = 256;
inline constexpr int kMergeItemsPerThread = 2;

using MergeSort = cub::BlockMergeSort<std::uint64_t, kMergeThreads, kMergeItemsPerThread>;

__device__ __forceinline__ std::int64_t partial_offset(std::int32_t column, std::int32_t group,
                                                       std::int32_t rank,
                                                       std::int32_t group_stride) {
    return (static_cast<std::int64_t>(column) * group_stride + group) * kLinearTopK + rank;
}

// Reduces fan-in groups of sorted Top-16 lists into one sorted list per output group.
__global__ __launch_bounds__(kMergeThreads, 2) void linear_topk_reduce_kernel(
    const std::uint64_t* __restrict__ input_keys, std::uint64_t* __restrict__ output_keys,
    std::int32_t input_groups, std::int32_t output_groups) {
    const std::int32_t output_group = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t column       = static_cast<std::int32_t>(blockIdx.y);
    const int tid                   = static_cast<int>(threadIdx.x);

    __shared__ typename MergeSort::TempStorage sort_storage;
    std::uint64_t keys[kMergeItemsPerThread];
    pdl::wait_for_dependencies();

#pragma unroll
    for (int item = 0; item < kMergeItemsPerThread; ++item) {
        const int p             = tid * kMergeItemsPerThread + item;
        const int local_partial = p / kLinearTopK;
        const int rank          = p - local_partial * kLinearTopK;
        const int input_group   = output_group * kLinearTopKMergeFanIn + local_partial;
        keys[item]              = input_group < input_groups
                                      ? input_keys[partial_offset(column, input_group, rank, input_groups)]
                                      : 0;
    }

    MergeSort(sort_storage).Sort(keys, common::ScoreIdOrderGreater{});
#pragma unroll
    for (int item = 0; item < kMergeItemsPerThread; ++item) {
        const int rank = tid * kMergeItemsPerThread + item;
        if (rank < kLinearTopK) {
            output_keys[partial_offset(column, output_group, rank, output_groups)] = keys[item];
        }
    }
    if (tid == 0) pdl::trigger_dependents();
}

// One CTA per column merges at most kLinearTopKMergeFanIn sorted lists and publishes the result.
// Stateless: no completion counter or memset, so the merge is safe inside switchable graph
// sections (upstream 22c225b60).
template <bool KeysOnly>
__global__ __launch_bounds__(kMergeThreads, 2) void linear_topk_final_kernel(
    const std::uint64_t* __restrict__ input_keys, std::int32_t input_groups,
    std::int32_t* __restrict__ candidate_ids, float* __restrict__ candidate_scores,
    std::uint64_t* __restrict__ candidate_keys) {
    const std::int32_t column = static_cast<std::int32_t>(blockIdx.x);
    const int tid             = static_cast<int>(threadIdx.x);

    __shared__ typename MergeSort::TempStorage sort_storage;
    std::uint64_t keys[kMergeItemsPerThread];
    pdl::wait_for_dependencies();

#pragma unroll
    for (int item = 0; item < kMergeItemsPerThread; ++item) {
        const int p     = tid * kMergeItemsPerThread + item;
        const int group = p / kLinearTopK;
        const int rank  = p - group * kLinearTopK;
        keys[item]      = group < input_groups
                              ? input_keys[partial_offset(column, group, rank, input_groups)]
                              : 0;
    }
    MergeSort(sort_storage).Sort(keys, common::ScoreIdOrderGreater{});

#pragma unroll
    for (int item = 0; item < kMergeItemsPerThread; ++item) {
        const int rank = tid * kMergeItemsPerThread + item;
        if (rank < kLinearTopK) {
            const std::uint64_t key = keys[item];
            const std::int64_t out  = static_cast<std::int64_t>(column) * kLinearTopK + rank;
            if constexpr (KeysOnly)
                candidate_keys[out] = key;
            else {
                candidate_ids[out]    = common::id_from_order_key(key);
                candidate_scores[out] = common::score_from_order_key(key);
            }
        }
    }
}

__global__ void zero_u64_kernel(std::uint64_t* data, std::int64_t count) {
    const std::int64_t index = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) data[index] = 0;
}

static_assert(kLinearTopKMergeFanIn * kLinearTopK <= kMergeThreads * kMergeItemsPerThread);

} // namespace

template <bool KeysOnly>
void launch_merge(const LinearTopKWorkspace& workspace, int* ids, float* scores,
                  std::uint64_t* keys, cudaStream_t stream) {
    const auto* final_input = static_cast<const std::uint64_t*>(workspace.partial_keys.data);
    int final_groups        = workspace.producer_groups;
    if (workspace.producer_groups > kLinearTopKMergeFanIn) {
        const dim3 first_grid(static_cast<unsigned>(workspace.merge_groups),
                              static_cast<unsigned>(workspace.columns), 1U);
        CUDA_CHECK(pdl::launch_dependent(
            {first_grid, dim3(kMergeThreads), 0, stream}, linear_topk_reduce_kernel,
            static_cast<const std::uint64_t*>(workspace.partial_keys.data),
            static_cast<std::uint64_t*>(workspace.group_keys.data), workspace.producer_groups,
            workspace.merge_groups));
        final_input  = static_cast<const std::uint64_t*>(workspace.group_keys.data);
        final_groups = workspace.merge_groups;
        if (workspace.secondary_groups != 0) {
            const dim3 second_grid(static_cast<unsigned>(workspace.secondary_groups),
                                   static_cast<unsigned>(workspace.columns), 1U);
            CUDA_CHECK(pdl::launch_dependent(
                {second_grid, dim3(kMergeThreads), 0, stream}, linear_topk_reduce_kernel,
                static_cast<const std::uint64_t*>(workspace.group_keys.data),
                static_cast<std::uint64_t*>(workspace.secondary_keys.data),
                workspace.merge_groups, workspace.secondary_groups));
            final_input  = static_cast<const std::uint64_t*>(workspace.secondary_keys.data);
            final_groups = workspace.secondary_groups;
        }
    }
    CUDA_CHECK(pdl::launch_dependent(
        {dim3(static_cast<unsigned>(workspace.columns)), dim3(kMergeThreads), 0, stream},
        linear_topk_final_kernel<KeysOnly>, final_input, final_groups, ids, scores, keys));
}

void linear_topk_zero_keys_launch(Tensor& keys, cudaStream_t stream) {
    const std::int64_t count = keys.numel();
    if (count <= 0) return;
    constexpr int kBlock = 256;
    zero_u64_kernel<<<static_cast<unsigned>((count + kBlock - 1) / kBlock), kBlock, 0, stream>>>(
        static_cast<std::uint64_t*>(keys.data), count);
    CUDA_CHECK(cudaGetLastError());
}

void linear_topk_merge_launch(const LinearTopKWorkspace& workspace, Tensor& ids, Tensor& scores,
                              cudaStream_t stream) {
    launch_merge<false>(workspace, static_cast<int*>(ids.data), static_cast<float*>(scores.data),
                        nullptr, stream);
}

namespace topk_keys {
void merge(const LinearTopKWorkspace& workspace, Tensor& keys, cudaStream_t stream) {
    launch_merge<true>(workspace, nullptr, nullptr, static_cast<std::uint64_t*>(keys.data), stream);
}
} // namespace topk_keys
} // namespace ninfer::ops::detail
