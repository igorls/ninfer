#include "core/weight.h"
#include "ops/linear/topk/linear_topk_launch.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/math.h"
#include "ops/common/quant/fp8.cuh"
#include "ops/linear/topk/linear_topk_workspace.h"

#include <cub/warp/warp_merge_sort.cuh>
#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

constexpr int kTailRowsPerCta = 64;
constexpr int kTailWarps      = 4;
constexpr int kTailThreads    = kTailWarps * 32;

using TailWarpSort = cub::WarpMergeSort<std::uint64_t, 2, 32>;

// Sparse per-row FP8 shortlist tail producer.
// Each CTA handles 64 tail token slots for one batch row across all `steps_per_row` draft
// positions in a single pass, amortizing each random FP8 weight row load across all K steps
// and exiting early with zero DRAM reads when all 64 slots in a group are unused (-1).
template <int Hidden, int NumColTiles>
__global__ __launch_bounds__(kTailThreads, 4) void fp8_shortlist_tail_topk_kernel(
    const __nv_bfloat16* __restrict__ hidden, const std::uint8_t* __restrict__ weight_codes,
    const __nv_bfloat16* __restrict__ row_scales, const std::int32_t* __restrict__ tail_ids,
    std::int64_t tail_stride, std::int32_t tail_rows, std::int32_t prefix_rows,
    std::int32_t valid_rows, std::int32_t steps_per_row, std::int32_t prefix_groups,
    std::int32_t total_groups, std::uint64_t* __restrict__ partial_keys) {
    static_assert(Hidden % 64 == 0);
    constexpr int kMaxCols = NumColTiles * 8;

    __shared__ int smem_ids[kTailRowsPerCta];
    __shared__ float smem_scores[kMaxCols][kTailRowsPerCta + 1];
    __shared__ typename TailWarpSort::TempStorage smem_sort[kTailWarps];

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int gid        = lane >> 2;
    const int t          = lane & 3;
    const int b          = static_cast<int>(blockIdx.y);
    const int tail_group = static_cast<int>(blockIdx.x);

    // tail_ids is ready prior to the prefix kernel; hoist its load before PDL wait.
    int my_id = -1;
    if (tid < kTailRowsPerCta) {
        const int slot = tail_group * kTailRowsPerCta + tid;
        if (slot < tail_rows) {
            const int raw = __ldg(tail_ids + static_cast<std::int64_t>(b) * tail_stride + slot);
            if (raw >= prefix_rows && raw < valid_rows) my_id = raw;
        }
        smem_ids[tid] = my_id;
    }
    const int any_active = __syncthreads_or(tid < kTailRowsPerCta && my_id >= 0);

    pdl::wait_for_dependencies();

    const std::int32_t out_group = prefix_groups + tail_group;
    if (!any_active) {
        const int total_zero = steps_per_row * kLinearTopK;
        for (int i = tid; i < total_zero; i += kTailThreads) {
            const int s    = i / kLinearTopK;
            const int rank = i - s * kLinearTopK;
            const auto dst =
                (static_cast<std::int64_t>(b * steps_per_row + s) * total_groups + out_group) *
                    kLinearTopK +
                rank;
            partial_keys[dst] = 0ULL;
        }
        if (tid == 0) pdl::trigger_dependents();
        return;
    }

    const int r0_idx       = warp * 16 + gid;
    const int r1_idx       = r0_idx + 8;
    const int id0          = smem_ids[r0_idx];
    const int id1          = smem_ids[r1_idx];
    const bool warp_active = __any_sync(0xffffffffu, id0 >= 0 || id1 >= 0);

    if (warp_active) {
        float acc[NumColTiles][4] = {};
        const auto* x_batch =
            hidden + static_cast<std::int64_t>(b) * steps_per_row * Hidden;
        const auto* w0_row =
            id0 >= 0 ? weight_codes + static_cast<std::int64_t>(id0) * Hidden : nullptr;
        const auto* w1_row =
            id1 >= 0 ? weight_codes + static_cast<std::int64_t>(id1) * Hidden : nullptr;

#pragma unroll 1
        for (int k = 0; k < Hidden; k += 64) {
            uint4 rw0 = make_uint4(0, 0, 0, 0);
            uint4 rw1 = make_uint4(0, 0, 0, 0);
            if (w0_row) {
                rw0 = common::streaming_load(
                    reinterpret_cast<const uint4*>(w0_row + k + 16 * t));
            }
            if (w1_row) {
                rw1 = common::streaming_load(
                    reinterpret_cast<const uint4*>(w1_row + k + 16 * t));
            }

            const unsigned a0_0 = common::fp8_e4m3x2_to_bf16x2_bits(rw0.x & 0xffffu);
            const unsigned a2_0 = common::fp8_e4m3x2_to_bf16x2_bits(rw0.x >> 16);
            const unsigned a0_1 = common::fp8_e4m3x2_to_bf16x2_bits(rw0.y & 0xffffu);
            const unsigned a2_1 = common::fp8_e4m3x2_to_bf16x2_bits(rw0.y >> 16);
            const unsigned a0_2 = common::fp8_e4m3x2_to_bf16x2_bits(rw0.z & 0xffffu);
            const unsigned a2_2 = common::fp8_e4m3x2_to_bf16x2_bits(rw0.z >> 16);
            const unsigned a0_3 = common::fp8_e4m3x2_to_bf16x2_bits(rw0.w & 0xffffu);
            const unsigned a2_3 = common::fp8_e4m3x2_to_bf16x2_bits(rw0.w >> 16);

            const unsigned a1_0 = common::fp8_e4m3x2_to_bf16x2_bits(rw1.x & 0xffffu);
            const unsigned a3_0 = common::fp8_e4m3x2_to_bf16x2_bits(rw1.x >> 16);
            const unsigned a1_1 = common::fp8_e4m3x2_to_bf16x2_bits(rw1.y & 0xffffu);
            const unsigned a3_1 = common::fp8_e4m3x2_to_bf16x2_bits(rw1.y >> 16);
            const unsigned a1_2 = common::fp8_e4m3x2_to_bf16x2_bits(rw1.z & 0xffffu);
            const unsigned a3_2 = common::fp8_e4m3x2_to_bf16x2_bits(rw1.z >> 16);
            const unsigned a1_3 = common::fp8_e4m3x2_to_bf16x2_bits(rw1.w & 0xffffu);
            const unsigned a3_3 = common::fp8_e4m3x2_to_bf16x2_bits(rw1.w >> 16);

#pragma unroll
            for (int c = 0; c < NumColTiles; ++c) {
                const int s_col = c * 8 + gid;
                uint4 b0        = make_uint4(0, 0, 0, 0);
                uint4 b1        = make_uint4(0, 0, 0, 0);
                if (s_col < steps_per_row) {
                    const auto* xp =
                        x_batch + static_cast<std::int64_t>(s_col) * Hidden + k + 16 * t;
                    b0 = __ldg(reinterpret_cast<const uint4*>(xp));
                    b1 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
                }
                common::mma_bf16(acc[c][0], acc[c][1], acc[c][2], acc[c][3], a0_0, a1_0, a2_0, a3_0,
                                 b0.x, b0.y);
                common::mma_bf16(acc[c][0], acc[c][1], acc[c][2], acc[c][3], a0_1, a1_1, a2_1, a3_1,
                                 b0.z, b0.w);
                common::mma_bf16(acc[c][0], acc[c][1], acc[c][2], acc[c][3], a0_2, a1_2, a2_2, a3_2,
                                 b1.x, b1.y);
                common::mma_bf16(acc[c][0], acc[c][1], acc[c][2], acc[c][3], a0_3, a1_3, a2_3, a3_3,
                                 b1.z, b1.w);
            }
        }

        const float scale0 = id0 >= 0 ? __bfloat162float(__ldg(row_scales + id0)) : 0.0F;
        const float scale1 = id1 >= 0 ? __bfloat162float(__ldg(row_scales + id1)) : 0.0F;
#pragma unroll
        for (int c = 0; c < NumColTiles; ++c) {
            const int s0 = c * 8 + 2 * t;
            const int s1 = s0 + 1;
            if (s0 < steps_per_row) {
                smem_scores[s0][r0_idx] = acc[c][0] * scale0;
                smem_scores[s0][r1_idx] = acc[c][2] * scale1;
            }
            if (s1 < steps_per_row) {
                smem_scores[s1][r0_idx] = acc[c][1] * scale0;
                smem_scores[s1][r1_idx] = acc[c][3] * scale1;
            }
        }
    }
    __syncthreads();

    for (int s = warp; s < steps_per_row; s += kTailWarps) {
        std::uint64_t keys[2] = {0ULL, 0ULL};
#pragma unroll
        for (int item = 0; item < 2; ++item) {
            const int local_row = lane * 2 + item;
            const int id        = smem_ids[local_row];
            if (id >= 0) {
                keys[item] = common::score_id_order_key(smem_scores[s][local_row], id);
            }
        }
        TailWarpSort(smem_sort[warp]).Sort(keys, common::ScoreIdOrderGreater{});
#pragma unroll
        for (int item = 0; item < 2; ++item) {
            const int rank = lane * 2 + item;
            if (rank < kLinearTopK) {
                const auto dst =
                    (static_cast<std::int64_t>(b * steps_per_row + s) * total_groups + out_group) *
                        kLinearTopK +
                    rank;
                partial_keys[dst] = keys[item];
            }
        }
    }
    __syncthreads();
    if (tid == 0) pdl::trigger_dependents();
}

template <int Hidden>
void launch_tail_for_hidden(const Tensor& hidden, const Weight& head, std::int32_t prefix_rows,
                            const Tensor& tail_ids, std::int32_t valid_rows,
                            std::int32_t steps_per_row, std::int32_t prefix_groups,
                            const LinearTopKWorkspace& workspace, cudaStream_t stream) {
    const std::int32_t tail_rows   = tail_ids.ne[0];
    const std::int32_t batch       = tail_ids.ne[1];
    const std::int64_t tail_stride = tail_ids.nb[1] / static_cast<std::int64_t>(sizeof(std::int32_t));
    const std::int32_t tail_groups = common::div_up(tail_rows, kTailRowsPerCta);
    const dim3 grid(static_cast<unsigned>(tail_groups), static_cast<unsigned>(batch), 1U);
    const dim3 block(kTailThreads);
    if (steps_per_row <= 8) {
        CUDA_CHECK(pdl::launch_dependent(
            {grid, block, 0, stream}, &fp8_shortlist_tail_topk_kernel<Hidden, 1>,
            static_cast<const __nv_bfloat16*>(hidden.data),
            static_cast<const std::uint8_t*>(head.qdata),
            static_cast<const __nv_bfloat16*>(head.scales),
            static_cast<const std::int32_t*>(tail_ids.data), tail_stride, tail_rows, prefix_rows,
            valid_rows, steps_per_row, prefix_groups, workspace.producer_groups,
            static_cast<std::uint64_t*>(workspace.partial_keys.data)));
    } else if (steps_per_row <= 16) {
        CUDA_CHECK(pdl::launch_dependent(
            {grid, block, 0, stream}, &fp8_shortlist_tail_topk_kernel<Hidden, 2>,
            static_cast<const __nv_bfloat16*>(hidden.data),
            static_cast<const std::uint8_t*>(head.qdata),
            static_cast<const __nv_bfloat16*>(head.scales),
            static_cast<const std::int32_t*>(tail_ids.data), tail_stride, tail_rows, prefix_rows,
            valid_rows, steps_per_row, prefix_groups, workspace.producer_groups,
            static_cast<std::uint64_t*>(workspace.partial_keys.data)));
    } else {
        throw std::invalid_argument("linear_split_shortlist_topk: steps_per_row must be in [1,16]");
    }
}

} // namespace

void linear_topk_fp8_shortlist_tail_launch(const Tensor& hidden, const Weight& head,
                                           std::int32_t prefix_rows, const Tensor& tail_ids,
                                           std::int32_t valid_rows, std::int32_t steps_per_row,
                                           std::int32_t prefix_groups,
                                           const LinearTopKWorkspace& workspace,
                                           cudaStream_t stream) {
    if (head.k == kLinearTopKHidden2048) {
        launch_tail_for_hidden<kLinearTopKHidden2048>(hidden, head, prefix_rows, tail_ids,
                                                      valid_rows, steps_per_row, prefix_groups,
                                                      workspace, stream);
        return;
    }
    if (head.k == kLinearTopKHidden) {
        launch_tail_for_hidden<kLinearTopKHidden>(hidden, head, prefix_rows, tail_ids, valid_rows,
                                                  steps_per_row, prefix_groups, workspace, stream);
        return;
    }
    throw std::invalid_argument("linear_split_shortlist_topk: unsupported hidden dimension");
}

} // namespace ninfer::ops::detail
