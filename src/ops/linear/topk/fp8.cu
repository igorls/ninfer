#include "core/weight.h"
#include "ops/linear/topk/linear_topk_launch.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/quant/fp8.cuh"
#include "ops/linear/kernels/fp8/fp8_schedule.cuh"
#include "ops/linear/topk/grouped_ksplit_topk.cuh"

#include <cub/block/block_merge_sort.cuh>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace ninfer::ops::detail {
namespace {

// Single-column streaming FP8 GEMV top-16 producer for B=1 decode.
// Each CTA owns kLinearTopKGroupedRows (128) vocabulary rows with 16-byte streaming
// weight loads (ld.global.cs) and SMEM-resident BF16 hidden vector, avoiding MMA padding
// waste and keeping the 509 MB FP8 head out of L2.
template <int Hidden>
__global__ __launch_bounds__(128, 4) void fp8_gemv_topk_kernel(
    const __nv_bfloat16* __restrict__ hidden, const std::uint8_t* __restrict__ weight_codes,
    const __nv_bfloat16* __restrict__ row_scales, std::int32_t valid_rows,
    std::uint64_t* __restrict__ partial_keys, std::int32_t producer_groups) {
    static_assert(Hidden % 512 == 0);
    constexpr int kThreads = 128;
    constexpr int kWarps   = 4;
    constexpr int kRows    = kLinearTopKGroupedRows;
    constexpr int kRowsPerWarp = kRows / kWarps;
    constexpr int kSteps   = Hidden / 512; // 32 lanes * 16 FP8 codes = 512 elements per step

    using BlockSort = cub::BlockMergeSort<std::uint64_t, kThreads, 1>;
    __shared__ __align__(16) __nv_bfloat16 x_shared[Hidden];
    __shared__ float row_scores[kRows];
    __shared__ typename BlockSort::TempStorage sort_storage;

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int row_begin = static_cast<int>(blockIdx.x) * kRows;

    const auto* x_vec = reinterpret_cast<const uint4*>(hidden);
    auto* x_dst       = reinterpret_cast<uint4*>(x_shared);
#pragma unroll
    for (int i = tid; i < Hidden / 8; i += kThreads) { x_dst[i] = x_vec[i]; }
    __syncthreads();

    const int warp_row_begin = row_begin + warp * kRowsPerWarp;
#pragma unroll 1
    for (int r = 0; r < kRowsPerWarp; r += 2) {
        const int r0 = warp_row_begin + r;
        const int r1 = r0 + 1;
        float acc0_a = 0.0F, acc0_b = 0.0F;
        float acc1_a = 0.0F, acc1_b = 0.0F;

        const auto* w0_base = weight_codes + static_cast<std::int64_t>(r0) * Hidden;
        const auto* w1_base = weight_codes + static_cast<std::int64_t>(r1) * Hidden;

#pragma unroll
        for (int step = 0; step < kSteps; ++step) {
            const int k_off = step * 512 + lane * 16;
            const uint4 c0  = common::streaming_load(reinterpret_cast<const uint4*>(w0_base + k_off));
            const uint4 c1  = common::streaming_load(reinterpret_cast<const uint4*>(w1_base + k_off));
            const uint4 x_lo = *reinterpret_cast<const uint4*>(x_shared + k_off);
            const uint4 x_hi = *reinterpret_cast<const uint4*>(x_shared + k_off + 8);

            const unsigned x_words[8] = {x_lo.x, x_lo.y, x_lo.z, x_lo.w,
                                         x_hi.x, x_hi.y, x_hi.z, x_hi.w};
            const unsigned c0_words[4] = {c0.x, c0.y, c0.z, c0.w};
            const unsigned c1_words[4] = {c1.x, c1.y, c1.z, c1.w};

#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 xa = common::bf16x2_bits_to_float2(x_words[q * 2]);
                const float2 xb = common::bf16x2_bits_to_float2(x_words[q * 2 + 1]);

                const unsigned w0a_bf16 = common::fp8_e4m3x2_to_bf16x2_bits(c0_words[q] & 0xffffu);
                const unsigned w0b_bf16 = common::fp8_e4m3x2_to_bf16x2_bits(c0_words[q] >> 16);
                const float2 w0a        = common::bf16x2_bits_to_float2(w0a_bf16);
                const float2 w0b        = common::bf16x2_bits_to_float2(w0b_bf16);
                acc0_a                  = fmaf(w0a.x, xa.x, acc0_a);
                acc0_b                  = fmaf(w0a.y, xa.y, acc0_b);
                acc0_a                  = fmaf(w0b.x, xb.x, acc0_a);
                acc0_b                  = fmaf(w0b.y, xb.y, acc0_b);

                const unsigned w1a_bf16 = common::fp8_e4m3x2_to_bf16x2_bits(c1_words[q] & 0xffffu);
                const unsigned w1b_bf16 = common::fp8_e4m3x2_to_bf16x2_bits(c1_words[q] >> 16);
                const float2 w1a        = common::bf16x2_bits_to_float2(w1a_bf16);
                const float2 w1b        = common::bf16x2_bits_to_float2(w1b_bf16);
                acc1_a                  = fmaf(w1a.x, xa.x, acc1_a);
                acc1_b                  = fmaf(w1a.y, xa.y, acc1_b);
                acc1_a                  = fmaf(w1b.x, xb.x, acc1_a);
                acc1_b                  = fmaf(w1b.y, xb.y, acc1_b);
            }
        }

        const float sum0 = common::warp_sum(acc0_a + acc0_b);
        const float sum1 = common::warp_sum(acc1_a + acc1_b);
        if (lane == 0) {
            row_scores[warp * kRowsPerWarp + r]     = sum0 * __bfloat162float(row_scales[r0]);
            row_scores[warp * kRowsPerWarp + r + 1] = sum1 * __bfloat162float(row_scales[r1]);
        }
    }
    __syncthreads();

    const int row        = row_begin + tid;
    std::uint64_t key[1] = {row < valid_rows ? common::score_id_order_key(row_scores[tid], row)
                                             : 0ULL};
    BlockSort(sort_storage).Sort(key, common::ScoreIdOrderGreater{});
    if (tid < kLinearTopK) {
        partial_keys[static_cast<std::int64_t>(blockIdx.x) * kLinearTopK + tid] = key[0];
    }
    if (tid == 0) pdl::trigger_dependents();
}

template <int Capacity, class Schedule, int Hidden>
__global__
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void fp8_grouped_ksplit_topk_kernel(
    const __nv_bfloat16* __restrict__ hidden, const std::uint8_t* __restrict__ weight_codes,
    const __nv_bfloat16* __restrict__ row_scales, std::int32_t valid_rows,
    std::uint64_t* __restrict__ partial_keys, std::int32_t producer_groups, int columns) {
    constexpr int kHidden    = Hidden;
    constexpr int kTileK     = Schedule::kTileKPerWarp;
    constexpr int kWarps     = Schedule::kKWarps;
    constexpr int kRows      = Schedule::kBlockRows;
    constexpr int kBlockK    = Schedule::kBlockK;
    constexpr int kGroups    = kHidden / kBlockK;
    constexpr int kTileCols  = Schedule::kBlockTokens;
    constexpr int kTokenMmas = kTileCols / 8;
    constexpr int kRowTiles  = kLinearTopKGroupedRows / kRows;
    static_assert(kRows == 16 && kLinearTopKGroupedRows == 128);
    static_assert((kHidden % kBlockK) == 0);
    static_assert(Capacity <= kTileCols);

    union SharedStorage {
        struct {
            std::uint8_t codes[kRows][kBlockK];
            __nv_bfloat16 activations[kWarps][kTileCols * kTileK];
        } staging;

        float partial[kWarps * kTokenMmas * 32 * 4];
    };

    __shared__ __align__(16) SharedStorage shared;
    __shared__ GroupedKSplitTopKStorage<Capacity, kWarps> topk;
    auto& code_shared = shared.staging.codes;
    auto& x_shared    = shared.staging.activations;

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int gid        = lane >> 2;
    const int lid        = lane & 3;
    const int b_row      = lane & 7;
    const int b_k_offset = ((lane >> 3) & 1) << 3;
    const int warp_k0    = warp * kTileK;

    grouped_ksplit_topk_initialize(topk);

    for (int row_tile = 0; row_tile < kRowTiles; ++row_tile) {
        const int row_begin =
            static_cast<int>(blockIdx.x) * kLinearTopKGroupedRows + row_tile * kRows;

        const auto stage_activation = [&](int group_k0) {
            constexpr int kItems = Capacity * (kTileK / 8);
            for (int item = lane; item < kItems; item += 32) {
                const int column = item / (kTileK / 8);
                const int k8     = item - column * (kTileK / 8);
                const int source = column < columns ? column : 0;
                common::cp_async_zfill<16, Cache::ca>(
                    &x_shared[warp][column * kTileK + common::swizzle_xor_64(column, k8 * 8)],
                    hidden + static_cast<std::int64_t>(source) * kHidden + group_k0 +
                        warp * kTileK + k8 * 8,
                    column < columns ? 16 : 0);
            }
        };

        const auto stage_codes = [&](int group_k0) {
#pragma unroll
            for (int row_item = 0; row_item < Schedule::kRowsPerLoaderWarp; ++row_item) {
                const int local_row = warp * Schedule::kRowsPerLoaderWarp + row_item;
                const int row       = row_begin + local_row;
                for (int chunk = lane; chunk < kBlockK / 16; chunk += 32) {
                    const int swizzled_chunk = chunk ^ (local_row & 7);
                    common::cp_async<16, Cache::cg>(&code_shared[local_row][swizzled_chunk * 16],
                                                    weight_codes +
                                                        static_cast<std::int64_t>(row) * kHidden +
                                                        group_k0 + chunk * 16);
                }
            }
        };

        float accumulators[kTokenMmas][4] = {};
        stage_codes(0);
        stage_activation(0);
        common::cp_commit();
        common::cp_wait<0>();
        __syncthreads();

#pragma unroll
        for (int group_index = 0; group_index < kGroups; ++group_index) {
#pragma unroll
            for (int k_step = 0; k_step < kTileK / 16; ++k_step) {
                const int code_col   = k_step * 16 + lid * 2;
                const auto load_pair = [&](int local_row, int col) {
                    const int chunk  = (warp_k0 + col) >> 4;
                    const int offset = (chunk ^ (local_row & 7)) * 16 + (col & 15);
                    return static_cast<unsigned>(
                        *reinterpret_cast<const std::uint16_t*>(&code_shared[local_row][offset]));
                };
                const unsigned a0 = common::fp8_e4m3x2_to_bf16x2_bits(load_pair(gid, code_col));
                const unsigned a1 = common::fp8_e4m3x2_to_bf16x2_bits(load_pair(gid + 8, code_col));
                const unsigned a2 = common::fp8_e4m3x2_to_bf16x2_bits(load_pair(gid, code_col + 8));
                const unsigned a3 = common::fp8_e4m3x2_to_bf16x2_bits(load_pair(gid + 8, code_col + 8));
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    unsigned b0;
                    unsigned b1;
                    const int row = token_mma * 8 + b_row;
                    common::ldmatrix_x2(
                        b0, b1,
                        common::smem_addr(
                            &x_shared[warp][row * kTileK +
                                            common::swizzle_xor_64(row, k_step * 16 + b_k_offset)]));
                    common::mma_bf16(accumulators[token_mma][0], accumulators[token_mma][1],
                                     accumulators[token_mma][2], accumulators[token_mma][3], a0, a1,
                                     a2, a3, b0, b1);
                }
            }

            if (group_index + 1 < kGroups) {
                __syncthreads();
                const int next_k0 = (group_index + 1) * kBlockK;
                stage_codes(next_k0);
                stage_activation(next_k0);
                common::cp_commit();
                common::cp_wait<0>();
                __syncthreads();
            }
        }

        __syncthreads();
        float* partial = shared.partial;
        if ((warp & 1) != 0) {
#pragma unroll
            for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                common::store_vec(partial + ((warp * kTokenMmas + token_mma) * 32 + lane) * 4,
                                  make_float4(accumulators[token_mma][0], accumulators[token_mma][1],
                                              accumulators[token_mma][2],
                                              accumulators[token_mma][3]));
            }
        }
        __syncthreads();

        if ((warp & 1) == 0) {
#pragma unroll
            for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                const float4 partner = common::load_vec<float4>(
                    partial + (((warp + 1) * kTokenMmas + token_mma) * 32 + lane) * 4);
                accumulators[token_mma][0] += partner.x;
                accumulators[token_mma][1] += partner.y;
                accumulators[token_mma][2] += partner.z;
                accumulators[token_mma][3] += partner.w;
                if (warp != 0) {
                    common::store_vec(
                        partial + ((warp * kTokenMmas + token_mma) * 32 + lane) * 4,
                        make_float4(accumulators[token_mma][0], accumulators[token_mma][1],
                                    accumulators[token_mma][2], accumulators[token_mma][3]));
                }
            }
        }
        __syncthreads();

        if (warp == 0) {
            unsigned lane_scale = 0;
            if (lid < 2) {
                lane_scale = static_cast<unsigned>(
                    reinterpret_cast<const std::uint16_t*>(row_scales)[row_begin + gid + lid * 8]);
            }
            constexpr unsigned kMask = 0xffffffffu;
            const unsigned top_bits  = __shfl_sync(kMask, lane_scale, lane & ~3);
            const unsigned bot_bits  = __shfl_sync(kMask, lane_scale, (lane & ~3) + 1);
            const float top_scale =
                __bfloat162float(__ushort_as_bfloat16(static_cast<std::uint16_t>(top_bits)));
            const float bot_scale =
                __bfloat162float(__ushort_as_bfloat16(static_cast<std::uint16_t>(bot_bits)));
#pragma unroll
            for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                float4 sum = make_float4(accumulators[token_mma][0], accumulators[token_mma][1],
                                         accumulators[token_mma][2], accumulators[token_mma][3]);
#pragma unroll
                for (int split = 2; split < kWarps; split += 2) {
                    const float4 value = common::load_vec<float4>(
                        partial + ((split * kTokenMmas + token_mma) * 32 + lane) * 4);
                    sum.x += value.x;
                    sum.y += value.y;
                    sum.z += value.z;
                    sum.w += value.w;
                }
                const int column0 = token_mma * 8 + 2 * lid;
                if (column0 < Capacity) {
                    partial[gid * kTileCols + column0]       = sum.x * top_scale;
                    partial[(gid + 8) * kTileCols + column0] = sum.z * bot_scale;
                }
                if (column0 + 1 < Capacity) {
                    partial[gid * kTileCols + column0 + 1]       = sum.y * top_scale;
                    partial[(gid + 8) * kTileCols + column0 + 1] = sum.w * bot_scale;
                }
            }
        }
        __syncthreads();
        grouped_ksplit_topk_consume<Capacity, kTileCols, kWarps>(partial, topk, row_begin,
                                                                 valid_rows, columns);
    }

    grouped_ksplit_topk_publish(topk, partial_keys, producer_groups, columns);
    if (tid == 0) pdl::trigger_dependents();
}

using Launch = void (*)(const Tensor&, const Weight&, std::int32_t, const LinearTopKWorkspace&,
                        std::int32_t, cudaStream_t);

template <int Hidden, int KWarps, int Capacity>
void launch_tile(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                 const LinearTopKWorkspace& workspace, std::int32_t launch_groups,
                 cudaStream_t stream) {
    using Schedule = Fp8A16SlicedKMmaSchedule<KWarps, Capacity, 2>;
    fp8_grouped_ksplit_topk_kernel<Capacity, Schedule, Hidden>
        <<<launch_groups, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(hidden.data),
            static_cast<const std::uint8_t*>(head.qdata),
            static_cast<const __nv_bfloat16*>(head.scales), valid_rows,
            static_cast<std::uint64_t*>(workspace.partial_keys.data), workspace.producer_groups,
            hidden.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

template <int Hidden, int KWarps, std::size_t... Indices>
constexpr auto make_launchers(std::index_sequence<Indices...>) {
    return std::array<Launch, sizeof...(Indices)>{&launch_tile<Hidden, KWarps, 8 * (1 + Indices)>...};
}

constexpr auto kLaunchers5120 = make_launchers<kLinearTopKHidden, 8>(std::make_index_sequence<3>{});
constexpr auto kLaunchers2048 =
    make_launchers<kLinearTopKHidden2048, 4>(std::make_index_sequence<3>{});

} // namespace

void linear_topk_fp8_launch(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                            const LinearTopKWorkspace& workspace, cudaStream_t stream,
                            std::int32_t grid_groups) {
    const std::int32_t launch_groups = grid_groups > 0 ? grid_groups : workspace.producer_groups;
    if (workspace.tile_columns == 0) {
        if (hidden.ne[1] == 1) {
            if (head.k == kLinearTopKHidden2048) {
                fp8_gemv_topk_kernel<kLinearTopKHidden2048>
                    <<<launch_groups, 128, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(hidden.data),
                        static_cast<const std::uint8_t*>(head.qdata),
                        static_cast<const __nv_bfloat16*>(head.scales), valid_rows,
                        static_cast<std::uint64_t*>(workspace.partial_keys.data),
                        workspace.producer_groups);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
            if (head.k == kLinearTopKHidden) {
                fp8_gemv_topk_kernel<kLinearTopKHidden>
                    <<<launch_groups, 128, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(hidden.data),
                        static_cast<const std::uint8_t*>(head.qdata),
                        static_cast<const __nv_bfloat16*>(head.scales), valid_rows,
                        static_cast<std::uint64_t*>(workspace.partial_keys.data),
                        workspace.producer_groups);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        const int bucket = (hidden.ne[1] - 1) / 8;
        if (head.k == kLinearTopKHidden2048) {
            kLaunchers2048[bucket](hidden, head, valid_rows, workspace, launch_groups, stream);
            return;
        }
        if (head.k == kLinearTopKHidden) {
            kLaunchers5120[bucket](hidden, head, valid_rows, workspace, launch_groups, stream);
            return;
        }
        throw std::invalid_argument("linear_topk FP8: unsupported hidden dimension");
    } else {
        linear_topk_fp8_m64_launch(hidden, head, valid_rows, workspace, stream, launch_groups);
    }
}
} // namespace ninfer::ops::detail
