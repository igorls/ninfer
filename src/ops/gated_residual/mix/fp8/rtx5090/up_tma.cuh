#pragma once

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/host/launch.h"
#include "ops/common/numeric/math.cuh"
#include "ops/gated_residual/mix/fp8/kernel/output.cuh"
#include "ops/linear/kernels/fp8/fp8_a8_tma_mma.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail::hc::mix::fp8 {

inline constexpr int kRtxPro4500Sm = 82;
inline constexpr int kRtx5090Sm    = 170;
inline constexpr int kRtxPro6000Sm = 188;
inline constexpr int kSmallSmMax   = 96;
inline constexpr int kMidSmMax     = 176;

inline constexpr int select_wave_sm(int sm_count) noexcept {
    if (sm_count <= kSmallSmMax) return kRtxPro4500Sm;
    if (sm_count <= kMidSmMax) return kRtx5090Sm;
    return kRtxPro6000Sm;
}

static_assert(select_wave_sm(82) == 82 && select_wave_sm(96) == 82);
static_assert(select_wave_sm(97) == 170 && select_wave_sm(170) == 170 && select_wave_sm(176) == 170);
static_assert(select_wave_sm(177) == 188 && select_wave_sm(188) == 188);

struct FusedUpOutput {
    const __nv_bfloat16* updated;
    const __nv_bfloat16* norm_weight;
    const float* inv_rms;
    __nv_bfloat16* x;
    int columns;
};

namespace up_tma {

template <int F>
__device__ __forceinline__ int sig_index(int t, int s, int f) {
    static_assert(F >= 8 && (F & (F - 1)) == 0);
    constexpr int kVecMask = F / 8 - 1;
    return (t * kStreams + s) * F + (f ^ ((t & kVecMask) * 8));
}

template <class Schedule>
inline constexpr int kScratchBytes = [] {
    constexpr int tma_bytes =
        Schedule::kStages * (Schedule::kBlockTokens + Schedule::kBlockRows) * Schedule::kBlockK;
    constexpr int epi_bytes = Schedule::kBlockTokens * Schedule::kBlockRows * int(sizeof(float));
    constexpr int bytes     = tma_bytes > epi_bytes ? tma_bytes : epi_bytes;
    return (bytes + 127) / 128 * 128;
}();

template <class Schedule, int Width, int Rank, bool Fused, class Output>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void stream_up_tma_kernel(
    const __grid_constant__ Fp8TmaDescriptors descriptors,
    Fp8A8OperandsT<__nv_bfloat16> operands, Output output, int token_offset, int count) {
    constexpr int BT     = Schedule::kBlockTokens;
    constexpr int BR     = Schedule::kBlockRows;
    constexpr int BK     = Schedule::kBlockK;
    constexpr int S      = Schedule::kStages;
    constexpr int F      = BR / kStreams;
    constexpr int kTotal = Width * kStreams;
    constexpr int kTiles = Rank / BK;
    static_assert(BK == 128 && Rank % BK == 0);
    static_assert(BR % kStreams == 0 && Width % F == 0);
    static_assert(F >= 8 && (F & (F - 1)) == 0);
    static_assert(Schedule::kWarpsRows == kStreams && Schedule::kWarpRows == F);
    static_assert(Schedule::kConsumerWarps * 32 == 256);

    const int row_tiles   = Width / F;
    const int token_tiles = common::div_up(count, BT);
    int row_tile = 0, token_tile = 0;
    fp8_mma_tile_coordinates<Schedule>(static_cast<int>(blockIdx.x), row_tiles, token_tiles,
                                       row_tile, token_tile);
    const int d_begin     = row_tile * F;
    const int token_begin = token_offset + token_tile * BT;
    const int up_limit    = token_offset + count;

    extern __shared__ __align__(128) unsigned char smem[];
    auto* activation = smem;
    auto* weight     = activation + S * BT * BK;
    auto* full       = reinterpret_cast<std::uint64_t*>(smem + kScratchBytes<Schedule>);
    auto* empty      = full + S;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < S; ++stage) {
            common::cta_mbarrier_init(full + stage, 1);
            common::cta_mbarrier_init(empty + stage, Schedule::kConsumerWarps * 32);
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    const bool is_producer = static_cast<int>(threadIdx.x) < Schedule::kProducerThreads;
    float accumulators[Schedule::kMmaTokens][Schedule::kMmaRows][4]{};

    if (is_producer) {
        if (threadIdx.x == 0) {
#pragma unroll
            for (int kt = 0; kt < kTiles; ++kt) {
                const int stage = kt % S;
                common::cta_mbarrier_wait(empty + stage, 1U ^ ((kt / S) & 1U));
                common::cta_mbarrier_arrive_expect_tx(full + stage, (BT + BR) * BK);
                common::tma_load_2d(activation + stage * BT * BK, &descriptors.activation, kt * BK,
                                    token_begin, full + stage);
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    common::tma_load_2d(weight + (stage * BR + s * F) * BK, &descriptors.weight,
                                        kt * BK, s * Width + d_begin, full + stage);
                }
            }
        }
    } else {
        const int tid  = static_cast<int>(threadIdx.x) - Schedule::kProducerThreads;
        const int warp = tid >> 5;
        const int lane = tid & 31;
#pragma unroll
        for (int kt = 0; kt < kTiles; ++kt) {
            const int stage = kt % S;
            common::cta_mbarrier_wait(full + stage, (kt / S) & 1U);
            fp8_mma_compute_stage<Schedule>(activation + stage * BT * BK, weight + stage * BR * BK,
                                            accumulators, warp, lane);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            common::cta_mbarrier_arrive(empty + stage);
        }
    }

    // All threads (producer + consumers) reach this barrier before epilogue reuses smem.
    __syncthreads();

    auto* sig_smem = reinterpret_cast<float*>(smem);
    if (!is_producer) {
        const int tid   = static_cast<int>(threadIdx.x) - Schedule::kProducerThreads;
        const int warp  = tid >> 5;
        const int lane  = tid & 31;
        const int wr    = warp % Schedule::kWarpsRows; // stream index 0..3
        const int wt    = warp / Schedule::kWarpsRows;
        const int acc_t = lane >> 2;
        const int acc_r = 2 * (lane & 3);

        float2 w_scales[Schedule::kMmaRows];
#pragma unroll
        for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
            const int f = mr * 8 + acc_r;
            w_scales[mr] = fp8_row_scale_pair(operands.scales + wr * Width + d_begin + f);
        }
#pragma unroll
        for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
            const int t0   = wt * Schedule::kWarpTokens + mt * 16 + acc_t;
            const int t1   = t0 + 8;
            const int tok0 = token_begin + t0;
            const int tok1 = token_begin + t1;
            const float xs0 = tok0 < up_limit ? __ldg(operands.x_scales + tok0) : 0.0F;
            const float xs1 = tok1 < up_limit ? __ldg(operands.x_scales + tok1) : 0.0F;
#pragma unroll
            for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
                const int f      = mr * 8 + acc_r;
                const float2 ws  = w_scales[mr];
                const auto& v    = accumulators[mt][mr];
                *reinterpret_cast<float2*>(sig_smem + sig_index<F>(t0, wr, f)) = make_float2(
                    common::sigmoid(v[0] * xs0 * ws.x), common::sigmoid(v[1] * xs0 * ws.y));
                *reinterpret_cast<float2*>(sig_smem + sig_index<F>(t1, wr, f)) = make_float2(
                    common::sigmoid(v[2] * xs1 * ws.x), common::sigmoid(v[3] * xs1 * ws.y));
            }
        }
    }
    __syncthreads();

    // Coalesced 128-bit (uint4 = 8 BF16) epilogue across 256 consumer threads:
    // F=32 -> 4 threads/token (64B sectors), F=64 -> 8 threads/token (128B full cache lines).
    if (!is_producer) {
        constexpr int kThreadsPerTok = F / 8;
        constexpr int kToksPerStep   = 256 / kThreadsPerTok;
        const int tid                = static_cast<int>(threadIdx.x) - Schedule::kProducerThreads;
        const int f_off              = (tid % kThreadsPerTok) * 8;
        const int t_lane             = tid / kThreadsPerTok;

        uint4 nw_vec[kStreams];
        if constexpr (Fused) {
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                nw_vec[s] = common::load_ldg<uint4>(output.norm_weight + s * Width + d_begin + f_off);
            }
        }

        for (int t = t_lane; t < BT; t += kToksPerStep) {
            const int token = token_begin + t;
            if (token < output.columns) {
                float inv_arr[kStreams];
                if constexpr (Fused) {
                    const float4 inv = *reinterpret_cast<const float4*>(
                        output.inv_rms + std::int64_t(token) * kStreams);
                    inv_arr[0] = inv.x;
                    inv_arr[1] = inv.y;
                    inv_arr[2] = inv.z;
                    inv_arr[3] = inv.w;
                }
                float sum[8]{};
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    const int sidx    = sig_index<F>(t, s, f_off);
                    const float4 sig0 = *reinterpret_cast<const float4*>(sig_smem + sidx);
                    const float4 sig1 = *reinterpret_cast<const float4*>(sig_smem + sidx + 4);
                    const float sig_a[8] = {sig0.x, sig0.y, sig0.z, sig0.w,
                                            sig1.x, sig1.y, sig1.z, sig1.w};
                    if constexpr (Fused) {
                        const uint4 uv = common::load_vec<uint4>(
                            output.updated + std::int64_t(token) * kTotal + s * Width + d_begin +
                            f_off);
                        const auto* up    = reinterpret_cast<const __nv_bfloat162*>(&uv);
                        const auto* wp    = reinterpret_cast<const __nv_bfloat162*>(&nw_vec[s]);
                        const float inv_s = inv_arr[s];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 u = __bfloat1622float2(up[i]);
                            const float2 w = __bfloat1622float2(wp[i]);
                            const float g0 = sig_a[2 * i] * (u.x * inv_s * (1.0F + w.x));
                            const float g1 = sig_a[2 * i + 1] * (u.y * inv_s * (1.0F + w.y));
                            sum[2 * i] += g0;
                            sum[2 * i + 1] += g1;
                        }
                    } else {
                        const uint4 zv = common::load_vec<uint4>(
                            output.z + std::int64_t(token) * kTotal + s * Width + d_begin + f_off);
                        const auto* zp = reinterpret_cast<const __nv_bfloat162*>(&zv);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 z = __bfloat1622float2(zp[i]);
                            const float g0 = sig_a[2 * i] * z.x;
                            const float g1 = sig_a[2 * i + 1] * z.y;
                            sum[2 * i] += g0;
                            sum[2 * i + 1] += g1;
                        }
                    }
                }
                uint4 out_vec;
                auto* op = reinterpret_cast<__nv_bfloat162*>(&out_vec);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    op[i] = __floats2bfloat162_rn(sum[2 * i] * 0.25F, sum[2 * i + 1] * 0.25F);
                }
                common::store_vec(output.x + std::int64_t(token) * Width + d_begin + f_off, out_vec);
            }
        }
    }
}

template <class Schedule, int Width, int Rank, bool Fused, class Output>
void launch_stream_up_tma(const Fp8A8OperandsT<__nv_bfloat16>& operands, Output output,
                          cudaStream_t stream) {
    constexpr int F      = Schedule::kBlockRows / kStreams;
    constexpr int kTotal = Width * kStreams;
    static_assert(Rank % Schedule::kBlockK == 0 && Width % F == 0);
    validate_fp8_operands<Schedule>(operands);
    if (operands.rows != kTotal || operands.k != Rank) {
        throw std::invalid_argument("HC FP8 TMA up: operand geometry mismatch");
    }
    const Fp8TmaDescriptors descriptors{
        fp8_tma_map(operands.x, operands.tokens, Rank, Schedule::kBlockTokens, Schedule::kBlockK),
        fp8_tma_map(operands.codes, kTotal, Rank, F, Schedule::kBlockK)};
    constexpr auto kernel = stream_up_tma_kernel<Schedule, Width, Rank, Fused, Output>;
    constexpr int bytes   = kScratchBytes<Schedule> + Schedule::kBarrierBytes;
    const int dynamic     = common::prepare_shared<bytes, kernel, true>();
    common::for_each_token_slice(operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const int blocks = (Width / F) * common::div_up(count, Schedule::kBlockTokens);
        stream_up_tma_kernel<Schedule, Width, Rank, Fused, Output>
            <<<blocks, Schedule::kThreads, dynamic, stream>>>(descriptors, operands, output, offset,
                                                              count);
        CUDA_CHECK(cudaGetLastError());
    });
}

} // namespace up_tma
} // namespace ninfer::ops::detail::hc::mix::fp8
