#include "ops/linear/gather/gather_launch.h"

#include "core/device.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/quant/fp8.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail {
namespace {

constexpr int kHidden       = 2048;
constexpr int kHiddenVecs   = kHidden / 8;  // 256 uint4 BF16 vectors per hidden column (4096 B)
constexpr int kFp8VecsPerRow = kHidden / 16; // 128 uint4 FP8 vectors per weight row (2048 B)
constexpr int kWarpsPerCta  = 8;
constexpr int kThreads      = kWarpsPerCta * 32;
constexpr int kRowsPerWarp  = 4;
constexpr int kRowsPerCta   = kWarpsPerCta * kRowsPerWarp; // 32 candidate rows per CTA

template <class Scale>
__device__ __forceinline__ float load_row_scale(const Scale* __restrict__ scales, std::int32_t id) {
    if constexpr (std::is_same_v<Scale, __nv_bfloat16>)
        return __bfloat162float(__ldg(scales + id));
    else
        return __ldg(scales + id);
}

__device__ __forceinline__ void decode_fp8_uint4(uint4 wv, float2 (&w)[8]) {
    const unsigned words[4]{wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned lo = common::fp8_e4m3x2_to_bf16x2_bits(words[i] & 0xffffu);
        const unsigned hi = common::fp8_e4m3x2_to_bf16x2_bits(words[i] >> 16);
        w[i * 2]          = common::bf16x2_bits_to_float2(lo);
        w[i * 2 + 1]      = common::bf16x2_bits_to_float2(hi);
    }
}

__device__ __forceinline__ float dot_16_bf16(const float2 (&w)[8], uint4 xv0, uint4 xv1,
                                             float acc) {
    const float2 x0 = common::bf16x2_bits_to_float2(xv0.x);
    const float2 x1 = common::bf16x2_bits_to_float2(xv0.y);
    const float2 x2 = common::bf16x2_bits_to_float2(xv0.z);
    const float2 x3 = common::bf16x2_bits_to_float2(xv0.w);
    const float2 x4 = common::bf16x2_bits_to_float2(xv1.x);
    const float2 x5 = common::bf16x2_bits_to_float2(xv1.y);
    const float2 x6 = common::bf16x2_bits_to_float2(xv1.z);
    const float2 x7 = common::bf16x2_bits_to_float2(xv1.w);
    acc             = fmaf(w[0].x, x0.x, acc);
    acc             = fmaf(w[0].y, x0.y, acc);
    acc             = fmaf(w[1].x, x1.x, acc);
    acc             = fmaf(w[1].y, x1.y, acc);
    acc             = fmaf(w[2].x, x2.x, acc);
    acc             = fmaf(w[2].y, x2.y, acc);
    acc             = fmaf(w[3].x, x3.x, acc);
    acc             = fmaf(w[3].y, x3.y, acc);
    acc             = fmaf(w[4].x, x4.x, acc);
    acc             = fmaf(w[4].y, x4.y, acc);
    acc             = fmaf(w[5].x, x5.x, acc);
    acc             = fmaf(w[5].y, x5.y, acc);
    acc             = fmaf(w[6].x, x6.x, acc);
    acc             = fmaf(w[6].y, x6.y, acc);
    acc             = fmaf(w[7].x, x7.x, acc);
    acc             = fmaf(w[7].y, x7.y, acc);
    return acc;
}

__device__ __forceinline__ float dot_single_token(const uint4* __restrict__ w_vec,
                                                  const uint4* __restrict__ x_smem, int lane) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
#pragma unroll
    for (int iter = 0; iter < kFp8VecsPerRow / 32; ++iter) {
        const int k16 = iter * 32 + lane;
        const uint4 wv = __ldg(w_vec + k16);
        float2 w[8];
        decode_fp8_uint4(wv, w);
        const uint4 xv0 = x_smem[k16 * 2];
        const uint4 xv1 = x_smem[k16 * 2 + 1];
        const float2 x0 = common::bf16x2_bits_to_float2(xv0.x);
        const float2 x1 = common::bf16x2_bits_to_float2(xv0.y);
        const float2 x2 = common::bf16x2_bits_to_float2(xv0.z);
        const float2 x3 = common::bf16x2_bits_to_float2(xv0.w);
        const float2 x4 = common::bf16x2_bits_to_float2(xv1.x);
        const float2 x5 = common::bf16x2_bits_to_float2(xv1.y);
        const float2 x6 = common::bf16x2_bits_to_float2(xv1.z);
        const float2 x7 = common::bf16x2_bits_to_float2(xv1.w);
        acc0            = fmaf(w[0].x, x0.x, acc0);
        acc1            = fmaf(w[0].y, x0.y, acc1);
        acc0            = fmaf(w[1].x, x1.x, acc0);
        acc1            = fmaf(w[1].y, x1.y, acc1);
        acc0            = fmaf(w[2].x, x2.x, acc0);
        acc1            = fmaf(w[2].y, x2.y, acc1);
        acc0            = fmaf(w[3].x, x3.x, acc0);
        acc1            = fmaf(w[3].y, x3.y, acc1);
        acc0            = fmaf(w[4].x, x4.x, acc0);
        acc1            = fmaf(w[4].y, x4.y, acc1);
        acc0            = fmaf(w[5].x, x5.x, acc0);
        acc1            = fmaf(w[5].y, x5.y, acc1);
        acc0            = fmaf(w[6].x, x6.x, acc0);
        acc1            = fmaf(w[6].y, x6.y, acc1);
        acc0            = fmaf(w[7].x, x7.x, acc0);
        acc1            = fmaf(w[7].y, x7.y, acc1);
    }
    return common::warp_reduce_sum(acc0 + acc1);
}

template <class Scale, int TokenTile, bool SharedIds>
__global__ __launch_bounds__(kThreads, TokenTile == 8 ? 2 : 4) void linear_indexed_gather_fp8_vec_kernel(
    const __nv_bfloat16* __restrict__ hidden, const std::uint8_t* __restrict__ weight_codes,
    const Scale* __restrict__ row_scales, const std::int32_t* __restrict__ ids,
    float* __restrict__ logits, std::int32_t head_rows, std::int32_t candidates,
    std::int32_t tokens, std::int32_t id_token_stride) {
    __shared__ alignas(16) uint4 hidden_smem[TokenTile][kHiddenVecs];

    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int token_begin = static_cast<int>(blockIdx.y) * TokenTile;
    const int live_t      = min(TokenTile, tokens - token_begin);

    // Stage active hidden vectors [2048, live_t] once per CTA (amortized over 32 candidate rows).
    const auto* hidden_vec =
        reinterpret_cast<const uint4*>(hidden + static_cast<std::int64_t>(token_begin) * kHidden);
    const int total_vecs = live_t * kHiddenVecs;
    for (int idx = tid; idx < total_vecs; idx += kThreads) {
        const int t        = idx / kHiddenVecs;
        const int k8       = idx - t * kHiddenVecs;
        hidden_smem[t][k8] = __ldg(hidden_vec + idx);
    }
    __syncthreads();

    const int row_base = static_cast<int>(blockIdx.x) * kRowsPerCta + warp * kRowsPerWarp;

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int row = row_base + r;
        if (row >= candidates) break;

        if constexpr (TokenTile == 1) {
            const std::int32_t id =
                ids[row +
                    (SharedIds ? 0 : static_cast<std::int64_t>(token_begin) * id_token_stride)];
            float result = 0.0f;
            if (static_cast<std::uint32_t>(id) < static_cast<std::uint32_t>(head_rows)) {
                const auto* w_vec = reinterpret_cast<const uint4*>(
                    weight_codes + static_cast<std::int64_t>(id) * kHidden);
                const float r_scale = load_row_scale(row_scales, id);
                result              = dot_single_token(w_vec, hidden_smem[0], lane) * r_scale;
            }
            if (lane == 0) {
                logits[row + static_cast<std::int64_t>(token_begin) * candidates] = result;
            }
        } else if constexpr (SharedIds) {
            const std::int32_t id = ids[row];
            if (static_cast<std::uint32_t>(id) >= static_cast<std::uint32_t>(head_rows)) {
                if (lane == 0) {
#pragma unroll
                    for (int t = 0; t < TokenTile; ++t) {
                        if (t < live_t) {
                            logits[row + static_cast<std::int64_t>(token_begin + t) * candidates] =
                                0.0f;
                        }
                    }
                }
                continue;
            }
            const auto* w_vec = reinterpret_cast<const uint4*>(
                weight_codes + static_cast<std::int64_t>(id) * kHidden);
            const float r_scale  = load_row_scale(row_scales, id);
            float acc[TokenTile] = {};
#pragma unroll
            for (int iter = 0; iter < kFp8VecsPerRow / 32; ++iter) {
                const int k16  = iter * 32 + lane;
                const uint4 wv = __ldg(w_vec + k16);
                float2 w[8];
                decode_fp8_uint4(wv, w);
#pragma unroll
                for (int t = 0; t < TokenTile; ++t) {
                    if (t < live_t) {
                        acc[t] = dot_16_bf16(w, hidden_smem[t][k16 * 2],
                                             hidden_smem[t][k16 * 2 + 1], acc[t]);
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < TokenTile; ++t) {
                if (t < live_t) {
                    const float sum = common::warp_reduce_sum(acc[t]) * r_scale;
                    if (lane == 0) {
                        logits[row + static_cast<std::int64_t>(token_begin + t) * candidates] = sum;
                    }
                }
            }
        } else {
            // Per-token ids: collapse shared fixed-prefix shortlist rows (87.6% of 32K) into one
            // FP8 weight read across all active batch lanes.
            std::int32_t lane_id = -1;
            if (lane < live_t) {
                lane_id =
                    ids[row + static_cast<std::int64_t>(token_begin + lane) * id_token_stride];
            }
            std::int32_t row_ids[TokenTile];
            bool all_same = true;
            row_ids[0]    = __shfl_sync(common::kFullWarpMask, lane_id, 0);
#pragma unroll
            for (int t = 1; t < TokenTile; ++t) {
                row_ids[t] = __shfl_sync(common::kFullWarpMask, lane_id, t);
                if (t < live_t && row_ids[t] != row_ids[0]) { all_same = false; }
            }

            if (all_same) {
                const std::int32_t id = row_ids[0];
                if (static_cast<std::uint32_t>(id) >= static_cast<std::uint32_t>(head_rows)) {
                    if (lane == 0) {
#pragma unroll
                        for (int t = 0; t < TokenTile; ++t) {
                            if (t < live_t) {
                                logits[row +
                                       static_cast<std::int64_t>(token_begin + t) * candidates] =
                                    0.0f;
                            }
                        }
                    }
                    continue;
                }
                const auto* w_vec = reinterpret_cast<const uint4*>(
                    weight_codes + static_cast<std::int64_t>(id) * kHidden);
                const float r_scale  = load_row_scale(row_scales, id);
                float acc[TokenTile] = {};
#pragma unroll
                for (int iter = 0; iter < kFp8VecsPerRow / 32; ++iter) {
                    const int k16  = iter * 32 + lane;
                    const uint4 wv = __ldg(w_vec + k16);
                    float2 w[8];
                    decode_fp8_uint4(wv, w);
#pragma unroll
                    for (int t = 0; t < TokenTile; ++t) {
                        if (t < live_t) {
                            acc[t] = dot_16_bf16(w, hidden_smem[t][k16 * 2],
                                                 hidden_smem[t][k16 * 2 + 1], acc[t]);
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < TokenTile; ++t) {
                    if (t < live_t) {
                        const float sum = common::warp_reduce_sum(acc[t]) * r_scale;
                        if (lane == 0) {
                            logits[row + static_cast<std::int64_t>(token_begin + t) * candidates] =
                                sum;
                        }
                    }
                }
            } else {
                // Dynamic tail rows: deduplicate any matching ids across batch lanes.
                unsigned active_mask = 0u;
#pragma unroll
                for (int t = 0; t < TokenTile; ++t) {
                    if (t < live_t) {
                        if (static_cast<std::uint32_t>(row_ids[t]) <
                            static_cast<std::uint32_t>(head_rows)) {
                            active_mask |= (1u << t);
                        } else if (lane == 0) {
                            logits[row + static_cast<std::int64_t>(token_begin + t) * candidates] =
                                0.0f;
                        }
                    }
                }

                while (active_mask != 0u) {
                    const int leader             = __ffs(static_cast<int>(active_mask)) - 1;
                    const std::int32_t target_id = row_ids[leader];
                    unsigned group_mask          = 0u;
#pragma unroll
                    for (int t = 0; t < TokenTile; ++t) {
                        if (((active_mask >> t) & 1u) != 0u && row_ids[t] == target_id) {
                            group_mask |= (1u << t);
                        }
                    }
                    active_mask &= ~group_mask;

                    const auto* w_vec = reinterpret_cast<const uint4*>(
                        weight_codes + static_cast<std::int64_t>(target_id) * kHidden);
                    const float r_scale = load_row_scale(row_scales, target_id);
                    if (group_mask == (1u << leader)) {
                        const float sum =
                            dot_single_token(w_vec, hidden_smem[leader], lane) * r_scale;
                        if (lane == 0) {
                            logits[row + static_cast<std::int64_t>(token_begin + leader) *
                                             candidates] = sum;
                        }
                    } else {
                        float acc[TokenTile] = {};
#pragma unroll
                        for (int iter = 0; iter < kFp8VecsPerRow / 32; ++iter) {
                            const int k16  = iter * 32 + lane;
                            const uint4 wv = __ldg(w_vec + k16);
                            float2 w[8];
                            decode_fp8_uint4(wv, w);
#pragma unroll
                            for (int t = 0; t < TokenTile; ++t) {
                                if (((group_mask >> t) & 1u) != 0u) {
                                    acc[t] = dot_16_bf16(w, hidden_smem[t][k16 * 2],
                                                         hidden_smem[t][k16 * 2 + 1], acc[t]);
                                }
                            }
                        }
#pragma unroll
                        for (int t = 0; t < TokenTile; ++t) {
                            if (((group_mask >> t) & 1u) != 0u) {
                                const float sum = common::warp_reduce_sum(acc[t]) * r_scale;
                                if (lane == 0) {
                                    logits[row + static_cast<std::int64_t>(token_begin + t) *
                                                     candidates] = sum;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

template <class Scale, int TokenTile, bool SharedIds>
void launch_vec(const void* hidden, const void* weight_codes, const void* row_scales,
                const void* ids, void* logits, std::int32_t head_rows, std::int32_t candidates,
                std::int32_t tokens, std::int32_t id_token_stride, cudaStream_t stream) {
    const std::int64_t row_blocks =
        (static_cast<std::int64_t>(candidates) + kRowsPerCta - 1) / kRowsPerCta;
    const std::int64_t token_blocks =
        (static_cast<std::int64_t>(tokens) + TokenTile - 1) / TokenTile;
    if (row_blocks <= 0 || row_blocks > 0x7fffffff || token_blocks <= 0 || token_blocks > 65535) {
        throw std::invalid_argument("linear_indexed_gather: candidate grid does not fit");
    }
    const dim3 grid(static_cast<unsigned>(row_blocks), static_cast<unsigned>(token_blocks));
    linear_indexed_gather_fp8_vec_kernel<Scale, TokenTile, SharedIds><<<grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(hidden), static_cast<const std::uint8_t*>(weight_codes),
        static_cast<const Scale*>(row_scales), static_cast<const std::int32_t*>(ids),
        static_cast<float*>(logits), head_rows, candidates, tokens, id_token_stride);
    CUDA_CHECK(cudaGetLastError());
}

template <class Scale>
void dispatch_scale(const void* hidden, const void* weight_codes, const void* row_scales,
                    const void* ids, void* logits, std::int32_t head_rows, std::int32_t candidates,
                    std::int32_t tokens, std::int32_t id_token_stride, cudaStream_t stream) {
    const bool shared = (id_token_stride == 0);
    if (tokens == 1) {
        if (shared)
            launch_vec<Scale, 1, true>(hidden, weight_codes, row_scales, ids, logits, head_rows,
                                       candidates, tokens, id_token_stride, stream);
        else
            launch_vec<Scale, 1, false>(hidden, weight_codes, row_scales, ids, logits, head_rows,
                                        candidates, tokens, id_token_stride, stream);
    } else if (tokens <= 4) {
        if (shared)
            launch_vec<Scale, 4, true>(hidden, weight_codes, row_scales, ids, logits, head_rows,
                                       candidates, tokens, id_token_stride, stream);
        else
            launch_vec<Scale, 4, false>(hidden, weight_codes, row_scales, ids, logits, head_rows,
                                        candidates, tokens, id_token_stride, stream);
    } else {
        if (shared)
            launch_vec<Scale, 8, true>(hidden, weight_codes, row_scales, ids, logits, head_rows,
                                       candidates, tokens, id_token_stride, stream);
        else
            launch_vec<Scale, 8, false>(hidden, weight_codes, row_scales, ids, logits, head_rows,
                                        candidates, tokens, id_token_stride, stream);
    }
}

} // namespace

void linear_indexed_gather_fp8_launch(const void* hidden, const void* weight_codes,
                                      const void* row_scales, bool fp32_scales, const void* ids,
                                      void* logits, std::int32_t head_rows, std::int32_t k,
                                      std::int32_t candidates, std::int32_t tokens,
                                      std::int32_t id_token_stride, cudaStream_t stream) {
    if (k != kHidden) {
        throw std::invalid_argument("linear_indexed_gather: unsupported hidden dimension");
    }
    const std::int64_t work =
        static_cast<std::int64_t>(candidates) * static_cast<std::int64_t>(tokens);
    if (work <= 0 || work > 0x7fffffff) {
        throw std::invalid_argument("linear_indexed_gather: candidate grid does not fit");
    }
    if (fp32_scales)
        dispatch_scale<float>(hidden, weight_codes, row_scales, ids, logits, head_rows, candidates,
                              tokens, id_token_stride, stream);
    else
        dispatch_scale<__nv_bfloat16>(hidden, weight_codes, row_scales, ids, logits, head_rows,
                                      candidates, tokens, id_token_stride, stream);
}

} // namespace ninfer::ops::detail
