#include "ops/linear/gather/gather_launch.h"

#include "core/device.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/convert.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

constexpr int kHidden       = 2048;
constexpr int kVecsPerRow   = kHidden / 8; // 256 uint4 vectors per row (4096 bytes)
constexpr int kWarpsPerCta  = 8;
constexpr int kThreads      = kWarpsPerCta * 32;
constexpr int kRowsPerWarp  = 4;
constexpr int kRowsPerCta   = kWarpsPerCta * kRowsPerWarp; // 32 candidate rows per CTA

__device__ __forceinline__ float dot_single_token(const uint4* __restrict__ w_vec,
                                                  const uint4* __restrict__ x_smem, int lane) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
#pragma unroll
    for (int iter = 0; iter < kVecsPerRow / 32; ++iter) {
        const int k8    = iter * 32 + lane;
        const uint4 wv  = __ldg(w_vec + k8);
        const uint4 xv  = x_smem[k8];
        const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
        const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
        const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
        const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
        const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
        const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
        const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
        const float2 x3 = common::bf16x2_bits_to_float2(xv.w);
        acc0            = fmaf(w0.x, x0.x, acc0);
        acc1            = fmaf(w0.y, x0.y, acc1);
        acc0            = fmaf(w1.x, x1.x, acc0);
        acc1            = fmaf(w1.y, x1.y, acc1);
        acc0            = fmaf(w2.x, x2.x, acc0);
        acc1            = fmaf(w2.y, x2.y, acc1);
        acc0            = fmaf(w3.x, x3.x, acc0);
        acc1            = fmaf(w3.y, x3.y, acc1);
    }
    return common::warp_reduce_sum(acc0 + acc1);
}

template <int TokenTile, bool SharedIds>
__global__ __launch_bounds__(kThreads, TokenTile == 8 ? 2 : 4) void linear_indexed_gather_bf16_vec_kernel(
    const __nv_bfloat16* __restrict__ hidden, const __nv_bfloat16* __restrict__ weight,
    const std::int32_t* __restrict__ ids, float* __restrict__ logits, std::int32_t head_rows,
    std::int32_t candidates, std::int32_t tokens, std::int32_t id_token_stride) {
    __shared__ alignas(16) uint4 hidden_smem[TokenTile][kVecsPerRow];

    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int token_begin = static_cast<int>(blockIdx.y) * TokenTile;
    const int live_t      = min(TokenTile, tokens - token_begin);

    // Stage active hidden vectors [2048, live_t] once per CTA (amortized over 32 candidate rows).
    const auto* hidden_vec =
        reinterpret_cast<const uint4*>(hidden + static_cast<std::int64_t>(token_begin) * kHidden);
    const int total_vecs = live_t * kVecsPerRow;
    for (int idx = tid; idx < total_vecs; idx += kThreads) {
        const int t          = idx / kVecsPerRow;
        const int k8         = idx - t * kVecsPerRow;
        hidden_smem[t][k8]   = __ldg(hidden_vec + idx);
    }
    __syncthreads();

    const int row_base = static_cast<int>(blockIdx.x) * kRowsPerCta + warp * kRowsPerWarp;

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int row = row_base + r;
        if (row >= candidates) break;

        if constexpr (TokenTile == 1) {
            const std::int32_t id =
                ids[row + (SharedIds ? 0 : static_cast<std::int64_t>(token_begin) * id_token_stride)];
            float result = 0.0f;
            if (static_cast<std::uint32_t>(id) < static_cast<std::uint32_t>(head_rows)) {
                const auto* w_vec =
                    reinterpret_cast<const uint4*>(weight + static_cast<std::int64_t>(id) * kHidden);
                result = dot_single_token(w_vec, hidden_smem[0], lane);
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
            const auto* w_vec =
                reinterpret_cast<const uint4*>(weight + static_cast<std::int64_t>(id) * kHidden);
            float acc[TokenTile] = {};
#pragma unroll
            for (int iter = 0; iter < kVecsPerRow / 32; ++iter) {
                const int k8    = iter * 32 + lane;
                const uint4 wv  = __ldg(w_vec + k8);
                const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
                const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
                const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
                const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
#pragma unroll
                for (int t = 0; t < TokenTile; ++t) {
                    if (t < live_t) {
                        const uint4 xv  = hidden_smem[t][k8];
                        const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
                        const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
                        const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
                        const float2 x3 = common::bf16x2_bits_to_float2(xv.w);
                        float a         = acc[t];
                        a               = fmaf(w0.x, x0.x, a);
                        a               = fmaf(w0.y, x0.y, a);
                        a               = fmaf(w1.x, x1.x, a);
                        a               = fmaf(w1.y, x1.y, a);
                        a               = fmaf(w2.x, x2.x, a);
                        a               = fmaf(w2.y, x2.y, a);
                        a               = fmaf(w3.x, x3.x, a);
                        a               = fmaf(w3.y, x3.y, a);
                        acc[t]          = a;
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < TokenTile; ++t) {
                if (t < live_t) {
                    const float sum = common::warp_reduce_sum(acc[t]);
                    if (lane == 0) {
                        logits[row + static_cast<std::int64_t>(token_begin + t) * candidates] = sum;
                    }
                }
            }
        } else {
            // Per-token ids: load the live_t ids once across lanes 0..live_t-1 and broadcast.
            // In Qwen4 MTP 32K shortlist, 28,705 fixed rows (87.6%) and unused tail slots are
            // identical across all batch lanes, collapsing B weight reads into 1.
            std::int32_t lane_id = -1;
            if (lane < live_t) {
                lane_id = ids[row + static_cast<std::int64_t>(token_begin + lane) * id_token_stride];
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
                const auto* w_vec =
                    reinterpret_cast<const uint4*>(weight + static_cast<std::int64_t>(id) * kHidden);
                float acc[TokenTile] = {};
#pragma unroll
                for (int iter = 0; iter < kVecsPerRow / 32; ++iter) {
                    const int k8    = iter * 32 + lane;
                    const uint4 wv  = __ldg(w_vec + k8);
                    const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
                    const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
                    const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
                    const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
#pragma unroll
                    for (int t = 0; t < TokenTile; ++t) {
                        if (t < live_t) {
                            const uint4 xv  = hidden_smem[t][k8];
                            const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
                            const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
                            const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
                            const float2 x3 = common::bf16x2_bits_to_float2(xv.w);
                            float a         = acc[t];
                            a               = fmaf(w0.x, x0.x, a);
                            a               = fmaf(w0.y, x0.y, a);
                            a               = fmaf(w1.x, x1.x, a);
                            a               = fmaf(w1.y, x1.y, a);
                            a               = fmaf(w2.x, x2.x, a);
                            a               = fmaf(w2.y, x2.y, a);
                            a               = fmaf(w3.x, x3.x, a);
                            a               = fmaf(w3.y, x3.y, a);
                            acc[t]          = a;
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < TokenTile; ++t) {
                    if (t < live_t) {
                        const float sum = common::warp_reduce_sum(acc[t]);
                        if (lane == 0) {
                            logits[row + static_cast<std::int64_t>(token_begin + t) * candidates] =
                                sum;
                        }
                    }
                }
            } else {
                // Dynamic tail rows: deduplicate any matching ids across batch lanes so each
                // unique weight row at this candidate index is still loaded only once.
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
                        weight + static_cast<std::int64_t>(target_id) * kHidden);
                    if (group_mask == (1u << leader)) {
                        const float sum = dot_single_token(w_vec, hidden_smem[leader], lane);
                        if (lane == 0) {
                            logits[row + static_cast<std::int64_t>(token_begin + leader) *
                                             candidates] = sum;
                        }
                    } else {
                        float acc[TokenTile] = {};
#pragma unroll
                        for (int iter = 0; iter < kVecsPerRow / 32; ++iter) {
                            const int k8    = iter * 32 + lane;
                            const uint4 wv  = __ldg(w_vec + k8);
                            const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
                            const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
                            const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
                            const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
#pragma unroll
                            for (int t = 0; t < TokenTile; ++t) {
                                if (((group_mask >> t) & 1u) != 0u) {
                                    const uint4 xv  = hidden_smem[t][k8];
                                    const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
                                    const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
                                    const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
                                    const float2 x3 = common::bf16x2_bits_to_float2(xv.w);
                                    float a         = acc[t];
                                    a               = fmaf(w0.x, x0.x, a);
                                    a               = fmaf(w0.y, x0.y, a);
                                    a               = fmaf(w1.x, x1.x, a);
                                    a               = fmaf(w1.y, x1.y, a);
                                    a               = fmaf(w2.x, x2.x, a);
                                    a               = fmaf(w2.y, x2.y, a);
                                    a               = fmaf(w3.x, x3.x, a);
                                    a               = fmaf(w3.y, x3.y, a);
                                    acc[t]          = a;
                                }
                            }
                        }
#pragma unroll
                        for (int t = 0; t < TokenTile; ++t) {
                            if (((group_mask >> t) & 1u) != 0u) {
                                const float sum = common::warp_reduce_sum(acc[t]);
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

template <int TokenTile, bool SharedIds>
void launch_vec(const void* hidden, const void* weight, const void* ids, void* logits,
                std::int32_t head_rows, std::int32_t candidates, std::int32_t tokens,
                std::int32_t id_token_stride, cudaStream_t stream) {
    const std::int64_t row_blocks =
        (static_cast<std::int64_t>(candidates) + kRowsPerCta - 1) / kRowsPerCta;
    const std::int64_t token_blocks =
        (static_cast<std::int64_t>(tokens) + TokenTile - 1) / TokenTile;
    if (row_blocks <= 0 || row_blocks > 0x7fffffff || token_blocks <= 0 || token_blocks > 65535) {
        throw std::invalid_argument("linear_indexed_gather: candidate grid does not fit");
    }
    const dim3 grid(static_cast<unsigned>(row_blocks), static_cast<unsigned>(token_blocks));
    linear_indexed_gather_bf16_vec_kernel<TokenTile, SharedIds><<<grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(hidden), static_cast<const __nv_bfloat16*>(weight),
        static_cast<const std::int32_t*>(ids), static_cast<float*>(logits), head_rows, candidates,
        tokens, id_token_stride);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void linear_indexed_gather_bf16_launch(const void* hidden, const void* weight, const void* ids,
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
    const bool shared = (id_token_stride == 0);
    if (tokens == 1) {
        if (shared) {
            launch_vec<1, true>(hidden, weight, ids, logits, head_rows, candidates, tokens,
                                id_token_stride, stream);
        } else {
            launch_vec<1, false>(hidden, weight, ids, logits, head_rows, candidates, tokens,
                                 id_token_stride, stream);
        }
    } else if (tokens <= 4) {
        if (shared) {
            launch_vec<4, true>(hidden, weight, ids, logits, head_rows, candidates, tokens,
                                id_token_stride, stream);
        } else {
            launch_vec<4, false>(hidden, weight, ids, logits, head_rows, candidates, tokens,
                                 id_token_stride, stream);
        }
    } else {
        if (shared) {
            launch_vec<8, true>(hidden, weight, ids, logits, head_rows, candidates, tokens,
                                id_token_stride, stream);
        } else {
            launch_vec<8, false>(hidden, weight, ids, logits, head_rows, candidates, tokens,
                                 id_token_stride, stream);
        }
    }
}

} // namespace ninfer::ops::detail
