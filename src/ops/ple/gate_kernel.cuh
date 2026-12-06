#pragma once

#include "core/pdl.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/ple/operands.h"

#include <cuda_bf16.h>

namespace ninfer::ops::detail::ple {

struct GateArguments {
    const __nv_bfloat16 *key, *value, *residual, *norm_key, *norm_query, *norm_conv;
    __nv_bfloat16 *gated, *records;
    const std::int32_t *valid, *offsets;
    std::int64_t key_token, key_batch, value_token, value_batch, record_token, record_batch;
    int tokens, batch;
    float epsilon;
};

inline GateArguments make_gate_arguments(const PleProjectionView& projected, const Tensor& residual,
                                         const PleGateParameters& parameters,
                                         const PleBatchView& batch,
                                         const PleConvRecordWindowView* records,
                                         Tensor* gated_value) {
    return {static_cast<const __nv_bfloat16*>(projected.key.data),
            static_cast<const __nv_bfloat16*>(projected.value.data),
            static_cast<const __nv_bfloat16*>(residual.data),
            static_cast<const __nv_bfloat16*>(parameters.norm_key.data),
            static_cast<const __nv_bfloat16*>(parameters.norm_query.data),
            static_cast<const __nv_bfloat16*>(parameters.norm_conv.data),
            gated_value ? static_cast<__nv_bfloat16*>(gated_value->data) : nullptr,
            records ? static_cast<__nv_bfloat16*>(records->values.data) : nullptr,
            static_cast<const std::int32_t*>(batch.valid_columns.data),
            records ? static_cast<const std::int32_t*>(records->offsets.data) : nullptr,
            projected.key.nb[2] / 2,
            projected.key.nb[3] / 2,
            projected.value.nb[1] / 2,
            projected.value.nb[2] / 2,
            records ? records->values.nb[1] / 2 : 0,
            records ? records->values.nb[2] / 2 : 0,
            residual.ne[2],
            residual.ne[3],
            parameters.rms_epsilon};
}

// Computes one active (b, t, s) column of ple_gate in-register and invokes emit(item, d, u, n)
// with the exact rounded BF16 gated value u and normalized record value n.
template <int Features, int Block, int Width, class Emit>
__device__ __forceinline__ void gate_column(const GateArguments& a, int b, int t, int s,
                                            std::int64_t base, Emit&& emit) {
    constexpr int items = (Features + Block * Width - 1) / (Block * Width);
    constexpr int warps = Block / common::kWarpSize;
    __shared__ float sums[3][warps];
    __shared__ float scalar;
    const int lane = static_cast<int>(threadIdx.x) % common::kWarpSize;
    const int warp = static_cast<int>(threadIdx.x) / common::kWarpSize;

    const auto* key = a.key + b * a.key_batch + t * a.key_token + s * Features;
    float kk = 0.0F, qq = 0.0F, dot = 0.0F;
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int d = (static_cast<int>(threadIdx.x) + i * Block) * Width;
        if (d < Features) {
            const auto k  = common::Bf16Vector<Width>::load(key + d);
            const auto q  = common::Bf16Vector<Width>::load(a.residual + base + d);
            const auto wk = common::Bf16Vector<Width>::load(a.norm_key + s * Features + d);
            const auto wq = common::Bf16Vector<Width>::load(a.norm_query + s * Features + d);
#pragma unroll
            for (int v = 0; v < Width; ++v) {
                const float x = __bfloat162float(k.word[v]);
                const float y = __bfloat162float(q.word[v]);
                kk            = fmaf(x, x, kk);
                qq            = fmaf(y, y, qq);
                dot           = fmaf(x * (1.0F + __bfloat162float(wk.word[v])),
                                     y * (1.0F + __bfloat162float(wq.word[v])), dot);
            }
        }
    }
    kk  = common::warp_reduce_sum(kk);
    qq  = common::warp_reduce_sum(qq);
    dot = common::warp_reduce_sum(dot);
    if (lane == 0) {
        sums[0][warp] = kk;
        sums[1][warp] = qq;
        sums[2][warp] = dot;
    }
    __syncthreads();
    if (warp == 0) {
        kk  = common::warp_reduce_sum(lane < warps ? sums[0][lane] : 0.0F);
        qq  = common::warp_reduce_sum(lane < warps ? sums[1][lane] : 0.0F);
        dot = common::warp_reduce_sum(lane < warps ? sums[2][lane] : 0.0F);
        if (lane == 0) {
            const float score = dot * rsqrtf(kk / float(Features) + a.epsilon) *
                                rsqrtf(qq / float(Features) + a.epsilon) *
                                (1.0F / sqrtf(float(Features)));
            const float sign = float(score > 0.0F) - float(score < 0.0F);
            scalar           = common::sigmoid(sign * sqrtf(fmaxf(fabsf(score), 1e-6F)));
        }
    }
    __syncthreads();
    const float gate  = scalar;
    const auto* value = a.value + b * a.value_batch + t * a.value_token;
    common::Bf16Vector<Width> values[items];
    float uu = 0.0F;
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int d = (static_cast<int>(threadIdx.x) + i * Block) * Width;
        if (d < Features) {
            const auto v = common::Bf16Vector<Width>::load(value + d);
#pragma unroll
            for (int j = 0; j < Width; ++j) {
                values[i].word[j] = __float2bfloat16_rn(gate * __bfloat162float(v.word[j]));
                const float u     = __bfloat162float(values[i].word[j]);
                uu                = fmaf(u, u, uu);
            }
        }
    }
    if constexpr ((Block & (Block - 1)) == 0) {
        uu = common::block_reduce_sum<Block>(uu, sums[0]);
    } else {
        uu = common::warp_reduce_sum(uu);
        if (lane == 0) sums[0][warp] = uu;
        __syncthreads();
        if (warp == 0) uu = common::warp_reduce_sum(lane < warps ? sums[0][lane] : 0.0F);
    }
    if (threadIdx.x == 0) scalar = rsqrtf(uu / float(Features) + a.epsilon);
    __syncthreads();
    const float inverse = scalar;
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int d = (static_cast<int>(threadIdx.x) + i * Block) * Width;
        if (d < Features) {
            const auto weight = common::Bf16Vector<Width>::load(a.norm_conv + s * Features + d);
            common::Bf16Vector<Width> norm_out;
#pragma unroll
            for (int v = 0; v < Width; ++v) {
                norm_out.word[v] =
                    __float2bfloat16_rn(__bfloat162float(values[i].word[v]) * inverse *
                                        (1.0F + __bfloat162float(weight.word[v])));
            }
            emit(i, d, values[i], norm_out);
        }
    }
}

} // namespace ninfer::ops::detail::ple
