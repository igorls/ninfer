#include "ninfer/ops/residual_add_rmsnorm.h"

#include "core/device.h"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.h"

#include <cuda_bf16.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

// Fast warp-level fused post-norm residual add (+ optional output_scale + optional next pre-norm)
// for D == 512, 16-byte aligned. One warp owns one column (16 BF16s/lane via two uint4 loads).
// Zero shared memory, zero __syncthreads(), supports exact residual_out == residual alias.
template <bool HasNextNorm, int Block = 128>
__launch_bounds__(Block) __global__
    void post_rmsnorm_residual_add_d512_warp_kernel(const uint4* __restrict__ residual,
                                                    const uint4* __restrict__ branch,
                                                    const uint4* __restrict__ post_weight,
                                                    const uint4* __restrict__ next_weight,
                                                    float epsilon, float output_scale,
                                                    uint4* __restrict__ residual_out,
                                                    uint4* __restrict__ normalized_out,
                                                    std::int32_t columns) {
    constexpr int kWarpsPerBlock = Block / 32;
    const int warp               = static_cast<int>(threadIdx.x) >> 5;
    const int lane               = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t col       = static_cast<std::int32_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (col >= columns) { return; }

    constexpr int kVecsPerRow = 64; // 512 / 8
    const std::int64_t base   = static_cast<std::int64_t>(col) * kVecsPerRow;

    common::Bf16x8Bits b0, b1;
    b0.raw = branch[base + lane];
    b1.raw = branch[base + lane + 32];

    float bf0[8], bf1[8];
    float b_sq = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 v0 = __bfloat1622float2(b0.pair[p]);
        const float2 v1 = __bfloat1622float2(b1.pair[p]);
        bf0[2 * p]      = v0.x;
        bf0[2 * p + 1]  = v0.y;
        bf1[2 * p]      = v1.x;
        bf1[2 * p + 1]  = v1.y;
        b_sq            = fmaf(v0.x, v0.x, b_sq);
        b_sq            = fmaf(v0.y, v0.y, b_sq);
        b_sq            = fmaf(v1.x, v1.x, b_sq);
        b_sq            = fmaf(v1.y, v1.y, b_sq);
    }

    b_sq = common::warp_reduce_sum(b_sq);
    const float inv_b =
        __shfl_sync(common::kFullWarpMask, rsqrtf(b_sq * (1.0f / 512.0f) + epsilon), 0);

    common::Bf16x8Bits res0, res1, pw0, pw1, rout0, rout1;
    res0.raw = residual[base + lane];
    res1.raw = residual[base + lane + 32];
    pw0.raw  = post_weight[lane];
    pw1.raw  = post_weight[lane + 32];

    float rf0[8], rf1[8];
    float r_sq = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 rv0 = __bfloat1622float2(res0.pair[p]);
        const float2 rv1 = __bfloat1622float2(res1.pair[p]);
        const float2 w0  = __bfloat1622float2(pw0.pair[p]);
        const float2 w1  = __bfloat1622float2(pw1.pair[p]);

        const float y0x = (rv0.x + bf0[2 * p] * inv_b * w0.x) * output_scale;
        const float y0y = (rv0.y + bf0[2 * p + 1] * inv_b * w0.y) * output_scale;
        const float y1x = (rv1.x + bf1[2 * p] * inv_b * w1.x) * output_scale;
        const float y1y = (rv1.y + bf1[2 * p + 1] * inv_b * w1.y) * output_scale;

        rout0.pair[p] = __floats2bfloat162_rn(y0x, y0y);
        rout1.pair[p] = __floats2bfloat162_rn(y1x, y1y);

        if constexpr (HasNextNorm) {
            // Next pre-norm consumes the exact published BF16 words of residual_out.
            const float2 pub0 = __bfloat1622float2(rout0.pair[p]);
            const float2 pub1 = __bfloat1622float2(rout1.pair[p]);
            rf0[2 * p]        = pub0.x;
            rf0[2 * p + 1]    = pub0.y;
            rf1[2 * p]        = pub1.x;
            rf1[2 * p + 1]    = pub1.y;
            r_sq              = fmaf(pub0.x, pub0.x, r_sq);
            r_sq              = fmaf(pub0.y, pub0.y, r_sq);
            r_sq              = fmaf(pub1.x, pub1.x, r_sq);
            r_sq              = fmaf(pub1.y, pub1.y, r_sq);
        }
    }

    residual_out[base + lane]      = rout0.raw;
    residual_out[base + lane + 32] = rout1.raw;

    if constexpr (HasNextNorm) {
        r_sq = common::warp_reduce_sum(r_sq);
        const float inv_r =
            __shfl_sync(common::kFullWarpMask, rsqrtf(r_sq * (1.0f / 512.0f) + epsilon), 0);

        common::Bf16x8Bits nw0, nw1, nout0, nout1;
        nw0.raw = next_weight[lane];
        nw1.raw = next_weight[lane + 32];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 w0 = __bfloat1622float2(nw0.pair[p]);
            const float2 w1 = __bfloat1622float2(nw1.pair[p]);
            nout0.pair[p] =
                __floats2bfloat162_rn(rf0[2 * p] * inv_r * w0.x, rf0[2 * p + 1] * inv_r * w0.y);
            nout1.pair[p] =
                __floats2bfloat162_rn(rf1[2 * p] * inv_r * w1.x, rf1[2 * p + 1] * inv_r * w1.y);
        }
        normalized_out[base + lane]      = nout0.raw;
        normalized_out[base + lane + 32] = nout1.raw;
    }
}

template <bool HasNextNorm>
__launch_bounds__(256) __global__
    void post_rmsnorm_residual_add_generic_kernel(const __nv_bfloat16* residual,
                                                  const __nv_bfloat16* branch,
                                                  const __nv_bfloat16* post_weight,
                                                  const __nv_bfloat16* next_weight, float epsilon,
                                                  float output_scale, __nv_bfloat16* residual_out,
                                                  __nv_bfloat16* normalized_out, std::int32_t d,
                                                  std::int32_t columns) {
    const std::int32_t col = static_cast<std::int32_t>(blockIdx.x);
    if (col >= columns) { return; }

    const std::int64_t base = static_cast<std::int64_t>(col) * d;
    float b_sq              = 0.0f;
    for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < d; i += 256) {
        const float bv = __bfloat162float(branch[base + i]);
        b_sq           = fmaf(bv, bv, b_sq);
    }

    __shared__ float warp_sums[8];
    __shared__ float inv_b_shared;
    __shared__ float inv_r_shared;
    b_sq = common::block_reduce_sum<256>(b_sq, warp_sums);
    if (threadIdx.x == 0) { inv_b_shared = rsqrtf(b_sq / static_cast<float>(d) + epsilon); }
    __syncthreads();
    const float inv_b = inv_b_shared;

    float r_sq = 0.0f;
    for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < d; i += 256) {
        const float bv = __bfloat162float(branch[base + i]);
        const float pw = __bfloat162float(post_weight[i]);
        const float rv = __bfloat162float(residual[base + i]);
        const __nv_bfloat16 r_bf16 =
            __float2bfloat16_rn((rv + bv * inv_b * pw) * output_scale);
        residual_out[base + i] = r_bf16;
        if constexpr (HasNextNorm) {
            const float rf = __bfloat162float(r_bf16);
            r_sq           = fmaf(rf, rf, r_sq);
        }
    }

    if constexpr (HasNextNorm) {
        r_sq = common::block_reduce_sum<256>(r_sq, warp_sums);
        if (threadIdx.x == 0) { inv_r_shared = rsqrtf(r_sq / static_cast<float>(d) + epsilon); }
        __syncthreads();
        const float inv_r = inv_r_shared;

        for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < d; i += 256) {
            const float rf            = __bfloat162float(residual_out[base + i]);
            const float nw            = __bfloat162float(next_weight[i]);
            normalized_out[base + i]  = __float2bfloat16_rn(rf * inv_r * nw);
        }
    }
}

} // namespace

void post_rmsnorm_residual_add(const Tensor& residual, const Tensor& branch, const Tensor& weight,
                               float epsilon, float output_scale, Tensor& residual_out,
                               CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "post_rmsnorm_residual_add";
    const int d = residual.ne[0], m = residual.ne[1];
    if (d <= 0 || m < 0 || !(epsilon > 0.0f) || !std::isfinite(epsilon) ||
        !std::isfinite(output_scale)) {
        throw std::invalid_argument(
            "post_rmsnorm_residual_add: invalid extent, epsilon, or output_scale");
    }

    std::uintptr_t alignment = 0;
    for (const Tensor* t :
         std::array<const Tensor*, 4>{&residual, &branch, &weight, &residual_out}) {
        const int cols = (t == &weight) ? 1 : m;
        operand::dtype(*t, DType::BF16, op, "operand must be BF16");
        operand::shape(*t, {d, cols, 1, 1}, op, "operand");
        if (m > 0) {
            operand::tensor(*t, DType::BF16, {d, cols}, 2, op, "operand", execution.device());
        }
        alignment |= reinterpret_cast<std::uintptr_t>(t->data);
    }
    if (m == 0) { return; }

    const auto r_out = operand::range(residual_out, op);
    operand::disjoint(r_out, operand::range(branch, op), op);
    operand::disjoint(r_out, operand::range(weight, op), op);
    if (residual_out.data != residual.data) {
        operand::disjoint(r_out, operand::range(residual, op), op);
    }

    const auto stream = execution.stream();
    if (d == 512 && (alignment & 15u) == 0) {
        constexpr int kBlock         = 128;
        constexpr int kWarpsPerBlock = kBlock / 32;
        const auto grid =
            static_cast<unsigned>(common::div_up(m, kWarpsPerBlock));
        post_rmsnorm_residual_add_d512_warp_kernel<false, kBlock><<<grid, kBlock, 0, stream>>>(
            static_cast<const uint4*>(residual.data), static_cast<const uint4*>(branch.data),
            static_cast<const uint4*>(weight.data), nullptr, epsilon, output_scale,
            static_cast<uint4*>(residual_out.data), nullptr, m);
    } else {
        post_rmsnorm_residual_add_generic_kernel<false><<<static_cast<unsigned>(m), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(residual.data),
            static_cast<const __nv_bfloat16*>(branch.data),
            static_cast<const __nv_bfloat16*>(weight.data), nullptr, epsilon, output_scale,
            static_cast<__nv_bfloat16*>(residual_out.data), nullptr, d, m);
    }
    CUDA_CHECK(cudaGetLastError());
}

void post_rmsnorm_residual_add_rmsnorm(const Tensor& residual, const Tensor& branch,
                                       const Tensor& post_weight, const Tensor& next_weight,
                                       float epsilon, float output_scale, Tensor& residual_out,
                                       Tensor& normalized_out, CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "post_rmsnorm_residual_add_rmsnorm";
    const int d = residual.ne[0], m = residual.ne[1];
    if (d <= 0 || m < 0 || !(epsilon > 0.0f) || !std::isfinite(epsilon) ||
        !std::isfinite(output_scale)) {
        throw std::invalid_argument(
            "post_rmsnorm_residual_add_rmsnorm: invalid extent, epsilon, or output_scale");
    }

    std::uintptr_t alignment = 0;
    for (const Tensor* t :
         std::array<const Tensor*, 6>{&residual, &branch, &post_weight, &next_weight, &residual_out,
                                      &normalized_out}) {
        const int cols = (t == &post_weight || t == &next_weight) ? 1 : m;
        operand::dtype(*t, DType::BF16, op, "operand must be BF16");
        operand::shape(*t, {d, cols, 1, 1}, op, "operand");
        if (m > 0) {
            operand::tensor(*t, DType::BF16, {d, cols}, 2, op, "operand", execution.device());
        }
        alignment |= reinterpret_cast<std::uintptr_t>(t->data);
    }
    if (m == 0) { return; }

    const auto r_out = operand::range(residual_out, op);
    const auto n_out = operand::range(normalized_out, op);
    operand::disjoint(r_out, n_out, op);
    for (const Tensor* input : {&residual, &branch, &post_weight, &next_weight}) {
        const auto in_r = operand::range(*input, op);
        operand::disjoint(n_out, in_r, op);
        if (input != &residual || residual_out.data != residual.data) {
            operand::disjoint(r_out, in_r, op);
        }
    }

    const auto stream = execution.stream();
    if (d == 512 && (alignment & 15u) == 0) {
        constexpr int kBlock         = 128;
        constexpr int kWarpsPerBlock = kBlock / 32;
        const auto grid =
            static_cast<unsigned>(common::div_up(m, kWarpsPerBlock));
        post_rmsnorm_residual_add_d512_warp_kernel<true, kBlock><<<grid, kBlock, 0, stream>>>(
            static_cast<const uint4*>(residual.data), static_cast<const uint4*>(branch.data),
            static_cast<const uint4*>(post_weight.data),
            static_cast<const uint4*>(next_weight.data), epsilon, output_scale,
            static_cast<uint4*>(residual_out.data), static_cast<uint4*>(normalized_out.data), m);
    } else {
        post_rmsnorm_residual_add_generic_kernel<true>
            <<<static_cast<unsigned>(m), 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(residual.data),
                static_cast<const __nv_bfloat16*>(branch.data),
                static_cast<const __nv_bfloat16*>(post_weight.data),
                static_cast<const __nv_bfloat16*>(next_weight.data), epsilon, output_scale,
                static_cast<__nv_bfloat16*>(residual_out.data),
                static_cast<__nv_bfloat16*>(normalized_out.data), d, m);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
