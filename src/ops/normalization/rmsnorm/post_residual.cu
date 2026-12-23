#include "ninfer/ops/residual_add_rmsnorm.h"
#include "ninfer/ops/rmsnorm.h"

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

namespace {

// Exact match to rmsnorm_d6656_kernel reduction tree (stride 128..32 + warp shfl_down 16..1)
// preserving BOTH intermediate BF16 rounding boundaries (post-norm output and updated residual).
// Uses 100% coalesced uint4 (16B) global loads/stores when 16B-aligned, staging the column in
// 13.3 KiB shared memory to preserve exact per-thread k=0..25 FP32 accumulation order with only
// 4 __syncthreads() (down from 11) and zero cross-T variation.
template <bool PostUnitOffset, bool NextUnitOffset>
__launch_bounds__(256) __global__ void post_rmsnorm_residual_add_d6656_vec_kernel(
    const uint4* __restrict__ residual, const uint4* __restrict__ branch,
    const uint4* __restrict__ post_weight, const uint4* __restrict__ next_weight, float post_eps,
    float next_eps, uint4* __restrict__ residual_out, uint4* __restrict__ normalized_out) {
    constexpr int width = 6656, threads = 256, count = width / threads;
    constexpr int vecs_per_row = width / 8; // 832
    const auto base_v          = static_cast<std::int64_t>(blockIdx.x) * vecs_per_row;
    const int t                = static_cast<int>(threadIdx.x);
    const int lane             = t & 31;

    __shared__ __align__(16) uint4 s_vecs[vecs_per_row];
    __shared__ float scratch1[threads];
    __shared__ float scratch2[threads];
    auto* s_bf16 = reinterpret_cast<const __nv_bfloat16*>(s_vecs);

#pragma unroll
    for (int i = t; i < vecs_per_row; i += threads) { s_vecs[i] = branch[base_v + i]; }
    __syncthreads();

    float sum1 = 0.F;
#pragma unroll
    for (int k = 0; k < count; ++k) {
        const float v = __bfloat162float(s_bf16[t + k * threads]);
        sum1 += v * v;
    }
    scratch1[t] = sum1;
    __syncthreads();

    // Every warp evaluates the exact 256-slot reduction tree (stride 128, 64, 32 + shfl_down 16..1)
    // locally so zero extra broadcast __syncthreads() is required.
    const float a0   = scratch1[lane] + scratch1[lane + 128];
    const float a1   = scratch1[lane + 32] + scratch1[lane + 160];
    const float a2   = scratch1[lane + 64] + scratch1[lane + 192];
    const float a3   = scratch1[lane + 96] + scratch1[lane + 224];
    float red1       = (a0 + a2) + (a1 + a3);
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        red1 += __shfl_down_sync(0xffffffffu, red1, stride);
    }
    const float inv1 = __shfl_sync(0xffffffffu, rsqrtf(red1 / float(width) + post_eps), 0);

    // After barrier 2, every warp finished reading s_vecs for sum1; each thread now owns
    // its exclusive uint4 slots i = t, t+256, t+512, t+768 for in-place s_vecs overwrite.
#pragma unroll
    for (int i = t; i < vecs_per_row; i += threads) {
        const uint4 b_raw = s_vecs[i];
        const uint4 p_raw = __ldg(post_weight + i);
        const uint4 r_raw = residual[base_v + i];
        const auto* bh2   = reinterpret_cast<const __nv_bfloat162*>(&b_raw);
        const auto* ph2   = reinterpret_cast<const __nv_bfloat162*>(&p_raw);
        const auto* rh2   = reinterpret_cast<const __nv_bfloat162*>(&r_raw);
        uint4 out_raw;
        auto* oh2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 bf = __bfloat1622float2(bh2[p]);
            const float2 pf = __bfloat1622float2(ph2[p]);
            const float2 rf = __bfloat1622float2(rh2[p]);
            const float g0  = PostUnitOffset ? (pf.x + 1.0f) : pf.x;
            const float g1  = PostUnitOffset ? (pf.y + 1.0f) : pf.y;
            const __nv_bfloat162 n1 =
                __floats2bfloat162_rn(bf.x * inv1 * g0, bf.y * inv1 * g1);
            const float2 n1f = __bfloat1622float2(n1);
            oh2[p]           = __floats2bfloat162_rn(rf.x + n1f.x, rf.y + n1f.y);
        }
        s_vecs[i]              = out_raw;
        residual_out[base_v + i] = out_raw;
    }
    __syncthreads();

    float sum2 = 0.F;
#pragma unroll
    for (int k = 0; k < count; ++k) {
        const float rf = __bfloat162float(s_bf16[t + k * threads]);
        sum2 += rf * rf;
    }
    scratch2[t] = sum2;
    __syncthreads();

    const float b0   = scratch2[lane] + scratch2[lane + 128];
    const float b1   = scratch2[lane + 32] + scratch2[lane + 160];
    const float b2   = scratch2[lane + 64] + scratch2[lane + 192];
    const float b3   = scratch2[lane + 96] + scratch2[lane + 224];
    float red2       = (b0 + b2) + (b1 + b3);
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        red2 += __shfl_down_sync(0xffffffffu, red2, stride);
    }
    const float inv2 = __shfl_sync(0xffffffffu, rsqrtf(red2 / float(width) + next_eps), 0);

#pragma unroll
    for (int i = t; i < vecs_per_row; i += threads) {
        const uint4 r_raw = s_vecs[i];
        const uint4 n_raw = __ldg(next_weight + i);
        const auto* rh2   = reinterpret_cast<const __nv_bfloat162*>(&r_raw);
        const auto* nh2   = reinterpret_cast<const __nv_bfloat162*>(&n_raw);
        uint4 out_raw;
        auto* oh2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 rf = __bfloat1622float2(rh2[p]);
            const float2 nf = __bfloat1622float2(nh2[p]);
            const float g0  = NextUnitOffset ? (nf.x + 1.0f) : nf.x;
            const float g1  = NextUnitOffset ? (nf.y + 1.0f) : nf.y;
            oh2[p]          = __floats2bfloat162_rn(rf.x * inv2 * g0, rf.y * inv2 * g1);
        }
        normalized_out[base_v + i] = out_raw;
    }
}

template <bool PostUnitOffset, bool NextUnitOffset>
__launch_bounds__(256) __global__
    void post_rmsnorm_residual_add_d6656_kernel(const __nv_bfloat16* __restrict__ residual,
                                                const __nv_bfloat16* __restrict__ branch,
                                                const __nv_bfloat16* __restrict__ post_weight,
                                                const __nv_bfloat16* __restrict__ next_weight,
                                                float post_eps, float next_eps,
                                                __nv_bfloat16* __restrict__ residual_out,
                                                __nv_bfloat16* __restrict__ normalized_out) {
    constexpr int width = 6656, threads = 256, count = width / threads;
    const auto base = static_cast<std::int64_t>(blockIdx.x) * width;
    const int t     = static_cast<int>(threadIdx.x);
    __nv_bfloat16 values[count], gains1[count], res_vals[count];
    float sum1 = 0.F;
#pragma unroll
    for (int k = 0; k < count; ++k) {
        const int i   = t + k * threads;
        values[k]     = branch[base + i];
        gains1[k]     = post_weight[i];
        const float v = __bfloat162float(values[k]);
        sum1 += v * v;
    }

    __shared__ float scratch[threads];
    scratch[t] = sum1;
    __syncthreads();
#pragma unroll
    for (int stride = threads / 2; stride >= 32; stride >>= 1) {
        if (t < stride) scratch[t] += scratch[t + stride];
        __syncthreads();
    }
    if (t < 32) {
        float value = scratch[t];
#pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1)
            value += __shfl_down_sync(0xffffffffu, value, stride);
        if (t == 0) scratch[0] = rsqrtf(value / float(width) + post_eps);
    }
    __syncthreads();
    const float inv1 = scratch[0];

    float sum2 = 0.F;
#pragma unroll
    for (int k = 0; k < count; ++k) {
        const int i     = t + k * threads;
        float g1        = __bfloat162float(gains1[k]);
        if constexpr (PostUnitOffset) g1 += 1.0f;
        const __nv_bfloat16 norm1 = __float2bfloat16_rn(__bfloat162float(values[k]) * inv1 * g1);
        const __nv_bfloat16 r_old = residual[base + i];
        const __nv_bfloat16 r_new =
            __float2bfloat16_rn(__bfloat162float(r_old) + __bfloat162float(norm1));
        res_vals[k]          = r_new;
        residual_out[base + i] = r_new;
        const float rf       = __bfloat162float(r_new);
        sum2 += rf * rf;
    }

    __syncthreads();
    scratch[t] = sum2;
    __syncthreads();
#pragma unroll
    for (int stride = threads / 2; stride >= 32; stride >>= 1) {
        if (t < stride) scratch[t] += scratch[t + stride];
        __syncthreads();
    }
    if (t < 32) {
        float value = scratch[t];
#pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1)
            value += __shfl_down_sync(0xffffffffu, value, stride);
        if (t == 0) scratch[0] = rsqrtf(value / float(width) + next_eps);
    }
    __syncthreads();
    const float inv2 = scratch[0];

#pragma unroll
    for (int k = 0; k < count; ++k) {
        const int i = t + k * threads;
        float g2    = __bfloat162float(next_weight[i]);
        if constexpr (NextUnitOffset) g2 += 1.0f;
        normalized_out[base + i] =
            __float2bfloat16_rn(__bfloat162float(res_vals[k]) * inv2 * g2);
    }
}

template <bool PostUnitOffset, bool NextUnitOffset>
__launch_bounds__(256) __global__ void post_rmsnorm_residual_add_rounded_generic_kernel(
    const __nv_bfloat16* residual, const __nv_bfloat16* branch, const __nv_bfloat16* post_weight,
    const __nv_bfloat16* next_weight, float post_eps, float next_eps, __nv_bfloat16* residual_out,
    __nv_bfloat16* normalized_out, std::int32_t d, std::int32_t columns) {
    const std::int32_t col = static_cast<std::int32_t>(blockIdx.x);
    if (col >= columns) { return; }
    const std::int64_t base = static_cast<std::int64_t>(col) * d;
    __shared__ float scratch[256];
    const int t = static_cast<int>(threadIdx.x);

    float sum1 = 0.F;
    for (std::int32_t i = t; i < d; i += 256) {
        const float v = __bfloat162float(branch[base + i]);
        sum1 += v * v;
    }
    scratch[t] = sum1;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (t < stride) scratch[t] += scratch[t + stride];
        __syncthreads();
    }
    const float inv1 = rsqrtf(scratch[0] / float(d) + post_eps);
    __syncthreads();

    float sum2 = 0.F;
    for (std::int32_t i = t; i < d; i += 256) {
        float g1 = __bfloat162float(post_weight[i]);
        if constexpr (PostUnitOffset) g1 += 1.0f;
        const __nv_bfloat16 norm1 =
            __float2bfloat16_rn(__bfloat162float(branch[base + i]) * inv1 * g1);
        const __nv_bfloat16 r_new = __float2bfloat16_rn(__bfloat162float(residual[base + i]) +
                                                        __bfloat162float(norm1));
        residual_out[base + i] = r_new;
        const float rf         = __bfloat162float(r_new);
        sum2 += rf * rf;
    }
    scratch[t] = sum2;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (t < stride) scratch[t] += scratch[t + stride];
        __syncthreads();
    }
    const float inv2 = rsqrtf(scratch[0] / float(d) + next_eps);
    __syncthreads();

    for (std::int32_t i = t; i < d; i += 256) {
        float g2 = __bfloat162float(next_weight[i]);
        if constexpr (NextUnitOffset) g2 += 1.0f;
        normalized_out[base + i] =
            __float2bfloat16_rn(__bfloat162float(residual_out[base + i]) * inv2 * g2);
    }
}

} // namespace

void post_rmsnorm_residual_add_rmsnorm(const Tensor& residual, const Tensor& branch,
                                       const Tensor& post_weight, float post_epsilon,
                                       bool post_unit_offset, const Tensor& next_weight,
                                       float next_epsilon, bool next_unit_offset,
                                       Tensor& residual_out, Tensor& normalized_out,
                                       CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "post_rmsnorm_residual_add_rmsnorm";
    const int d = residual.ne[0], m = residual.ne[1];
    if (d <= 0 || m < 0 || !(post_epsilon > 0.0f) || !std::isfinite(post_epsilon) ||
        !(next_epsilon > 0.0f) || !std::isfinite(next_epsilon)) {
        throw std::invalid_argument("post_rmsnorm_residual_add_rmsnorm: invalid extent or epsilon");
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
    const auto launch = [&]<bool PostOff, bool NextOff>() {
        if (d == 6656 && (alignment & 15u) == 0) {
            post_rmsnorm_residual_add_d6656_vec_kernel<PostOff, NextOff>
                <<<static_cast<unsigned>(m), 256, 0, stream>>>(
                    static_cast<const uint4*>(residual.data),
                    static_cast<const uint4*>(branch.data),
                    static_cast<const uint4*>(post_weight.data),
                    static_cast<const uint4*>(next_weight.data), post_epsilon, next_epsilon,
                    static_cast<uint4*>(residual_out.data),
                    static_cast<uint4*>(normalized_out.data));
        } else if (d == 6656) {
            post_rmsnorm_residual_add_d6656_kernel<PostOff, NextOff>
                <<<static_cast<unsigned>(m), 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(residual.data),
                    static_cast<const __nv_bfloat16*>(branch.data),
                    static_cast<const __nv_bfloat16*>(post_weight.data),
                    static_cast<const __nv_bfloat16*>(next_weight.data), post_epsilon, next_epsilon,
                    static_cast<__nv_bfloat16*>(residual_out.data),
                    static_cast<__nv_bfloat16*>(normalized_out.data));
        } else {
            post_rmsnorm_residual_add_rounded_generic_kernel<PostOff, NextOff>
                <<<static_cast<unsigned>(m), 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(residual.data),
                    static_cast<const __nv_bfloat16*>(branch.data),
                    static_cast<const __nv_bfloat16*>(post_weight.data),
                    static_cast<const __nv_bfloat16*>(next_weight.data), post_epsilon, next_epsilon,
                    static_cast<__nv_bfloat16*>(residual_out.data),
                    static_cast<__nv_bfloat16*>(normalized_out.data), d, m);
        }
    };
    if (post_unit_offset && next_unit_offset)
        launch.template operator()<true, true>();
    else if (post_unit_offset && !next_unit_offset)
        launch.template operator()<true, false>();
    else if (!post_unit_offset && next_unit_offset)
        launch.template operator()<false, true>();
    else
        launch.template operator()<false, false>();
    CUDA_CHECK(cudaGetLastError());
}

namespace {

constexpr int kD6656Width   = 6656;
constexpr int kD6656Threads = 832;
constexpr int kD6656Warps   = kD6656Threads / 32;
static_assert(kD6656Threads * 8 == kD6656Width, "D=6656 must map exactly to 832 threads x 8 BF16");
static_assert(kD6656Warps <= 32, "D=6656 warp count must fit in one warp-level reduction");

__device__ __forceinline__ void unpack_bf16_8(const uint4 packed, float (&out)[8]) {
    const auto* h2 = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(h2[j]);
        out[2 * j]     = f.x;
        out[2 * j + 1] = f.y;
    }
}

__device__ __forceinline__ uint4 pack_bf16_8(const float (&in)[8]) {
    uint4 packed;
    auto* h2 = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        h2[j] = __floats2bfloat162_rn(in[2 * j], in[2 * j + 1]);
    }
    return packed;
}

template <int FixedRank>
__device__ __forceinline__ void apply_d6656_subspace_fixed_rank(
    float (&yv)[8], const float* __restrict__ q_cols, const float* __restrict__ w_ptr,
    float req_scale, int base, int warp, int lane,
    float (&warp_dots)[kMaxSubspaceRank][kD6656Warps]) {
    float4 q0_reg[FixedRank];
    float4 q1_reg[FixedRank];
#pragma unroll
    for (int k = 0; k < FixedRank; ++k) {
        const float* qk = q_cols + std::int64_t(k) * kD6656Width + base;
        q0_reg[k]       = __ldg(reinterpret_cast<const float4*>(qk));
        q1_reg[k]       = __ldg(reinterpret_cast<const float4*>(qk + 4));
    }

    float acc[FixedRank];
#pragma unroll
    for (int k = 0; k < FixedRank; ++k) {
        const float4 q0 = q0_reg[k];
        const float4 q1 = q1_reg[k];
        float a         = fmaf(q0.x, yv[0], 0.0F);
        a               = fmaf(q0.y, yv[1], a);
        a               = fmaf(q0.z, yv[2], a);
        a               = fmaf(q0.w, yv[3], a);
        a               = fmaf(q1.x, yv[4], a);
        a               = fmaf(q1.y, yv[5], a);
        a               = fmaf(q1.z, yv[6], a);
        a               = fmaf(q1.w, yv[7], a);
        acc[k]          = a;
    }

#pragma unroll
    for (int k = 0; k < FixedRank; ++k) {
        const float sum = common::warp_reduce_sum(acc[k]);
        if (lane == 0) warp_dots[k][warp] = sum;
    }
    __syncthreads();

    float partial[FixedRank];
#pragma unroll
    for (int k = 0; k < FixedRank; ++k) {
        partial[k] = (lane < kD6656Warps) ? warp_dots[k][lane] : 0.0F;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int k = 0; k < FixedRank; ++k) {
            partial[k] += __shfl_xor_sync(common::kFullWarpMask, partial[k], offset);
        }
    }
#pragma unroll
    for (int k = 0; k < FixedRank; ++k) {
        const float ck = req_scale * __ldg(w_ptr + k) * partial[k];
        if (ck == 0.0F) continue;
        const float4 q0 = q0_reg[k];
        const float4 q1 = q1_reg[k];
        yv[0]           = fmaf(-ck, q0.x, yv[0]);
        yv[1]           = fmaf(-ck, q0.y, yv[1]);
        yv[2]           = fmaf(-ck, q0.z, yv[2]);
        yv[3]           = fmaf(-ck, q0.w, yv[3]);
        yv[4]           = fmaf(-ck, q1.x, yv[4]);
        yv[5]           = fmaf(-ck, q1.y, yv[5]);
        yv[6]           = fmaf(-ck, q1.z, yv[6]);
        yv[7]           = fmaf(-ck, q1.w, yv[7]);
    }
}

template <bool PostUnitOffset, bool NextUnitOffset>
__launch_bounds__(kD6656Threads, 1) __global__ void post_rmsnorm_residual_add_d6656_subspace_kernel(
    const __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ branch,
    const __nv_bfloat16* __restrict__ post_weight, const __nv_bfloat16* __restrict__ next_weight,
    float post_eps, float next_eps, __nv_bfloat16* __restrict__ residual_out,
    __nv_bfloat16* __restrict__ normalized_out, int columns, int tokens_per_row,
    const std::int32_t* __restrict__ token_to_row, SubspaceTarget target, std::uint32_t layer,
    const SubspaceOverlayDeviceSlot* __restrict__ device_slots,
    const RowOverlayBinding* __restrict__ row_bindings) {
    const int col = static_cast<int>(blockIdx.x);
    if (col >= columns) return;

    const int row               = token_to_row ? __ldg(token_to_row + col) : (col / tokens_per_row);
    const std::int32_t slot_idx = __ldg(&row_bindings[row].subspace_slot);
    const float req_scale       = __ldg(&row_bindings[row].subspace_scale);

    bool apply = (slot_idx >= 0 && slot_idx < static_cast<std::int32_t>(kMaxOverlaySlots) &&
                  req_scale != 0.0F);
    const SubspaceLayerDevice* layer_desc = nullptr;
    const float* w_ptr                    = nullptr;
    const float* d_ptr                    = nullptr;
    const float* q_cols                   = nullptr;
    int rank                              = 0;

    if (apply) {
        const SubspaceOverlayDeviceSlot* slot = device_slots + slot_idx;
        if (!__ldg(&slot->active) || layer >= __ldg(&slot->num_layers) ||
            static_cast<int>(__ldg(&slot->hidden_size)) != kD6656Width) {
            apply = false;
        } else {
            layer_desc = &slot->layers[layer];
            rank       = __ldg(&layer_desc->rank);
            q_cols     = layer_desc->q_cols;
            if (rank <= 0 || rank > static_cast<int>(kMaxSubspaceRank) || !q_cols) {
                apply = false;
            } else {
                const std::uint8_t has_attn   = __ldg(&layer_desc->has_attn);
                const std::uint8_t has_shared = __ldg(&layer_desc->has_shared);
                const std::uint8_t has_routed = __ldg(&layer_desc->has_routed);
                const std::uint8_t has_mask   = __ldg(&layer_desc->has_mask);
                switch (target) {
                case SubspaceTarget::AttnOut:
                    apply = (has_attn != 0) || (layer_desc->attn_row_norm_scale != nullptr);
                    w_ptr = has_attn ? layer_desc->w_attn : nullptr;
                    d_ptr = layer_desc->attn_row_norm_scale;
                    break;
                case SubspaceTarget::SharedMlp:
                    apply = (has_shared != 0) || (layer_desc->shared_mlp_row_norm_scale != nullptr);
                    w_ptr = has_shared ? layer_desc->w_shared_mlp : nullptr;
                    d_ptr = layer_desc->shared_mlp_row_norm_scale;
                    break;
                case SubspaceTarget::RoutedMlp:
                    apply = (has_routed != 0);
                    w_ptr = layer_desc->w_routed_mlp;
                    d_ptr = nullptr;
                    break;
                case SubspaceTarget::RoutedMlpUnmasked:
                    apply = (has_routed != 0) && (has_mask == 0);
                    w_ptr = layer_desc->w_routed_mlp;
                    d_ptr = nullptr;
                    break;
                }
            }
        }
    }

    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int base         = tid * 8;
    const std::int64_t off = std::int64_t(col) * kD6656Width + base;

    const uint4 b_raw = *reinterpret_cast<const uint4*>(branch + off);
    float yv[8];
    unpack_bf16_8(b_raw, yv);

    __shared__ float warp_dots[kMaxSubspaceRank][kD6656Warps];
    __shared__ float rms_dots[2][kD6656Warps];

    if (apply) {
        if (w_ptr != nullptr) {
            if (rank == 3) {
                apply_d6656_subspace_fixed_rank<3>(yv, q_cols, w_ptr, req_scale, base, warp, lane,
                                                   warp_dots);
            } else if (rank == 1) {
                apply_d6656_subspace_fixed_rank<1>(yv, q_cols, w_ptr, req_scale, base, warp, lane,
                                                   warp_dots);
            } else if (rank == 2) {
                apply_d6656_subspace_fixed_rank<2>(yv, q_cols, w_ptr, req_scale, base, warp, lane,
                                                   warp_dots);
            } else if (rank == 4) {
                apply_d6656_subspace_fixed_rank<4>(yv, q_cols, w_ptr, req_scale, base, warp, lane,
                                                   warp_dots);
            } else {
                for (int k = 0; k < rank; ++k) {
                    const float* qk = q_cols + std::int64_t(k) * kD6656Width + base;
                    const float4 q0 = __ldg(reinterpret_cast<const float4*>(qk));
                    const float4 q1 = __ldg(reinterpret_cast<const float4*>(qk + 4));
                    float a         = fmaf(q0.x, yv[0], 0.0F);
                    a               = fmaf(q0.y, yv[1], a);
                    a               = fmaf(q0.z, yv[2], a);
                    a               = fmaf(q0.w, yv[3], a);
                    a               = fmaf(q1.x, yv[4], a);
                    a               = fmaf(q1.y, yv[5], a);
                    a               = fmaf(q1.z, yv[6], a);
                    a               = fmaf(q1.w, yv[7], a);
                    const float sum = common::warp_reduce_sum(a);
                    if (lane == 0) warp_dots[k][warp] = sum;
                }
                __syncthreads();
                for (int k = 0; k < rank; ++k) {
                    const float partial = (lane < kD6656Warps) ? warp_dots[k][lane] : 0.0F;
                    const float total   = common::warp_sum(partial);
                    const float ck      = req_scale * __ldg(w_ptr + k) * total;
                    if (ck == 0.0F) continue;
                    const float* qk = q_cols + std::int64_t(k) * kD6656Width + base;
                    const float4 q0 = __ldg(reinterpret_cast<const float4*>(qk));
                    const float4 q1 = __ldg(reinterpret_cast<const float4*>(qk + 4));
                    yv[0]           = fmaf(-ck, q0.x, yv[0]);
                    yv[1]           = fmaf(-ck, q0.y, yv[1]);
                    yv[2]           = fmaf(-ck, q0.z, yv[2]);
                    yv[3]           = fmaf(-ck, q0.w, yv[3]);
                    yv[4]           = fmaf(-ck, q1.x, yv[4]);
                    yv[5]           = fmaf(-ck, q1.y, yv[5]);
                    yv[6]           = fmaf(-ck, q1.z, yv[6]);
                    yv[7]           = fmaf(-ck, q1.w, yv[7]);
                }
            }
        }
        if (d_ptr != nullptr) {
            const float4 d0 = __ldg(reinterpret_cast<const float4*>(d_ptr + base));
            const float4 d1 = __ldg(reinterpret_cast<const float4*>(d_ptr + base + 4));
            yv[0] *= fmaf(req_scale, d0.x - 1.0F, 1.0F);
            yv[1] *= fmaf(req_scale, d0.y - 1.0F, 1.0F);
            yv[2] *= fmaf(req_scale, d0.z - 1.0F, 1.0F);
            yv[3] *= fmaf(req_scale, d0.w - 1.0F, 1.0F);
            yv[4] *= fmaf(req_scale, d1.x - 1.0F, 1.0F);
            yv[5] *= fmaf(req_scale, d1.y - 1.0F, 1.0F);
            yv[6] *= fmaf(req_scale, d1.z - 1.0F, 1.0F);
            yv[7] *= fmaf(req_scale, d1.w - 1.0F, 1.0F);
        }
        // Preserve the exact BF16 semantic boundary between subspace_project and post_rmsnorm.
        unpack_bf16_8(pack_bf16_8(yv), yv);
    }

    // Load post_weight and residual in parallel with post-norm reduction.
    const uint4 pw_raw = __ldg(reinterpret_cast<const uint4*>(post_weight + base));
    const uint4 r_raw  = *reinterpret_cast<const uint4*>(residual + off);

    float sum1 = 0.0F;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum1 += yv[j] * yv[j];
    sum1 = common::warp_reduce_sum(sum1);
    if (lane == 0) rms_dots[0][warp] = sum1;
    __syncthreads();
    const float total1 = common::warp_sum((lane < kD6656Warps) ? rms_dots[0][lane] : 0.0F);
    const float inv1   = rsqrtf(total1 / static_cast<float>(kD6656Width) + post_eps);

    float pwf[8], rf[8];
    unpack_bf16_8(pw_raw, pwf);
    unpack_bf16_8(r_raw, rf);

    common::Bf16x8Bits rout_bits;
    float rnew_f[8];
    float sum2 = 0.0F;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float g0 = PostUnitOffset ? (pwf[2 * j] + 1.0F) : pwf[2 * j];
        const float g1 = PostUnitOffset ? (pwf[2 * j + 1] + 1.0F) : pwf[2 * j + 1];
        const __nv_bfloat162 norm1 =
            __floats2bfloat162_rn(yv[2 * j] * inv1 * g0, yv[2 * j + 1] * inv1 * g1);
        const float2 n1f = __bfloat1622float2(norm1);
        const __nv_bfloat162 rnew =
            __floats2bfloat162_rn(rf[2 * j] + n1f.x, rf[2 * j + 1] + n1f.y);
        rout_bits.pair[j] = rnew;
        const float2 rn   = __bfloat1622float2(rnew);
        rnew_f[2 * j]     = rn.x;
        rnew_f[2 * j + 1] = rn.y;
        sum2 += rn.x * rn.x + rn.y * rn.y;
    }
    *reinterpret_cast<uint4*>(residual_out + off) = rout_bits.raw;

    const uint4 nw_raw = __ldg(reinterpret_cast<const uint4*>(next_weight + base));
    sum2               = common::warp_reduce_sum(sum2);
    if (lane == 0) rms_dots[1][warp] = sum2;
    __syncthreads();
    const float total2 = common::warp_sum((lane < kD6656Warps) ? rms_dots[1][lane] : 0.0F);
    const float inv2   = rsqrtf(total2 / static_cast<float>(kD6656Width) + next_eps);

    float nwf[8];
    unpack_bf16_8(nw_raw, nwf);
    common::Bf16x8Bits nout_bits;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float g0 = NextUnitOffset ? (nwf[2 * j] + 1.0F) : nwf[2 * j];
        const float g1 = NextUnitOffset ? (nwf[2 * j + 1] + 1.0F) : nwf[2 * j + 1];
        nout_bits.pair[j] =
            __floats2bfloat162_rn(rnew_f[2 * j] * inv2 * g0, rnew_f[2 * j + 1] * inv2 * g1);
    }
    *reinterpret_cast<uint4*>(normalized_out + off) = nout_bits.raw;
}

} // namespace

void post_rmsnorm_residual_add_rmsnorm_subspace(
    const Tensor& residual, const Tensor& branch, const Tensor& post_weight, float post_epsilon,
    bool post_unit_offset, const Tensor& next_weight, float next_epsilon, bool next_unit_offset,
    Tensor& residual_out, Tensor& normalized_out, SubspaceTarget target, std::uint32_t layer,
    const SubspaceOverlayDeviceSlot* device_slots, const RowOverlayBinding* row_bindings,
    std::int32_t tokens_per_row, const std::int32_t* token_to_row, CudaExecutionView execution) {
    if (!device_slots || !row_bindings) {
        post_rmsnorm_residual_add_rmsnorm(residual, branch, post_weight, post_epsilon,
                                          post_unit_offset, next_weight, next_epsilon,
                                          next_unit_offset, residual_out, normalized_out,
                                          execution);
        return;
    }
    namespace operand        = common::operand;
    constexpr const char* op = "post_rmsnorm_residual_add_rmsnorm_subspace";
    const int d = residual.ne[0], m = residual.ne[1];
    if (d != kD6656Width || m < 0 || !(post_epsilon > 0.0f) || !std::isfinite(post_epsilon) ||
        !(next_epsilon > 0.0f) || !std::isfinite(next_epsilon)) {
        throw std::invalid_argument(
            "post_rmsnorm_residual_add_rmsnorm_subspace: requires D == 6656, valid M and epsilon");
    }
    if (!token_to_row && tokens_per_row <= 0) {
        throw std::invalid_argument(
            "post_rmsnorm_residual_add_rmsnorm_subspace: tokens_per_row must be positive");
    }

    for (const Tensor* t :
         std::array<const Tensor*, 6>{&residual, &branch, &post_weight, &next_weight, &residual_out,
                                      &normalized_out}) {
        const int cols = (t == &post_weight || t == &next_weight) ? 1 : m;
        operand::dtype(*t, DType::BF16, op, "operand must be BF16");
        operand::shape(*t, {d, cols, 1, 1}, op, "operand");
        if (m > 0) {
            operand::tensor(*t, DType::BF16, {d, cols}, 16, op, "operand", execution.device());
        }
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
    const auto launch = [&]<bool PostOff, bool NextOff>() {
        post_rmsnorm_residual_add_d6656_subspace_kernel<PostOff, NextOff>
            <<<static_cast<unsigned>(m), kD6656Threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(residual.data),
                static_cast<const __nv_bfloat16*>(branch.data),
                static_cast<const __nv_bfloat16*>(post_weight.data),
                static_cast<const __nv_bfloat16*>(next_weight.data), post_epsilon, next_epsilon,
                static_cast<__nv_bfloat16*>(residual_out.data),
                static_cast<__nv_bfloat16*>(normalized_out.data), m, tokens_per_row, token_to_row,
                target, layer, device_slots, row_bindings);
    };
    if (post_unit_offset && next_unit_offset)
        launch.template operator()<true, true>();
    else if (post_unit_offset && !next_unit_offset)
        launch.template operator()<true, false>();
    else if (!post_unit_offset && next_unit_offset)
        launch.template operator()<false, true>();
    else
        launch.template operator()<false, false>();
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_linear(const Tensor& x, const Tensor& norm_weight, float epsilon, bool unit_offset,
                    Tensor& norm_scratch, const Weight& weight, Tensor& out, LinearPolicy policy,
                    MemoryArena& workspace, CudaExecutionView execution) {
    rmsnorm(x, norm_weight, epsilon, unit_offset, norm_scratch, execution);
    linear(norm_scratch, weight, out, policy, workspace, execution);
}

void post_rmsnorm_residual_add_rmsnorm_linear(
    const Tensor& residual, const Tensor& branch, const Tensor& post_weight, float post_epsilon,
    bool post_unit_offset, const Tensor& next_weight, float next_epsilon, bool next_unit_offset,
    Tensor& residual_out, Tensor& norm_scratch, const Weight& weight, Tensor& out,
    LinearPolicy policy, MemoryArena& workspace, CudaExecutionView execution) {
    post_rmsnorm_residual_add_rmsnorm(residual, branch, post_weight, post_epsilon, post_unit_offset,
                                      next_weight, next_epsilon, next_unit_offset, residual_out,
                                      norm_scratch, execution);
    linear(norm_scratch, weight, out, policy, workspace, execution);
}

} // namespace ninfer::ops
