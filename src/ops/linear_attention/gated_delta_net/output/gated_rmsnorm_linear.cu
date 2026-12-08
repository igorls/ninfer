#include "ninfer/ops/gated_rmsnorm_linear.h"

#include "core/layout.h"
#include "core/pdl.cuh"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/rmsnorm.h"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/quant/fp8.cuh"
#include "ops/linear/kernels/fp8/fp8_a8_plan.h"
#include "ops/linear/kernels/fp8/fp8_instances.cuh"
#include "ops/linear/kernels/fp8/fp8_template_launch.cuh"
#include "ops/normalization/rmsnorm/kernel/epilogue.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

using detail::rmsnorm::Epilogue;
using detail::rmsnorm::apply_epilogue;

inline constexpr int kGdnHeadDim = 128;
inline constexpr int kGdnHeads   = 32;
inline constexpr int kGdnK       = kGdnHeadDim * kGdnHeads; // 4096
inline constexpr int kGdnN       = 2048;
inline constexpr int kDecodeMaxM    = 3;
inline constexpr int kA16SlicedMaxM = 48;

bool valid_gate(GatedRmsNormGate g) {
    return g == GatedRmsNormGate::SiLU || g == GatedRmsNormGate::Sigmoid;
}

bool is_fp8_row(QType qtype) {
    return qtype == QType::FP8_E4M3FN_ROW_BF16 || qtype == QType::FP8_E4M3FN_ROW_FP32;
}

bool is_fused_gdn_fp8(QType qtype, std::int32_t n, std::int32_t k, std::int32_t head_dim) {
    return is_fp8_row(qtype) && n == kGdnN && k == kGdnK && head_dim == kGdnHeadDim;
}

template <class Scale>
__device__ __forceinline__ float decode_row_scale(const Scale* scales, int row) {
    if constexpr (std::is_same_v<Scale, __nv_bfloat16>)
        return __bfloat162float(scales[row]);
    else
        return scales[row];
}

// Dedicated M=1 single-kernel fused gated RMSNorm + FP8 [2048, 4096] output projection:
// 512 CTAs x 256 threads (4 rows/CTA x 2 K-split warps/row) fills all 188 PRO 6000 / 170 5090 SMs
// without a tail-wave cliff, stages all 32 heads in 8 KiB SMEM with 1 barrier (down from 7),
// and streams FP8 weights with 128-bit uint4 loads (4 loads/warp).
template <Epilogue Gate, class Scale>
__global__ __launch_bounds__(256, 4) void fused_gated_rmsnorm_fp8_m1_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ norm_weight,
    const __nv_bfloat16* __restrict__ gate, float eps,
    const std::uint8_t* __restrict__ weight_codes, const Scale* __restrict__ row_scales,
    __nv_bfloat16* __restrict__ out) {
    constexpr int kWarps        = 8;
    constexpr int kRowsPerCta   = 4;
    constexpr int kHeadsPerWarp = kGdnHeads / kWarps; // 4

    __shared__ __align__(16) __nv_bfloat16 act_smem[kGdnK];
    __shared__ float partial_sum[kRowsPerCta];

    const int tid  = static_cast<int>(threadIdx.x);
    if (tid == 0) pdl::trigger_dependents();
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const auto gain_vec = common::load_vec<uint2>(norm_weight + lane * 4);
    const auto* w_gain  = reinterpret_cast<const __nv_bfloat16*>(&gain_vec);
    float w_f32[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w_f32[i] = __bfloat162float(w_gain[i]);

    // Phase 1: compute all 32 gated-RMSNorm heads in one pass (1 barrier total).
#pragma unroll
    for (int h_it = 0; h_it < kHeadsPerWarp; ++h_it) {
        const int head = h_it * kWarps + warp;
        const int feat = head * kGdnHeadDim + lane * 4;
        const uint2 xp = common::load_ldg<uint2>(x + feat);
        const uint2 zp = common::load_ldg<uint2>(gate + feat);
        const auto* xv = reinterpret_cast<const __nv_bfloat16*>(&xp);
        const auto* zv = reinterpret_cast<const __nv_bfloat16*>(&zp);

        float xf[4];
        float sq = 0.0F;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            xf[i] = __bfloat162float(xv[i]);
            sq    = fmaf(xf[i], xf[i], sq);
        }
        const float inv = rsqrtf(common::warp_sum(sq) * (1.0F / 128.0F) + eps);
        __nv_bfloat16 out_vals[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float g = __bfloat162float(zv[i]);
            out_vals[i]   = __float2bfloat16_rn(apply_epilogue<Gate>(xf[i], inv, w_f32[i], g));
        }
        common::store_vec(act_smem + feat, *reinterpret_cast<const uint2*>(out_vals));
    }
    __syncthreads();

    // Phase 2: 2 K-split warps per row stream 2048 FP8 codes each via 4 x 128-bit uint4 loads.
    const int row_local = warp >> 1;
    const int k_half    = warp & 1;
    const int row       = static_cast<int>(blockIdx.x) * kRowsPerCta + row_local;
    const auto* w_row   = weight_codes + std::int64_t(row) * kGdnK + k_half * (kGdnK / 2);
    const auto* a_half  = act_smem + k_half * (kGdnK / 2);

    float acc0 = 0.0F;
    float acc1 = 0.0F;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int k       = step * 512 + lane * 16;
        const uint4 codes = common::streaming_load(reinterpret_cast<const uint4*>(w_row + k));
        const uint4 a_lo  = *reinterpret_cast<const uint4*>(a_half + k);
        const uint4 a_hi  = *reinterpret_cast<const uint4*>(a_half + k + 8);
        const unsigned cw[4]{codes.x, codes.y, codes.z, codes.w};
        const unsigned aw[8]{a_lo.x, a_lo.y, a_lo.z, a_lo.w, a_hi.x, a_hi.y, a_hi.z, a_hi.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned lo_w = common::fp8_e4m3x2_to_bf16x2_bits(cw[i] & 0xffffu);
            const unsigned hi_w = common::fp8_e4m3x2_to_bf16x2_bits(cw[i] >> 16);
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)
            asm("{ .reg .b16 w0, w1, x0, x1;\n"
                "  mov.b32 {w0,w1}, %2; mov.b32 {x0,x1}, %3;\n"
                "  fma.rn.f32.bf16 %0, w0, x0, %0;\n"
                "  fma.rn.f32.bf16 %1, w1, x1, %1; }"
                : "+f"(acc0), "+f"(acc1)
                : "r"(lo_w), "r"(aw[i * 2]));
            asm("{ .reg .b16 w0, w1, x0, x1;\n"
                "  mov.b32 {w0,w1}, %2; mov.b32 {x0,x1}, %3;\n"
                "  fma.rn.f32.bf16 %0, w0, x0, %0;\n"
                "  fma.rn.f32.bf16 %1, w1, x1, %1; }"
                : "+f"(acc0), "+f"(acc1)
                : "r"(hi_w), "r"(aw[i * 2 + 1]));
#else
            const float2 wf0 = common::bf16x2_bits_to_float2(lo_w);
            const float2 wf1 = common::bf16x2_bits_to_float2(hi_w);
            const float2 av0 = common::bf16x2_bits_to_float2(aw[i * 2]);
            const float2 av1 = common::bf16x2_bits_to_float2(aw[i * 2 + 1]);
            acc0             = fmaf(wf0.x, av0.x, acc0);
            acc1             = fmaf(wf0.y, av0.y, acc1);
            acc0             = fmaf(wf1.x, av1.x, acc0);
            acc1             = fmaf(wf1.y, av1.y, acc1);
#endif
        }
    }
    const float sum = common::warp_sum(acc0 + acc1);
    if (k_half == 1 && lane == 0) partial_sum[row_local] = sum;
    __syncthreads();
    if (k_half == 0 && lane == 0) {
        const float r_scale = decode_row_scale(row_scales, row);
        out[row]            = __float2bfloat16_rn((sum + partial_sum[row_local]) * r_scale);
    }
}

// Single-kernel fused gated RMSNorm + FP8 [2048, 4096] output projection for M=2..8.
// Uses 128-bit uint4 FP8 weight loads and 1-group (M<=4, 1 barrier) / 2-group (M=8, 3 barriers)
// SMEM staging.
template <Epilogue Gate, class Scale, int Columns>
__global__ __launch_bounds__(256, 2) void fused_gated_rmsnorm_fp8_decode_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ norm_weight,
    const __nv_bfloat16* __restrict__ gate, float eps,
    const std::uint8_t* __restrict__ weight_codes, const Scale* __restrict__ row_scales,
    __nv_bfloat16* __restrict__ out, int columns) {
    constexpr int kWarps        = 8;
    constexpr int kGroups       = Columns <= 4 ? 1 : 2;
    constexpr int kGroupHeads   = kGdnHeads / kGroups; // 32 (M<=4) or 16 (M=8)
    constexpr int kGroupK       = kGroupHeads * kGdnHeadDim;
    constexpr int kHeadsPerWarp = kGroupHeads / kWarps;
    constexpr int kSteps        = kGroupK / 512;

    __shared__ __align__(16) __nv_bfloat16 act_smem[Columns][kGroupK];

    const int tid  = static_cast<int>(threadIdx.x);
    if (tid == 0) pdl::trigger_dependents();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * kWarps + warp;

    const auto gain_vec = common::load_vec<uint2>(norm_weight + lane * 4);
    const auto* w_gain  = reinterpret_cast<const __nv_bfloat16*>(&gain_vec);
    float w_f32[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w_f32[i] = __bfloat162float(w_gain[i]);

    const auto* w_row   = weight_codes + std::int64_t(row) * kGdnK;
    const float r_scale = decode_row_scale(row_scales, row);

    float acc[Columns]{};

#pragma unroll
    for (int grp = 0; grp < kGroups; ++grp) {
#pragma unroll
        for (int h_it = 0; h_it < kHeadsPerWarp; ++h_it) {
            const int local_head = h_it * kWarps + warp;
            const int head       = grp * kGroupHeads + local_head;
            const int feat       = head * kGdnHeadDim + lane * 4;
#pragma unroll
            for (int t = 0; t < Columns; ++t) {
                if (t < columns) {
                    const std::int64_t base = std::int64_t(t) * kGdnK + feat;
                    const uint2 xp          = common::load_ldg<uint2>(x + base);
                    const uint2 zp          = common::load_ldg<uint2>(gate + base);
                    const auto* xv          = reinterpret_cast<const __nv_bfloat16*>(&xp);
                    const auto* zv          = reinterpret_cast<const __nv_bfloat16*>(&zp);

                    float xf[4];
                    float sq = 0.0F;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        xf[i] = __bfloat162float(xv[i]);
                        sq    = fmaf(xf[i], xf[i], sq);
                    }
                    const float inv = rsqrtf(common::warp_sum(sq) * (1.0F / 128.0F) + eps);
                    __nv_bfloat16 out_vals[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float g = __bfloat162float(zv[i]);
                        out_vals[i] =
                            __float2bfloat16_rn(apply_epilogue<Gate>(xf[i], inv, w_f32[i], g));
                    }
                    common::store_vec(act_smem[t] + local_head * kGdnHeadDim + lane * 4,
                                      *reinterpret_cast<const uint2*>(out_vals));
                }
            }
        }
        __syncthreads();

        const int k_base = grp * kGroupK;
#pragma unroll
        for (int step = 0; step < kSteps; ++step) {
            const int local_k = step * 512 + lane * 16;
            const uint4 codes =
                common::streaming_load(reinterpret_cast<const uint4*>(w_row + k_base + local_k));
            const unsigned cw[4]{codes.x, codes.y, codes.z, codes.w};
            unsigned wb[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                wb[i * 2]     = common::fp8_e4m3x2_to_bf16x2_bits(cw[i] & 0xffffu);
                wb[i * 2 + 1] = common::fp8_e4m3x2_to_bf16x2_bits(cw[i] >> 16);
            }
#pragma unroll
            for (int t = 0; t < Columns; ++t) {
                if (t < columns) {
                    const uint4 a_lo = *reinterpret_cast<const uint4*>(act_smem[t] + local_k);
                    const uint4 a_hi = *reinterpret_cast<const uint4*>(act_smem[t] + local_k + 8);
                    const unsigned aw[8]{a_lo.x, a_lo.y, a_lo.z, a_lo.w,
                                         a_hi.x, a_hi.y, a_hi.z, a_hi.w};
                    float a = acc[t];
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)
                        asm("{ .reg .b16 w0, w1, x0, x1;\n"
                            "  mov.b32 {w0,w1}, %1; mov.b32 {x0,x1}, %2;\n"
                            "  fma.rn.f32.bf16 %0, w0, x0, %0;\n"
                            "  fma.rn.f32.bf16 %0, w1, x1, %0; }"
                            : "+f"(a)
                            : "r"(wb[p]), "r"(aw[p]));
#else
                        const float2 wf = common::bf16x2_bits_to_float2(wb[p]);
                        const float2 av = common::bf16x2_bits_to_float2(aw[p]);
                        a               = fmaf(wf.x, av.x, a);
                        a               = fmaf(wf.y, av.y, a);
#endif
                    }
                    acc[t] = a;
                }
            }
        }
        if constexpr (kGroups > 1) {
            if (grp + 1 < kGroups) __syncthreads();
        }
    }

#pragma unroll
    for (int t = 0; t < Columns; ++t) {
        const float sum = common::warp_sum(acc[t]);
        if (lane == 0 && t < columns) {
            out[std::int64_t(t) * kGdnN + row] = __float2bfloat16_rn(sum * r_scale);
        }
    }
}

__device__ float token_max_8warps(float value, float* maxima) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    value          = common::warp_max(value);
    if (lane == 0) maxima[warp] = value;
    __syncthreads();
    return common::warp_max(lane < 8 ? maxima[lane] : 0.0F);
}

template <Epilogue Gate, bool Rescale>
__device__ float compute_gated_heads(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                     const __nv_bfloat16* gate, float eps,
                                     float (&values)[4][4]) {
    constexpr int kWarps = 8;
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int pair0      = lane;
    const int pair1      = lane + 32;
    const auto base      = std::int64_t(blockIdx.x) * kGdnK;
    const auto* w2       = reinterpret_cast<const __nv_bfloat162*>(weight);
    const float2 w0      = __bfloat1622float2(w2[pair0]);
    const float2 w1      = __bfloat1622float2(w2[pair1]);
    float maximum        = 0.0F;
#pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
        const int head           = slot * kWarps + warp;
        const std::int64_t hbase = base + std::int64_t(head) * kGdnHeadDim;
        const auto* x2           = reinterpret_cast<const __nv_bfloat162*>(x + hbase);
        const auto* z2           = reinterpret_cast<const __nv_bfloat162*>(gate + hbase);
        const float2 x0          = __bfloat1622float2(x2[pair0]);
        const float2 x1          = __bfloat1622float2(x2[pair1]);
        float sum                = x0.x * x0.x + x0.y * x0.y;
        if constexpr (Gate == Epilogue::SiluGated) {
            sum += x1.x * x1.x + x1.y * x1.y;
        } else {
            sum = sum + x1.x * x1.x + x1.y * x1.y;
        }
        sum       = common::warp_reduce_sum(sum);
        float inv = lane == 0 ? rsqrtf(sum * (1.0F / 128.0F) + eps) : 0.0F;
        inv       = __shfl_sync(common::kFullWarpMask, inv, 0);

        const float2 z0 = __bfloat1622float2(z2[pair0]);
        const float2 z1 = __bfloat1622float2(z2[pair1]);
        const __nv_bfloat162 p0 =
            __floats2bfloat162_rn(apply_epilogue<Gate>(x0.x, inv, w0.x, z0.x),
                                  apply_epilogue<Gate>(x0.y, inv, w0.y, z0.y));
        const __nv_bfloat162 p1 =
            __floats2bfloat162_rn(apply_epilogue<Gate>(x1.x, inv, w1.x, z1.x),
                                  apply_epilogue<Gate>(x1.y, inv, w1.y, z1.y));
        const float2 r0 = __bfloat1622float2(p0);
        const float2 r1 = __bfloat1622float2(p1);
        const float raw[4]{r0.x, r0.y, r1.x, r1.y};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float val = Rescale ? (raw[i] * 0x1p64F) : raw[i];
            values[slot][i] = val;
            maximum         = fmaxf(maximum, fabsf(val));
        }
    }
    return maximum;
}

// Direct per-head gated RMSNorm (rounded to BF16 to match the unfused semantic boundary) ->
// per-token FP8 E4M3 A8 quantization (zero BF16 DRAM intermediate).
template <Epilogue Gate>
__global__ __launch_bounds__(256) void gated_rmsnorm_fp8_a8_quantize_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ gate, float eps, std::uint8_t* __restrict__ codes,
    float* __restrict__ scales) {
    constexpr int kWarps = 8;
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const auto base      = std::int64_t(blockIdx.x) * kGdnK;
    __shared__ float maxima[kWarps];
    float values[4][4];
    const float maximum =
        token_max_8warps(compute_gated_heads<Gate, false>(x, weight, gate, eps, values), maxima);
    float scale = maximum / 448.0F;
    float inv   = scale > 0.0F ? 1.0F / scale : 0.0F;
    if (isinf(inv)) {
        __syncthreads();
        const float lifted =
            token_max_8warps(compute_gated_heads<Gate, true>(x, weight, gate, eps, values), maxima);
        scale = (lifted / 448.0F) * 0x1p-64F;
        inv   = scale > 0.0F ? 1.0F / (scale * 0x1p64F) : 0.0F;
    }
    if (threadIdx.x == 0) scales[blockIdx.x] = scale;
#pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
        const int head     = slot * kWarps + warp;
        const auto* v      = values[slot];
        auto* out_pairs    = reinterpret_cast<std::uint16_t*>(
            codes + base + std::int64_t(head) * kGdnHeadDim);
        out_pairs[lane]      = __nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv, v[1] * inv),
                                                       __NV_SATFINITE, __NV_E4M3);
        out_pairs[lane + 32] = __nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv, v[3] * inv),
                                                       __NV_SATFINITE, __NV_E4M3);
    }
}

// Fast 1-warp-per-head BF16 gated RMSNorm for M=4..48: zero SMEM, zero barriers, feeds exact A16
// Tensor Core sliced-K MMA (matching n2048_k4096.cu's A8 crossover at M>48 and
// rmsnorm_d128_bf16x2_kernel's exact pair reduction order).
template <Epilogue Gate>
__global__ __launch_bounds__(128, 4) void gated_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ norm_weight,
    const __nv_bfloat16* __restrict__ gate, float eps, __nv_bfloat16* __restrict__ out) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) pdl::trigger_dependents();
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int head  = static_cast<int>(blockIdx.x) * 4 + warp;
    const int token = static_cast<int>(blockIdx.y);
    const std::int64_t hbase = std::int64_t(token) * kGdnK + std::int64_t(head) * kGdnHeadDim;
    const int pair0          = lane;
    const int pair1          = lane + 32;

    const auto* x2 = reinterpret_cast<const __nv_bfloat162*>(x + hbase);
    const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(norm_weight);
    const auto* z2 = reinterpret_cast<const __nv_bfloat162*>(gate + hbase);
    auto* out2     = reinterpret_cast<__nv_bfloat162*>(out + hbase);

    const float2 x0 = __bfloat1622float2(x2[pair0]);
    const float2 x1 = __bfloat1622float2(x2[pair1]);
    float sum       = x0.x * x0.x + x0.y * x0.y;
    if constexpr (Gate == Epilogue::SiluGated) {
        sum += x1.x * x1.x + x1.y * x1.y;
    } else {
        sum = sum + x1.x * x1.x + x1.y * x1.y;
    }
    sum       = common::warp_reduce_sum(sum);
    float inv = lane == 0 ? rsqrtf(sum * (1.0F / 128.0F) + eps) : 0.0F;
    inv       = __shfl_sync(common::kFullWarpMask, inv, 0);

    const float2 w0 = __bfloat1622float2(w2[pair0]);
    const float2 w1 = __bfloat1622float2(w2[pair1]);
    const float2 z0 = __bfloat1622float2(z2[pair0]);
    const float2 z1 = __bfloat1622float2(z2[pair1]);
    out2[pair0] = __floats2bfloat162_rn(apply_epilogue<Gate>(x0.x, inv, w0.x, z0.x),
                                        apply_epilogue<Gate>(x0.y, inv, w0.y, z0.y));
    out2[pair1] = __floats2bfloat162_rn(apply_epilogue<Gate>(x1.x, inv, w1.x, z1.x),
                                        apply_epilogue<Gate>(x1.y, inv, w1.y, z1.y));
}

template <Epilogue Gate, class Scale>
void launch_a16_sliced_m4_48(const Tensor& x, const Tensor& norm_weight, const Tensor& gate,
                             float eps, const Weight& weight, const Tensor& normalized, Tensor& out,
                             cudaStream_t stream) {
    using namespace detail;
    using SlicedM8  = Fp8ScheduleInstance<Fp8SlicedInstance<8, 8, 2>, kGdnK>;
    using SlicedM16 = Fp8ScheduleInstance<Fp8SlicedInstance<16, 8, 2>, kGdnK>;
    using SlicedM32 = Fp8ScheduleInstance<Fp8SlicedInstance<32, 8, 2>, kGdnK>;
    using SlicedM48 = Fp8ScheduleInstance<Fp8SlicedInstance<48, 4, 2>, kGdnK>;
    const int tokens = x.ne[2];
    gated_rmsnorm_bf16_kernel<Gate><<<dim3(kGdnHeads / 4, tokens), 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const __nv_bfloat16*>(norm_weight.data),
        static_cast<const __nv_bfloat16*>(gate.data), eps,
        static_cast<__nv_bfloat16*>(normalized.data));
    CUDA_CHECK(cudaGetLastError());
    const auto op = fp8_a16_operands<Scale>(normalized, weight);
    const LinearBf16Output dst{static_cast<__nv_bfloat16*>(out.data), kGdnN};
    if (tokens <= 8) {
        launch_fp8_a16_sliced_k_mma<SlicedM8>(op, dst, LinearIdentityEpilogue{}, stream);
    } else if (tokens <= 16) {
        launch_fp8_a16_sliced_k_mma<SlicedM16>(op, dst, LinearIdentityEpilogue{}, stream);
    } else if (tokens <= 32) {
        launch_fp8_a16_sliced_k_mma<SlicedM32>(op, dst, LinearIdentityEpilogue{}, stream);
    } else {
        launch_fp8_a16_sliced_k_mma<SlicedM48>(op, dst, LinearIdentityEpilogue{}, stream);
    }
}

template <class Schedule, class Tag>
struct GdnOutSchedule : Schedule {};
struct GdnOutBf16Tag {};
struct GdnOutFp32Tag {};

template <class Scale, class Tag>
void launch_prequantized_a8(const Weight& weight, Tensor& out, detail::Fp8A8Workspace scratch,
                            int tokens, cudaStream_t stream) {
    using namespace detail;
    using T64R16 = GdnOutSchedule<
        Fp8A8MmaSchedule<64, 16, 128, 2, 2, 3, 2, Cache::cg, Cache::cg,
                         Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>,
        Tag>;
    using T64      = GdnOutSchedule<Fp8A8T64R64K128, Tag>;
    using Tma64    = GdnOutSchedule<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>, Tag>;
    using TmaMid   = GdnOutSchedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1>, Tag>;
    using TmaBulk  = GdnOutSchedule<Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1>, Tag>;
    const auto op  = fp8_a8_operands<Scale>(weight, scratch, tokens);
    const LinearBf16Output dst{static_cast<__nv_bfloat16*>(out.data), kGdnN};
    if (tokens <= 64) {
        launch_fp8_a8_mma<Fp8ScheduleInstance<T64R16, kGdnK>>(op, dst, LinearIdentityEpilogue{},
                                                              stream);
    } else if (tokens <= 128) {
        launch_fp8_a8_mma<Fp8ScheduleInstance<T64, kGdnK>>(op, dst, LinearIdentityEpilogue{},
                                                           stream);
    } else if (tokens <= 640) {
        launch_fp8_a8_tma_mma<Fp8ScheduleInstance<Tma64, kGdnK>>(op, dst, LinearIdentityEpilogue{},
                                                                 stream, nullptr);
    } else if (tokens <= 1536) {
        launch_fp8_a8_tma_mma<Fp8ScheduleInstance<TmaMid, kGdnK>>(op, dst, LinearIdentityEpilogue{},
                                                                  stream, nullptr);
    } else {
        launch_fp8_a8_tma_mma<Fp8ScheduleInstance<TmaBulk, kGdnK>>(
            op, dst, LinearIdentityEpilogue{}, stream, nullptr);
    }
}

template <Epilogue Gate, class Scale, int Columns>
void launch_fused_decode_cols(const Tensor& x, const Tensor& norm_weight, const Tensor& gate,
                              float eps, const Weight& weight, Tensor& out, int tokens,
                              cudaStream_t stream) {
    fused_gated_rmsnorm_fp8_decode_kernel<Gate, Scale, Columns><<<kGdnN / 8, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const __nv_bfloat16*>(norm_weight.data),
        static_cast<const __nv_bfloat16*>(gate.data), eps,
        static_cast<const std::uint8_t*>(weight.qdata), static_cast<const Scale*>(weight.scales),
        static_cast<__nv_bfloat16*>(out.data), tokens);
    CUDA_CHECK(cudaGetLastError());
}

template <Epilogue Gate, class Scale>
void launch_fused_decode(const Tensor& x, const Tensor& norm_weight, const Tensor& gate, float eps,
                         const Weight& weight, Tensor& out, cudaStream_t stream) {
    const int tokens = x.ne[2];
    if (tokens == 1) {
        fused_gated_rmsnorm_fp8_m1_kernel<Gate, Scale><<<kGdnN / 4, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(norm_weight.data),
            static_cast<const __nv_bfloat16*>(gate.data), eps,
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const Scale*>(weight.scales), static_cast<__nv_bfloat16*>(out.data));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (tokens == 2)
        return launch_fused_decode_cols<Gate, Scale, 2>(x, norm_weight, gate, eps, weight, out,
                                                        tokens, stream);
    launch_fused_decode_cols<Gate, Scale, 4>(x, norm_weight, gate, eps, weight, out, tokens,
                                             stream);
}

} // namespace

std::size_t gated_rmsnorm_linear_workspace_capacity_bytes(
    QType qtype, std::int32_t output_rows, std::int32_t input_rows, std::int32_t head_dim,
    LinearPolicy policy, std::int32_t min_tokens, std::int32_t max_tokens) {
    if (!valid_linear_policy(policy))
        throw std::invalid_argument("gated_rmsnorm_linear: unsupported policy");
    if (min_tokens <= 0 || max_tokens < min_tokens)
        throw std::invalid_argument("gated_rmsnorm_linear: invalid token interval");
    if (head_dim <= 0 || input_rows <= 0 || output_rows <= 0 || (input_rows % head_dim) != 0)
        throw std::invalid_argument("gated_rmsnorm_linear: invalid geometry");

    if (is_fused_gdn_fp8(qtype, output_rows, input_rows, head_dim)) {
        if (max_tokens <= kDecodeMaxM) return 0;
        std::size_t sliced_bytes = 0;
        if (min_tokens <= kA16SlicedMaxM) {
            WorkspaceLayoutBuilder sliced_layout;
            (void)sliced_layout.alloc(DType::BF16,
                                      {input_rows, std::min(max_tokens, kA16SlicedMaxM)}, 256);
            sliced_bytes = sliced_layout.peak_bytes(1);
            if (max_tokens <= kA16SlicedMaxM) return sliced_bytes;
        }
        if (allows_a8(policy)) {
            return std::max(sliced_bytes,
                            detail::fp8_a8_workspace_capacity_bytes(max_tokens, input_rows, 0));
        }
    }

    const std::size_t linear_bytes = linear_workspace_capacity_bytes(
        qtype, output_rows, input_rows, policy, min_tokens, max_tokens);
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {input_rows, max_tokens}, 256);
    if (linear_bytes) (void)layout.alloc_bytes(linear_bytes, 256);
    return layout.peak_bytes(1);
}

void gated_rmsnorm_linear(const Tensor& x, const Tensor& norm_weight, const Tensor& gate, float eps,
                          GatedRmsNormGate gate_type, const Weight& weight, Tensor& out,
                          LinearPolicy policy, MemoryArena& workspace, CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "gated_rmsnorm_linear";
    if (!valid_gate(gate_type))
        throw std::invalid_argument("gated_rmsnorm_linear: unsupported gate type");
    if (!valid_linear_policy(policy))
        throw std::invalid_argument("gated_rmsnorm_linear: unsupported policy");
    if (!(eps > 0.0F && std::isfinite(eps)))
        throw std::invalid_argument("gated_rmsnorm_linear: epsilon must be positive and finite");
    if (workspace.device() != execution.device())
        throw std::invalid_argument("gated_rmsnorm_linear: workspace device mismatch");
    if (x.ne[0] <= 0 || x.ne[1] <= 0 || x.ne[2] <= 0 || x.ne[3] != 1)
        throw std::invalid_argument("gated_rmsnorm_linear: expected 3D [D,H,M] input");

    const std::int32_t head_dim = x.ne[0], heads = x.ne[1], tokens = x.ne[2];
    const auto k64 = std::int64_t(head_dim) * heads;
    if (k64 > std::numeric_limits<std::int32_t>::max() || k64 != weight.k || weight.n <= 0)
        throw std::invalid_argument("gated_rmsnorm_linear: input/weight K mismatch");
    const auto k = static_cast<std::int32_t>(k64);

    operand::tensor(x, DType::BF16, {head_dim, heads, tokens}, 16, op, "x", execution.device());
    operand::tensor(norm_weight, DType::BF16, {head_dim}, 16, op, "norm_weight",
                    execution.device());
    operand::tensor(gate, DType::BF16, {head_dim, heads, tokens}, 16, op, "gate",
                    execution.device());
    operand::tensor(out, DType::BF16, {weight.n, tokens}, 16, op, "out", execution.device());

    const auto out_range = operand::range(out, op);
    for (const Tensor* in : {&x, &norm_weight, &gate})
        operand::disjoint(operand::range(*in, op), out_range, op);

    if (is_fused_gdn_fp8(weight.qtype, weight.n, weight.k, head_dim)) {
        const auto fp8_meta = common::validate_fp8_weight(weight, op);
        operand::device(weight.device, execution.device(), op, "weight");
        const auto q_range = operand::range(weight.qdata, fp8_meta.code_plane_bytes, op);
        const auto s_range = operand::range(weight.scales, fp8_meta.scale_plane_bytes, op);
        operand::disjoint(q_range, out_range, op);
        operand::disjoint(s_range, out_range, op);

        // Regime 1: M=1..3 single-kernel fusion (zero workspace, zero intermediate DRAM traffic).
        if (tokens <= kDecodeMaxM) {
            if (weight.qtype == QType::FP8_E4M3FN_ROW_FP32) {
                if (gate_type == GatedRmsNormGate::SiLU)
                    launch_fused_decode<Epilogue::SiluGated, float>(x, norm_weight, gate, eps,
                                                                    weight, out,
                                                                    execution.stream());
                else
                    launch_fused_decode<Epilogue::SigmoidGated, float>(x, norm_weight, gate, eps,
                                                                       weight, out,
                                                                       execution.stream());
            } else {
                if (gate_type == GatedRmsNormGate::SiLU)
                    launch_fused_decode<Epilogue::SiluGated, __nv_bfloat16>(
                        x, norm_weight, gate, eps, weight, out, execution.stream());
                else
                    launch_fused_decode<Epilogue::SigmoidGated, __nv_bfloat16>(
                        x, norm_weight, gate, eps, weight, out, execution.stream());
            }
            return;
        }

        // Regime 1b: M=4..48 fast 1-warp/head BF16 norm -> exact A16 Tensor Core sliced-K MMA
        // (exact A16 under both AllowA8 and A16Only, matching n2048_k4096.cu's M>48 A8 threshold).
        if (tokens <= kA16SlicedMaxM) {
            auto scope       = workspace.scope();
            auto normalized  = workspace.alloc(DType::BF16, {kGdnK, tokens}, 256);
            const auto ws_r  = operand::range(normalized, op);
            operand::disjoint(ws_r, out_range, op);
            for (const Tensor* in : {&x, &norm_weight, &gate})
                operand::disjoint(ws_r, operand::range(*in, op), op);
            operand::disjoint(ws_r, q_range, op);
            operand::disjoint(ws_r, s_range, op);
            if (weight.qtype == QType::FP8_E4M3FN_ROW_FP32) {
                if (gate_type == GatedRmsNormGate::SiLU)
                    launch_a16_sliced_m4_48<Epilogue::SiluGated, float>(
                        x, norm_weight, gate, eps, weight, normalized, out, execution.stream());
                else
                    launch_a16_sliced_m4_48<Epilogue::SigmoidGated, float>(
                        x, norm_weight, gate, eps, weight, normalized, out, execution.stream());
            } else {
                if (gate_type == GatedRmsNormGate::SiLU)
                    launch_a16_sliced_m4_48<Epilogue::SiluGated, __nv_bfloat16>(
                        x, norm_weight, gate, eps, weight, normalized, out, execution.stream());
                else
                    launch_a16_sliced_m4_48<Epilogue::SigmoidGated, __nv_bfloat16>(
                        x, norm_weight, gate, eps, weight, normalized, out, execution.stream());
            }
            return;
        }

        // Regime 2: M>=49 with AllowA8 -> fused BF16-rounded gated_rmsnorm -> FP8 A8 quantize -> MMA/TMA.
        if (allows_a8(policy)) {
            auto scope       = workspace.scope();
            const auto before = workspace.used();
            const auto scratch =
                detail::allocate_fp8_a8_workspace(workspace, tokens, weight.k, 0);
            const auto used_bytes = workspace.used() - before;
            if (used_bytes) {
                const auto ws_range = operand::range(scratch.codes, used_bytes, op);
                operand::disjoint(ws_range, out_range, op);
                for (const Tensor* in : {&x, &norm_weight, &gate})
                    operand::disjoint(ws_range, operand::range(*in, op), op);
                operand::disjoint(ws_range, q_range, op);
                operand::disjoint(ws_range, s_range, op);
            }
            if (gate_type == GatedRmsNormGate::SiLU) {
                gated_rmsnorm_fp8_a8_quantize_kernel<Epilogue::SiluGated>
                    <<<tokens, 256, 0, execution.stream()>>>(
                        static_cast<const __nv_bfloat16*>(x.data),
                        static_cast<const __nv_bfloat16*>(norm_weight.data),
                        static_cast<const __nv_bfloat16*>(gate.data), eps, scratch.codes,
                        scratch.scales);
            } else {
                gated_rmsnorm_fp8_a8_quantize_kernel<Epilogue::SigmoidGated>
                    <<<tokens, 256, 0, execution.stream()>>>(
                        static_cast<const __nv_bfloat16*>(x.data),
                        static_cast<const __nv_bfloat16*>(norm_weight.data),
                        static_cast<const __nv_bfloat16*>(gate.data), eps, scratch.codes,
                        scratch.scales);
            }
            CUDA_CHECK(cudaGetLastError());
            if (weight.qtype == QType::FP8_E4M3FN_ROW_FP32)
                launch_prequantized_a8<float, GdnOutFp32Tag>(weight, out, scratch, tokens,
                                                             execution.stream());
            else
                launch_prequantized_a8<__nv_bfloat16, GdnOutBf16Tag>(weight, out, scratch, tokens,
                                                                     execution.stream());
            return;
        }
    }

    // Fallback: general shape/policy/format route via public gated_rmsnorm + linear.
    auto scope      = workspace.scope();
    auto normalized = workspace.alloc(DType::BF16, {head_dim, heads, tokens}, 256);
    if (gate_type == GatedRmsNormGate::SiLU)
        silu_gated_rmsnorm(x, norm_weight, gate, eps, normalized, execution);
    else
        sigmoid_gated_rmsnorm(x, norm_weight, gate, eps, normalized, execution);
    linear(normalized.view({k, tokens}), weight, out, policy, workspace, execution);
}

} // namespace ninfer::ops
