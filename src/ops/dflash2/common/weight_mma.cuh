#pragma once

#include "core/device.h"
#include "core/pdl.cuh"
#include "core/tensor.h"
#include "core/weight.h"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/quant/fp8.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::dflash2::detail {

enum class WeightKind : std::uint8_t {
    Bf16,
    Fp8RowBf16,
    Fp8RowFp32,
    Q8G32Fp16,
};

struct MatrixWeightView {
    WeightKind kind          = WeightKind::Bf16;
    const void* qdata        = nullptr;
    const void* scales       = nullptr;
    std::int32_t rows        = 0;
    std::int32_t cols        = 0;
    std::size_t qdata_bytes  = 0;
    std::size_t scales_bytes = 0;
};

inline MatrixWeightView validate_matrix_weight(const Weight& w, Device device, const char* op_name,
                                               const char* label) {
    if (w.device != device) {
        throw std::invalid_argument(std::string(op_name) + ": " + label + " on wrong device");
    }
    if (w.ndim != 2 || w.n <= 0 || w.k <= 0 || w.shape[0] != w.n || w.shape[1] != w.k ||
        w.shape[2] != 1 || w.shape[3] != 1 || w.padded_shape[0] != w.n ||
        w.padded_shape[1] != w.k || w.padded_shape[2] != 1 || w.padded_shape[3] != 1 ||
        w.qhigh != nullptr || w.high_plane_bytes != 0 || !common::operand::aligned(w.qdata, 16)) {
        throw std::invalid_argument(std::string(op_name) + ": invalid " + label + " geometry");
    }
    if ((w.k % 32) != 0) {
        throw std::invalid_argument(std::string(op_name) + ": " + label +
                                    " K must be a multiple of 32");
    }
    MatrixWeightView view{};
    view.qdata  = w.qdata;
    view.scales = w.scales;
    view.rows   = w.n;
    view.cols   = w.k;

    switch (w.qtype) {
    case QType::BF16:
        if (w.layout != QuantLayout::Contiguous || w.scales != nullptr) {
            throw std::invalid_argument(std::string(op_name) + ": invalid BF16 " + label);
        }
        view.kind        = WeightKind::Bf16;
        view.qdata_bytes = std::size_t(w.n) * std::size_t(w.k) * sizeof(__nv_bfloat16);
        break;
    case QType::FP8_E4M3FN_ROW_BF16:
        if (w.layout != QuantLayout::RowScale || w.scale_dtype != DType::BF16 ||
            w.scales == nullptr) {
            throw std::invalid_argument(std::string(op_name) + ": invalid FP8_ROW_BF16 " + label);
        }
        view.kind         = WeightKind::Fp8RowBf16;
        view.qdata_bytes  = std::size_t(w.n) * std::size_t(w.k);
        view.scales_bytes = std::size_t(w.n) * sizeof(__nv_bfloat16);
        break;
    case QType::FP8_E4M3FN_ROW_FP32:
        if (w.layout != QuantLayout::RowScaleFp32 || w.scale_dtype != DType::FP32 ||
            w.scales == nullptr) {
            throw std::invalid_argument(std::string(op_name) + ": invalid FP8_ROW_FP32 " + label);
        }
        view.kind         = WeightKind::Fp8RowFp32;
        view.qdata_bytes  = std::size_t(w.n) * std::size_t(w.k);
        view.scales_bytes = std::size_t(w.n) * sizeof(float);
        break;
    case QType::Q8_G32_FP16:
        if (w.layout != QuantLayout::RowSplit || w.scale_dtype != DType::FP16 || w.group != 32 ||
            w.group_size != 32 || !common::operand::aligned(w.scales, 4)) {
            throw std::invalid_argument(std::string(op_name) + ": invalid Q8_G32_FP16 " + label);
        }
        view.kind         = WeightKind::Q8G32Fp16;
        view.qdata_bytes  = std::size_t(w.n) * std::size_t(w.k);
        view.scales_bytes = std::size_t(w.n) * std::size_t(w.k / 32) * sizeof(__half);
        break;
    default:
        throw std::invalid_argument(std::string(op_name) + ": unsupported weight qtype for " +
                                    label);
    }
    if (w.payload_bytes < view.qdata_bytes + view.scales_bytes) {
        throw std::invalid_argument(std::string(op_name) + ": " + label + " payload too small");
    }
    return view;
}

#ifdef __CUDACC__

__device__ __forceinline__ uint2 streaming_load_u2(const void* ptr) {
    uint2 value;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                 : "=r"(value.x), "=r"(value.y)
                 : "l"(ptr));
    return value;
}

__device__ __forceinline__ std::uint32_t streaming_load_u32(const void* ptr) {
    std::uint32_t value;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(value) : "l"(ptr));
    return value;
}

__device__ __forceinline__ float2 load_fp16_scale_pair(const __half* ptr) {
    if ((reinterpret_cast<std::uintptr_t>(ptr) & 3u) == 0u) {
        const std::uint32_t bits = streaming_load_u32(ptr);
        return __half22float2(*reinterpret_cast<const __half2*>(&bits));
    }
    return make_float2(__half2float(__ldg(ptr)), __half2float(__ldg(ptr + 1)));
}

// ============================================================================
// High-bandwidth ZERO-BARRIER Direct-L1 Warp MMA Engine for Sliced-K (B=1..2)
//
// Processes 64 K-elements per step with:
//   - ZERO shared memory and ZERO __syncthreads() in the K-loop!
//   - Streaming cold-L2 weight loads (ld.global.cs.v4/v2) so activations stay 100% in L1/L2!
//   - Single 128-bit uint4 weight load for 16 FP8 codes -> 4 back-to-back m16n8k16 MMAs!
//   - Paired uint2 Q8 loads + single 32-bit load of 2 FP16 scales -> 4 back-to-back MMAs!
//   - Paired uint4 BF16 loads -> 4 back-to-back MMAs!
// ============================================================================
template <WeightKind Kind, int NumColTiles>
struct WarpMmaDirect {
    float acc[NumColTiles][4];

    __device__ __forceinline__ void zero() {
#pragma unroll
        for (int c = 0; c < NumColTiles; ++c) {
            acc[c][0] = 0.0f;
            acc[c][1] = 0.0f;
            acc[c][2] = 0.0f;
            acc[c][3] = 0.0f;
        }
    }

    // Single 32-element K-step (used for tail when warp slice has odd number of 32-element groups).
    __device__ __forceinline__ void step32(const void* qdata, const void* scales, int row_base,
                                           int rows_total, int k_base, int k_total,
                                           const __nv_bfloat16* __restrict__ x, int col_base,
                                           int tokens) {
        const int lane = threadIdx.x & 31;
        const int gid  = lane >> 2;
        const int t    = lane & 3;
        const int r0   = row_base + gid;
        const int r1   = r0 + 8;
        const bool v0  = r0 < rows_total;
        const bool v1  = r1 < rows_total;

        unsigned a0_0 = 0, a1_0 = 0, a2_0 = 0, a3_0 = 0;
        unsigned a0_1 = 0, a1_1 = 0, a2_1 = 0, a3_1 = 0;
        float s0 = 1.0f, s1 = 1.0f;

        if constexpr (Kind == WeightKind::Bf16) {
            const auto* w = static_cast<const __nv_bfloat16*>(qdata);
            if (v0) {
                const uint4 u = common::streaming_load(
                    reinterpret_cast<const uint4*>(w + std::int64_t(r0) * k_total + k_base + 8 * t));
                a0_0 = u.x;
                a2_0 = u.y;
                a0_1 = u.z;
                a2_1 = u.w;
            }
            if (v1) {
                const uint4 u = common::streaming_load(
                    reinterpret_cast<const uint4*>(w + std::int64_t(r1) * k_total + k_base + 8 * t));
                a1_0 = u.x;
                a3_0 = u.y;
                a1_1 = u.z;
                a3_1 = u.w;
            }
        } else if constexpr (Kind == WeightKind::Fp8RowBf16 || Kind == WeightKind::Fp8RowFp32) {
            const auto* w = static_cast<const std::uint8_t*>(qdata);
            if (v0) {
                const uint2 raw = streaming_load_u2(w + std::int64_t(r0) * k_total + k_base + 8 * t);
                a0_0            = common::fp8_e4m3x2_to_bf16x2_bits(raw.x & 0xffffu);
                a2_0            = common::fp8_e4m3x2_to_bf16x2_bits(raw.x >> 16);
                a0_1            = common::fp8_e4m3x2_to_bf16x2_bits(raw.y & 0xffffu);
                a2_1            = common::fp8_e4m3x2_to_bf16x2_bits(raw.y >> 16);
            }
            if (v1) {
                const uint2 raw = streaming_load_u2(w + std::int64_t(r1) * k_total + k_base + 8 * t);
                a1_0            = common::fp8_e4m3x2_to_bf16x2_bits(raw.x & 0xffffu);
                a3_0            = common::fp8_e4m3x2_to_bf16x2_bits(raw.x >> 16);
                a1_1            = common::fp8_e4m3x2_to_bf16x2_bits(raw.y & 0xffffu);
                a3_1            = common::fp8_e4m3x2_to_bf16x2_bits(raw.y >> 16);
            }
        } else {
            const auto* w    = static_cast<const std::uint8_t*>(qdata);
            const auto* sc   = static_cast<const __half*>(scales);
            const int g_idx  = k_base >> 5;
            const int groups = k_total >> 5;
            if (v0) {
                const uint2 raw = streaming_load_u2(w + std::int64_t(r0) * k_total + k_base + 8 * t);
                a0_0            = common::int8x2_to_bf16x2_bits(raw.x & 0xffffu);
                a2_0            = common::int8x2_to_bf16x2_bits(raw.x >> 16);
                a0_1            = common::int8x2_to_bf16x2_bits(raw.y & 0xffffu);
                a2_1            = common::int8x2_to_bf16x2_bits(raw.y >> 16);
                s0              = __half2float(__ldg(sc + std::int64_t(r0) * groups + g_idx));
            }
            if (v1) {
                const uint2 raw = streaming_load_u2(w + std::int64_t(r1) * k_total + k_base + 8 * t);
                a1_0            = common::int8x2_to_bf16x2_bits(raw.x & 0xffffu);
                a3_0            = common::int8x2_to_bf16x2_bits(raw.x >> 16);
                a1_1            = common::int8x2_to_bf16x2_bits(raw.y & 0xffffu);
                a3_1            = common::int8x2_to_bf16x2_bits(raw.y >> 16);
                s1              = __half2float(__ldg(sc + std::int64_t(r1) * groups + g_idx));
            }
        }

#pragma unroll
        for (int c = 0; c < NumColTiles; ++c) {
            const int gc = col_base + c * 8 + gid;
            uint4 bx     = make_uint4(0, 0, 0, 0);
            if (gc < tokens) {
                bx = __ldg(
                    reinterpret_cast<const uint4*>(x + std::int64_t(gc) * k_total + k_base + 8 * t));
            }
            if constexpr (Kind == WeightKind::Q8G32Fp16) {
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                common::mma_bf16(g0, g1, g2, g3, a0_0, a1_0, a2_0, a3_0, bx.x, bx.y);
                common::mma_bf16(g0, g1, g2, g3, a0_1, a1_1, a2_1, a3_1, bx.z, bx.w);
                acc[c][0] = fmaf(s0, g0, acc[c][0]);
                acc[c][1] = fmaf(s0, g1, acc[c][1]);
                acc[c][2] = fmaf(s1, g2, acc[c][2]);
                acc[c][3] = fmaf(s1, g3, acc[c][3]);
            } else {
                common::mma_bf16(acc[c][0], acc[c][1], acc[c][2], acc[c][3], a0_0, a1_0, a2_0, a3_0,
                                 bx.x, bx.y);
                common::mma_bf16(acc[c][0], acc[c][1], acc[c][2], acc[c][3], a0_1, a1_1, a2_1, a3_1,
                                 bx.z, bx.w);
            }
        }
    }

    // 64-element K-step with 128-bit coalesced loads and full instruction-level latency hiding!
    __device__ __forceinline__ void step64(const void* qdata, const void* scales, int row_base,
                                           int rows_total, int k_base, int k_total,
                                           const __nv_bfloat16* __restrict__ x, int col_base,
                                           int tokens) {
        const int lane = threadIdx.x & 31;
        const int gid  = lane >> 2;
        const int t    = lane & 3;
        const int r0   = row_base + gid;
        const int r1   = r0 + 8;
        const bool v0  = r0 < rows_total;
        const bool v1  = r1 < rows_total;

        if constexpr (Kind == WeightKind::Fp8RowBf16 || Kind == WeightKind::Fp8RowFp32) {
            // ONE 128-bit streaming load per row covers 16 FP8 weights -> 4 back-to-back MMAs!
            const auto* w = static_cast<const std::uint8_t*>(qdata);
            uint4 rw0     = make_uint4(0, 0, 0, 0);
            uint4 rw1     = make_uint4(0, 0, 0, 0);
            if (v0)
                rw0 = common::streaming_load(reinterpret_cast<const uint4*>(
                    w + std::int64_t(r0) * k_total + k_base + 16 * t));
            if (v1)
                rw1 = common::streaming_load(reinterpret_cast<const uint4*>(
                    w + std::int64_t(r1) * k_total + k_base + 16 * t));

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
                const int gc = col_base + c * 8 + gid;
                uint4 b0     = make_uint4(0, 0, 0, 0);
                uint4 b1     = make_uint4(0, 0, 0, 0);
                if (gc < tokens) {
                    const auto* xp = x + std::int64_t(gc) * k_total + k_base + 16 * t;
                    b0             = __ldg(reinterpret_cast<const uint4*>(xp));
                    b1             = __ldg(reinterpret_cast<const uint4*>(xp + 8));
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
        } else if constexpr (Kind == WeightKind::Q8G32Fp16) {
            // Issue BOTH 32-element group loads + alignment-safe FP16 scale pair loads!
            const auto* w    = static_cast<const std::uint8_t*>(qdata);
            const auto* sc   = static_cast<const __half*>(scales);
            const int g_idx  = k_base >> 5;
            const int groups = k_total >> 5;

            uint2 r0_g0 = make_uint2(0, 0), r0_g1 = make_uint2(0, 0);
            uint2 r1_g0 = make_uint2(0, 0), r1_g1 = make_uint2(0, 0);
            float2 s0 = make_float2(0.0f, 0.0f);
            float2 s1 = make_float2(0.0f, 0.0f);

            if (v0) {
                const auto* wp = w + std::int64_t(r0) * k_total + k_base + 8 * t;
                r0_g0          = streaming_load_u2(wp);
                r0_g1          = streaming_load_u2(wp + 32);
                s0             = load_fp16_scale_pair(sc + std::int64_t(r0) * groups + g_idx);
            }
            if (v1) {
                const auto* wp = w + std::int64_t(r1) * k_total + k_base + 8 * t;
                r1_g0          = streaming_load_u2(wp);
                r1_g1          = streaming_load_u2(wp + 32);
                s1             = load_fp16_scale_pair(sc + std::int64_t(r1) * groups + g_idx);
            }

            const unsigned a0_0 = common::int8x2_to_bf16x2_bits(r0_g0.x & 0xffffu);
            const unsigned a2_0 = common::int8x2_to_bf16x2_bits(r0_g0.x >> 16);
            const unsigned a0_1 = common::int8x2_to_bf16x2_bits(r0_g0.y & 0xffffu);
            const unsigned a2_1 = common::int8x2_to_bf16x2_bits(r0_g0.y >> 16);
            const unsigned a1_0 = common::int8x2_to_bf16x2_bits(r1_g0.x & 0xffffu);
            const unsigned a3_0 = common::int8x2_to_bf16x2_bits(r1_g0.x >> 16);
            const unsigned a1_1 = common::int8x2_to_bf16x2_bits(r1_g0.y & 0xffffu);
            const unsigned a3_1 = common::int8x2_to_bf16x2_bits(r1_g0.y >> 16);

            const unsigned b0_0 = common::int8x2_to_bf16x2_bits(r0_g1.x & 0xffffu);
            const unsigned b2_0 = common::int8x2_to_bf16x2_bits(r0_g1.x >> 16);
            const unsigned b0_1 = common::int8x2_to_bf16x2_bits(r0_g1.y & 0xffffu);
            const unsigned b2_1 = common::int8x2_to_bf16x2_bits(r0_g1.y >> 16);
            const unsigned b1_0 = common::int8x2_to_bf16x2_bits(r1_g1.x & 0xffffu);
            const unsigned b3_0 = common::int8x2_to_bf16x2_bits(r1_g1.x >> 16);
            const unsigned b1_1 = common::int8x2_to_bf16x2_bits(r1_g1.y & 0xffffu);
            const unsigned b3_1 = common::int8x2_to_bf16x2_bits(r1_g1.y >> 16);

#pragma unroll
            for (int c = 0; c < NumColTiles; ++c) {
                const int gc = col_base + c * 8 + gid;
                uint4 x0     = make_uint4(0, 0, 0, 0);
                uint4 x1     = make_uint4(0, 0, 0, 0);
                if (gc < tokens) {
                    const auto* xp = x + std::int64_t(gc) * k_total + k_base + 8 * t;
                    x0             = __ldg(reinterpret_cast<const uint4*>(xp));
                    x1             = __ldg(reinterpret_cast<const uint4*>(xp + 32));
                }
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                common::mma_bf16(p0, p1, p2, p3, a0_0, a1_0, a2_0, a3_0, x0.x, x0.y);
                common::mma_bf16(p0, p1, p2, p3, a0_1, a1_1, a2_1, a3_1, x0.z, x0.w);
                acc[c][0] = fmaf(s0.x, p0, acc[c][0]);
                acc[c][1] = fmaf(s0.x, p1, acc[c][1]);
                acc[c][2] = fmaf(s1.x, p2, acc[c][2]);
                acc[c][3] = fmaf(s1.x, p3, acc[c][3]);

                float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
                common::mma_bf16(q0, q1, q2, q3, b0_0, b1_0, b2_0, b3_0, x1.x, x1.y);
                common::mma_bf16(q0, q1, q2, q3, b0_1, b1_1, b2_1, b3_1, x1.z, x1.w);
                acc[c][0] = fmaf(s0.y, q0, acc[c][0]);
                acc[c][1] = fmaf(s0.y, q1, acc[c][1]);
                acc[c][2] = fmaf(s1.y, q2, acc[c][2]);
                acc[c][3] = fmaf(s1.y, q3, acc[c][3]);
            }
        } else { // Bf16
            const auto* w = static_cast<const __nv_bfloat16*>(qdata);
            uint4 u0_0 = make_uint4(0, 0, 0, 0), u0_1 = make_uint4(0, 0, 0, 0);
            uint4 u1_0 = make_uint4(0, 0, 0, 0), u1_1 = make_uint4(0, 0, 0, 0);
            if (v0) {
                const auto* wp = w + std::int64_t(r0) * k_total + k_base + 8 * t;
                u0_0           = common::streaming_load(reinterpret_cast<const uint4*>(wp));
                u0_1           = common::streaming_load(reinterpret_cast<const uint4*>(wp + 32));
            }
            if (v1) {
                const auto* wp = w + std::int64_t(r1) * k_total + k_base + 8 * t;
                u1_0           = common::streaming_load(reinterpret_cast<const uint4*>(wp));
                u1_1           = common::streaming_load(reinterpret_cast<const uint4*>(wp + 32));
            }

#pragma unroll
            for (int c = 0; c < NumColTiles; ++c) {
                const int gc = col_base + c * 8 + gid;
                uint4 x0     = make_uint4(0, 0, 0, 0);
                uint4 x1     = make_uint4(0, 0, 0, 0);
                if (gc < tokens) {
                    const auto* xp = x + std::int64_t(gc) * k_total + k_base + 8 * t;
                    x0             = __ldg(reinterpret_cast<const uint4*>(xp));
                    x1             = __ldg(reinterpret_cast<const uint4*>(xp + 32));
                }
                common::mma_bf16(acc[c][0], acc[c][1], acc[c][2], acc[c][3], u0_0.x, u1_0.x, u0_0.y,
                                 u1_0.y, x0.x, x0.y);
                common::mma_bf16(acc[c][0], acc[c][1], acc[c][2], acc[c][3], u0_0.z, u1_0.z, u0_0.w,
                                 u1_0.w, x0.z, x0.w);
                common::mma_bf16(acc[c][0], acc[c][1], acc[c][2], acc[c][3], u0_1.x, u1_1.x, u0_1.y,
                                 u1_1.y, x1.x, x1.y);
                common::mma_bf16(acc[c][0], acc[c][1], acc[c][2], acc[c][3], u0_1.z, u1_1.z, u0_1.w,
                                 u1_1.w, x1.z, x1.w);
            }
        }
    }

    // Compacted-column 32-element K-step (skips dead columns via smem_cols[0..live-1]).
    __device__ __forceinline__ void step32_indexed(const void* qdata, const void* scales,
                                                   int row_base, int rows_total, int k_base,
                                                   int k_total, const __nv_bfloat16* __restrict__ x,
                                                   const int* __restrict__ smem_cols, int live) {
        const int lane = threadIdx.x & 31;
        const int gid  = lane >> 2;
        const int t    = lane & 3;
        const int r0   = row_base + gid;
        const int r1   = r0 + 8;
        const bool v0  = r0 < rows_total;
        const bool v1  = r1 < rows_total;

        unsigned a0_0 = 0, a1_0 = 0, a2_0 = 0, a3_0 = 0;
        unsigned a0_1 = 0, a1_1 = 0, a2_1 = 0, a3_1 = 0;
        float s0 = 1.0f, s1 = 1.0f;

        if constexpr (Kind == WeightKind::Bf16) {
            const auto* w = static_cast<const __nv_bfloat16*>(qdata);
            if (v0) {
                const uint4 u = common::streaming_load(
                    reinterpret_cast<const uint4*>(w + std::int64_t(r0) * k_total + k_base + 8 * t));
                a0_0 = u.x;
                a2_0 = u.y;
                a0_1 = u.z;
                a2_1 = u.w;
            }
            if (v1) {
                const uint4 u = common::streaming_load(
                    reinterpret_cast<const uint4*>(w + std::int64_t(r1) * k_total + k_base + 8 * t));
                a1_0 = u.x;
                a3_0 = u.y;
                a1_1 = u.z;
                a3_1 = u.w;
            }
        } else if constexpr (Kind == WeightKind::Fp8RowBf16 || Kind == WeightKind::Fp8RowFp32) {
            const auto* w = static_cast<const std::uint8_t*>(qdata);
            if (v0) {
                const uint2 raw = streaming_load_u2(w + std::int64_t(r0) * k_total + k_base + 8 * t);
                a0_0            = common::fp8_e4m3x2_to_bf16x2_bits(raw.x & 0xffffu);
                a2_0            = common::fp8_e4m3x2_to_bf16x2_bits(raw.x >> 16);
                a0_1            = common::fp8_e4m3x2_to_bf16x2_bits(raw.y & 0xffffu);
                a2_1            = common::fp8_e4m3x2_to_bf16x2_bits(raw.y >> 16);
            }
            if (v1) {
                const uint2 raw = streaming_load_u2(w + std::int64_t(r1) * k_total + k_base + 8 * t);
                a1_0            = common::fp8_e4m3x2_to_bf16x2_bits(raw.x & 0xffffu);
                a3_0            = common::fp8_e4m3x2_to_bf16x2_bits(raw.x >> 16);
                a1_1            = common::fp8_e4m3x2_to_bf16x2_bits(raw.y & 0xffffu);
                a3_1            = common::fp8_e4m3x2_to_bf16x2_bits(raw.y >> 16);
            }
        } else {
            const auto* w    = static_cast<const std::uint8_t*>(qdata);
            const auto* sc   = static_cast<const __half*>(scales);
            const int g_idx  = k_base >> 5;
            const int groups = k_total >> 5;
            if (v0) {
                const uint2 raw = streaming_load_u2(w + std::int64_t(r0) * k_total + k_base + 8 * t);
                a0_0            = common::int8x2_to_bf16x2_bits(raw.x & 0xffffu);
                a2_0            = common::int8x2_to_bf16x2_bits(raw.x >> 16);
                a0_1            = common::int8x2_to_bf16x2_bits(raw.y & 0xffffu);
                a2_1            = common::int8x2_to_bf16x2_bits(raw.y >> 16);
                s0              = __half2float(__ldg(sc + std::int64_t(r0) * groups + g_idx));
            }
            if (v1) {
                const uint2 raw = streaming_load_u2(w + std::int64_t(r1) * k_total + k_base + 8 * t);
                a1_0            = common::int8x2_to_bf16x2_bits(raw.x & 0xffffu);
                a3_0            = common::int8x2_to_bf16x2_bits(raw.x >> 16);
                a1_1            = common::int8x2_to_bf16x2_bits(raw.y & 0xffffu);
                a3_1            = common::int8x2_to_bf16x2_bits(raw.y >> 16);
                s1              = __half2float(__ldg(sc + std::int64_t(r1) * groups + g_idx));
            }
        }

#pragma unroll
        for (int c = 0; c < NumColTiles; ++c) {
            if (c * 8 >= live) break;
            const int lc = c * 8 + gid;
            uint4 bx     = make_uint4(0, 0, 0, 0);
            if (lc < live) {
                const int gc = smem_cols[lc];
                bx           = __ldg(
                    reinterpret_cast<const uint4*>(x + std::int64_t(gc) * k_total + k_base + 8 * t));
            }
            if constexpr (Kind == WeightKind::Q8G32Fp16) {
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                common::mma_bf16(g0, g1, g2, g3, a0_0, a1_0, a2_0, a3_0, bx.x, bx.y);
                common::mma_bf16(g0, g1, g2, g3, a0_1, a1_1, a2_1, a3_1, bx.z, bx.w);
                acc[c][0] = fmaf(s0, g0, acc[c][0]);
                acc[c][1] = fmaf(s0, g1, acc[c][1]);
                acc[c][2] = fmaf(s1, g2, acc[c][2]);
                acc[c][3] = fmaf(s1, g3, acc[c][3]);
            } else {
                common::mma_bf16(acc[c][0], acc[c][1], acc[c][2], acc[c][3], a0_0, a1_0, a2_0, a3_0,
                                 bx.x, bx.y);
                common::mma_bf16(acc[c][0], acc[c][1], acc[c][2], acc[c][3], a0_1, a1_1, a2_1, a3_1,
                                 bx.z, bx.w);
            }
        }
    }

    // Compacted-column 64-element K-step (amortizes one 128-bit weight load over up to 64 live cols).
    __device__ __forceinline__ void step64_indexed(const void* qdata, const void* scales,
                                                   int row_base, int rows_total, int k_base,
                                                   int k_total, const __nv_bfloat16* __restrict__ x,
                                                   const int* __restrict__ smem_cols, int live) {
        const int lane = threadIdx.x & 31;
        const int gid  = lane >> 2;
        const int t    = lane & 3;
        const int r0   = row_base + gid;
        const int r1   = r0 + 8;
        const bool v0  = r0 < rows_total;
        const bool v1  = r1 < rows_total;

        if constexpr (Kind == WeightKind::Fp8RowBf16 || Kind == WeightKind::Fp8RowFp32) {
            const auto* w = static_cast<const std::uint8_t*>(qdata);
            uint4 rw0     = make_uint4(0, 0, 0, 0);
            uint4 rw1     = make_uint4(0, 0, 0, 0);
            if (v0)
                rw0 = common::streaming_load(reinterpret_cast<const uint4*>(
                    w + std::int64_t(r0) * k_total + k_base + 16 * t));
            if (v1)
                rw1 = common::streaming_load(reinterpret_cast<const uint4*>(
                    w + std::int64_t(r1) * k_total + k_base + 16 * t));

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
                if (c * 8 >= live) break;
                const int lc = c * 8 + gid;
                uint4 b0     = make_uint4(0, 0, 0, 0);
                uint4 b1     = make_uint4(0, 0, 0, 0);
                if (lc < live) {
                    const int gc   = smem_cols[lc];
                    const auto* xp = x + std::int64_t(gc) * k_total + k_base + 16 * t;
                    b0             = __ldg(reinterpret_cast<const uint4*>(xp));
                    b1             = __ldg(reinterpret_cast<const uint4*>(xp + 8));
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
        } else if constexpr (Kind == WeightKind::Q8G32Fp16) {
            const auto* w    = static_cast<const std::uint8_t*>(qdata);
            const auto* sc   = static_cast<const __half*>(scales);
            const int g_idx  = k_base >> 5;
            const int groups = k_total >> 5;

            uint2 r0_g0 = make_uint2(0, 0), r0_g1 = make_uint2(0, 0);
            uint2 r1_g0 = make_uint2(0, 0), r1_g1 = make_uint2(0, 0);
            float2 s0 = make_float2(0.0f, 0.0f);
            float2 s1 = make_float2(0.0f, 0.0f);

            if (v0) {
                const auto* wp = w + std::int64_t(r0) * k_total + k_base + 8 * t;
                r0_g0          = streaming_load_u2(wp);
                r0_g1          = streaming_load_u2(wp + 32);
                s0             = load_fp16_scale_pair(sc + std::int64_t(r0) * groups + g_idx);
            }
            if (v1) {
                const auto* wp = w + std::int64_t(r1) * k_total + k_base + 8 * t;
                r1_g0          = streaming_load_u2(wp);
                r1_g1          = streaming_load_u2(wp + 32);
                s1             = load_fp16_scale_pair(sc + std::int64_t(r1) * groups + g_idx);
            }

            const unsigned a0_0 = common::int8x2_to_bf16x2_bits(r0_g0.x & 0xffffu);
            const unsigned a2_0 = common::int8x2_to_bf16x2_bits(r0_g0.x >> 16);
            const unsigned a0_1 = common::int8x2_to_bf16x2_bits(r0_g0.y & 0xffffu);
            const unsigned a2_1 = common::int8x2_to_bf16x2_bits(r0_g0.y >> 16);
            const unsigned a1_0 = common::int8x2_to_bf16x2_bits(r1_g0.x & 0xffffu);
            const unsigned a3_0 = common::int8x2_to_bf16x2_bits(r1_g0.x >> 16);
            const unsigned a1_1 = common::int8x2_to_bf16x2_bits(r1_g0.y & 0xffffu);
            const unsigned a3_1 = common::int8x2_to_bf16x2_bits(r1_g0.y >> 16);

            const unsigned b0_0 = common::int8x2_to_bf16x2_bits(r0_g1.x & 0xffffu);
            const unsigned b2_0 = common::int8x2_to_bf16x2_bits(r0_g1.x >> 16);
            const unsigned b0_1 = common::int8x2_to_bf16x2_bits(r0_g1.y & 0xffffu);
            const unsigned b2_1 = common::int8x2_to_bf16x2_bits(r0_g1.y >> 16);
            const unsigned b1_0 = common::int8x2_to_bf16x2_bits(r1_g1.x & 0xffffu);
            const unsigned b3_0 = common::int8x2_to_bf16x2_bits(r1_g1.x >> 16);
            const unsigned b1_1 = common::int8x2_to_bf16x2_bits(r1_g1.y & 0xffffu);
            const unsigned b3_1 = common::int8x2_to_bf16x2_bits(r1_g1.y >> 16);

#pragma unroll
            for (int c = 0; c < NumColTiles; ++c) {
                if (c * 8 >= live) break;
                const int lc = c * 8 + gid;
                uint4 x0     = make_uint4(0, 0, 0, 0);
                uint4 x1     = make_uint4(0, 0, 0, 0);
                if (lc < live) {
                    const int gc   = smem_cols[lc];
                    const auto* xp = x + std::int64_t(gc) * k_total + k_base + 8 * t;
                    x0             = __ldg(reinterpret_cast<const uint4*>(xp));
                    x1             = __ldg(reinterpret_cast<const uint4*>(xp + 32));
                }
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                common::mma_bf16(p0, p1, p2, p3, a0_0, a1_0, a2_0, a3_0, x0.x, x0.y);
                common::mma_bf16(p0, p1, p2, p3, a0_1, a1_1, a2_1, a3_1, x0.z, x0.w);
                acc[c][0] = fmaf(s0.x, p0, acc[c][0]);
                acc[c][1] = fmaf(s0.x, p1, acc[c][1]);
                acc[c][2] = fmaf(s1.x, p2, acc[c][2]);
                acc[c][3] = fmaf(s1.x, p3, acc[c][3]);

                float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
                common::mma_bf16(q0, q1, q2, q3, b0_0, b1_0, b2_0, b3_0, x1.x, x1.y);
                common::mma_bf16(q0, q1, q2, q3, b0_1, b1_1, b2_1, b3_1, x1.z, x1.w);
                acc[c][0] = fmaf(s0.y, q0, acc[c][0]);
                acc[c][1] = fmaf(s0.y, q1, acc[c][1]);
                acc[c][2] = fmaf(s1.y, q2, acc[c][2]);
                acc[c][3] = fmaf(s1.y, q3, acc[c][3]);
            }
        } else { // Bf16
            const auto* w = static_cast<const __nv_bfloat16*>(qdata);
            uint4 u0_0 = make_uint4(0, 0, 0, 0), u0_1 = make_uint4(0, 0, 0, 0);
            uint4 u1_0 = make_uint4(0, 0, 0, 0), u1_1 = make_uint4(0, 0, 0, 0);
            if (v0) {
                const auto* wp = w + std::int64_t(r0) * k_total + k_base + 8 * t;
                u0_0           = common::streaming_load(reinterpret_cast<const uint4*>(wp));
                u0_1           = common::streaming_load(reinterpret_cast<const uint4*>(wp + 32));
            }
            if (v1) {
                const auto* wp = w + std::int64_t(r1) * k_total + k_base + 8 * t;
                u1_0           = common::streaming_load(reinterpret_cast<const uint4*>(wp));
                u1_1           = common::streaming_load(reinterpret_cast<const uint4*>(wp + 32));
            }

#pragma unroll
            for (int c = 0; c < NumColTiles; ++c) {
                if (c * 8 >= live) break;
                const int lc = c * 8 + gid;
                uint4 x0     = make_uint4(0, 0, 0, 0);
                uint4 x1     = make_uint4(0, 0, 0, 0);
                if (lc < live) {
                    const int gc   = smem_cols[lc];
                    const auto* xp = x + std::int64_t(gc) * k_total + k_base + 8 * t;
                    x0             = __ldg(reinterpret_cast<const uint4*>(xp));
                    x1             = __ldg(reinterpret_cast<const uint4*>(xp + 32));
                }
                common::mma_bf16(acc[c][0], acc[c][1], acc[c][2], acc[c][3], u0_0.x, u1_0.x, u0_0.y,
                                 u1_0.y, x0.x, x0.y);
                common::mma_bf16(acc[c][0], acc[c][1], acc[c][2], acc[c][3], u0_0.z, u1_0.z, u0_0.w,
                                 u1_0.w, x0.z, x0.w);
                common::mma_bf16(acc[c][0], acc[c][1], acc[c][2], acc[c][3], u0_1.x, u1_1.x, u0_1.y,
                                 u1_1.y, x1.x, x1.y);
                common::mma_bf16(acc[c][0], acc[c][1], acc[c][2], acc[c][3], u0_1.z, u1_1.z, u0_1.w,
                                 u1_1.w, x1.z, x1.w);
            }
        }
    }

    __device__ __forceinline__ void apply_row_scales(const void* scales, int row_base,
                                                     int rows_total) {
        if constexpr (Kind == WeightKind::Fp8RowBf16 || Kind == WeightKind::Fp8RowFp32) {
            const int gid = (threadIdx.x & 31) >> 2;
            const int r0  = row_base + gid;
            const int r1  = r0 + 8;
            float s0 = 0.0f, s1 = 0.0f;
            if constexpr (Kind == WeightKind::Fp8RowBf16) {
                const auto* sc = static_cast<const __nv_bfloat16*>(scales);
                if (r0 < rows_total) s0 = __bfloat162float(__ldg(sc + r0));
                if (r1 < rows_total) s1 = __bfloat162float(__ldg(sc + r1));
            } else {
                const auto* sc = static_cast<const float*>(scales);
                if (r0 < rows_total) s0 = __ldg(sc + r0);
                if (r1 < rows_total) s1 = __ldg(sc + r1);
            }
#pragma unroll
            for (int c = 0; c < NumColTiles; ++c) {
                acc[c][0] *= s0;
                acc[c][1] *= s0;
                acc[c][2] *= s1;
                acc[c][3] *= s1;
            }
        }
    }
};

// ============================================================================
// SMEM-staged WarpMma32 (used for wide batches B >= 4 and context_kv_materialize)
// ============================================================================
template <WeightKind Kind, int NumColTiles>
struct WarpMma32 {
    float acc[NumColTiles][4];

    __device__ __forceinline__ void zero() {
#pragma unroll
        for (int c = 0; c < NumColTiles; ++c) {
            acc[c][0] = 0.0f;
            acc[c][1] = 0.0f;
            acc[c][2] = 0.0f;
            acc[c][3] = 0.0f;
        }
    }

    __device__ __forceinline__ void step(const void* qdata, const void* scales, int row_base,
                                         int rows_total, int k_base, int k_total,
                                         const __nv_bfloat16 (*smem_x)[32]) {
        const int lane = threadIdx.x & 31;
        const int gid  = lane >> 2;
        const int t    = lane & 3;
        const int r0   = row_base + gid;
        const int r1   = r0 + 8;
        const bool v0  = r0 < rows_total;
        const bool v1  = r1 < rows_total;

        unsigned a0_0 = 0, a1_0 = 0, a2_0 = 0, a3_0 = 0;
        unsigned a0_1 = 0, a1_1 = 0, a2_1 = 0, a3_1 = 0;
        float s0 = 1.0f, s1 = 1.0f;

        if constexpr (Kind == WeightKind::Bf16) {
            const auto* w = static_cast<const __nv_bfloat16*>(qdata);
            if (v0) {
                const uint4 u = common::streaming_load(
                    reinterpret_cast<const uint4*>(w + std::int64_t(r0) * k_total + k_base + 8 * t));
                a0_0 = u.x;
                a2_0 = u.y;
                a0_1 = u.z;
                a2_1 = u.w;
            }
            if (v1) {
                const uint4 u = common::streaming_load(
                    reinterpret_cast<const uint4*>(w + std::int64_t(r1) * k_total + k_base + 8 * t));
                a1_0 = u.x;
                a3_0 = u.y;
                a1_1 = u.z;
                a3_1 = u.w;
            }
        } else if constexpr (Kind == WeightKind::Fp8RowBf16 || Kind == WeightKind::Fp8RowFp32) {
            const auto* w = static_cast<const std::uint8_t*>(qdata);
            if (v0) {
                const uint2 raw = streaming_load_u2(w + std::int64_t(r0) * k_total + k_base + 8 * t);
                a0_0            = common::fp8_e4m3x2_to_bf16x2_bits(raw.x & 0xffffu);
                a2_0            = common::fp8_e4m3x2_to_bf16x2_bits(raw.x >> 16);
                a0_1            = common::fp8_e4m3x2_to_bf16x2_bits(raw.y & 0xffffu);
                a2_1            = common::fp8_e4m3x2_to_bf16x2_bits(raw.y >> 16);
            }
            if (v1) {
                const uint2 raw = streaming_load_u2(w + std::int64_t(r1) * k_total + k_base + 8 * t);
                a1_0            = common::fp8_e4m3x2_to_bf16x2_bits(raw.x & 0xffffu);
                a3_0            = common::fp8_e4m3x2_to_bf16x2_bits(raw.x >> 16);
                a1_1            = common::fp8_e4m3x2_to_bf16x2_bits(raw.y & 0xffffu);
                a3_1            = common::fp8_e4m3x2_to_bf16x2_bits(raw.y >> 16);
            }
        } else {
            const auto* w    = static_cast<const std::uint8_t*>(qdata);
            const auto* sc   = static_cast<const __half*>(scales);
            const int g_idx  = k_base >> 5;
            const int groups = k_total >> 5;
            if (v0) {
                const uint2 raw = streaming_load_u2(w + std::int64_t(r0) * k_total + k_base + 8 * t);
                a0_0            = common::int8x2_to_bf16x2_bits(raw.x & 0xffffu);
                a2_0            = common::int8x2_to_bf16x2_bits(raw.x >> 16);
                a0_1            = common::int8x2_to_bf16x2_bits(raw.y & 0xffffu);
                a2_1            = common::int8x2_to_bf16x2_bits(raw.y >> 16);
                s0              = __half2float(__ldg(sc + std::int64_t(r0) * groups + g_idx));
            }
            if (v1) {
                const uint2 raw = streaming_load_u2(w + std::int64_t(r1) * k_total + k_base + 8 * t);
                a1_0            = common::int8x2_to_bf16x2_bits(raw.x & 0xffffu);
                a3_0            = common::int8x2_to_bf16x2_bits(raw.x >> 16);
                a1_1            = common::int8x2_to_bf16x2_bits(raw.y & 0xffffu);
                a3_1            = common::int8x2_to_bf16x2_bits(raw.y >> 16);
                s1              = __half2float(__ldg(sc + std::int64_t(r1) * groups + g_idx));
            }
        }

#pragma unroll
        for (int c = 0; c < NumColTiles; ++c) {
            const uint4 bx = *reinterpret_cast<const uint4*>(&smem_x[c * 8 + gid][8 * t]);
            if constexpr (Kind == WeightKind::Q8G32Fp16) {
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                common::mma_bf16(g0, g1, g2, g3, a0_0, a1_0, a2_0, a3_0, bx.x, bx.y);
                common::mma_bf16(g0, g1, g2, g3, a0_1, a1_1, a2_1, a3_1, bx.z, bx.w);
                acc[c][0] = fmaf(s0, g0, acc[c][0]);
                acc[c][1] = fmaf(s0, g1, acc[c][1]);
                acc[c][2] = fmaf(s1, g2, acc[c][2]);
                acc[c][3] = fmaf(s1, g3, acc[c][3]);
            } else {
                common::mma_bf16(acc[c][0], acc[c][1], acc[c][2], acc[c][3], a0_0, a1_0, a2_0, a3_0,
                                 bx.x, bx.y);
                common::mma_bf16(acc[c][0], acc[c][1], acc[c][2], acc[c][3], a0_1, a1_1, a2_1, a3_1,
                                 bx.z, bx.w);
            }
        }
    }

    __device__ __forceinline__ void apply_row_scales(const void* scales, int row_base,
                                                     int rows_total) {
        if constexpr (Kind == WeightKind::Fp8RowBf16 || Kind == WeightKind::Fp8RowFp32) {
            const int gid = (threadIdx.x & 31) >> 2;
            const int r0  = row_base + gid;
            const int r1  = r0 + 8;
            float s0 = 0.0f, s1 = 0.0f;
            if constexpr (Kind == WeightKind::Fp8RowBf16) {
                const auto* sc = static_cast<const __nv_bfloat16*>(scales);
                if (r0 < rows_total) s0 = __bfloat162float(__ldg(sc + r0));
                if (r1 < rows_total) s1 = __bfloat162float(__ldg(sc + r1));
            } else {
                const auto* sc = static_cast<const float*>(scales);
                if (r0 < rows_total) s0 = __ldg(sc + r0);
                if (r1 < rows_total) s1 = __ldg(sc + r1);
            }
#pragma unroll
            for (int c = 0; c < NumColTiles; ++c) {
                acc[c][0] *= s0;
                acc[c][1] *= s0;
                acc[c][2] *= s1;
                acc[c][3] *= s1;
            }
        }
    }
};

// Dispatch helper over all 4 supported WeightKind representations.
template <class Fn>
void dispatch_weight_kind(WeightKind kind, Fn&& fn) {
    switch (kind) {
    case WeightKind::Bf16:
        fn.template operator()<WeightKind::Bf16>();
        return;
    case WeightKind::Fp8RowBf16:
        fn.template operator()<WeightKind::Fp8RowBf16>();
        return;
    case WeightKind::Fp8RowFp32:
        fn.template operator()<WeightKind::Fp8RowFp32>();
        return;
    case WeightKind::Q8G32Fp16:
        fn.template operator()<WeightKind::Q8G32Fp16>();
        return;
    }
}

#endif // __CUDACC__

} // namespace ninfer::ops::dflash2::detail
