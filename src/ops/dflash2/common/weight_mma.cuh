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
    view.qdata = w.qdata;
    view.scales = w.scales;
    view.rows  = w.n;
    view.cols  = w.k;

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

// Warp-level m16n8k32 dot-product step using K-permuted contiguous loads:
// For a 32-element K-group [k_base .. k_base + 31]:
//   - tid_in_group = lane & 3 loads 8 contiguous K elements [k_base + 8*t .. k_base + 8*t + 7]
//   - Step 0 multiplies pairs {0,1} (a0*b0) and {2,3} (a2*b1)
//   - Step 1 multiplies pairs {4,5} (a0*b0) and {6,7} (a2*b1)
// Because all 32 elements share the same Q8 scale (and all K elements share FP8/BF16 scale),
// this K-permutation is mathematically exact with zero warp shuffles and 100% coalesced loads.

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

    // smem_x layout: [NumColTiles * 8][32] BF16 (padded or packed 32 BF16 = 64 bytes per col).
    __device__ __forceinline__ void step(const void* qdata, const void* scales, int row_base,
                                         int rows_total, int k_base, int k_total,
                                         const __nv_bfloat16 (*smem_x)[32]) {
        const int lane = threadIdx.x & 31;
        const int gid  = lane >> 2; // 0..7
        const int t    = lane & 3;  // 0..3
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
                const uint2 raw =
                    common::load_vec<uint2>(w + std::int64_t(r0) * k_total + k_base + 8 * t);
                a0_0 = common::fp8_e4m3x2_to_bf16x2_bits(raw.x & 0xffffu);
                a2_0 = common::fp8_e4m3x2_to_bf16x2_bits(raw.x >> 16);
                a0_1 = common::fp8_e4m3x2_to_bf16x2_bits(raw.y & 0xffffu);
                a2_1 = common::fp8_e4m3x2_to_bf16x2_bits(raw.y >> 16);
            }
            if (v1) {
                const uint2 raw =
                    common::load_vec<uint2>(w + std::int64_t(r1) * k_total + k_base + 8 * t);
                a1_0 = common::fp8_e4m3x2_to_bf16x2_bits(raw.x & 0xffffu);
                a3_0 = common::fp8_e4m3x2_to_bf16x2_bits(raw.x >> 16);
                a1_1 = common::fp8_e4m3x2_to_bf16x2_bits(raw.y & 0xffffu);
                a3_1 = common::fp8_e4m3x2_to_bf16x2_bits(raw.y >> 16);
            }
        } else { // Q8G32Fp16
            const auto* w    = static_cast<const std::uint8_t*>(qdata);
            const auto* sc   = static_cast<const __half*>(scales);
            const int g_idx  = k_base >> 5;
            const int groups = k_total >> 5;
            if (v0) {
                const uint2 raw =
                    common::load_vec<uint2>(w + std::int64_t(r0) * k_total + k_base + 8 * t);
                a0_0 = common::int8x2_to_bf16x2_bits(raw.x & 0xffffu);
                a2_0 = common::int8x2_to_bf16x2_bits(raw.x >> 16);
                a0_1 = common::int8x2_to_bf16x2_bits(raw.y & 0xffffu);
                a2_1 = common::int8x2_to_bf16x2_bits(raw.y >> 16);
                s0   = __half2float(sc[std::int64_t(r0) * groups + g_idx]);
            }
            if (v1) {
                const uint2 raw =
                    common::load_vec<uint2>(w + std::int64_t(r1) * k_total + k_base + 8 * t);
                a1_0 = common::int8x2_to_bf16x2_bits(raw.x & 0xffffu);
                a3_0 = common::int8x2_to_bf16x2_bits(raw.x >> 16);
                a1_1 = common::int8x2_to_bf16x2_bits(raw.y & 0xffffu);
                a3_1 = common::int8x2_to_bf16x2_bits(raw.y >> 16);
                s1   = __half2float(sc[std::int64_t(r1) * groups + g_idx]);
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
                if (r0 < rows_total) s0 = __bfloat162float(sc[r0]);
                if (r1 < rows_total) s1 = __bfloat162float(sc[r1]);
            } else {
                const auto* sc = static_cast<const float*>(scales);
                if (r0 < rows_total) s0 = sc[r0];
                if (r1 < rows_total) s1 = sc[r1];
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
