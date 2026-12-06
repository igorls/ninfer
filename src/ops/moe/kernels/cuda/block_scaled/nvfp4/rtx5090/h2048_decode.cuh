#pragma once

#include "core/pdl.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/quant/fp8.cuh"
#include "ops/common/quant/nvfp4.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_engine.h"
#include "ops/moe/kernels/cuda/output.cuh"
#include "ops/moe/kernels/cuda/routing/topk.cuh"

#include <type_traits>

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048::decode {

inline constexpr int H = Shape::hidden;
inline constexpr int I = Shape::intermediate;
inline constexpr int E = Shape::experts;
inline constexpr int K = Shape::top_k;

struct Matrix {
    const std::uint8_t* codes  = nullptr;
    const std::uint8_t* scales = nullptr;
    float divisor              = 1.0F;
};

__device__ __forceinline__ Matrix resolve_matrix(const ExpertMatrixDeviceView& bank, int expert) {
    if (bank.offsets) {
        const auto offset = bank.offsets[expert];
        if (offset == kExpertAbsentOffset) return {};
        return {reinterpret_cast<const std::uint8_t*>(bank.codes) + offset,
                reinterpret_cast<const std::uint8_t*>(bank.scales) + offset,
                bank.matrix_scales[expert * bank.matrix_scale_stride]};
    }
    const std::uint32_t slot = bank.expert_indices ? bank.expert_indices[expert]
                                                   : static_cast<std::uint32_t>(expert);
    if (slot == UINT32_MAX) return {};
    return {reinterpret_cast<const std::uint8_t*>(bank.codes) +
                static_cast<std::uint64_t>(slot) * bank.code_stride,
            reinterpret_cast<const std::uint8_t*>(bank.scales) +
                static_cast<std::uint64_t>(slot) * bank.scale_stride,
            bank.matrix_scales[static_cast<std::uint64_t>(slot) * bank.matrix_scale_stride]};
}

// Two adjacent K16 NVFP4 groups (32 elements = 16 code bytes + 2 E4M3 scale bytes).
struct GroupPair {
    int4 codes;
    std::uint16_t scales;
};

template <int Features, bool Streaming = false>
__device__ __forceinline__ GroupPair load_pairs(Matrix weight, int row, int group) {
    GroupPair packed;
    const auto* address = weight.codes + std::int64_t(row) * (Features / 2) + group * 8;
    if constexpr (Streaming) {
        asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
            : "=r"(packed.codes.x), "=r"(packed.codes.y), "=r"(packed.codes.z), "=r"(packed.codes.w)
            : "l"(address));
    } else {
        asm("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
            : "=r"(packed.codes.x), "=r"(packed.codes.y), "=r"(packed.codes.z), "=r"(packed.codes.w)
            : "l"(address));
    }
    packed.scales = common::load_vec<std::uint16_t>(
        weight.scales + common::nvfp4_scale_byte_offset(row, group, Features));
    return packed;
}

// Native CUDA 13.2+ PTX dot product of 16 NVFP4 weights against 16 BF16 activations.
// E2M1 * finite E4M3 has at most 6 significand bits, so BF16 multiplication is exact.
template <int Part>
__device__ __forceinline__ void dot_group_bf16(GroupPair packed, uint4 x0, uint4 x1, float& even,
                                               float& odd) {
    const unsigned x[]{x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    const int2 codes          = Part == 0 ? make_int2(packed.codes.x, packed.codes.y)
                                          : make_int2(packed.codes.z, packed.codes.w);
    const unsigned scale_code = (packed.scales >> (8 * Part)) & 255u;
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)
    const unsigned short scale_pair = static_cast<unsigned short>(scale_code * 257u);
    unsigned scale;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(scale) : "h"(scale_pair));
    const unsigned words[]{static_cast<unsigned>(codes.x), static_cast<unsigned>(codes.y)};
#    pragma unroll
    for (int p = 0; p < 8; ++p) {
        const unsigned code = (words[p / 4] >> ((p % 4) * 8)) & 255u;
        asm("{ .reg .b8 c; .reg .b16 x0, x1, w0, w1; .reg .b32 w;\n"
            "  cvt.u8.u32 c, %3;\n"
            "  cvt.rn.bf16x2.e2m1x2 w, c;\n"
            "  mul.rn.bf16x2 w, w, %4;\n"
            "  mov.b32 {x0, x1}, %2;\n"
            "  mov.b32 {w0, w1}, w;\n"
            "  fma.rn.f32.bf16 %0, x0, w0, %0;\n"
            "  fma.rn.f32.bf16 %1, x1, w1, %1; }"
            : "+f"(even), "+f"(odd)
            : "r"(x[p]), "r"(code), "r"(scale));
    }
#else
    const auto w = common::nvfp4_dequant_f16x16(codes, static_cast<std::uint8_t>(scale_code));
    const int halves[]{w.lo.x, w.lo.y, w.lo.z, w.lo.w, w.hi.x, w.hi.y, w.hi.z, w.hi.w};
#    pragma unroll
    for (int p = 0; p < 8; ++p) {
        const auto a = common::bf16x2_bits_to_float2(x[p]);
        const auto b = __half22float2(*reinterpret_cast<const __half2*>(halves + p));
        even         = fmaf(a.x, b.x, even);
        odd          = fmaf(a.y, b.y, odd);
    }
#endif
}

// Native CUDA 13.2+ PTX weight dequant dot product against 16 FP32 activations (4 x float4).
template <int Part>
__device__ __forceinline__ void dot_group_f32(GroupPair packed, float4 x0, float4 x1, float4 x2,
                                              float4 x3, float& even, float& odd) {
    const float2 xs[]{make_float2(x0.x, x0.y), make_float2(x0.z, x0.w), make_float2(x1.x, x1.y),
                      make_float2(x1.z, x1.w), make_float2(x2.x, x2.y), make_float2(x2.z, x2.w),
                      make_float2(x3.x, x3.y), make_float2(x3.z, x3.w)};
    const int2 codes          = Part == 0 ? make_int2(packed.codes.x, packed.codes.y)
                                          : make_int2(packed.codes.z, packed.codes.w);
    const unsigned scale_code = (packed.scales >> (8 * Part)) & 255u;
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)
    const unsigned short scale_pair = static_cast<unsigned short>(scale_code * 257u);
    unsigned scale;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(scale) : "h"(scale_pair));
    const unsigned words[]{static_cast<unsigned>(codes.x), static_cast<unsigned>(codes.y)};
#    pragma unroll
    for (int p = 0; p < 8; ++p) {
        const unsigned code = (words[p / 4] >> ((p % 4) * 8)) & 255u;
        unsigned wbits;
        asm("{ .reg .b8 c;\n"
            "  cvt.u8.u32 c, %1;\n"
            "  cvt.rn.bf16x2.e2m1x2 %0, c;\n"
            "  mul.rn.bf16x2 %0, %0, %2; }"
            : "=r"(wbits)
            : "r"(code), "r"(scale));
        const float2 w = common::bf16x2_bits_to_float2(wbits);
        even           = fmaf(xs[p].x, w.x, even);
        odd            = fmaf(xs[p].y, w.y, odd);
    }
#else
    const auto w = common::nvfp4_dequant_f16x16(codes, static_cast<std::uint8_t>(scale_code));
    const int halves[]{w.lo.x, w.lo.y, w.lo.z, w.lo.w, w.hi.x, w.hi.y, w.hi.z, w.hi.w};
#    pragma unroll
    for (int p = 0; p < 8; ++p) {
        const auto b = __half22float2(*reinterpret_cast<const __half2*>(halves + p));
        even         = fmaf(xs[p].x, b.x, even);
        odd          = fmaf(xs[p].y, b.y, odd);
    }
#endif
}

__device__ __forceinline__ float dot8_bf16(uint4 x, uint4 w, float sum) {
    const unsigned xs[]{x.x, x.y, x.z, x.w};
    const unsigned ws[]{w.x, w.y, w.z, w.w};
    float odd = 0.0F;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)
        asm("{ .reg .b16 x0, x1, w0, w1;\n"
            "  mov.b32 {x0, x1}, %2;\n"
            "  mov.b32 {w0, w1}, %3;\n"
            "  fma.rn.f32.bf16 %0, x0, w0, %0;\n"
            "  fma.rn.f32.bf16 %1, x1, w1, %1; }"
            : "+f"(sum), "+f"(odd)
            : "r"(xs[j]), "r"(ws[j]));
#else
        const auto a = common::bf16x2_bits_to_float2(xs[j]);
        const auto b = common::bf16x2_bits_to_float2(ws[j]);
        sum          = fmaf(a.x, b.x, sum);
        odd          = fmaf(a.y, b.y, odd);
#endif
    }
    return sum + odd;
}

__device__ __forceinline__ float dot8_f32_bf16(float4 x0, float4 x1, uint4 w, float sum) {
    const float2 a0 = make_float2(x0.x, x0.y), a1 = make_float2(x0.z, x0.w);
    const float2 a2 = make_float2(x1.x, x1.y), a3 = make_float2(x1.z, x1.w);
    const float2 b0 = common::bf16x2_bits_to_float2(w.x);
    const float2 b1 = common::bf16x2_bits_to_float2(w.y);
    const float2 b2 = common::bf16x2_bits_to_float2(w.z);
    const float2 b3 = common::bf16x2_bits_to_float2(w.w);
    float odd       = 0.0F;
    sum             = fmaf(a0.x, b0.x, sum);
    odd             = fmaf(a0.y, b0.y, odd);
    sum             = fmaf(a1.x, b1.x, sum);
    odd             = fmaf(a1.y, b1.y, odd);
    sum             = fmaf(a2.x, b2.x, sum);
    odd             = fmaf(a2.y, b2.y, odd);
    sum             = fmaf(a3.x, b3.x, sum);
    odd             = fmaf(a3.y, b3.y, odd);
    return sum + odd;
}

__device__ __forceinline__ uint4 widen8_fp8_to_bf16(uint2 codes) {
    return make_uint4(common::fp8_e4m3x2_to_bf16x2_bits(static_cast<std::uint16_t>(codes.x)),
                      common::fp8_e4m3x2_to_bf16x2_bits(static_cast<std::uint16_t>(codes.x >> 16)),
                      common::fp8_e4m3x2_to_bf16x2_bits(static_cast<std::uint16_t>(codes.y)),
                      common::fp8_e4m3x2_to_bf16x2_bits(static_cast<std::uint16_t>(codes.y >> 16)));
}

// Polymorphic shared-weight readers supporting BF16, FP8_E4M3FN_ROW_BF16, and FP8_E4M3FN_ROW_FP32.
struct Bf16SharedMatrix {
    const __nv_bfloat16* data = nullptr;

    __device__ __forceinline__ uint4 load8(int row, int col, int k) const {
        return common::load_vec<uint4>(data + std::int64_t(row) * k + col);
    }

    __device__ __forceinline__ float row_scale(int) const { return 1.0F; }
};

template <class ScaleT>
struct Fp8RowSharedMatrix {
    const std::uint8_t* codes = nullptr;
    const ScaleT* scales      = nullptr;

    __device__ __forceinline__ uint4 load8(int row, int col, int k) const {
        return widen8_fp8_to_bf16(
            common::load_vec<uint2>(codes + std::int64_t(row) * k + col));
    }

    __device__ __forceinline__ float row_scale(int row) const {
        if constexpr (std::is_same_v<ScaleT, __nv_bfloat16>) {
            return __bfloat162float(scales[row]);
        } else {
            return scales[row];
        }
    }
};

struct NoShared {};

template <class SharedMatrix>
struct SharedDownReader {
    SharedMatrix weights;
    const float* activation = nullptr;
    const float* beta       = nullptr;

    // Single-token accumulate for Regime 1 decode_vector_down (1 warp computes Rows rows).
    template <int Rows>
    __device__ __forceinline__ void accumulate_single(int first_row, float (&out)[Rows]) const {
        const int lane = threadIdx.x & 31;
        const float b  = beta[0];
        float4 x0[2], x1[2];
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int k = (iter * 32 + lane) * 8;
            x0[iter]    = common::load_vec<float4>(activation + k);
            x1[iter]    = common::load_vec<float4>(activation + k + 4);
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const int row = first_row + r;
            float sum     = 0.0F;
#pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int k = (iter * 32 + lane) * 8;
                sum         = dot8_f32_bf16(x0[iter], x1[iter], weights.load8(row, k, I), sum);
            }
            out[r] = common::warp_reduce_sum(sum) * weights.row_scale(row) * b;
        }
    }

    // Multi-token parallel-warp shared down for Regime 2 small::vector_down.
    // Loads each shared down row ONCE into registers across all `tokens` in the batch.
    template <int Rows, int SharedWarps>
    __device__ __forceinline__ void accumulate_batch(int shared_warp, int tokens, int first_row,
                                                     float (&dense)[kSmallBatch][Rows]) const {
        const int lane = threadIdx.x & 31;
        for (int r = shared_warp; r < Rows; r += SharedWarps) {
            const int row = first_row + r;
            uint4 w[2];
#pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int k = (iter * 32 + lane) * 8;
                w[iter]     = weights.load8(row, k, I);
            }
            const float scale = weights.row_scale(row);
            for (int t = 0; t < tokens; ++t) {
                const float bt = beta[t];
                if (bt == 0.0F) {
                    if (!lane) dense[t][r] = 0.0F;
                    continue;
                }
                const float* act = activation + std::int64_t(t) * I;
                float sum        = 0.0F;
#pragma unroll
                for (int iter = 0; iter < 2; ++iter) {
                    const int k     = (iter * 32 + lane) * 8;
                    const float4 x0 = common::load_vec<float4>(act + k);
                    const float4 x1 = common::load_vec<float4>(act + k + 4);
                    sum             = dot8_f32_bf16(x0, x1, w[iter], sum);
                }
                sum = common::warp_reduce_sum(sum);
                if (!lane) dense[t][r] = sum * scale * bt;
            }
        }
    }
};

// Regime 1 & Regime 2 fused front-end:
// Computes 256-row BF16 router + 1-row shared_score + 512-pair shared gate/up SwiGLU in 1 kernel,
// interleaving router warps (every 3rd warp) with shared gate/up warps.
// For Small=true (T=2..16): stages x in SMEM; for Packed=true (AllowA4): also quantizes x -> A4.
template <int Warps, bool Small, bool Packed, class SharedMatrix>
__global__ __launch_bounds__(Warps * 32, 2) void decode_control_shared(
    const __nv_bfloat16* x, const __nv_bfloat16* control, SharedMatrix shared_gu, float* scores,
    float* shared_product, TokenValidity validity, PackedRows small_input, float input_divisor) {
    static_assert(I == 2 * E);
    static_assert(!Packed || Warps * 32 >= H / 16);
    constexpr int vectors = H / 8;
    const int warp        = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    if (!threadIdx.x) pdl::trigger_dependents();
    const int token = Small ? static_cast<int>(blockIdx.y) : 0;
    x += std::int64_t(token) * H;
    if constexpr (Small) {
        __shared__ __align__(16) __nv_bfloat16 staged[H];
        for (int i = threadIdx.x; i < vectors; i += Warps * 32) {
            common::store_vec(staged + i * 8, common::load_vec<uint4>(x + i * 8));
        }
        __syncthreads();
        x = staged;
    }
    scores += std::int64_t(token) * Shape::score_rows;
    shared_product += std::int64_t(token) * I;

    if constexpr (Packed) {
        if (!blockIdx.x && threadIdx.x < H / 16) {
            const auto q = common::quantize_nvfp4_k16(x + threadIdx.x * 16, input_divisor);
            common::store_vec(small_input.codes + std::int64_t(token) * (H / 2) + threadIdx.x * 8,
                              make_uint2(q.codes_lo, q.codes_hi));
            small_input.scales[std::int64_t(token) * (H / 16) + threadIdx.x] = q.scale;
        }
    }

    const int task = static_cast<int>(blockIdx.x) * Warps + warp;
    if (task >= E + I + 1 || !validity.contains(token)) return;

    // Interleave 257 control rows (route == 0, group = 0..256) with 512 shared gate/up rows.
    const int group = task / 3;
    const int slot  = task % 3;
    if (slot == 0) {
        const int row = group;
        float dot     = 0.0F;
#pragma unroll
        for (int v = lane; v < vectors; v += 32) {
            dot = dot8_bf16(common::load_vec<uint4>(x + v * 8),
                            common::load_vec<uint4>(control + std::int64_t(row) * H + v * 8), dot);
        }
        dot = common::warp_reduce_sum(dot);
        if (!lane) scores[row] = dot;
    } else {
        const int row = group * 2 + slot - 1;
        float gate = 0.0F, up = 0.0F;
#pragma unroll
        for (int v = lane; v < vectors; v += 32) {
            const uint4 xv = common::load_vec<uint4>(x + v * 8);
            gate           = dot8_bf16(xv, shared_gu.load8(row, v * 8, H), gate);
            up             = dot8_bf16(xv, shared_gu.load8(row + I, v * 8, H), up);
        }
        gate = common::warp_reduce_sum(gate) * shared_gu.row_scale(row);
        up   = common::warp_reduce_sum(up) * shared_gu.row_scale(row + I);
        if (!lane) shared_product[row] = common::silu(gate) * up;
    }
}

// Standalone shared gate/up kernel for Regime 1 & 2 when called via routed_swiglu (no control).
template <int Warps, class SharedMatrix>
__global__ __launch_bounds__(Warps * 32, 2) void small_shared_gate_only(
    const __nv_bfloat16* x, SharedMatrix shared_gu, float* shared_product) {
    constexpr int vectors = H / 8;
    const int warp        = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int token       = blockIdx.y;
    const int row         = static_cast<int>(blockIdx.x) * Warps + warp;
    if (row >= I) return;
    x += std::int64_t(token) * H;
    float gate = 0.0F, up = 0.0F;
#pragma unroll
    for (int v = lane; v < vectors; v += 32) {
        const uint4 xv = common::load_vec<uint4>(x + v * 8);
        gate           = dot8_bf16(xv, shared_gu.load8(row, v * 8, H), gate);
        up             = dot8_bf16(xv, shared_gu.load8(row + I, v * 8, H), up);
    }
    gate = common::warp_reduce_sum(gate) * shared_gu.row_scale(row);
    up   = common::warp_reduce_sum(up) * shared_gu.row_scale(row + I);
    if (!lane) shared_product[std::int64_t(token) * I + row] = common::silu(gate) * up;
}

// Standalone shared down for Subset == None in Regime 1 & 2.
template <int Warps, class Output, class SharedMatrix>
__global__ __launch_bounds__(Warps * 32, 2) void small_shared_down_only(
    const float* shared_product, SharedMatrix shared_down, const float* beta, Output output) {
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int token = blockIdx.y;
    const int row   = static_cast<int>(blockIdx.x) * Warps + warp;
    if (row >= H) return;
    const float* act = shared_product + std::int64_t(token) * I;
    float sum        = 0.0F;
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int k     = (iter * 32 + lane) * 8;
        const float4 x0 = common::load_vec<float4>(act + k);
        const float4 x1 = common::load_vec<float4>(act + k + 4);
        sum             = dot8_f32_bf16(x0, x1, shared_down.load8(row, k, I), sum);
    }
    sum = common::warp_reduce_sum(sum);
    if (!lane) {
        const std::int64_t index = std::int64_t(token) * H + row;
        const bool live          = output.is_live(token);
        output.store(index,
                     output.initial(index, live) + beta[token] * shared_down.row_scale(row) * sum,
                     live);
    }
}

// Regime 1 (T=1) routed gate+up using CUDA 13.3 native PTX cvt.rn.bf16x2.e2m1x2 + fma.rn.f32.bf16.
// 1 CTA = 4 warps = 4 intermediate rows of 1 routed expert; 8 * 128 = 1024 CTAs fill all 188 SMs.
__global__ __launch_bounds__(128, 4) void decode_vector_gate(
    const __nv_bfloat16* x, ExpertMatrixDeviceView bank, const int* ids, ExpertSubsetKind subset,
    const int* mask, float* product) {
    if (!threadIdx.x) pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int route  = blockIdx.y;
    const int expert = ids[route];
    if (!expert_in_subset(subset, mask, expert)) return;
    const auto weight = resolve_matrix(bank, expert);
    if (!weight.codes) return;
    const int row  = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    float ge = 0.0F, go = 0.0F, ue = 0.0F, uo = 0.0F;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int group = lane * 2 + i * 64;
        const auto g    = load_pairs<H, true>(weight, row, group);
        const auto u    = load_pairs<H, true>(weight, row + I, group);
        const auto* in  = x + group * 16;
        const uint4 x0  = common::load_vec<uint4>(in);
        const uint4 x1  = common::load_vec<uint4>(in + 8);
        const uint4 x2  = common::load_vec<uint4>(in + 16);
        const uint4 x3  = common::load_vec<uint4>(in + 24);
        dot_group_bf16<0>(g, x0, x1, ge, go);
        dot_group_bf16<1>(g, x2, x3, ge, go);
        dot_group_bf16<0>(u, x0, x1, ue, uo);
        dot_group_bf16<1>(u, x2, x3, ue, uo);
    }
    const float gate = common::warp_reduce_sum(ge + go) / weight.divisor;
    const float up   = common::warp_reduce_sum(ue + uo) / weight.divisor;
    if (!lane) {
        product[std::int64_t(route) * I + row] = common::silu(gate) * up;
    }
}

// Regime 1 (T=1) fused K=8 routed down + 1 shared down + residual add.
// Uses vectorized float4 activation loads, native CUDA 13.3 PTX weight dequant, and Rows=8
// (256 CTAs -> saturates all 188 PRO 6000 SMs & 170 RTX 5090 SMs in 1 wave!).
template <int Rows, class Output, class Shared>
__global__ __launch_bounds__((K + !std::is_same_v<Shared, NoShared>) * 32, 2) void decode_vector_down(
    const float* product, ExpertMatrixDeviceView bank, const int* ids, const float* coefficients,
    ExpertSubsetKind subset, const int* mask, Output output, Shared shared) {
    constexpr bool has_shared = !std::is_same_v<Shared, NoShared>;
    __shared__ float partials[K + has_shared][Rows];
    const int lane  = threadIdx.x & 31;
    const int route = threadIdx.x >> 5;
    const int half  = lane >> 4;
    const int group = 2 * (lane & 15);
    pdl::wait_for_dependencies();

    Matrix weight{};
    if (route < K && expert_in_subset(subset, mask, ids[route])) {
        weight = resolve_matrix(bank, ids[route]);
    }

    // Load this warp's 32 FP32 intermediate elements ONCE (8 x float4) before the row tile loop!
    float4 a0{}, a1{}, a2{}, a3{}, b0{}, b1{}, b2{}, b3{};
    float coefficient = 0.0F;
    if (weight.codes) {
        const float* act = product + std::int64_t(route) * I + group * 16;
        a0               = common::load_vec<float4>(act);
        a1               = common::load_vec<float4>(act + 4);
        a2               = common::load_vec<float4>(act + 8);
        a3               = common::load_vec<float4>(act + 12);
        b0               = common::load_vec<float4>(act + 16);
        b1               = common::load_vec<float4>(act + 20);
        b2               = common::load_vec<float4>(act + 24);
        b3               = common::load_vec<float4>(act + 28);
        coefficient      = coefficients[route] / weight.divisor;
    }

    for (int tile = static_cast<int>(blockIdx.x); tile < H / Rows; tile += static_cast<int>(gridDim.x)) {
        const int first_row = tile * Rows;
        if (route < K) {
#pragma unroll
            for (int r = 0; r < Rows; r += 2) {
                float value = 0.0F;
                if (weight.codes) {
                    const auto encoded = load_pairs<I, true>(weight, first_row + r + half, group);
                    float even = 0.0F, odd = 0.0F;
                    dot_group_f32<0>(encoded, a0, a1, a2, a3, even, odd);
                    dot_group_f32<1>(encoded, b0, b1, b2, b3, even, odd);
                    value = common::warp_sum<16>(even + odd) * coefficient;
                }
                if ((lane & 15) == 0) partials[route][r + half] = value;
            }
        }
        if constexpr (has_shared) {
            if (route == K) {
                float tail[Rows]{};
                shared.template accumulate_single<Rows>(first_row, tail);
                if (!lane) {
#pragma unroll
                    for (int r = 0; r < Rows; ++r) partials[K][r] = tail[r];
                }
            }
        }
        __syncthreads();
        if (threadIdx.x < Rows) {
            const int index = first_row + threadIdx.x;
            const bool live = output.is_live(0);
            float value     = 0.0F;
#pragma unroll
            for (int j = 0; j < K + has_shared; ++j) value += partials[j][threadIdx.x];
            output.store(index, output.initial(index, live) + value, live);
        }
        __syncthreads();
    }
}

template <class Output, class Shared = NoShared>
void launch_decode_down(const float* product, const ExpertMatrixDeviceView& bank, const int* ids,
                        const float* coefficients, ExpertSubsetKind subset, const int* mask,
                        Output output, CudaExecutionView execution, Shared shared = {}) {
    constexpr bool has_shared = !std::is_same_v<Shared, NoShared>;
    // Rows=4 -> 512 CTAs gives ~10% max/avg SM imbalance on 188-SM PRO 6000 (0.4% on 170-SM 5090),
    // vs 47% imbalance with Rows=8 (256 CTAs), while keeping 2+ CTAs/SM resident.
    constexpr int rows   = 4;
    constexpr int blocks = H / rows;
    CUDA_CHECK(pdl::launch_dependent(
        {dim3(blocks), dim3((K + has_shared) * 32), 0, execution.stream()},
        decode_vector_down<rows, Output, Shared>, product, bank, ids, coefficients, subset, mask,
        output, shared));
}

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048::decode
