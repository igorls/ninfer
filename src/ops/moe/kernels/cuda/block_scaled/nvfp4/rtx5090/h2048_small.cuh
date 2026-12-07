#pragma once

#include "core/pdl.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/quant/nvfp4.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_decode.cuh"
#include "ops/moe/kernels/cuda/routing/topk.cuh"

#include <type_traits>

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048::small_batch {

using decode::E;
using decode::H;
using decode::I;
using decode::K;

// Block-wide inclusive prefix sum over E = 256 threads (8 warps).
__device__ __forceinline__ int inclusive_scan_256(int value, int (&warp_totals)[E / 32]) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int other = __shfl_up_sync(0xffffffffu, value, d);
        if (lane >= d) value += other;
    }
    if (lane == 31) warp_totals[warp] = value;
    __syncthreads();
    if (!warp) {
        int sum = lane < (E / 32) ? warp_totals[lane] : 0;
#pragma unroll
        for (int d = 1; d < (E / 32); d <<= 1) {
            const int other = __shfl_up_sync(0xffffffffu, sum, d);
            if (lane >= d) sum += other;
        }
        if (lane < (E / 32)) warp_totals[lane] = sum;
    }
    __syncthreads();
    const int out = value + (warp ? warp_totals[warp - 1] : 0);
    // Ensure every warp finishes reading warp_totals before a caller can reuse the buffer.
    __syncthreads();
    return out;
}

// Compacts up to kSmallBatch * K = 128 route assignments into a dense list of unique active
// experts, each carrying a 16-bit token bitmask and 16 packed 3-bit route ranks.
__device__ __forceinline__ void compact(const int* ids, int tokens, SmallGroups groups) {
    static_assert(kSmallBatch * K <= E);
    __shared__ unsigned masks[E];
    __shared__ unsigned slots[2][E];
    __shared__ int scan[E / 32];
    const int tid = threadIdx.x;
    masks[tid] = slots[0][tid] = slots[1][tid] = 0u;
    __syncthreads();
    if (tid < tokens * K) {
        const int expert = ids[tid];
        if (expert >= 0) {
            const int token = tid / K;
            const int rank  = tid % K;
            atomicOr(masks + expert, 1u << token);
            atomicOr(&slots[token >> 3][expert], static_cast<unsigned>(rank) << (3 * (token & 7)));
        }
    }
    __syncthreads();
    const int end = inclusive_scan_256(masks[tid] != 0u ? 1 : 0, scan);
    if (masks[tid]) {
        groups.list[end - 1] = {tid, masks[tid], {slots[0][tid], slots[1][tid]}};
    }
    if (tid == E - 1) *groups.count = end;
}

__device__ __forceinline__ int assignment_for(SmallExpert group, int token) {
    return token * K + static_cast<int>((group.slots[token >> 3] >> (3 * (token & 7))) & (K - 1));
}

// Fused top-8 softmax route selection + sigmoid shared gate (+ expert compaction when Group=true).
template <bool Group>
__global__ void decode_select(const float* scores, int* ids, float* coefficients, float* beta,
                              TokenValidity validity, int tokens, SmallGroups groups) {
    __shared__ float logits[Group ? (E / 32) : 1][K];
    if (!threadIdx.x) pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    if constexpr (Group) {
        const int warp = threadIdx.x >> 5;
        for (int t = warp; t < tokens; t += (E / 32)) {
            routing::select_experts<Shape, true>(
                scores + std::int64_t(t) * Shape::score_rows, ids + t * K, coefficients + t * K,
                beta + t, logits[warp], validity.contains(t));
        }
        __syncthreads();
        compact(ids, tokens, groups);
    } else {
        routing::select_experts<Shape, true>(scores, ids, coefficients, beta, logits[0],
                                             validity.contains(0));
    }
}

// Standalone Regime 2 grouping kernel for routed_swiglu (caller supplies routes).
__global__ void group_routes(const int* ids, int tokens, SmallGroups groups) {
    if (!threadIdx.x) pdl::trigger_dependents();
    compact(ids, tokens, groups);
}

// Standalone Regime 2 input A4 quantization for routed_swiglu AllowA4 (1 CTA per token, 128 threads).
__global__ void quantize_small_input(const __nv_bfloat16* x, PackedRows input, float divisor) {
    if (!threadIdx.x) pdl::trigger_dependents();
    const int token = blockIdx.x;
    const int group = threadIdx.x;
    const auto q    = common::quantize_nvfp4_k16(x + std::int64_t(token) * H + group * 16, divisor);
    common::store_vec(input.codes + std::int64_t(token) * (H / 2) + group * 8,
                      make_uint2(q.codes_lo, q.codes_hi));
    input.scales[std::int64_t(token) * (H / 16) + group] = q.scale;
}

// Blackwell native W4A4 mma_nvfp4_e4m3 row-pair holder.
// Loads two weight rows ONCE into warp registers (4 x uint4 for H=2048, 1 x uint4 for I=512).
// Each lane quad supplies a disjoint K64 segment into both A (weight rows) and B (activation);
// the 8 diagonal MMA outputs (lanes 0,4,9,13,18,22,27,31) reduce via {4, 9, 18} XOR shuffles.
template <int Features>
struct PackedRowPair {
    static_assert(Features % 512 == 0);
    static constexpr int chunks = Features / 512;
    uint4 codes[chunks];
    unsigned scales[chunks];

    __device__ __forceinline__ void load(decode::Matrix w, int first, int second) {
        const int lane = threadIdx.x & 31;
#pragma unroll
        for (int i = 0; i < chunks; ++i) {
            const int k   = i * 8 + (lane >> 2);
            const int col = k * 32 + (lane & 3) * 4;
            const auto* a = w.codes + std::int64_t(first) * (Features / 2) + col;
            const auto* b = w.codes + std::int64_t(second) * (Features / 2) + col;
            codes[i]      = make_uint4(common::load_vec<unsigned>(a), common::load_vec<unsigned>(b),
                                       common::load_vec<unsigned>(a + 16),
                                       common::load_vec<unsigned>(b + 16));
            scales[i]     = common::load_vec<unsigned>(
                w.scales +
                common::nvfp4_scale_byte_offset((lane & 1) ? second : first, k * 4, Features));
        }
    }

    __device__ __forceinline__ float2 dot(PackedRows input, int row_index) const {
        const int lane    = threadIdx.x & 31;
        const int segment = lane >> 2;
        float c[4]{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
        for (int i = 0; i < chunks; ++i) {
            const int k   = i * 8 + segment;
            const auto* b = input.codes + std::int64_t(row_index) * (Features / 2) + k * 32 +
                            (lane & 3) * 4;
            const unsigned bs = common::load_vec<unsigned>(
                input.scales + std::int64_t(row_index) * (Features / 16) + k * 4);
            const uint4 a = codes[i];
            common::mma_nvfp4_e4m3(c[0], c[1], c[2], c[3], a.x, a.y, a.z, a.w,
                                   common::load_vec<unsigned>(b),
                                   common::load_vec<unsigned>(b + 16), scales[i], bs);
        }
        float lo = (segment & 1) ? c[1] : c[0];
        float hi = (segment & 1) ? c[3] : c[2];
#pragma unroll
        for (int delta : {4, 9, 18}) {
            lo += __shfl_xor_sync(0xffffffffu, lo, delta);
            hi += __shfl_xor_sync(0xffffffffu, hi, delta);
        }
        return make_float2(lo, hi);
    }
};

__device__ __forceinline__ float rescale_safe(float v, float factor, float weight_divisor,
                                              float input_divisor, float coefficient = 1.0F) {
    return isfinite(factor) && (factor != 0.0F || coefficient == 0.0F)
               ? v * factor
               : static_cast<float>(static_cast<double>(v) * coefficient / weight_divisor /
                                    input_divisor);
}

// Regime 2 (T = 2..16) expert-grouped gate+up + SwiGLU (+ fused A4 pack when Packed=true).
// Loads each unique active expert's gate+up weights ONCE into warp registers across all tokens!
template <bool Packed>
__global__ __launch_bounds__(256, 2) void small_vector_gate(
    const __nv_bfloat16* x, ExpertMatrixDeviceView bank, SmallGroups groups,
    ExpertSubsetKind subset, const int* mask, float* product_f32, PackedRows input,
    PackedRows packed_product, float gu_divisor, float down_divisor) {
    constexpr int warps = 8;
    constexpr int rows  = Packed ? 16 : 8;
    __shared__ float values[Packed ? kSmallBatch : 1][rows];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (!threadIdx.x) pdl::trigger_dependents();
    pdl::wait_for_dependencies();

    const int count = *groups.count;
    const int total = count * (I / rows);
    for (int tile = static_cast<int>(blockIdx.x); tile < total; tile += static_cast<int>(gridDim.x)) {
        const int first  = (tile % (I / rows)) * rows;
        const auto group = groups.list[tile / (I / rows)];
        if (!expert_in_subset(subset, mask, group.expert)) continue;
        const auto w = decode::resolve_matrix(bank, group.expert);

#pragma unroll
        for (int panel = 0; panel < rows / warps; ++panel) {
            const int row = first + panel * warps + warp;
            PackedRowPair<H> packed;
            decode::GroupPair g[2], u[2];
            if (w.codes) {
                if constexpr (Packed) {
                    packed.load(w, row, row + I);
                } else {
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int k_group = lane * 2 + i * 64;
                        g[i]              = decode::load_pairs<H>(w, row, k_group);
                        u[i]              = decode::load_pairs<H>(w, row + I, k_group);
                    }
                }
            }
            for (unsigned live = group.tokens; live; live &= live - 1) {
                const int t = __ffs(live) - 1;
                float v     = 0.0F;
                if (w.codes) {
                    float gate, up;
                    if constexpr (Packed) {
                        const float2 dot   = packed.dot(input, t);
                        const float factor = 1.0F / (gu_divisor * w.divisor);
                        gate               = rescale_safe(dot.x, factor, w.divisor, gu_divisor);
                        up                 = rescale_safe(dot.y, factor, w.divisor, gu_divisor);
                    } else {
                        float ge = 0.0F, go = 0.0F, ue = 0.0F, uo = 0.0F;
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const auto* in = x + std::int64_t(t) * H + (lane * 2 + i * 64) * 16;
                            const uint4 x0 = common::load_vec<uint4>(in);
                            const uint4 x1 = common::load_vec<uint4>(in + 8);
                            const uint4 x2 = common::load_vec<uint4>(in + 16);
                            const uint4 x3 = common::load_vec<uint4>(in + 24);
                            decode::dot_group_bf16<0>(g[i], x0, x1, ge, go);
                            decode::dot_group_bf16<1>(g[i], x2, x3, ge, go);
                            decode::dot_group_bf16<0>(u[i], x0, x1, ue, uo);
                            decode::dot_group_bf16<1>(u[i], x2, x3, ue, uo);
                        }
                        gate = common::warp_reduce_sum(ge + go) / w.divisor;
                        up   = common::warp_reduce_sum(ue + uo) / w.divisor;
                    }
                    v = common::silu(gate) * up;
                }
                if (!lane) {
                    if constexpr (Packed) {
                        values[t][panel * warps + warp] = v;
                    } else {
                        product_f32[std::int64_t(assignment_for(group, t)) * I + row] = v;
                    }
                }
            }
        }

        if constexpr (Packed) {
            __syncthreads();
            const int t          = threadIdx.x >> 3;
            const int pair       = threadIdx.x & 7;
            const bool live      = t < kSmallBatch && (((group.tokens >> t) & 1u) != 0u);
            const unsigned peers = __ballot_sync(0xffffffffu, live);
            if (live) {
                const float2 v = common::load_vec<float2>(values[t] + pair * 2);
                float m        = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
                for (int d = 1; d < 8; d <<= 1) {
                    m = fmaxf(m, __shfl_xor_sync(peers, m, d, 8));
                }
                const std::uint8_t sc = common::nvfp4_activation_scale(m, down_divisor);
                const std::uint8_t code =
                    common::quantize_nvfp4_activation_pair(v, down_divisor, sc);
                const int a = assignment_for(group, t);
                packed_product.codes[std::int64_t(a) * (I / 2) + first / 2 + pair] = code;
                if (!pair) {
                    packed_product.scales[std::int64_t(a) * (I / 16) + first / 16] = sc;
                }
            }
            __syncthreads();
        }
    }
}

// Regime 2 (T = 2..16) expert-grouped down + parallel-warp shared down + deterministic reduction.
// Rows = 4 -> H / 4 = 512 CTAs balances evenly across 188-SM PRO 6000 & 170-SM RTX 5090 and
// avoids A16 register spills.
template <bool Packed, int Rows, class Output, class Shared>
__global__ __launch_bounds__((8 + 2 * !std::is_same_v<Shared, decode::NoShared>) * 32, 2)
void small_vector_down(const float* product_f32, PackedRows packed_product,
                       ExpertMatrixDeviceView bank, SmallGroups groups, const float* alpha,
                       ExpertSubsetKind subset, const int* mask, int tokens, float down_divisor,
                       Output out, Shared shared) {
    constexpr bool has_shared = !std::is_same_v<Shared, decode::NoShared>;
    __shared__ float partial[kSmallBatch * K][Rows];
    __shared__ float dense[has_shared ? kSmallBatch : 1][Rows];
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int first = static_cast<int>(blockIdx.x) * Rows;

    for (int i = threadIdx.x; i < tokens * K * Rows; i += static_cast<int>(blockDim.x)) {
        partial[i / Rows][i % Rows] = 0.0F;
    }
    pdl::wait_for_dependencies();
    __syncthreads();

    if (warp < 8) {
        const int count = *groups.count;
        for (int i = warp; i < count; i += 8) {
            const auto group = groups.list[i];
            if (!expert_in_subset(subset, mask, group.expert)) continue;
            const auto w = decode::resolve_matrix(bank, group.expert);
            if (!w.codes) continue;

            PackedRowPair<I> packed[Rows / 2];
            decode::GroupPair weights[Rows / 2];
#pragma unroll
            for (int r = 0; r < Rows; r += 2) {
                if constexpr (Packed) {
                    packed[r / 2].load(w, first + r, first + r + 1);
                } else {
                    weights[r / 2] =
                        decode::load_pairs<I>(w, first + r + (lane >> 4), 2 * (lane & 15));
                }
            }

            for (unsigned live = group.tokens; live; live &= live - 1) {
                const int t = __ffs(live) - 1;
                const int a = assignment_for(group, t);
                if constexpr (Packed) {
                    const float coefficient = alpha[a];
                    const float factor      = coefficient / (w.divisor * down_divisor);
#pragma unroll
                    for (int r = 0; r < Rows; r += 2) {
                        const float2 v = packed[r / 2].dot(packed_product, a);
                        if (!lane) {
                            common::store_vec(
                                partial[a] + r,
                                make_float2(
                                    rescale_safe(v.x, factor, w.divisor, down_divisor, coefficient),
                                    rescale_safe(v.y, factor, w.divisor, down_divisor,
                                                 coefficient)));
                        }
                    }
                } else {
                    const float* act = product_f32 + std::int64_t(a) * I + (lane & 15) * 32;
                    const float4 a0  = common::load_vec<float4>(act);
                    const float4 a1  = common::load_vec<float4>(act + 4);
                    const float4 a2  = common::load_vec<float4>(act + 8);
                    const float4 a3  = common::load_vec<float4>(act + 12);
                    const float4 b0  = common::load_vec<float4>(act + 16);
                    const float4 b1  = common::load_vec<float4>(act + 20);
                    const float4 b2  = common::load_vec<float4>(act + 24);
                    const float4 b3  = common::load_vec<float4>(act + 28);
                    const float coefficient = alpha[a] / w.divisor;
#pragma unroll
                    for (int r = 0; r < Rows; r += 2) {
                        float e = 0.0F, o = 0.0F;
                        decode::dot_group_f32<0>(weights[r / 2], a0, a1, a2, a3, e, o);
                        decode::dot_group_f32<1>(weights[r / 2], b0, b1, b2, b3, e, o);
                        const float v = common::warp_sum<16>(e + o) * coefficient;
                        if ((lane & 15) == 0) partial[a][r + (lane >> 4)] = v;
                    }
                }
            }
        }
    } else if constexpr (has_shared) {
        shared.template accumulate_batch<Rows, 2>(warp - 8, tokens, first, dense);
    }

    __syncthreads();
    for (int i = threadIdx.x; i < tokens * Rows; i += static_cast<int>(blockDim.x)) {
        const int t          = i / Rows;
        const int r          = i % Rows;
        const std::int64_t idx = std::int64_t(t) * H + first + r;
        const bool live      = out.is_live(t);
        float v              = out.initial(idx, live);
        if constexpr (has_shared) v += dense[t][r];
        // Deterministic fixed expert-rank reduction order j = 0..7.
#pragma unroll
        for (int j = 0; j < K; ++j) v += partial[t * K + j][r];
        out.store(idx, v, live);
    }
}

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048::small_batch
