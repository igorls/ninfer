#include "ninfer/ops/dflash2_attention.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/graph_profile.h"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/convert.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::dflash2 {
namespace {

using namespace ninfer::ops::common;

constexpr int kHeadDim    = 128;
constexpr int kKeyBlock   = 16;
constexpr int kWarps      = 4;
constexpr int kQTileRows  = kWarps * 16; // 64 query rows per CTA
constexpr int kMaxSplits  = 32;

struct AttentionPlan {
    int num_q_tiles = 1;
    int num_splits  = 1;
    int group       = 8;
};

inline std::size_t align_up(std::size_t bytes, std::size_t alignment = 256) {
    return (bytes + alignment - 1) & ~(alignment - 1);
}

void validate_geometry_and_window(AttentionHeadGeometry geometry, std::uint32_t window,
                                  std::int32_t batch_size, std::int32_t tokens,
                                  const char* op) {
    if (geometry.head_dim != kHeadDim || geometry.kv_heads <= 0 || geometry.query_heads <= 0 ||
        (geometry.query_heads % geometry.kv_heads) != 0) {
        throw std::invalid_argument(std::string(op) +
                                    ": requires D=128 and query_heads divisible by kv_heads");
    }
    const int group = geometry.query_heads / geometry.kv_heads;
    if (group != 1 && group != 2 && group != 4 && group != 8) {
        throw std::invalid_argument(std::string(op) + ": GQA group ratio must be in {1,2,4,8}");
    }
    if (window == 0 || batch_size <= 0 || tokens < 1 || tokens > 16) {
        throw std::invalid_argument(std::string(op) + ": invalid window, batch_size, or tokens");
    }
}

AttentionPlan make_plan(AttentionHeadGeometry geometry, std::uint32_t window, ContextBucket bucket,
                        std::int32_t batch_size, std::int32_t tokens,
                        std::int32_t multiprocessor_count) {
    const int group       = geometry.query_heads / geometry.kv_heads;
    const int q_rows      = group * tokens;
    const int num_q_tiles = (q_rows + kQTileRows - 1) / kQTileRows;
    const int max_ctx     = static_cast<int>(std::min<std::uint64_t>(
        context_bucket_tokens(bucket), std::uint64_t(window)));
    // Each split handles at least 64 context keys (4 key-blocks of 16) so split overhead stays tiny.
    const int max_useful = std::clamp((max_ctx + 63) / 64, 1, kMaxSplits);
    const int base_ctas  = std::max(1, batch_size * geometry.kv_heads * num_q_tiles);
    const int sm_target  = std::max(1, multiprocessor_count);
    // Saturate PRO 6000 (188 SMs) / 5090 (170 SMs) cleanly while keeping single-split when small.
    const int desired_splits = (sm_target + base_ctas - 1) / base_ctas;
    const int num_splits     = std::clamp(desired_splits, 1, max_useful);
    return {num_q_tiles, num_splits, group};
}

__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(kFullWarpMask, v, 1));
    v = fmaxf(v, __shfl_xor_sync(kFullWarpMask, v, 2));
    return v;
}

__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(kFullWarpMask, v, 1);
    v += __shfl_xor_sync(kFullWarpMask, v, 2);
    return v;
}

// ============================================================================
// Blackwell Split-K FlashAttention-2 kernel (D=128, m16n8k16 BF16 QK^T + FP16/BF16 PV)
//
// Grid: (num_q_tiles, Hkv * num_splits, B)
// Block: 4 warps = 128 threads; each warp owns 16 query rows (row r = w * group + g).
// Split `s = num_splits - 1` handles both its context slice AND the temporary query block
// [0..valid_cols), guaranteeing every query sees all live causal/symmetric query keys.
// ============================================================================
template <bool Causal, bool DirectOutput, bool ContextVIsFp16>
__global__ __launch_bounds__(kWarps * 32) void split_k_sliding_window_kernel(
    const __nv_bfloat16* __restrict__ q_ptr, const __nv_bfloat16* __restrict__ qk_ptr,
    const __nv_bfloat16* __restrict__ qv_ptr, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ valid_columns, const std::byte* __restrict__ ctx_k_base,
    const std::int64_t* __restrict__ ctx_k_offsets, std::size_t ctx_k_field_offset,
    const std::byte* __restrict__ ctx_v_base, const std::int64_t* __restrict__ ctx_v_offsets,
    std::size_t ctx_v_field_offset, std::uint32_t ctx_capacity, std::uint32_t ctx_padded_capacity,
    int hq, int hkv, int group, int width, int window, float scale, int num_splits,
    float* __restrict__ partial_acc, float* __restrict__ partial_m, float* __restrict__ partial_l,
    __nv_bfloat16* __restrict__ out_ptr) {
    // Shared memory: 16x128 BF16 K (4 KB) + 128x16 transposed V (4 KB) = 8 KB total!
    // Transposed V [128][16] allows 1-instruction 32-bit loads for m16n8k16 B operands.
    __shared__ __align__(16) __nv_bfloat16 smem_k[kKeyBlock][kHeadDim];
    __shared__ __align__(16) std::uint16_t smem_vt[kHeadDim][kKeyBlock];

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int gid    = lane >> 2; // 0..7
    const int t      = lane & 3;  // 0..3
    const int q_tile = blockIdx.x;
    const int kv_h   = blockIdx.y / num_splits;
    const int split  = blockIdx.y % num_splits;
    const int b      = blockIdx.z;

    pdl::wait_for_dependencies();

    const int valid_cols  = valid_columns[b];
    const int q_rows_max  = group * width;
    const int warp_r_base = q_tile * kQTileRows + warp * 16;
    const int r0          = warp_r_base + gid;
    const int r1          = r0 + 8;

    const int w0    = r0 < q_rows_max ? (r0 / group) : width;
    const int g0    = r0 < q_rows_max ? (r0 % group) : 0;
    const int w1    = r1 < q_rows_max ? (r1 / group) : width;
    const int g1    = r1 < q_rows_max ? (r1 % group) : 0;
    const bool act0 = (r0 < q_rows_max) && (w0 < valid_cols);
    const bool act1 = (r1 < q_rows_max) && (w1 < valid_cols);

    // Early out if entire batch row has 0 valid columns: zero outputs cleanly without reading KV.
    // For Split-K (!DirectOutput), split_k_reduce_kernel zeroes out_ptr directly when
    // w >= valid_columns[b] without reading partials, so skip partial stores completely.
    if (valid_cols <= 0) {
        if constexpr (DirectOutput) {
            if (r0 < q_rows_max) {
                const int qh = kv_h * group + g0;
                auto* dst    = out_ptr + ((std::int64_t(b) * width + w0) * hq + qh) * kHeadDim;
                for (int d = t * 2; d < kHeadDim; d += 8) {
                    dst[d]     = __float2bfloat16_rn(0.0f);
                    dst[d + 1] = __float2bfloat16_rn(0.0f);
                }
            }
            if (r1 < q_rows_max) {
                const int qh = kv_h * group + g1;
                auto* dst    = out_ptr + ((std::int64_t(b) * width + w1) * hq + qh) * kHeadDim;
                for (int d = t * 2; d < kHeadDim; d += 8) {
                    dst[d]     = __float2bfloat16_rn(0.0f);
                    dst[d + 1] = __float2bfloat16_rn(0.0f);
                }
            }
        }
        if (tid == 0) pdl::trigger_dependents();
        return;
    }

    const int pos_l = positions[b * width + 0];

    // Context visible range across the entire block: [ctx_start, pos_l).
    const int ctx_start        = max(0, pos_l - window + 1);
    const int ctx_total        = max(0, pos_l - ctx_start);
    const int num_ctx_blocks   = (ctx_total + kKeyBlock - 1) / kKeyBlock;
    const int blocks_per_split = (num_ctx_blocks + num_splits - 1) / num_splits;
    const int blk_begin        = split * blocks_per_split;
    const int blk_end          = min(num_ctx_blocks, blk_begin + blocks_per_split);

    // 0-ULP exact empty Split-K skip: non-final splits with zero context blocks are never read
    // by split_k_reduce_kernel, so exit before loading Q or writing partial zeros.
    if constexpr (!DirectOutput) {
        if (blk_begin >= blk_end && split != num_splits - 1) {
            if (tid == 0) pdl::trigger_dependents();
            return;
        }
    }

    const int p0 = act0 ? positions[b * width + w0] : 0;
    const int p1 = act1 ? positions[b * width + w1] : 0;

    // Load warp's 16x128 Q fragment into registers (8 K-steps of 16 -> 32 unsigned regs).
    unsigned q_frag[8][4];
    {
        const __nv_bfloat16* q0_src =
            act0 ? (q_ptr + ((std::int64_t(b) * width + w0) * hq + (kv_h * group + g0)) * kHeadDim)
                 : nullptr;
        const __nv_bfloat16* q1_src =
            act1 ? (q_ptr + ((std::int64_t(b) * width + w1) * hq + (kv_h * group + g1)) * kHeadDim)
                 : nullptr;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d_lo = ks * 16 + 2 * t;
            const int d_hi = d_lo + 8;
            if (act0) {
                q_frag[ks][0] = load_vec<unsigned>(q0_src + d_lo);
                q_frag[ks][2] = load_vec<unsigned>(q0_src + d_hi);
            } else {
                q_frag[ks][0] = 0u;
                q_frag[ks][2] = 0u;
            }
            if (act1) {
                q_frag[ks][1] = load_vec<unsigned>(q1_src + d_lo);
                q_frag[ks][3] = load_vec<unsigned>(q1_src + d_hi);
            } else {
                q_frag[ks][1] = 0u;
                q_frag[ks][3] = 0u;
            }
        }
    }

    float acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc[dt][0] = 0.0f;
        acc[dt][1] = 0.0f;
        acc[dt][2] = 0.0f;
        acc[dt][3] = 0.0f;
    }
    float m0 = -CUDART_INF_F, l0 = 0.0f;
    float m1 = -CUDART_INF_F, l1 = 0.0f;

    const __nv_bfloat16* rec_k = nullptr;
    const std::uint16_t* rec_v = nullptr;
    if (ctx_total > 0 && blk_begin < blk_end) {
        const auto k_off = ctx_k_offsets[b];
        const auto v_off = ctx_v_offsets[b];
        rec_k            = reinterpret_cast<const __nv_bfloat16*>(
            ctx_k_base + k_off + ctx_k_field_offset) +
                std::int64_t(kv_h) * ctx_padded_capacity * kHeadDim;
        rec_v = reinterpret_cast<const std::uint16_t*>(
                    ctx_v_base + v_off + ctx_v_field_offset) +
                std::int64_t(kv_h) * ctx_padded_capacity * kHeadDim;
    }

    auto process_block = [&](int key_pos_base, int key_count, bool is_query_block) {
        // Compute S = Q @ K^T -> s0 (keys 0..7) and s1 (keys 8..15)
        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d_lo = ks * 16 + 2 * t;
            const int d_hi = d_lo + 8;
            const unsigned kb0_0 = load_vec<unsigned>(&smem_k[gid][d_lo]);
            const unsigned kb1_0 = load_vec<unsigned>(&smem_k[gid][d_hi]);
            const unsigned kb0_1 = load_vec<unsigned>(&smem_k[gid + 8][d_lo]);
            const unsigned kb1_1 = load_vec<unsigned>(&smem_k[gid + 8][d_hi]);
            mma_bf16(s0[0], s0[1], s0[2], s0[3], q_frag[ks][0], q_frag[ks][1], q_frag[ks][2],
                     q_frag[ks][3], kb0_0, kb1_0);
            mma_bf16(s1[0], s1[1], s1[2], s1[3], q_frag[ks][0], q_frag[ks][1], q_frag[ks][2],
                     q_frag[ks][3], kb0_1, kb1_1);
        }

        // Apply scale and exact causal/symmetric sliding-window mask.
        const auto mask_score = [&](float val, bool active_q, int q_pos, int k_local) -> float {
            if (!active_q || k_local >= key_count) return -CUDART_INF_F;
            const int k_pos = key_pos_base + k_local;
            if constexpr (Causal) {
                const int diff = q_pos - k_pos;
                if (diff < 0 || diff >= window) return -CUDART_INF_F;
            } else {
                const int diff = q_pos - k_pos;
                if (diff >= window || -diff >= window) return -CUDART_INF_F;
            }
            return val * scale;
        };

        const int k0 = 2 * t;
        const int k1 = k0 + 1;
        const int k2 = 8 + 2 * t;
        const int k3 = k2 + 1;

        s0[0] = mask_score(s0[0], act0, p0, k0);
        s0[1] = mask_score(s0[1], act0, p0, k1);
        s1[0] = mask_score(s1[0], act0, p0, k2);
        s1[1] = mask_score(s1[1], act0, p0, k3);

        s0[2] = mask_score(s0[2], act1, p1, k0);
        s0[3] = mask_score(s0[3], act1, p1, k1);
        s1[2] = mask_score(s1[2], act1, p1, k2);
        s1[3] = mask_score(s1[3], act1, p1, k3);

        // Online softmax update for row0 and row1.
        const float mb0 = quad_max(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1])));
        const float mb1 = quad_max(fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3])));

        const bool has0  = (mb0 > -CUDART_INF_F);
        const bool has1  = (mb1 > -CUDART_INF_F);
        const float mn0  = has0 ? fmaxf(m0, mb0) : m0;
        const float mn1  = has1 ? fmaxf(m1, mb1) : m1;
        const float a0   = (has0 && m0 > -CUDART_INF_F) ? expf(m0 - mn0) : (has0 ? 0.0f : 1.0f);
        const float a1   = (has1 && m1 > -CUDART_INF_F) ? expf(m1 - mn1) : (has1 ? 0.0f : 1.0f);

        if (has0 || has1) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                acc[dt][0] *= a0;
                acc[dt][1] *= a0;
                acc[dt][2] *= a1;
                acc[dt][3] *= a1;
            }
            l0 *= a0;
            l1 *= a1;
            m0 = mn0;
            m1 = mn1;
        }

        const float p00 = (has0 && s0[0] > -CUDART_INF_F) ? expf(s0[0] - mn0) : 0.0f;
        const float p01 = (has0 && s0[1] > -CUDART_INF_F) ? expf(s0[1] - mn0) : 0.0f;
        const float p02 = (has0 && s1[0] > -CUDART_INF_F) ? expf(s1[0] - mn0) : 0.0f;
        const float p03 = (has0 && s1[1] > -CUDART_INF_F) ? expf(s1[1] - mn0) : 0.0f;

        const float p10 = (has1 && s0[2] > -CUDART_INF_F) ? expf(s0[2] - mn1) : 0.0f;
        const float p11 = (has1 && s0[3] > -CUDART_INF_F) ? expf(s0[3] - mn1) : 0.0f;
        const float p12 = (has1 && s1[2] > -CUDART_INF_F) ? expf(s1[2] - mn1) : 0.0f;
        const float p13 = (has1 && s1[3] > -CUDART_INF_F) ? expf(s1[3] - mn1) : 0.0f;

        l0 += quad_sum((p00 + p01) + (p02 + p03));
        l1 += quad_sum((p10 + p11) + (p12 + p13));

        // O += P @ V: exact lane match with m16n8k16 Matrix A!
        if (!is_query_block && ContextVIsFp16) {
            const unsigned pa0 = pack_f16x2(p00, p01);
            const unsigned pa1 = pack_f16x2(p10, p11);
            const unsigned pa2 = pack_f16x2(p02, p03);
            const unsigned pa3 = pack_f16x2(p12, p13);
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int d          = dt * 8 + gid;
                const unsigned vb0   = load_vec<unsigned>(&smem_vt[d][2 * t]);
                const unsigned vb1   = load_vec<unsigned>(&smem_vt[d][8 + 2 * t]);
                mma_f16(acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3], pa0, pa1, pa2, pa3, vb0,
                        vb1);
            }
        } else {
            const unsigned pa0 = pack_bf16x2(p00, p01);
            const unsigned pa1 = pack_bf16x2(p10, p11);
            const unsigned pa2 = pack_bf16x2(p02, p03);
            const unsigned pa3 = pack_bf16x2(p12, p13);
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int d          = dt * 8 + gid;
                const unsigned vb0   = load_vec<unsigned>(&smem_vt[d][2 * t]);
                const unsigned vb1   = load_vec<unsigned>(&smem_vt[d][8 + 2 * t]);
                mma_bf16(acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3], pa0, pa1, pa2, pa3, vb0,
                         vb1);
            }
        }
    };

    // 1. Iterate over this split's committed cyclic context key blocks.
    for (int blk = blk_begin; blk < blk_end; ++blk) {
        const int key_pos_base = ctx_start + blk * kKeyBlock;
        const int key_count    = min(kKeyBlock, pos_l - key_pos_base);

        // Cooperatively load K[16, 128] and V^T[128, 16]: 128 threads x 16 = 2048 elements = 16 passes
        // Use 256 uint4 loads (2 per thread for K, 2 per thread for V)!
        for (int idx = tid; idx < kKeyBlock * (kHeadDim / 8); idx += kWarps * 32) {
            const int lk = idx >> 4;        // 0..15
            const int d0 = (idx & 15) << 3; // 0..120 step 8
            uint4 kv     = make_uint4(0, 0, 0, 0);
            uint4 vv     = make_uint4(0, 0, 0, 0);
            if (lk < key_count) {
                const std::uint32_t slot =
                    static_cast<std::uint32_t>(key_pos_base + lk) % ctx_capacity;
                kv = *reinterpret_cast<const uint4*>(rec_k + std::int64_t(slot) * kHeadDim + d0);
                vv = *reinterpret_cast<const uint4*>(rec_v + std::int64_t(slot) * kHeadDim + d0);
            }
            *reinterpret_cast<uint4*>(&smem_k[lk][d0]) = kv;
            const auto* v_words                        = reinterpret_cast<const std::uint16_t*>(&vv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                smem_vt[d0 + j][lk] = v_words[j];
            }
        }
        __syncthreads();

        process_block(key_pos_base, key_count, false);
        __syncthreads();
    }

    // 2. Final split also processes the temporary query block [0 .. valid_cols) (W <= 16 = 1 block!).
    if (split == num_splits - 1) {
        for (int idx = tid; idx < kKeyBlock * (kHeadDim / 8); idx += kWarps * 32) {
            const int lk = idx >> 4;
            const int d0 = (idx & 15) << 3;
            uint4 kv     = make_uint4(0, 0, 0, 0);
            uint4 vv     = make_uint4(0, 0, 0, 0);
            if (lk < valid_cols) {
                const std::int64_t off = ((std::int64_t(b) * width + lk) * hkv + kv_h) * kHeadDim + d0;
                kv                     = *reinterpret_cast<const uint4*>(qk_ptr + off);
                vv                     = *reinterpret_cast<const uint4*>(qv_ptr + off);
            }
            *reinterpret_cast<uint4*>(&smem_k[lk][d0]) = kv;
            const auto* v_words                        = reinterpret_cast<const std::uint16_t*>(&vv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                smem_vt[d0 + j][lk] = v_words[j];
            }
        }
        __syncthreads();

        process_block(pos_l, valid_cols, true);
        __syncthreads();
    }

    // 3. Emit final output (DirectOutput) or split partial (acc, m, l).
    // Note: in m16n8 output C for dt in 0..15:
    //   acc[dt][0] -> (row0, dt*8 + 2*t),     acc[dt][1] -> (row0, dt*8 + 2*t + 1)
    //   acc[dt][2] -> (row1, dt*8 + 2*t),     acc[dt][3] -> (row1, dt*8 + 2*t + 1)
    if constexpr (DirectOutput) {
        if (r0 < q_rows_max) {
            const int qh      = kv_h * group + g0;
            const float inv_l = (act0 && l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            auto* dst         = out_ptr + ((std::int64_t(b) * width + w0) * hq + qh) * kHeadDim;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int d0   = dt * 8 + 2 * t;
                dst[d0]        = __float2bfloat16_rn(act0 ? acc[dt][0] * inv_l : 0.0f);
                dst[d0 + 1]    = __float2bfloat16_rn(act0 ? acc[dt][1] * inv_l : 0.0f);
            }
        }
        if (r1 < q_rows_max) {
            const int qh      = kv_h * group + g1;
            const float inv_l = (act1 && l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            auto* dst         = out_ptr + ((std::int64_t(b) * width + w1) * hq + qh) * kHeadDim;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int d0   = dt * 8 + 2 * t;
                dst[d0]        = __float2bfloat16_rn(act1 ? acc[dt][2] * inv_l : 0.0f);
                dst[d0 + 1]    = __float2bfloat16_rn(act1 ? acc[dt][3] * inv_l : 0.0f);
            }
        }
    } else {
        if (r0 < q_rows_max) {
            const int qh = kv_h * group + g0;
            const std::int64_t slot =
                ((std::int64_t(b) * width + w0) * hq + qh) * num_splits + split;
            if (t == 0) {
                partial_m[slot] = act0 ? m0 : -CUDART_INF_F;
                partial_l[slot] = act0 ? l0 : 0.0f;
            }
            auto* dst = partial_acc + slot * kHeadDim;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int d0 = dt * 8 + 2 * t;
                dst[d0]      = act0 ? acc[dt][0] : 0.0f;
                dst[d0 + 1]  = act0 ? acc[dt][1] : 0.0f;
            }
        }
        if (r1 < q_rows_max) {
            const int qh = kv_h * group + g1;
            const std::int64_t slot =
                ((std::int64_t(b) * width + w1) * hq + qh) * num_splits + split;
            if (t == 0) {
                partial_m[slot] = act1 ? m1 : -CUDART_INF_F;
                partial_l[slot] = act1 ? l1 : 0.0f;
            }
            auto* dst = partial_acc + slot * kHeadDim;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int d0 = dt * 8 + 2 * t;
                dst[d0]      = act1 ? acc[dt][2] : 0.0f;
                dst[d0 + 1]  = act1 ? acc[dt][3] : 0.0f;
            }
        }
    }

    if (tid == 0) pdl::trigger_dependents();
}

// ============================================================================
// PDL-chained Split-K Reduce kernel: 1 CTA per (b, w, qh), 128 threads (1 per D)
// ============================================================================
__global__ __launch_bounds__(128) void split_k_reduce_kernel(
    const float* __restrict__ partial_acc, const float* __restrict__ partial_m,
    const float* __restrict__ partial_l, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ valid_columns, __nv_bfloat16* __restrict__ out_ptr, int hq,
    int width, int window, int num_splits) {
    const int d   = threadIdx.x; // 0..127
    const int qh  = blockIdx.x;
    const int w   = blockIdx.y;
    const int b   = blockIdx.z;

    pdl::wait_for_dependencies();

    const std::int64_t base_head = (std::int64_t(b) * width + w) * hq + qh;
    auto* dst                    = out_ptr + base_head * kHeadDim;

    if (w >= valid_columns[b]) {
        dst[d] = __float2bfloat16_rn(0.0f);
        if (d == 0) pdl::trigger_dependents();
        return;
    }

    const int pos_l            = positions[b * width + 0];
    const int ctx_start        = max(0, pos_l - window + 1);
    const int ctx_total        = max(0, pos_l - ctx_start);
    const int num_ctx_blocks   = (ctx_total + kKeyBlock - 1) / kKeyBlock;
    const int blocks_per_split = (num_ctx_blocks + num_splits - 1) / num_splits;
    const int active_ctx_splits =
        blocks_per_split > 0
            ? min(num_splits - 1, (num_ctx_blocks + blocks_per_split - 1) / blocks_per_split)
            : 0;

    const std::int64_t split_base = base_head * num_splits;
    float m_max                   = partial_m[split_base + (num_splits - 1)];
    for (int s = 0; s < active_ctx_splits; ++s) {
        m_max = fmaxf(m_max, partial_m[split_base + s]);
    }
    if (m_max <= -CUDART_INF_F) {
        dst[d] = __float2bfloat16_rn(0.0f);
        if (d == 0) pdl::trigger_dependents();
        return;
    }

    float acc_sum = 0.0f;
    float l_sum   = 0.0f;
    auto accum_split = [&](int s) {
        const float ms = partial_m[split_base + s];
        if (ms > -CUDART_INF_F) {
            const float alpha = expf(ms - m_max);
            l_sum += partial_l[split_base + s] * alpha;
            acc_sum = fmaf(partial_acc[(split_base + s) * kHeadDim + d], alpha, acc_sum);
        }
    };
    for (int s = 0; s < active_ctx_splits; ++s) accum_split(s);
    accum_split(num_splits - 1);

    const float inv_l = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f;
    dst[d]            = __float2bfloat16_rn(acc_sum * inv_l);
    if (d == 0) pdl::trigger_dependents();
}

std::size_t workspace_bytes_for_plan(AttentionHeadGeometry g, int batch, int tokens,
                                     int num_splits) {
    if (num_splits <= 1) return 0;
    const std::size_t slots =
        std::size_t(batch) * std::size_t(tokens) * std::size_t(g.query_heads) * std::size_t(num_splits);
    return align_up(slots * kHeadDim * sizeof(float)) + align_up(slots * sizeof(float)) +
           align_up(slots * sizeof(float));
}

} // namespace

OpGraphProfile causal_sliding_window_attention_graph_profile(AttentionHeadGeometry geometry,
                                                             std::uint32_t window,
                                                             ContextBucket bucket,
                                                             std::int32_t batch_size,
                                                             std::int32_t tokens, bool causal,
                                                             std::int32_t multiprocessor_count) {
    validate_geometry_and_window(geometry, window, batch_size, tokens,
                                 "dflash2::causal_sliding_window_attention_graph_profile");
    if (!valid_context_bucket(bucket)) {
        throw std::invalid_argument("dflash2::causal_sliding_window_attention: invalid bucket");
    }
    const auto plan = make_plan(geometry, window, bucket, batch_size, tokens, multiprocessor_count);
    const std::array<std::uint64_t, 6> words{
        static_cast<std::uint64_t>(0xD2F1A542ULL),
        static_cast<std::uint64_t>(causal ? 1 : 0),
        (static_cast<std::uint64_t>(geometry.query_heads) << 32) |
            static_cast<std::uint64_t>(geometry.kv_heads),
        (static_cast<std::uint64_t>(batch_size) << 32) | static_cast<std::uint64_t>(tokens),
        (static_cast<std::uint64_t>(plan.num_q_tiles) << 32) |
            static_cast<std::uint64_t>(plan.num_splits),
        static_cast<std::uint64_t>(window),
    };
    return ops::detail::make_op_graph_profile(words);
}

std::size_t causal_sliding_window_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, std::uint32_t window, ContextBucketRange buckets,
    std::int32_t batch_size, std::int32_t min_tokens, std::int32_t max_tokens, bool /*causal*/,
    std::int32_t multiprocessor_count) {
    validate_geometry_and_window(geometry, window, batch_size, max_tokens,
                                 "dflash2::causal_sliding_window_attention_workspace");
    if (min_tokens < 1 || min_tokens > max_tokens) {
        throw std::invalid_argument("dflash2::causal_sliding_window_attention: invalid token range");
    }
    buckets.validate(ContextBucket::M1, "dflash2::causal_sliding_window_attention");
    std::size_t peak = 0;
    for (int bi = static_cast<int>(buckets.first); bi <= static_cast<int>(buckets.last); ++bi) {
        const auto bucket = static_cast<ContextBucket>(bi);
        for (int t = min_tokens; t <= max_tokens; ++t) {
            const auto plan = make_plan(geometry, window, bucket, batch_size, t, multiprocessor_count);
            peak = std::max(peak, workspace_bytes_for_plan(geometry, batch_size, t, plan.num_splits));
        }
    }
    return peak;
}

void causal_sliding_window_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                                     const Tensor& positions, const Tensor& valid_columns,
                                     AttentionHeadGeometry geometry, std::uint32_t window,
                                     float scale, const ConstCyclicKVCacheLayerView& context,
                                     ContextBucket bucket, MemoryArena& workspace, Tensor& out,
                                     CudaExecutionView execution, bool causal) {
    constexpr char kOp[] = "dflash2::causal_sliding_window_attention";
    const int tokens     = q.ne[2];
    const int batch      = q.ne[3];
    validate_geometry_and_window(geometry, window, batch, tokens, kOp);
    if (!valid_context_bucket(bucket) || !std::isfinite(scale) || scale <= 0.0f) {
        throw std::invalid_argument("dflash2::causal_sliding_window_attention: invalid bucket/scale");
    }
    const auto dev = execution.device();
    operand::tensor(q, DType::BF16, {kHeadDim, geometry.query_heads, tokens, batch}, 16, kOp, "q",
                    dev);
    operand::tensor(query_k, DType::BF16, {kHeadDim, geometry.kv_heads, tokens, batch}, 16, kOp,
                    "query_k", dev);
    operand::tensor(query_v, DType::BF16, {kHeadDim, geometry.kv_heads, tokens, batch}, 16, kOp,
                    "query_v", dev);
    operand::tensor(out, DType::BF16, {kHeadDim, geometry.query_heads, tokens, batch}, 16, kOp,
                    "out", dev);
    operand::tensor(positions, DType::I32, {tokens, batch}, 4, kOp, "positions", dev);
    operand::tensor(valid_columns, DType::I32, {batch}, 4, kOp, "valid_columns", dev);

    if (context.device() != dev || context.head_dim != kHeadDim ||
        context.num_kv_heads != geometry.kv_heads || context.capacity < window ||
        context.padded_capacity < context.capacity ||
        context.k.field.tensor.dtype != DType::BF16 ||
        (context.v.field.tensor.dtype != DType::FP16 &&
         context.v.field.tensor.dtype != DType::BF16)) {
        throw std::invalid_argument(
            "dflash2::causal_sliding_window_attention: invalid cyclic KV cache view");
    }
    operand::tensor(context.k.records.byte_offsets, DType::I64, {batch}, 8, kOp, "k_offsets", dev);
    operand::tensor(context.v.records.byte_offsets, DType::I64, {batch}, 8, kOp, "v_offsets", dev);

    const bool v_is_fp16 = (context.v.field.tensor.dtype == DType::FP16);
    const auto plan =
        make_plan(geometry, window, bucket, batch, tokens, execution.multiprocessor_count());
    const auto stream = execution.stream();

    const dim3 grid(plan.num_q_tiles, geometry.kv_heads * plan.num_splits, batch);
    const dim3 block(kWarps * 32);

    const auto* k_base = static_cast<const std::byte*>(context.k.records.storage.data);
    const auto* k_offs = static_cast<const std::int64_t*>(context.k.records.byte_offsets.data);
    const auto k_foff  = context.k.field.tensor.region.offset;
    const auto* v_base = static_cast<const std::byte*>(context.v.records.storage.data);
    const auto* v_offs = static_cast<const std::int64_t*>(context.v.records.byte_offsets.data);
    const auto v_foff  = context.v.field.tensor.region.offset;

    const auto dispatch_split = [&]<bool IsCausal, bool IsDirect, bool VFp16>(
                                    float* p_acc, float* p_m, float* p_l) {
        CUDA_CHECK(pdl::launch_dependent(
            {grid, block, 0, stream},
            &split_k_sliding_window_kernel<IsCausal, IsDirect, VFp16>,
            static_cast<const __nv_bfloat16*>(q.data),
            static_cast<const __nv_bfloat16*>(query_k.data),
            static_cast<const __nv_bfloat16*>(query_v.data),
            static_cast<const std::int32_t*>(positions.data),
            static_cast<const std::int32_t*>(valid_columns.data), k_base, k_offs, k_foff, v_base,
            v_offs, v_foff, context.capacity, context.padded_capacity, geometry.query_heads,
            geometry.kv_heads, plan.group, tokens, static_cast<int>(window), scale, plan.num_splits,
            p_acc, p_m, p_l, static_cast<__nv_bfloat16*>(out.data)));
    };

    const auto run_with_flags = [&](bool direct, float* p_acc, float* p_m, float* p_l) {
        if (causal) {
            if (direct) {
                if (v_is_fp16) dispatch_split.template operator()<true, true, true>(p_acc, p_m, p_l);
                else dispatch_split.template operator()<true, true, false>(p_acc, p_m, p_l);
            } else {
                if (v_is_fp16) dispatch_split.template operator()<true, false, true>(p_acc, p_m, p_l);
                else dispatch_split.template operator()<true, false, false>(p_acc, p_m, p_l);
            }
        } else {
            if (direct) {
                if (v_is_fp16) dispatch_split.template operator()<false, true, true>(p_acc, p_m, p_l);
                else dispatch_split.template operator()<false, true, false>(p_acc, p_m, p_l);
            } else {
                if (v_is_fp16) dispatch_split.template operator()<false, false, true>(p_acc, p_m, p_l);
                else dispatch_split.template operator()<false, false, false>(p_acc, p_m, p_l);
            }
        }
    };

    if (plan.num_splits == 1) {
        run_with_flags(true, nullptr, nullptr, nullptr);
        return;
    }

    auto scope         = workspace.scope();
    const int slots    = batch * tokens * geometry.query_heads * plan.num_splits;
    Tensor partial_acc = workspace.alloc(DType::FP32, {kHeadDim, slots});
    Tensor partial_m   = workspace.alloc(DType::FP32, {slots});
    Tensor partial_l   = workspace.alloc(DType::FP32, {slots});

    run_with_flags(false, static_cast<float*>(partial_acc.data),
                   static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data));

    const dim3 reduce_grid(geometry.query_heads, tokens, batch);
    CUDA_CHECK(pdl::launch_dependent(
        {reduce_grid, dim3(128), 0, stream}, &split_k_reduce_kernel,
        static_cast<const float*>(partial_acc.data), static_cast<const float*>(partial_m.data),
        static_cast<const float*>(partial_l.data),
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(valid_columns.data),
        static_cast<__nv_bfloat16*>(out.data), geometry.query_heads, tokens,
        static_cast<int>(window), plan.num_splits));
}

} // namespace ninfer::ops::dflash2
