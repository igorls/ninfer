#pragma once

#include "core/device.h"
#include "core/tensor.h"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops::detail::bidirectional {

inline constexpr std::int32_t kTileRows = 32;

struct alignas(16) TileDescriptor {
    std::int32_t q0;
    std::int32_t begin;
    std::int32_t end;
    std::int32_t reserved;
};

static_assert(sizeof(TileDescriptor) == 16);

[[nodiscard]] constexpr std::int32_t max_tile_count(std::int32_t max_tokens,
                                                    std::int32_t max_segments) noexcept {
    return (max_tokens + kTileRows - 1) / kTileRows + max_segments - 1;
}

// On-device tile scheduler reading DeviceRaggedBatch directly with zero host readback.
// Safe for CUDA Graph capture/replay with varying live (num_seqs, total_tokens, cu_seqlens).
template <int QueryRows>
__launch_bounds__(256) __global__
    void prepare_tiles_kernel(const std::int32_t* __restrict__ cu_seqlens,
                              const std::int32_t* __restrict__ num_seqs_ptr,
                              const std::int32_t* __restrict__ total_tokens_ptr,
                              std::int32_t max_segments, std::int32_t max_tokens,
                              TileDescriptor* __restrict__ tiles, std::int32_t max_tiles) {
    for (int tile = static_cast<int>(threadIdx.x); tile < max_tiles;
         tile += static_cast<int>(blockDim.x)) {
        tiles[tile] = {-1, 0, 0, 0};
    }
    __syncthreads();

    const int s_real = min(max(*num_seqs_ptr, 0), max_segments);
    const int t_real = min(max(*total_tokens_ptr, 0), max_tokens);
    if (s_real <= 0 || t_real <= 0) { return; }

    for (int s = static_cast<int>(threadIdx.x); s < s_real; s += static_cast<int>(blockDim.x)) {
        const int begin = cu_seqlens[s];
        const int end   = cu_seqlens[s + 1];
        if (begin < 0 || end <= begin || end > t_real) { continue; }
        // Segment s owns [floor(begin/R)+s, floor(begin/R)+s+ceil((end-begin)/R)).
        // Proven disjoint across segments and strictly within ceil(max_tokens/R) + max_segments - 1.
        int next = begin / QueryRows + s;
        for (int q0 = begin; q0 < end && next < max_tiles; q0 += QueryRows) {
            tiles[next++] = {q0, begin, end, 0};
        }
    }
}

template <int Rows, int Threads, int D>
__device__ __forceinline__ void stage_matrix_cp_async(__nv_bfloat16* __restrict__ dst,
                                                      const __nv_bfloat16* __restrict__ src,
                                                      int row0, int row_end, int head, int heads,
                                                      int tid) {
    constexpr int kVecsPerRow = D / 8;
    const std::int64_t head_off = static_cast<std::int64_t>(head) * D;
    const std::int64_t tok_stride = static_cast<std::int64_t>(heads) * D;
    for (int chunk = tid; chunk < Rows * kVecsPerRow; chunk += Threads) {
        const int r           = chunk / kVecsPerRow;
        const int d           = (chunk % kVecsPerRow) * 8;
        const bool in_range   = (row0 + r) < row_end;
        const int t           = in_range ? (row0 + r) : row0;
        __nv_bfloat16* smem   = dst + r * D + common::swizzle_xor_64(r, d);
        const __nv_bfloat16* gmem = src + static_cast<std::int64_t>(t) * tok_stride + head_off + d;
        common::cp_async_zfill<16, Cache::cg>(smem, gmem, in_range ? 16 : 0);
    }
}

// Blackwell sm_120a BF16 MMA bidirectional varlen FlashAttention kernel with optional symmetric SWA.
// WarpsQ = Br / 16 = 2 warps over query rows; WarpsD = D / 128 (2 for D=256, 4 for D=512).
// Each warp owns 16 query rows and 128 D-dimensions -> 64 FP32 accumulator registers (zero spills).
template <int D, int Hq, int Hkv, int Br = 32, int Bc = 32>
__launch_bounds__((Br / 16) * (D / 128) * 32) __global__
    void bidirectional_flash_kernel(const __nv_bfloat16* __restrict__ q,
                                    const __nv_bfloat16* __restrict__ k,
                                    const __nv_bfloat16* __restrict__ v,
                                    const TileDescriptor* __restrict__ tiles, float scale,
                                    std::int32_t half_window, __nv_bfloat16* __restrict__ out) {
    static_assert(D == 256 || D == 512);
    static_assert(Br == 32 && Bc == 32);
    static_assert(Hq % Hkv == 0);

    constexpr int kWarpsQ     = Br / 16;   // 2
    constexpr int kDChunk     = 128;
    constexpr int kWarpsD     = D / kDChunk; // 2 (D=256) or 4 (D=512)
    constexpr int kThreads    = kWarpsQ * kWarpsD * 32; // 128 or 256
    constexpr int kQKNt       = Bc / 8;     // 4
    constexpr int kQKKs       = kDChunk / 16; // 8
    constexpr int kPVNt       = kDChunk / 8;  // 16
    constexpr int kPVKs       = Bc / 16;    // 2
    constexpr int kRowBytes   = D * static_cast<int>(sizeof(__nv_bfloat16));
    constexpr int kGroupSize  = Hq / Hkv;
    constexpr unsigned kFull  = 0xffffffffu;

    const TileDescriptor tile = tiles[blockIdx.x];
    if (tile.q0 < 0) { return; }

    const int q_start = tile.q0;
    const int q_stop  = min(tile.q0 + Br, tile.end);
    if (q_start >= q_stop) { return; }

    int k_begin = tile.begin;
    int k_end   = tile.end;
    if (half_window >= 0) {
        k_begin = max(tile.begin, q_start - half_window);
        k_end   = min(tile.end, (q_stop - 1) + half_window + 1);
    }
    if (k_begin >= k_end) { return; }

    const int q_head  = static_cast<int>(blockIdx.y);
    const int kv_head = q_head / kGroupSize;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int wq      = warp / kWarpsD;
    const int wd      = warp % kWarpsD;

    // Dynamic shared memory layout:
    //   q_s  : Br * D BF16          (16 KB for D=256, 32 KB for D=512)
    //   kv_s : Bc * D BF16          (16 KB for D=256, 32 KB for D=512)
    //   s_s  : WarpsQ * WarpsD * 16 * 32 floats (8 KB for D=256, 16 KB for D=512)
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto* q_s  = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    auto* kv_s = q_s + Br * D;
    auto* s_s  = reinterpret_cast<float*>(kv_s + Bc * D);

    // Stage Q tile once into shared memory.
    stage_matrix_cp_async<Br, kThreads, D>(q_s, q, q_start, tile.end, q_head, Hq, tid);
    common::cp_commit();

    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

    const unsigned q_sbase  = common::smem_addr(q_s);
    const unsigned kv_sbase = common::smem_addr(kv_s);

    const int d_slice_base     = wd * kDChunk;
    const unsigned q_lane_base = q_sbase + static_cast<unsigned>((wq * 16 + a_rowoff) * kRowBytes);
    const unsigned q_as        = static_cast<unsigned>((a_mat >> 1) << 4);
    const unsigned q_r         = static_cast<unsigned>(a_rin << 4);

    const unsigned k_lane_base = kv_sbase + static_cast<unsigned>(b_rin * kRowBytes) +
                                 static_cast<unsigned>((lane >> 4) * 8 * kRowBytes);
    const unsigned k_as        = static_cast<unsigned>((b_koff >> 3) << 4);
    const unsigned k_r         = static_cast<unsigned>(b_rin << 4);

    const unsigned v_lane_base = kv_sbase + static_cast<unsigned>(((lane >> 3) & 1) * 8 * kRowBytes) +
                                 static_cast<unsigned>(b_rin * kRowBytes);
    const unsigned v_as        = static_cast<unsigned>((lane >> 4) << 4);
    const unsigned v_r         = static_cast<unsigned>(b_rin << 4);

    float acc[kPVNt][4];
#pragma unroll
    for (int n = 0; n < kPVNt; ++n) {
#pragma unroll
        for (int item = 0; item < 4; ++item) { acc[n][item] = 0.0f; }
    }
    float m0 = -CUDART_INF_F;
    float m1 = -CUDART_INF_F;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const float scale_log2e = scale * common::kLog2E;
    const int query0        = q_start + wq * 16 + gid;
    const int query1        = query0 + 8;

    const int key_blocks = (k_end - k_begin + Bc - 1) / Bc;

    // Wait for Q tile before first K stage enters loop.
    common::cp_wait<0>();
    __syncthreads();

    for (int kb = 0; kb < key_blocks; ++kb) {
        const int key0 = k_begin + kb * Bc;

        // 1. Stage K block into kv_s.
        stage_matrix_cp_async<Bc, kThreads, D>(kv_s, k, key0, k_end, kv_head, Hkv, tid);
        common::cp_commit();
        common::cp_wait<0>();
        __syncthreads();

        // 2. Partial QK^T over this warp's 128-element D-slice.
        float score[kQKNt][4];
#pragma unroll
        for (int nt = 0; nt < kQKNt; ++nt) {
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
        }

        unsigned af[2][4];
        unsigned bf[2][kQKNt][2];
        const unsigned d0_bytes = static_cast<unsigned>(d_slice_base << 1);
        common::ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3],
                            common::swizzle_xor_address(q_lane_base, d0_bytes, q_as, q_r));
#pragma unroll
        for (int nt2 = 0; nt2 < kQKNt; nt2 += 2) {
            common::ldmatrix_x4(
                bf[0][nt2][0], bf[0][nt2][1], bf[0][nt2 + 1][0], bf[0][nt2 + 1][1],
                common::swizzle_xor_address(
                    k_lane_base + static_cast<unsigned>(nt2 * 8 * kRowBytes), d0_bytes, k_as, k_r));
        }
#pragma unroll
        for (int ks = 0; ks < kQKKs; ++ks) {
            const int cur = ks & 1;
            const int nxt = cur ^ 1;
            if (ks + 1 < kQKKs) {
                const unsigned ck = static_cast<unsigned>((d_slice_base + (ks + 1) * 16) << 1);
                common::ldmatrix_x4(af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3],
                                    common::swizzle_xor_address(q_lane_base, ck, q_as, q_r));
#pragma unroll
                for (int nt2 = 0; nt2 < kQKNt; nt2 += 2) {
                    common::ldmatrix_x4(
                        bf[nxt][nt2][0], bf[nxt][nt2][1], bf[nxt][nt2 + 1][0], bf[nxt][nt2 + 1][1],
                        common::swizzle_xor_address(
                            k_lane_base + static_cast<unsigned>(nt2 * 8 * kRowBytes), ck, k_as,
                            k_r));
                }
            }
#pragma unroll
            for (int nt = 0; nt < kQKNt; ++nt) {
                common::mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af[cur][0],
                                 af[cur][1], af[cur][2], af[cur][3], bf[cur][nt][0],
                                 bf[cur][nt][1]);
            }
        }

        // 3. Publish partial QK^T scores to bank-conflict-free lane-major buffer.
        constexpr int kWarpScoreFloats = kQKNt * 4 * 32; // 16 * 32 = 512 floats
        float* s_mine = s_s + (wq * kWarpsD + wd) * kWarpScoreFloats;
#pragma unroll
        for (int nt = 0; nt < kQKNt; ++nt) {
#pragma unroll
            for (int item = 0; item < 4; ++item) {
                s_mine[(nt * 4 + item) * 32 + lane] = score[nt][item];
            }
        }
        __syncthreads();

        // 4. Immediately kick off async V load into kv_s while reducing scores & running softmax!
        stage_matrix_cp_async<Bc, kThreads, D>(kv_s, v, key0, k_end, kv_head, Hkv, tid);
        common::cp_commit();

        // 5. Sum partial QK^T scores across all WarpsD warps for this wq.
#pragma unroll
        for (int nt = 0; nt < kQKNt; ++nt) {
#pragma unroll
            for (int item = 0; item < 4; ++item) {
                float total = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarpsD; ++w) {
                    total += s_s[(wq * kWarpsD + w) * kWarpScoreFloats + (nt * 4 + item) * 32 +
                                 lane];
                }
                score[nt][item] = total;
            }
        }

        // 6. Apply exact segment & symmetric SWA mask (|q - k| <= half_window) + online softmax.
        const bool full_tile =
            (tile.q0 + Br <= tile.end) && (key0 + Bc <= k_end) &&
            (half_window < 0 ||
             (key0 >= (q_stop - 1) - half_window && (key0 + Bc - 1) <= q_start + half_window));

        float block_max0 = -CUDART_INF_F;
        float block_max1 = -CUDART_INF_F;
        if (full_tile) {
#pragma unroll
            for (int nt = 0; nt < kQKNt; ++nt) {
                block_max0 = fmaxf(block_max0, fmaxf(score[nt][0], score[nt][1]));
                block_max1 = fmaxf(block_max1, fmaxf(score[nt][2], score[nt][3]));
            }
        } else {
            const bool q0_ok = query0 < tile.end;
            const bool q1_ok = query1 < tile.end;
#pragma unroll
            for (int nt = 0; nt < kQKNt; ++nt) {
                const int key_a  = key0 + nt * 8 + 2 * lid;
                const int key_b  = key_a + 1;
                const bool ka_ok = key_a < k_end;
                const bool kb_ok = key_b < k_end;
                const bool m00 =
                    q0_ok && ka_ok && (half_window < 0 || abs(query0 - key_a) <= half_window);
                const bool m01 =
                    q0_ok && kb_ok && (half_window < 0 || abs(query0 - key_b) <= half_window);
                const bool m10 =
                    q1_ok && ka_ok && (half_window < 0 || abs(query1 - key_a) <= half_window);
                const bool m11 =
                    q1_ok && kb_ok && (half_window < 0 || abs(query1 - key_b) <= half_window);
                score[nt][0] = m00 ? score[nt][0] : -CUDART_INF_F;
                score[nt][1] = m01 ? score[nt][1] : -CUDART_INF_F;
                score[nt][2] = m10 ? score[nt][2] : -CUDART_INF_F;
                score[nt][3] = m11 ? score[nt][3] : -CUDART_INF_F;
                block_max0   = fmaxf(block_max0, fmaxf(score[nt][0], score[nt][1]));
                block_max1   = fmaxf(block_max1, fmaxf(score[nt][2], score[nt][3]));
            }
        }
        block_max0 = common::warp_max<4>(block_max0, kFull);
        block_max1 = common::warp_max<4>(block_max1, kFull);

        const float next_m0 = fmaxf(m0, block_max0);
        const float next_m1 = fmaxf(m1, block_max1);
        const float m0_l2   = next_m0 * scale_log2e;
        const float m1_l2   = next_m1 * scale_log2e;
        const float alpha0  = (m0 > -CUDART_INF_F)
                                  ? common::exp2_approx(__fmaf_rn(m0, scale_log2e, -m0_l2))
                                  : 0.0f;
        const float alpha1  = (m1 > -CUDART_INF_F)
                                  ? common::exp2_approx(__fmaf_rn(m1, scale_log2e, -m1_l2))
                                  : 0.0f;

        unsigned p_frag[kPVKs][4];
        float sum0 = 0.0f;
        float sum1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < kQKNt; ++nt) {
            const float p00 = (full_tile || score[nt][0] > -CUDART_INF_F)
                                  ? common::exp2_approx(__fmaf_rn(score[nt][0], scale_log2e, -m0_l2))
                                  : 0.0f;
            const float p01 = (full_tile || score[nt][1] > -CUDART_INF_F)
                                  ? common::exp2_approx(__fmaf_rn(score[nt][1], scale_log2e, -m0_l2))
                                  : 0.0f;
            const float p10 = (full_tile || score[nt][2] > -CUDART_INF_F)
                                  ? common::exp2_approx(__fmaf_rn(score[nt][2], scale_log2e, -m1_l2))
                                  : 0.0f;
            const float p11 = (full_tile || score[nt][3] > -CUDART_INF_F)
                                  ? common::exp2_approx(__fmaf_rn(score[nt][3], scale_log2e, -m1_l2))
                                  : 0.0f;
            sum0 += p00 + p01;
            sum1 += p10 + p11;
            const int pk               = nt >> 1;
            const int slot             = (nt & 1) << 1;
            p_frag[pk][slot]           = common::pack_bf16x2(p00, p01);
            p_frag[pk][slot + 1]       = common::pack_bf16x2(p10, p11);
        }

        l0 = __fmaf_rn(l0, alpha0, sum0);
        l1 = __fmaf_rn(l1, alpha1, sum1);
        m0 = next_m0;
        m1 = next_m1;

        if (alpha0 != 1.0f) {
#pragma unroll
            for (int n = 0; n < kPVNt; ++n) {
                acc[n][0] *= alpha0;
                acc[n][1] *= alpha0;
            }
        }
        if (alpha1 != 1.0f) {
#pragma unroll
            for (int n = 0; n < kPVNt; ++n) {
                acc[n][2] *= alpha1;
                acc[n][3] *= alpha1;
            }
        }

        // 7. Wait for V block in kv_s and run PV MMA over this warp's 128-element D-slice.
        common::cp_wait<0>();
        __syncthreads();

        constexpr int kPVTilePairs = kPVNt / 2; // 8
        constexpr int kPVLoads     = kPVKs * kPVTilePairs; // 16
        unsigned vf[2][4];
        common::ldmatrix_x4_t(vf[0][0], vf[0][1], vf[0][2], vf[0][3],
                              common::swizzle_xor_address(v_lane_base, d0_bytes, v_as, v_r));
#pragma unroll
        for (int load = 0; load < kPVLoads; ++load) {
            const int pk   = load / kPVTilePairs;
            const int n2   = (load % kPVTilePairs) * 2;
            const int cur  = load & 1;
            const int next = cur ^ 1;
            if (load + 1 < kPVLoads) {
                const int next_pk = (load + 1) / kPVTilePairs;
                const int next_n2 = ((load + 1) % kPVTilePairs) * 2;
                const unsigned next_col_bytes =
                    static_cast<unsigned>((d_slice_base + next_n2 * 8) << 1);
                common::ldmatrix_x4_t(
                    vf[next][0], vf[next][1], vf[next][2], vf[next][3],
                    common::swizzle_xor_address(
                        v_lane_base + static_cast<unsigned>(next_pk * 16 * kRowBytes),
                        next_col_bytes, v_as, v_r));
            }
            common::mma_bf16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[pk][0],
                             p_frag[pk][1], p_frag[pk][2], p_frag[pk][3], vf[cur][0], vf[cur][1]);
            common::mma_bf16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3],
                             p_frag[pk][0], p_frag[pk][1], p_frag[pk][2], p_frag[pk][3],
                             vf[cur][2], vf[cur][3]);
        }

        if (kb + 1 < key_blocks) { __syncthreads(); }
    }

    // 8. Final normalization and BF16 store (live rows only; inert tail untouched).
    l0                 = common::warp_sum<4>(l0, kFull);
    l1                 = common::warp_sum<4>(l1, kFull);
    const float inv_l0 = l0 > 0.0f ? __frcp_rn(l0) : 0.0f;
    const float inv_l1 = l1 > 0.0f ? __frcp_rn(l1) : 0.0f;
#pragma unroll
    for (int n = 0; n < kPVNt; ++n) {
        const int d0 = d_slice_base + n * 8 + 2 * lid;
        if (query0 < tile.end) {
            const std::int64_t offset =
                (static_cast<std::int64_t>(query0) * Hq + q_head) * D + d0;
            common::store_vec(out + offset,
                              common::pack_bf16x2(acc[n][0] * inv_l0, acc[n][1] * inv_l0));
        }
        if (query1 < tile.end) {
            const std::int64_t offset =
                (static_cast<std::int64_t>(query1) * Hq + q_head) * D + d0;
            common::store_vec(out + offset,
                              common::pack_bf16x2(acc[n][2] * inv_l1, acc[n][3] * inv_l1));
        }
    }
}

} // namespace ninfer::ops::detail::bidirectional
