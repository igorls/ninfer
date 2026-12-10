#pragma once
#include "core/pdl.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/grouped_tile.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/epilogue.cuh"
#include "ops/softmax_attention/kernels/softmax.cuh"

namespace ninfer::ops::detail::qsa {
template <KvCacheStorage Storage, int N, int Parts, int Queries, bool Vector, SparseGqaLoad Load,
          int QueryHeads, int KvHeads, bool Ragged>
__global__
__launch_bounds__(Queries * HeadGeometry<QueryHeads, KvHeads>::ratio * Parts * 2) void
sparse_gqa_grouped_kernel(
    const __grid_constant__ SparseGqaKernelArguments<QueryHeads, KvHeads, Ragged> a) {
    constexpr int Ratio = HeadGeometry<QueryHeads, KvHeads>::ratio;
    static_assert((Queries * Ratio) % 16 == 0 && N % 16 == 0 && 256 % (Parts * 8) == 0);
    // Ratio heads per query occupy consecutive MMA rows, without per-query padding.
    constexpr int Rows = Queries * Ratio, Warps = Rows / 16 * Parts, Columns = 256 / Parts / 8;
    extern __shared__ __align__(16) unsigned char packed_smem[];
    using Tile       = SparseGqaGroupedTile<Storage, N, Warps, Vector, Load>;
    auto& tile       = *reinterpret_cast<Tile*>(packed_smem);
    auto& s          = static_cast<typename Tile::Base&>(tile);
    auto* qs   = reinterpret_cast<std::uint16_t*>(packed_smem + (sizeof(Tile) + 15) / 16 * 16);
    const auto first = a.begin + std::int64_t(a.group_query(blockIdx.x)) * Queries,
               total = std::int64_t(a.tokens) * a.batch;
    const int head = a.group_head(blockIdx.x), tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    if (!sparse_gqa_all_selected<Queries>(a, first)) return;
    const auto last = a.packet_end(first, Queries);
    const int end = last > first ? (Ragged ? a.work(last - 1).size : a.positions[last - 1] + 1) : 0;
    if constexpr (kSparseQuantized<Storage>) {
        for (int row = warp; row < Rows; row += Warps) {
            const auto q = first + row / Ratio;
            const int h  = row % Ratio;
            float values[8]{};
            if (q < last) {
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    values[i] = __bfloat162float(
                        a.query[(q * a.query_heads + head * Ratio + h) * 256 + lane + 32 * i]);
                kv::normalized_hadamard_d256_inplace(values, lane);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i)
                qs[row * 256 + common::swizzle_xor_64(row, lane + 32 * i)] =
                    __half_as_ushort(__float2half_rn(values[i]));
        }
    } else {
        for (int i = tid; i < Rows * 32; i += Warps * 32) {
            const int row = i / 32, d = i % 32 * 8;
            auto* dst    = qs + row * 256 + common::swizzle_xor_64(row, d);
            const auto q = first + row / Ratio;
            if (q < last)
                common::cp_async<16>(
                    dst, a.query + (q * a.query_heads + head * Ratio + row % Ratio) * 256 + d);
            else
                common::store_vec(dst, make_int4(0, 0, 0, 0));
        }
        common::cp_commit();
        common::cp_wait<0>();
    }
    __syncthreads();
    const int rowbase = warp / Parts * 16, gid = lane / 4, lid = lane % 4, part = warp % Parts;
    int positions[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const auto q = first + (rowbase + gid + 8 * j) / Ratio;
        positions[j] = q < last ? a.positions[q] : -1;
    }
    auto* ks = s.kv;
    auto* vs = s.kv + N * 256;
    float acc[Columns][4]{};
    OnlineSoftmaxRow state[2];
    constexpr float scale = common::kLog2E / 16;
    const SparseGqaWork work{end / 4, end / 4, end, 0, 1};
    typename Tile::State scale_state;
    if (end) {
        sparse_gqa_addresses<Storage>(a, s, work, last - 1, head, 0, end);
        scale_state = tile.prefetch(a, 0, end);
        common::cp_commit();
    }
    for (int k0 = 0; k0 < end; k0 += N) {
        tile.wait_key(scale_state);
        tile.template expand<true>(scale_state);
        if constexpr (Tile::joint_scales)
            tile.stage_value(a, k0, end);
        else
            tile.stage_value(scale_state, a, k0, end);
        common::cp_commit();
        float score[N / 8][4]{};
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            unsigned qf[4];
            const int qr = rowbase + (lane & 7) + ((lane >> 3) & 1) * 8,
                      qd = k * 16 + (lane >> 4) * 8;
            common::ldmatrix_x4(qf[0], qf[1], qf[2], qf[3],
                                common::smem_addr(qs + qr * 256 + common::swizzle_xor_64(qr, qd)));
#pragma unroll
            for (int n = 0; n < N / 8; ++n) {
                unsigned bf[2];
                const int r = n * 8 + (lane & 7), d = k * 16 + ((lane >> 3) & 1) * 8;
                common::ldmatrix_x2(bf[0], bf[1],
                                    common::smem_addr(ks + r * 256 + common::swizzle_xor_64(r, d)));
                sparse_gqa_qk<Storage>(score[n], qf, bf);
            }
        }
        if constexpr (Tile::joint_scales)
            tile.wait_value();
        else
            tile.wait_value(scale_state);
        tile.template expand<false>(scale_state);
        if (k0 + N < end) {
            sparse_gqa_addresses<Storage>(a, s, work, last - 1, head, k0 + N, end);
            scale_state = tile.prefetch(a, k0 + N, end);
            common::cp_commit();
        }
        float maximum[2] = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
        for (int n = 0; n < N / 8; ++n)
            for (int j = 0; j < 4; ++j) {
                if (k0 + n * 8 + lid * 2 + j % 2 > positions[j / 2]) score[n][j] = -CUDART_INF_F;
                maximum[j / 2] = fmaxf(maximum[j / 2], score[n][j]);
            }
        const float alpha[2] = {
            state[0].update(common::warp_max<4>(maximum[0], 0xffffffffu), scale),
            state[1].update(common::warp_max<4>(maximum[1], 0xffffffffu), scale)};
        unsigned pf[N / 16][4];
        float sum[2]{};
#pragma unroll
        for (int n = 0; n < N / 8; ++n) {
            const float p0 = state[0].probability(score[n][0], scale),
                        p1 = state[0].probability(score[n][1], scale),
                        p2 = state[1].probability(score[n][2], scale),
                        p3 = state[1].probability(score[n][3], scale);
            sum[0] += p0 + p1;
            sum[1] += p2 + p3;
            pf[n / 2][n % 2 * 2]     = common::pack_f16x2(p0, p1);
            pf[n / 2][n % 2 * 2 + 1] = common::pack_f16x2(p2, p3);
        }
        state[0].accumulate(alpha[0], sum[0]);
        state[1].accumulate(alpha[1], sum[1]);
#pragma unroll
        for (int n = 0; n < Columns; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j / 2];
#pragma unroll
            for (int k = 0; k < N / 16; ++k) {
                unsigned vf[2];
                const int r = k * 16 + ((lane >> 3) & 1) * 8 + (lane & 7),
                          d = part * (256 / Parts) + n * 8;
                common::ldmatrix_x2_t(
                    vf[0], vf[1], common::smem_addr(vs + r * 256 + common::swizzle_xor_64(r, d)));
                common::mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[k][0], pf[k][1],
                                pf[k][2], pf[k][3], vf[0], vf[1]);
            }
        }
        __syncthreads();
    }
    state[0].finish();
    state[1].finish();
    // All Q/K/V reads have finished; the entire allocation now holds FP32 value rows.
    auto* result = reinterpret_cast<float*>(packed_smem);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int row = rowbase + gid + j * 8, h = row % Ratio;
        const auto q = first + row / Ratio;
        if (q >= total) continue;
        const bool live = q < last;
        const float inv = live ? __frcp_rn(state[j].sum) : 0;
#pragma unroll
        for (int n = 0; n < Columns; ++n) {
            const int d = part * (256 / Parts) + n * 8 + lid * 2;
            if (live) {
                if constexpr (kSparseRotatedValue<Storage>)
                    *reinterpret_cast<float2*>(result + row * 256 + d) =
                        make_float2(acc[n][2 * j] * inv, acc[n][2 * j + 1] * inv);
                else
                    sparse_gqa_store(a, q, head * Ratio + h, d, acc[n][2 * j] * inv,
                                     acc[n][2 * j + 1] * inv);
            } else
                *reinterpret_cast<unsigned*>(a.out + (q * a.query_heads + head * Ratio + h) * 256 +
                                             d) = 0;
        }
    }
    if constexpr (kSparseRotatedValue<Storage>) {
        __syncthreads();
        for (int row = warp; row < Rows; row += Warps) {
            const auto q = first + row / Ratio;
            if (q >= last) continue;
            float values[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) values[i] = result[row * 256 + lane + 32 * i];
            sparse_gqa_inverse_gate(a, q, head * Ratio + row % Ratio, values);
        }
    }
}

// Union-block grouped-query sparse GQA for 16Q/2KV FP8 prefill: merges up to 8 consecutive
// queries' selected block lists in-CTA (0 global scratch, single kernel node), then loads and
// dequantizes each unique KV block once across an 8-warp Aliased double-buffered FP8 pipeline
// with exact per-query -inf masking and zero unselected cache reads.
//
// When a group's union is sparse/disjoint (U > kUnionGroupedFallbackBlocks), each warp instead
// falls back in-place to per-query 1-warp streaming over that query's own <= 512 selected blocks
// using an 8-tile x 16-token slice of shared memory, preventing union explosion while preserving
// identical single-CTA launch geometry, zero global scratch, and chunk invariance on 8-query
// boundaries.
inline constexpr int kUnionGroupedQueries        = 8;
inline constexpr int kUnionGroupedMaxEntries     = kUnionGroupedQueries * 512 + kUnionGroupedQueries;
inline constexpr int kUnionGroupedTileTokens     = 32;
inline constexpr int kUnionGroupedTileBlocks     = kUnionGroupedTileTokens / 4;
inline constexpr int kUnionGroupedFallbackBlocks = 960;

struct SparseGqaUnionStorage {
    alignas(16) int q_count[kUnionGroupedQueries];
    int q_complete[kUnionGroupedQueries];
    int q_tail[kUnionGroupedQueries];
    int q_size[kUnionGroupedQueries];
    int q_offset[kUnionGroupedQueries + 1];
    int warp_counts[8];
    int union_count;
    int max_block_id;
    alignas(16) std::int64_t addr_k[kUnionGroupedTileBlocks];
    std::int64_t addr_v[kUnionGroupedTileBlocks];
    std::int64_t addr_ks[kUnionGroupedTileBlocks];
    std::int64_t addr_vs[kUnionGroupedTileBlocks];
    std::uint32_t tile_entries[kUnionGroupedTileBlocks];
    int tile_len[kUnionGroupedTileBlocks];

    // Union of the grouped (union_entries + sort/attn) layout and the per-warp fallback layout.
    // The fallback runs only when U > kUnionGroupedFallbackBlocks and reads each query's own
    // block list directly from global memory, so it does not need union_entries.
    union {
        struct {
            alignas(16) std::uint32_t union_entries[kUnionGroupedMaxEntries];
            union {
                struct {
                    alignas(16) std::uint32_t sort_a[kUnionGroupedMaxEntries];
                    alignas(16) std::uint32_t sort_b[kUnionGroupedMaxEntries];
                    int warp_hist[8][16];
                    int digit_base[16];
                } sort;

                struct {
                    alignas(16) std::uint16_t qs[kUnionGroupedQueries * 8 * 256];
                    alignas(16) std::uint16_t kv_decoded[kUnionGroupedTileTokens * 256];
                    alignas(16) std::uint8_t kv_packed[kUnionGroupedTileTokens * 256];
                    // Score fragments exchanged between the two value-half warps of each query pair.
                    alignas(16) float4 scores[4][kUnionGroupedTileTokens / 8][32];
                } attn;
            };
        } grouped;

        // Per-warp private storage for the 1-warp-per-query fallback (8 warps x 16-token tiles):
        // 8 * (8192 + 4096) = 98,304 B = 96 KiB. Reuses kv_decoded for Q staging (4 KiB) and
        // FP32 output redistribution (8 KiB).
        struct {
            alignas(16) std::uint16_t kv_decoded[8][16 * 256];
            alignas(16) std::uint8_t kv_packed[8][16 * 256];
        } per_query;
    };
};

template <bool Vector, int QueryHeads, int KvHeads, bool Ragged>
__device__ __forceinline__ void sparse_gqa_union_per_query_fallback(
    const SparseGqaKernelArguments<QueryHeads, KvHeads, Ragged>& a, SparseGqaUnionStorage& s,
    std::int64_t sub_first, int sub_len, int head) {
    constexpr int Ratio       = HeadGeometry<QueryHeads, KvHeads>::ratio;
    constexpr int N           = 16;
    constexpr float scale     = common::kLog2E / 16.0F;
    const int lane            = threadIdx.x & 31;
    const int warp            = threadIdx.x >> 5;
    const int gid             = lane >> 2;
    const int lid             = lane & 3;
    const int first_head      = head * Ratio;

    if (warp < sub_len) {
        const std::int64_t q = sub_first + warp;
        const int cnt        = s.q_count[warp];
        const int comp       = s.q_complete[warp];
        const int size       = s.q_size[warp];
        if (size == 0) {
            for (int i = lane; i < Ratio * 128; i += 32) {
                *reinterpret_cast<unsigned*>(
                    a.out + (q * a.query_heads + first_head + i / 128) * 256 + (i % 128) * 2) = 0;
            }
        } else {
            auto* ks     = s.per_query.kv_decoded[warp];
            auto* packed = s.per_query.kv_packed[warp];
            // Prepare Hadamard-transformed FP16 queries in ks[0..7] then load into registers.
            for (int h = 0; h < Ratio; ++h) {
                float values[8];
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    values[i] = __bfloat162float(
                        a.query[(q * a.query_heads + first_head + h) * 256 + lane + 32 * i]);
                kv::normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    ks[h * 256 + common::swizzle_xor_64(h, lane + 32 * i)] =
                        __half_as_ushort(__float2half_rn(values[i]));
            }
            __syncwarp();
            unsigned qf[16][2];
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const int r = lane & 7;
                const int d = k * 16 + ((lane >> 3) & 1) * 8;
                common::ldmatrix_x2(
                    qf[k][0], qf[k][1],
                    common::smem_addr(ks + r * 256 + common::swizzle_xor_64(r, d)));
            }
            __syncwarp();

            const int trow     = a.table_row(q);
            const auto* tbase  = a.tables + std::int64_t(trow) * a.table_stride;
            const auto* q_ids  = a.ids + q * 512;
            const bool full_s  = (cnt == comp);
            float acc[16][4]{};
            OnlineSoftmaxRow state[2];

            // Warp-local page offsets for the 4 blocks (16 tokens) of the current tile:
            // lane l in [0..3] holds block l's page base, lane l in [4..31] unused.
            auto load_tile_pages = [&](int k0) -> std::int64_t {
                std::int64_t page = 0;
                if (lane < 4 && k0 + lane * 4 < size) {
                    const int group = k0 / 4 + lane;
                    const int g     = (group < cnt) ? (full_s ? group : q_ids[group]) : comp;
                    page            = tbase[g / 16];
                }
                return page;
            };
            auto load_tile_row0 = [&](int k0) -> int {
                int r0 = 0;
                if (lane < 4 && k0 + lane * 4 < size) {
                    const int group = k0 / 4 + lane;
                    const int g     = (group < cnt) ? (full_s ? group : q_ids[group]) : comp;
                    r0              = 4 * (g % 16);
                }
                return r0;
            };

            auto stage_kv = [&]<bool Key>(int k0, std::int64_t pages, int row0s) -> unsigned {
                const auto plane  = Key ? a.key : a.value;
                const auto splane = Key ? a.key_scale : a.value_scale;
                // Each lane loads 1 scale byte (lane/2 = row 0..15, lane&1 = half 0..1).
                const int srow    = lane >> 1;
                const int sbi     = srow >> 2;
                const std::int64_t spage = __shfl_sync(0xffffffffu, pages, sbi);
                const int sr0            = __shfl_sync(0xffffffffu, row0s, sbi);
                unsigned sc              = 127;
                if (k0 + srow < size) {
                    const std::int64_t saddr =
                        spage + head * splane.head + (sr0 + (srow & 3)) * splane.row;
                    sc = splane.data[saddr + (lane & 1)];
                }
                // 16 rows * 16 chunks of 16B = 256 chunks -> 8 chunks per lane (2 rows per half-warp).
                const int d = (lane & 15) * 16;
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const std::int64_t p = __shfl_sync(0xffffffffu, pages, bi);
                    const int r0         = __shfl_sync(0xffffffffu, row0s, bi);
                    const std::int64_t base = p + head * plane.head + r0 * plane.row;
#pragma unroll
                    for (int pass = 0; pass < 2; ++pass) {
                        const int off = pass * 2 + (lane >> 4);
                        const int r   = bi * 4 + off;
                        auto* dst     = packed + r * 256 + d;
                        if (k0 + r < size)
                            sparse_gqa_copy_16<Vector, 256>(dst, plane.data + base + off * plane.row,
                                                            d);
                        else
                            common::store_vec(dst, make_int4(0, 0, 0, 0));
                    }
                }
                common::cp_commit();
                return sc;
            };

            auto wait_and_expand = [&](unsigned sc, int live_rows) {
                const bool half_scale   = sc >= 103 && sc <= 142;
                const unsigned primary  = half_scale ? sc : min(142u, max(113u, sc));
                const auto mult         = __float2half_rn(__uint_as_float(primary << 23));
                const unsigned packed_s = unsigned(__half_as_ushort(mult)) | (sc << 16);
                common::cp_wait<0>();
                __syncwarp();
                const bool all_half = __all_sync(0xffffffffu, half_scale);
                for (int r = 0; r < N; ++r) {
                    const unsigned row_sc =
                        __shfl_sync(0xffffffffu, packed_s, r * 2 + (lane >> 4));
                    common::store_vec(
                        ks + r * 256 + common::swizzle_xor_64(r, lane * 8),
                        common::fp8_dequant_f16x8_scaled(
                            packed + r * 256 + lane * 8,
                            __ushort_as_half(static_cast<unsigned short>(row_sc))));
                }
                __syncwarp();
                if (!all_half) {
                    const int srow     = lane >> 1;
                    const int exponent = int(packed_s >> 16);
                    if (srow < live_rows && (exponent < 103 || exponent > 142)) {
                        const int p_exp = min(142, max(113, exponent));
                        const int resid = min(15, max(-24, exponent - p_exp));
                        const auto rsc  = __float2half_rn(__uint_as_float(unsigned(resid + 127) << 23));
                        const auto rsc2 = __halves2half2(rsc, rsc);
                        const int begin = (lane & 1) * 128;
                        for (int d = begin; d < begin + 128; d += 8) {
                            auto* target = ks + srow * 256 + common::swizzle_xor_64(srow, d);
                            auto values  = common::load_vec<int4>(target);
                            auto* pairs  = reinterpret_cast<__half2*>(&values);
#pragma unroll
                            for (int j = 0; j < 4; ++j) pairs[j] = __hmul2(pairs[j], rsc2);
                            common::store_vec(target, values);
                        }
                    }
                    __syncwarp();
                }
            };

            std::int64_t cur_pages = load_tile_pages(0);
            int cur_row0           = load_tile_row0(0);
            unsigned key_sc        = stage_kv.template operator()<true>(0, cur_pages, cur_row0);
            for (int k0 = 0; k0 < size; k0 += N) {
                const int live_rows = min(N, size - k0);
                wait_and_expand(key_sc, live_rows);
                const unsigned val_sc = stage_kv.template operator()<false>(k0, cur_pages, cur_row0);

                float score[1][4]{};
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    unsigned kf[4];
                    const int r = (lane & 7) + ((lane >> 3) & 1) * 8;
                    const int d = k * 16 + (lane >> 4) * 8;
                    common::ldmatrix_x4(
                        kf[0], kf[1], kf[2], kf[3],
                        common::smem_addr(ks + r * 256 + common::swizzle_xor_64(r, d)));
                    common::mma_f16(score[0][0], score[0][1], score[0][2], score[0][3], kf[0],
                                    kf[1], kf[2], kf[3], qf[k][0], qf[k][1]);
                }

                wait_and_expand(val_sc, live_rows);
                if (k0 + N < size) {
                    cur_pages = load_tile_pages(k0 + N);
                    cur_row0  = load_tile_row0(k0 + N);
                    key_sc    = stage_kv.template operator()<true>(k0 + N, cur_pages, cur_row0);
                }

                // Online softmax over the 16 keys (compact K*Q^T layout: keys in gid + (j/2)*8,
                // heads in lid*2 + j%2).
                float maximum[2] = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int ordinal = k0 + gid + (j >> 1) * 8;
                    if (ordinal >= size) score[0][j] = -CUDART_INF_F;
                    maximum[j & 1] = fmaxf(maximum[j & 1], score[0][j]);
                }
                float alpha[2];
                for (int h = 0; h < 2; ++h) {
                    float m = maximum[h];
#pragma unroll
                    for (int delta = 4; delta <= 16; delta *= 2)
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, delta));
                    alpha[h] = state[h].update(m, scale);
                }
                float p[4];
                float tile_sum[2]{};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    p[j] = state[j & 1].probability(score[0][j], scale);
                    tile_sum[j & 1] += p[j];
                }
                const unsigned packed_p[2] = {common::pack_f16x2(p[0], p[1]),
                                              common::pack_f16x2(p[2], p[3])};
                const int source           = lid * 8 + (gid >> 1);
                unsigned pf[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const unsigned lo = __shfl_sync(0xffffffffu, packed_p[j], source);
                    const unsigned hi = __shfl_sync(0xffffffffu, packed_p[j], source + 4);
                    pf[j]             = __byte_perm(lo, hi, (gid & 1) ? 0x7632 : 0x5410);
                }
                state[0].accumulate(alpha[0], tile_sum[0]);
                state[1].accumulate(alpha[1], tile_sum[1]);

#pragma unroll
                for (int n = 0; n < 16; ++n) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j & 1];
                    unsigned vf[4];
                    const int r = (lane & 7) + (lane >> 4) * 8;
                    const int d = n * 16 + ((lane >> 3) & 1) * 8;
                    common::ldmatrix_x4_t(
                        vf[0], vf[1], vf[2], vf[3],
                        common::smem_addr(ks + r * 256 + common::swizzle_xor_64(r, d)));
                    common::mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], vf[0], vf[1],
                                    vf[2], vf[3], pf[0], pf[1]);
                }
                __syncwarp();
            }

            float sum[2] = {state[0].sum, state[1].sum};
#pragma unroll
            for (int delta = 4; delta <= 16; delta *= 2) {
                sum[0] += __shfl_xor_sync(0xffffffffu, sum[0], delta);
                sum[1] += __shfl_xor_sync(0xffffffffu, sum[1], delta);
            }
            const float inv[2] = {__frcp_rn(sum[0]), __frcp_rn(sum[1])};
            auto* partial      = reinterpret_cast<float*>(ks);
#pragma unroll
            for (int n = 0; n < 16; ++n) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int h = lid * 2 + (j & 1);
                    const int d = n * 16 + gid + (j >> 1) * 8;
                    partial[h * 256 + d] = acc[n][j] * inv[j & 1];
                }
            }
            __syncwarp();
            sparse_gqa_compact_store_vector<false, Ratio>(a, q, first_head, partial);
        }
    }
    __syncthreads();
}

template <bool Vector, int QueryHeads, int KvHeads, bool Ragged>
__device__ __forceinline__ void sparse_gqa_union_grouped_subrun(
    const SparseGqaKernelArguments<QueryHeads, KvHeads, Ragged>& a, SparseGqaUnionStorage& s,
    std::int64_t sub_first, int sub_len, int head) {
    constexpr int Ratio   = HeadGeometry<QueryHeads, KvHeads>::ratio;
    constexpr int Warps   = 8;
    constexpr int Threads = Warps * 32;
    constexpr int Parts   = 2;
    constexpr int Columns = 256 / Parts / 8;
    static_assert(Ratio == 8 && KvHeads == 2);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid < kUnionGroupedQueries) {
        if (tid < sub_len) {
            const auto w      = a.work(sub_first + tid);
            s.q_count[tid]    = w.count;
            s.q_complete[tid] = w.complete;
            s.q_tail[tid]     = w.size - w.count * 4;
            s.q_size[tid]     = w.size;
        } else {
            s.q_count[tid]    = 0;
            s.q_complete[tid] = 0;
            s.q_tail[tid]     = 0;
            s.q_size[tid]     = 0;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int off = 0;
        s.q_offset[0] = 0;
#pragma unroll
        for (int qi = 0; qi < kUnionGroupedQueries; ++qi) {
            off += s.q_count[qi] + (s.q_tail[qi] > 0 ? 1 : 0);
            s.q_offset[qi + 1] = off;
        }
        s.union_count  = 0;
        s.max_block_id = 0;
    }
    __syncthreads();

    const int raw_total = s.q_offset[sub_len];
    if (raw_total == 0) {
        for (int i = tid; i < sub_len * Ratio * 128; i += Threads) {
            const int qi = i / (Ratio * 128);
            const int h  = (i / 128) % Ratio;
            const int d2 = (i % 128) * 2;
            *reinterpret_cast<unsigned*>(
                a.out + ((sub_first + qi) * a.query_heads + head * Ratio + h) * 256 + d2) = 0;
        }
        __syncthreads();
        return;
    }

    // Fast pre-sort union-size check via a 256-word (8192-bit) bloom filter in SMEM, sampled
    // on every query's block list only after staging sort_a? Even faster: stage sort_a with zero
    // atomics (identical to baseline!), AND only when raw_total > kUnionGroupedFallbackBlocks
    // test whether the 8 queries even disagree (compare first/mid/last blocks of qi>0 against
    // qi=0); if queries disagree, run a quick bloom pass on sort_a -> zero overhead on shared
    // or contiguous groups AND skips the 4-6 pass radix sort on scattered/random groups!
    auto& gs      = s.grouped;
    int local_max = 0;
    for (int qi = 0; qi < sub_len; ++qi) {
        const int cnt        = s.q_count[qi];
        const int off        = s.q_offset[qi];
        const std::int64_t q = sub_first + qi;
        const bool full_s    = (cnt == s.q_complete[qi]);
        for (int i = tid; i < cnt; i += Threads) {
            const int g = full_s ? i : a.ids[q * 512 + i];
            gs.sort.sort_a[off + i] =
                (std::uint32_t(g) & 0x3fffffu) | (3u << 22) | (1u << (24 + qi));
            local_max = max(local_max, g);
        }
        if (s.q_tail[qi] > 0 && tid == 0) {
            const int g = s.q_complete[qi];
            gs.sort.sort_a[off + cnt] =
                (std::uint32_t(g) & 0x3fffffu) | (std::uint32_t(s.q_tail[qi] - 1) << 22);
            local_max = max(local_max, g);
        }
    }
    local_max = common::warp_max<32>(local_max, 0xffffffffu);
    if (lane == 0) s.warp_counts[warp] = local_max;
    __syncthreads();
    if (tid == 0) {
        int m = 0;
#pragma unroll
        for (int w = 0; w < Warps; ++w) m = max(m, s.warp_counts[w]);
        s.max_block_id = m;
    }
    __syncthreads();

    // Quick pre-sort bloom lower-bound on union size U when raw_total > kUnionGroupedFallbackBlocks.
    // First check a fast 1-pass test: if all queries have identical block_ids in the same positions
    // (or nearly identical, i.e. mismatch count <= kUnionGroupedFallbackBlocks - q_count[0]), we
    // skip the bloom entirely with ZERO SMEM atomics (~0.5 us); otherwise build the 8192-bit bloom
    // over sort_a (from SMEM, zero extra global reads) so highly disjoint/random groups jump
    // straight to the 8-warp per-query fallback without paying for the 4-6 pass radix sort.
    // Deterministic on the 8-query group -> strictly preserves chunk invariance.
    if (raw_total > kUnionGroupedFallbackBlocks) {
        const int cnt0 = s.q_count[0];
        int local_diff = 0;
        for (int qi = 1; qi < sub_len; ++qi) {
            const int cnt = s.q_count[qi];
            const int off = s.q_offset[qi];
            for (int i = tid; i < cnt; i += Threads) {
                const bool same =
                    i < cnt0 && ((gs.sort.sort_a[off + i] & 0x3fffffu) ==
                                 (gs.sort.sort_a[i] & 0x3fffffu));
                local_diff += same ? 0 : 1;
            }
        }
        local_diff = common::warp_sum<32>(local_diff, 0xffffffffu);
        if (lane == 0) gs.sort.warp_hist[warp][0] = local_diff;
        __syncthreads();
        if (tid == 0) {
            int sum = 0;
#pragma unroll
            for (int w = 0; w < Warps; ++w) sum += gs.sort.warp_hist[w][0];
            s.union_count = sum;
        }
        __syncthreads();
        // Only run the SMEM bloom when positional differences alone could exceed the fallback
        // threshold (cnt0 + positional_diffs > kUnionGroupedFallbackBlocks).
        if (cnt0 + s.union_count > kUnionGroupedFallbackBlocks) {
            constexpr int kBloomWords = 256;
            if (tid < kBloomWords) gs.sort.sort_b[tid] = 0u;
            __syncthreads();
            for (int i = tid; i < raw_total; i += Threads) {
                const unsigned ug = gs.sort.sort_a[i] & 0x3fffffu;
                const unsigned h  = ((ug * 2654435761u) >> 19) & 8191u;
                const unsigned w  = h & 255u;
                const unsigned b  = 1u << (h >> 8);
                if ((gs.sort.sort_b[w] & b) == 0u) atomicOr(&gs.sort.sort_b[w], b);
            }
            __syncthreads();
            int bbits = (tid < kBloomWords) ? __popc(gs.sort.sort_b[tid]) : 0;
            bbits     = common::warp_sum<32>(bbits, 0xffffffffu);
            if (lane == 0) gs.sort.warp_hist[warp][0] = bbits;
            __syncthreads();
            if (tid == 0) {
                int sum = 0;
#pragma unroll
                for (int w = 0; w < Warps; ++w) sum += gs.sort.warp_hist[w][0];
                s.union_count = sum;
            }
            __syncthreads();
            if (s.union_count > kUnionGroupedFallbackBlocks) {
                sparse_gqa_union_per_query_fallback<Vector>(a, s, sub_first, sub_len, head);
                return;
            }
        }
    }

    // Even-pass 4-bit stable LSD radix sort over masked 22-bit block_id so sorted output always
    // lands in gs.sort.sort_a (disjoint from gs.union_entries).
    const int passes   = s.max_block_id < 256 ? 2 : (s.max_block_id < 65536 ? 4 : 6);
    const int per_warp = (raw_total + Warps - 1) / Warps;
    const int c_begin  = min(raw_total, warp * per_warp);
    const int c_end    = min(raw_total, c_begin + per_warp);
    for (int pass = 0; pass < passes; ++pass) {
        const int shift            = pass * 4;
        const std::uint32_t* src   = (pass & 1) ? gs.sort.sort_b : gs.sort.sort_a;
        std::uint32_t* dst         = (pass & 1) ? gs.sort.sort_a : gs.sort.sort_b;
        if (lane < 16) gs.sort.warp_hist[warp][lane] = 0;
        __syncwarp();
        for (int base = c_begin; base < c_end; base += 32) {
            const int idx         = base + lane;
            const bool valid      = idx < c_end;
            const unsigned active = __ballot_sync(0xffffffffu, valid);
            if (valid) {
                const unsigned digit = ((src[idx] & 0x3fffffu) >> shift) & 15u;
                const unsigned match = __match_any_sync(active, digit);
                if (__ffs(match) - 1 == lane) gs.sort.warp_hist[warp][digit] += __popc(match);
            }
            __syncwarp();
        }
        __syncthreads();
        if (tid < 16) {
            int sum = 0;
#pragma unroll
            for (int w = 0; w < Warps; ++w) {
                const int c              = gs.sort.warp_hist[w][tid];
                gs.sort.warp_hist[w][tid] = sum;
                sum += c;
            }
            gs.sort.digit_base[tid] = sum;
        }
        __syncthreads();
        if (tid == 0) {
            int base_sum = 0;
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                const int c           = gs.sort.digit_base[d];
                gs.sort.digit_base[d] = base_sum;
                base_sum += c;
            }
        }
        __syncthreads();
        if (lane < 16) gs.sort.warp_hist[warp][lane] += gs.sort.digit_base[lane];
        __syncthreads();
        for (int base = c_begin; base < c_end; base += 32) {
            const int idx         = base + lane;
            const bool valid      = idx < c_end;
            const unsigned active = __ballot_sync(0xffffffffu, valid);
            if (valid) {
                const std::uint32_t entry = src[idx];
                const unsigned digit      = ((entry & 0x3fffffu) >> shift) & 15u;
                const unsigned match      = __match_any_sync(active, digit);
                const int rank            = __popc(match & ((1u << lane) - 1));
                const int pos             = gs.sort.warp_hist[warp][digit] + rank;
                __syncwarp(active);
                dst[pos] = entry;
                if (__ffs(match) - 1 == lane) gs.sort.warp_hist[warp][digit] += __popc(match);
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // Deduplicate sorted block ids directly into gs.union_entries, merging complete_mask and
    // maximum live token count per block.
    int local_heads = 0;
    for (int base = c_begin; base < c_end; base += 32) {
        const int idx = base + lane;
        const bool is_head =
            idx < c_end &&
            (idx == 0 ||
             (gs.sort.sort_a[idx] & 0x3fffffu) != (gs.sort.sort_a[idx - 1] & 0x3fffffu));
        local_heads += __popc(__ballot_sync(0xffffffffu, is_head));
    }
    if (lane == 0) s.warp_counts[warp] = local_heads;
    __syncthreads();
    if (tid == 0) {
        int sum = 0;
#pragma unroll
        for (int w = 0; w < Warps; ++w) {
            const int c      = s.warp_counts[w];
            s.warp_counts[w] = sum;
            sum += c;
        }
        s.union_count = sum;
    }
    __syncthreads();
    if (s.union_count > kUnionGroupedFallbackBlocks) {
        sparse_gqa_union_per_query_fallback<Vector>(a, s, sub_first, sub_len, head);
        return;
    }
    int out_base = s.warp_counts[warp];
    for (int base = c_begin; base < c_end; base += 32) {
        const int idx = base + lane;
        const bool is_head =
            idx < c_end &&
            (idx == 0 ||
             (gs.sort.sort_a[idx] & 0x3fffffu) != (gs.sort.sort_a[idx - 1] & 0x3fffffu));
        const unsigned hmask = __ballot_sync(0xffffffffu, is_head);
        if (is_head) {
            const std::uint32_t e0  = gs.sort.sort_a[idx];
            const std::uint32_t bid = e0 & 0x3fffffu;
            std::uint32_t cmask     = e0 >> 24;
            std::uint32_t len_m1    = (e0 >> 22) & 3u;
            for (int j = idx + 1; j < raw_total && (gs.sort.sort_a[j] & 0x3fffffu) == bid; ++j) {
                const std::uint32_t ej = gs.sort.sort_a[j];
                cmask |= (ej >> 24);
                len_m1 = max(len_m1, (ej >> 22) & 3u);
            }
            const int out_idx         = out_base + __popc(hmask & ((1u << lane) - 1));
            gs.union_entries[out_idx] = bid | (len_m1 << 22) | (cmask << 24);
        }
        out_base += __popc(hmask);
    }
    __syncthreads();

    const int U    = s.union_count;
    const int trow = a.table_row(sub_first);

    // Prepare Hadamard-transformed FP16 queries into gs.attn.qs (reusing sort scratch).
    for (int row = warp; row < kUnionGroupedQueries * Ratio; row += Warps) {
        const int qi = row / Ratio;
        const int h  = row % Ratio;
        float values[8]{};
        if (qi < sub_len && s.q_size[qi] > 0) {
            const std::int64_t q = sub_first + qi;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                values[i] = __bfloat162float(
                    a.query[(q * a.query_heads + head * Ratio + h) * 256 + lane + 32 * i]);
            kv::normalized_hadamard_d256_inplace(values, lane);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
            gs.attn.qs[row * 256 + common::swizzle_xor_64(row, lane + 32 * i)] =
                __half_as_ushort(__float2half_rn(values[i]));
    }
    __syncthreads();

    const int rowbase        = (warp / Parts) * 16;
    const int part           = warp % Parts;
    const int pair           = warp / Parts;
    const int qi0            = pair * 2;
    const int qi1            = qi0 + 1;
    const int gid            = lane / 4;
    const int lid            = lane % 4;
    const int comp_q[2]      = {s.q_complete[qi0], s.q_complete[qi1]};
    const int tail_q[2]      = {s.q_tail[qi0], s.q_tail[qi1]};
    float acc[Columns][4]{};
    OnlineSoftmaxRow state[2];
    constexpr float scale    = common::kLog2E / 16.0F;
    constexpr int ScoreTiles = kUnionGroupedTileTokens / 8;

    const auto address_tile = [&](int b0) {
        if (tid < kUnionGroupedTileBlocks) {
            if (b0 + tid < U) {
                const std::uint32_t e = gs.union_entries[b0 + tid];
                const int g           = int(e & 0x3fffffu);
                const auto page       = a.tables[std::int64_t(trow) * a.table_stride + g / 16];
                const int row0        = 4 * (g % 16);
                s.tile_entries[tid]   = e;
                s.tile_len[tid]       = int((e >> 22) & 3u) + 1;
                s.addr_k[tid]         = page + head * a.key.head + row0 * a.key.row;
                s.addr_v[tid]         = page + head * a.value.head + row0 * a.value.row;
                s.addr_ks[tid]        = page + head * a.key_scale.head + row0 * a.key_scale.row;
                s.addr_vs[tid]        = page + head * a.value_scale.head + row0 * a.value_scale.row;
            } else {
                s.tile_entries[tid] = 0;
                s.tile_len[tid]     = 0;
            }
        }
        __syncthreads();
    };

    const auto stage_fp8 = [&]<bool Key>() -> unsigned {
        const auto plane   = Key ? a.key : a.value;
        const auto splane  = Key ? a.key_scale : a.value_scale;
        const auto* addrs  = Key ? s.addr_k : s.addr_v;
        const auto* saddrs = Key ? s.addr_ks : s.addr_vs;
        unsigned sc        = 127;
        const int srow     = (lane / 2) * Warps + warp;
        if (srow < kUnionGroupedTileTokens) {
            const int bi = srow / 4, off = srow % 4;
            if (off < s.tile_len[bi])
                sc = splane.data[saddrs[bi] + off * splane.row + (lane & 1)];
        }
        for (int i = tid; i < kUnionGroupedTileTokens * 16; i += Threads) {
            const int r = i / 16, bi = r / 4, off = r % 4, d = (i % 16) * 16;
            auto* dst = gs.attn.kv_packed + r * 256 + d;
            if (off < s.tile_len[bi])
                sparse_gqa_copy_16<Vector, 256>(dst, plane.data + addrs[bi] + off * plane.row, d);
            else
                common::store_vec(dst, make_int4(0, 0, 0, 0));
        }
        common::cp_commit();
        return sc;
    };

    const auto wait_and_expand_fp8 = [&](unsigned sc) {
        const bool half_scale   = sc >= 103 && sc <= 142;
        const unsigned primary  = half_scale ? sc : min(142u, max(113u, sc));
        const auto mult         = __float2half_rn(__uint_as_float(primary << 23));
        const unsigned packed_s = unsigned(__half_as_ushort(mult)) | (sc << 16);
        common::cp_wait<0>();
        const bool all_half = __syncthreads_and(half_scale);
        for (int r = warp; r < kUnionGroupedTileTokens; r += Warps) {
            const unsigned row_sc = __shfl_sync(0xffffffffu, packed_s, (r / Warps) * 2 + (lane / 16));
            common::store_vec(
                gs.attn.kv_decoded + r * 256 + common::swizzle_xor_64(r, lane * 8),
                common::fp8_dequant_f16x8_scaled(
                    gs.attn.kv_packed + r * 256 + lane * 8,
                    __ushort_as_half(static_cast<unsigned short>(row_sc))));
        }
        __syncthreads();
        if (!all_half) {
            const int srow     = (lane / 2) * Warps + warp;
            const int exponent = int(packed_s >> 16);
            if (srow < kUnionGroupedTileTokens && (exponent < 103 || exponent > 142)) {
                const int p_exp  = min(142, max(113, exponent));
                const int resid  = min(15, max(-24, exponent - p_exp));
                const auto rsc   = __float2half_rn(__uint_as_float(unsigned(resid + 127) << 23));
                const auto rsc2  = __halves2half2(rsc, rsc);
                const int begin  = (lane & 1) * 128;
                for (int d = begin; d < begin + 128; d += 8) {
                    auto* target = gs.attn.kv_decoded + srow * 256 + common::swizzle_xor_64(srow, d);
                    auto values  = common::load_vec<int4>(target);
                    auto* pairs  = reinterpret_cast<__half2*>(&values);
#pragma unroll
                    for (int j = 0; j < 4; ++j) pairs[j] = __hmul2(pairs[j], rsc2);
                    common::store_vec(target, values);
                }
            }
            __syncthreads();
        }
    };

    address_tile(0);
    unsigned key_sc = stage_fp8.template operator()<true>();
    for (int b0 = 0; b0 < U; b0 += kUnionGroupedTileBlocks) {
        // Compact the tile to the blocks this warp's query pair reads, in ascending tile order,
        // with each block's live token count for both queries (4-bit fields by rank). Both
        // value-half warps of a pair derive the same list; ranks past `count` stay zero (block 0,
        // no live tokens), so padded MMA columns read finite cache rows and are masked.
        unsigned blocks = 0, live[2] = {0u, 0u};
        int count = 0;
#pragma unroll
        for (int bi = 0; bi < kUnionGroupedTileBlocks; ++bi) {
            const std::uint32_t e = s.tile_entries[bi];
            const int g           = int(e & 0x3fffffu);
            unsigned length[2];
#pragma unroll
            for (int h = 0; h < 2; ++h)
                length[h] = ((e >> (24 + (h ? qi1 : qi0))) & 1u) ? 4u
                            : g == comp_q[h]                     ? unsigned(tail_q[h])
                                                                 : 0u;
            if (b0 + bi < U && (length[0] | length[1])) {
                blocks |= unsigned(bi) << (4 * count);
                live[0] |= length[0] << (4 * count);
                live[1] |= length[1] << (4 * count);
                ++count;
            }
        }
        const auto row_of = [&](int t) {
            return int((blocks >> (4 * (t >> 2))) & 15u) * 4 + (t & 3);
        };
        wait_and_expand_fp8(key_sc);
        const unsigned val_sc = stage_fp8.template operator()<false>();

        // The two value-half warps of a pair split the compact score tiles and exchange them.
        const int tiles   = (count + 1) >> 1;
        const int split   = (tiles + 1) >> 1;
        const int n_begin = part ? split : 0;
        const int n_end   = part ? tiles : split;
        float score[ScoreTiles][4]{};
        if (n_begin < n_end) {
            int key_row[ScoreTiles];
#pragma unroll
            for (int n = 0; n < ScoreTiles; ++n) key_row[n] = row_of(n * 8 + (lane & 7));
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                unsigned qf[4];
                const int qr = rowbase + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int qd = k * 16 + (lane >> 4) * 8;
                common::ldmatrix_x4(
                    qf[0], qf[1], qf[2], qf[3],
                    common::smem_addr(gs.attn.qs + qr * 256 + common::swizzle_xor_64(qr, qd)));
#pragma unroll
                for (int n = 0; n < ScoreTiles; ++n) {
                    if (n < n_begin || n >= n_end) continue;
                    unsigned bf[2];
                    const int r = key_row[n];
                    const int d = k * 16 + ((lane >> 3) & 1) * 8;
                    common::ldmatrix_x2(
                        bf[0], bf[1],
                        common::smem_addr(gs.attn.kv_decoded + r * 256 +
                                          common::swizzle_xor_64(r, d)));
                    common::mma_f16(score[n][0], score[n][1], score[n][2], score[n][3], qf[0],
                                    qf[1], qf[2], qf[3], bf[0], bf[1]);
                }
            }
#pragma unroll
            for (int n = 0; n < ScoreTiles; ++n)
                if (n >= n_begin && n < n_end)
                    gs.attn.scores[pair][n][lane] =
                        make_float4(score[n][0], score[n][1], score[n][2], score[n][3]);
        }
        if (count) {
            asm volatile("bar.sync %0, 64;" ::"r"(1 + pair) : "memory");
#pragma unroll
            for (int n = 0; n < ScoreTiles; ++n)
                if (n < tiles && (n < n_begin || n >= n_end)) {
                    const float4 v = gs.attn.scores[pair][n][lane];
                    score[n][0]    = v.x;
                    score[n][1]    = v.y;
                    score[n][2]    = v.z;
                    score[n][3]    = v.w;
                }
        }
        wait_and_expand_fp8(val_sc);
        if (b0 + kUnionGroupedTileBlocks < U) {
            address_tile(b0 + kUnionGroupedTileBlocks);
            key_sc = stage_fp8.template operator()<true>();
        }
        if (count) {
            float maximum[2] = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
            for (int n = 0; n < ScoreTiles; ++n) {
                const int rank = 2 * n + (lid >> 1);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int half = j >> 1;
                    const int off  = (lid & 1) * 2 + (j & 1);
                    if (off >= int((live[half] >> (4 * rank)) & 15u)) score[n][j] = -CUDART_INF_F;
                    maximum[half] = fmaxf(maximum[half], score[n][j]);
                }
            }
            const float alpha[2] = {
                state[0].update(common::warp_max<4>(maximum[0], 0xffffffffu), scale),
                state[1].update(common::warp_max<4>(maximum[1], 0xffffffffu), scale)};
            unsigned pf[kUnionGroupedTileTokens / 16][4];
            float sum[2]{};
#pragma unroll
            for (int n = 0; n < ScoreTiles; ++n) {
                const float p0 = state[0].probability(score[n][0], scale);
                const float p1 = state[0].probability(score[n][1], scale);
                const float p2 = state[1].probability(score[n][2], scale);
                const float p3 = state[1].probability(score[n][3], scale);
                sum[0] += p0 + p1;
                sum[1] += p2 + p3;
                pf[n / 2][(n % 2) * 2]     = common::pack_f16x2(p0, p1);
                pf[n / 2][(n % 2) * 2 + 1] = common::pack_f16x2(p2, p3);
            }
            state[0].accumulate(alpha[0], sum[0]);
            state[1].accumulate(alpha[1], sum[1]);
            const int steps = (count + 3) >> 2;
            int value_row[kUnionGroupedTileTokens / 16];
#pragma unroll
            for (int k = 0; k < kUnionGroupedTileTokens / 16; ++k)
                value_row[k] = row_of(k * 16 + ((lane >> 3) & 1) * 8 + (lane & 7));
#pragma unroll
            for (int n = 0; n < Columns; ++n) {
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j / 2];
#pragma unroll
                for (int k = 0; k < kUnionGroupedTileTokens / 16; ++k) {
                    if (k >= steps) continue;
                    unsigned vf[2];
                    const int r = value_row[k];
                    const int d = part * (256 / Parts) + n * 8;
                    common::ldmatrix_x2_t(
                        vf[0], vf[1],
                        common::smem_addr(gs.attn.kv_decoded + r * 256 +
                                          common::swizzle_xor_64(r, d)));
                    common::mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[k][0], pf[k][1],
                                    pf[k][2], pf[k][3], vf[0], vf[1]);
                }
            }
        }
        __syncthreads();
    }

    state[0].finish();
    state[1].finish();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int qi = j == 0 ? qi0 : qi1;
        if (qi >= sub_len) continue;
        const std::int64_t q = sub_first + qi;
        const bool live      = s.q_size[qi] > 0;
        const float inv      = live ? __frcp_rn(state[j].sum) : 0.0F;
        const int h          = head * Ratio + gid;
#pragma unroll
        for (int n = 0; n < Columns; ++n) {
            const int d = part * (256 / Parts) + n * 8 + lid * 2;
            if (live)
                sparse_gqa_store(a, q, h, d, acc[n][2 * j] * inv, acc[n][2 * j + 1] * inv);
            else
                *reinterpret_cast<unsigned*>(a.out + (q * a.query_heads + h) * 256 + d) = 0;
        }
    }
    __syncthreads();
}

template <bool Vector, int QueryHeads, int KvHeads, bool Ragged>
__global__ __launch_bounds__(256, 1) void sparse_gqa_union_grouped_kernel(
    const __grid_constant__ SparseGqaKernelArguments<QueryHeads, KvHeads, Ragged> a,
    int slab_queries) {
    extern __shared__ __align__(16) unsigned char smem[];
    auto& s                = *reinterpret_cast<SparseGqaUnionStorage*>(smem);
    const std::int64_t grp = a.group_query(blockIdx.x);
    const int head         = a.group_head(blockIdx.x);
    const std::int64_t first = a.begin + grp * kUnionGroupedQueries;
    const std::int64_t slab_end =
        min(std::int64_t(a.tokens) * a.batch, a.begin + std::int64_t(slab_queries));
    if (first < slab_end) {
        const int group_len = int(min(std::int64_t(kUnionGroupedQueries), slab_end - first));
        for (int offset = 0; offset < group_len;) {
            int sub_len = 1;
            while (offset + sub_len < group_len &&
                   a.same_segment(first + offset, first + offset + sub_len + 1))
                ++sub_len;
            sparse_gqa_union_grouped_subrun<Vector>(a, s, first + offset, sub_len, head);
            offset += sub_len;
        }
    }
    if (threadIdx.x == 0) pdl::trigger_dependents();
}
} // namespace ninfer::ops::detail::qsa
