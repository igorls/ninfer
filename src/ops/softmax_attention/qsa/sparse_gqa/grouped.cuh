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
inline constexpr int kUnionGroupedQueries    = 8;
inline constexpr int kUnionGroupedMaxEntries = kUnionGroupedQueries * 512 + kUnionGroupedQueries;
inline constexpr int kUnionGroupedTileTokens = 32;
inline constexpr int kUnionGroupedTileBlocks = kUnionGroupedTileTokens / 4;

struct SparseGqaUnionStorage {
    alignas(16) std::uint32_t union_entries[kUnionGroupedMaxEntries];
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
        } attn;
    };
};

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

    int local_max = 0;
    for (int qi = 0; qi < sub_len; ++qi) {
        const int cnt        = s.q_count[qi];
        const int off        = s.q_offset[qi];
        const std::int64_t q = sub_first + qi;
        for (int i = tid; i < cnt; i += Threads) {
            const int g = a.ids[q * 512 + i];
            s.sort.sort_a[off + i] =
                (std::uint32_t(g) & 0x3fffffu) | (3u << 22) | (1u << (24 + qi));
            local_max = max(local_max, g);
        }
        if (s.q_tail[qi] > 0 && tid == 0) {
            const int g = s.q_complete[qi];
            s.sort.sort_a[off + cnt] =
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

    // Even-pass 4-bit stable LSD radix sort over masked 22-bit block_id so sorted output always
    // lands in s.sort.sort_a (disjoint from s.union_entries).
    const int passes   = s.max_block_id < 256 ? 2 : (s.max_block_id < 65536 ? 4 : 6);
    const int per_warp = (raw_total + Warps - 1) / Warps;
    const int c_begin  = min(raw_total, warp * per_warp);
    const int c_end    = min(raw_total, c_begin + per_warp);
    for (int pass = 0; pass < passes; ++pass) {
        const int shift            = pass * 4;
        const std::uint32_t* src   = (pass & 1) ? s.sort.sort_b : s.sort.sort_a;
        std::uint32_t* dst         = (pass & 1) ? s.sort.sort_a : s.sort.sort_b;
        if (lane < 16) s.sort.warp_hist[warp][lane] = 0;
        __syncwarp();
        for (int base = c_begin; base < c_end; base += 32) {
            const int idx         = base + lane;
            const bool valid      = idx < c_end;
            const unsigned active = __ballot_sync(0xffffffffu, valid);
            if (valid) {
                const unsigned digit = ((src[idx] & 0x3fffffu) >> shift) & 15u;
                const unsigned match = __match_any_sync(active, digit);
                if (__ffs(match) - 1 == lane) s.sort.warp_hist[warp][digit] += __popc(match);
            }
            __syncwarp();
        }
        __syncthreads();
        if (tid < 16) {
            int sum = 0;
#pragma unroll
            for (int w = 0; w < Warps; ++w) {
                const int c             = s.sort.warp_hist[w][tid];
                s.sort.warp_hist[w][tid] = sum;
                sum += c;
            }
            s.sort.digit_base[tid] = sum;
        }
        __syncthreads();
        if (tid == 0) {
            int base_sum = 0;
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                const int c          = s.sort.digit_base[d];
                s.sort.digit_base[d] = base_sum;
                base_sum += c;
            }
        }
        __syncthreads();
        if (lane < 16) s.sort.warp_hist[warp][lane] += s.sort.digit_base[lane];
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
                const int pos             = s.sort.warp_hist[warp][digit] + rank;
                __syncwarp(active);
                dst[pos] = entry;
                if (__ffs(match) - 1 == lane) s.sort.warp_hist[warp][digit] += __popc(match);
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // Deduplicate sorted block ids directly into s.union_entries, merging complete_mask and
    // maximum live token count per block.
    int local_heads = 0;
    for (int base = c_begin; base < c_end; base += 32) {
        const int idx = base + lane;
        const bool is_head =
            idx < c_end &&
            (idx == 0 || (s.sort.sort_a[idx] & 0x3fffffu) != (s.sort.sort_a[idx - 1] & 0x3fffffu));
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
    int out_base = s.warp_counts[warp];
    for (int base = c_begin; base < c_end; base += 32) {
        const int idx = base + lane;
        const bool is_head =
            idx < c_end &&
            (idx == 0 || (s.sort.sort_a[idx] & 0x3fffffu) != (s.sort.sort_a[idx - 1] & 0x3fffffu));
        const unsigned hmask = __ballot_sync(0xffffffffu, is_head);
        if (is_head) {
            const std::uint32_t e0  = s.sort.sort_a[idx];
            const std::uint32_t bid = e0 & 0x3fffffu;
            std::uint32_t cmask     = e0 >> 24;
            std::uint32_t len_m1    = (e0 >> 22) & 3u;
            for (int j = idx + 1; j < raw_total && (s.sort.sort_a[j] & 0x3fffffu) == bid; ++j) {
                const std::uint32_t ej = s.sort.sort_a[j];
                cmask |= (ej >> 24);
                len_m1 = max(len_m1, (ej >> 22) & 3u);
            }
            const int out_idx        = out_base + __popc(hmask & ((1u << lane) - 1));
            s.union_entries[out_idx] = bid | (len_m1 << 22) | (cmask << 24);
        }
        out_base += __popc(hmask);
    }
    __syncthreads();

    const int U    = s.union_count;
    const int trow = a.table_row(sub_first);

    // Prepare Hadamard-transformed FP16 queries into s.attn.qs (reusing sort scratch).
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
            s.attn.qs[row * 256 + common::swizzle_xor_64(row, lane + 32 * i)] =
                __half_as_ushort(__float2half_rn(values[i]));
    }
    __syncthreads();

    const int rowbase            = (warp / Parts) * 16;
    const int part               = warp % Parts;
    const int qi0                = (warp / Parts) * 2;
    const int qi1                = qi0 + 1;
    const int gid                = lane / 4;
    const int lid                = lane % 4;
    const int comp_q[2]          = {s.q_complete[qi0], s.q_complete[qi1]};
    const int tail_q[2]          = {s.q_tail[qi0], s.q_tail[qi1]};
    const unsigned qpair_bitmask = (1u << qi0) | (1u << qi1);
    float acc[Columns][4]{};
    OnlineSoftmaxRow state[2];
    constexpr float scale = common::kLog2E / 16.0F;

    const auto address_tile = [&](int b0) {
        if (tid < kUnionGroupedTileBlocks) {
            if (b0 + tid < U) {
                const std::uint32_t e = s.union_entries[b0 + tid];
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
            auto* dst = s.attn.kv_packed + r * 256 + d;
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
                s.attn.kv_decoded + r * 256 + common::swizzle_xor_64(r, lane * 8),
                common::fp8_dequant_f16x8_scaled(
                    s.attn.kv_packed + r * 256 + lane * 8,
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
                    auto* target = s.attn.kv_decoded + srow * 256 + common::swizzle_xor_64(srow, d);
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
        std::uint32_t cur_e[kUnionGroupedTileBlocks];
        bool warp_active = false;
#pragma unroll
        for (int bi = 0; bi < kUnionGroupedTileBlocks; ++bi) {
            cur_e[bi] = s.tile_entries[bi];
            if (b0 + bi < U) {
                const int g = int(cur_e[bi] & 0x3fffffu);
                if (((cur_e[bi] >> 24) & qpair_bitmask) || (tail_q[0] > 0 && g == comp_q[0]) ||
                    (tail_q[1] > 0 && g == comp_q[1]))
                    warp_active = true;
            }
        }
        wait_and_expand_fp8(key_sc);
        const unsigned val_sc = stage_fp8.template operator()<false>();

        float score[kUnionGroupedTileTokens / 8][4]{};
        if (warp_active) {
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                unsigned qf[4];
                const int qr = rowbase + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int qd = k * 16 + (lane >> 4) * 8;
                common::ldmatrix_x4(
                    qf[0], qf[1], qf[2], qf[3],
                    common::smem_addr(s.attn.qs + qr * 256 + common::swizzle_xor_64(qr, qd)));
#pragma unroll
                for (int n = 0; n < kUnionGroupedTileTokens / 8; ++n) {
                    unsigned bf[2];
                    const int r = n * 8 + (lane & 7);
                    const int d = k * 16 + ((lane >> 3) & 1) * 8;
                    common::ldmatrix_x2(
                        bf[0], bf[1],
                        common::smem_addr(s.attn.kv_decoded + r * 256 +
                                          common::swizzle_xor_64(r, d)));
                    common::mma_f16(score[n][0], score[n][1], score[n][2], score[n][3], qf[0],
                                    qf[1], qf[2], qf[3], bf[0], bf[1]);
                }
            }
        }
        wait_and_expand_fp8(val_sc);
        if (b0 + kUnionGroupedTileBlocks < U) {
            address_tile(b0 + kUnionGroupedTileBlocks);
            key_sc = stage_fp8.template operator()<true>();
        }
        if (warp_active) {
            float maximum[2] = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
            for (int n = 0; n < kUnionGroupedTileTokens / 8; ++n) {
                const int bi        = 2 * n + (lid >> 1);
                const int off_base  = (lid & 1) << 1;
                const bool in_range = b0 + bi < U;
                const std::uint32_t e = cur_e[bi];
                const int g           = int(e & 0x3fffffu);
                const unsigned cmask  = e >> 24;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int half   = j >> 1;
                    const int qi     = half == 0 ? qi0 : qi1;
                    const int off    = off_base + (j & 1);
                    const bool valid = in_range &&
                                       (((cmask >> qi) & 1u) != 0u ||
                                        (g == comp_q[half] && off < tail_q[half]));
                    if (!valid) score[n][j] = -CUDART_INF_F;
                    maximum[half] = fmaxf(maximum[half], score[n][j]);
                }
            }
            const float alpha[2] = {
                state[0].update(common::warp_max<4>(maximum[0], 0xffffffffu), scale),
                state[1].update(common::warp_max<4>(maximum[1], 0xffffffffu), scale)};
            unsigned pf[kUnionGroupedTileTokens / 16][4];
            float sum[2]{};
#pragma unroll
            for (int n = 0; n < kUnionGroupedTileTokens / 8; ++n) {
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
#pragma unroll
            for (int n = 0; n < Columns; ++n) {
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j / 2];
#pragma unroll
                for (int k = 0; k < kUnionGroupedTileTokens / 16; ++k) {
                    unsigned vf[2];
                    const int r = k * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
                    const int d = part * (256 / Parts) + n * 8;
                    common::ldmatrix_x2_t(
                        vf[0], vf[1],
                        common::smem_addr(s.attn.kv_decoded + r * 256 +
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
