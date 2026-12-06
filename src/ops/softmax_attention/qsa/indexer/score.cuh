#pragma once

#include "core/pdl.cuh"
#include "ops/softmax_attention/qsa/indexer/work_map.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"

namespace ninfer::ops::detail::qsa {

__device__ __forceinline__ int indexer_swizzle(int row, int d) { return d ^ ((row & 7) << 3); }

template <int QueryTile, bool VectorCache, class Arguments, class Jobs>
__device__ __forceinline__ void indexer_score_mma(const Arguments& a, int worker, int stride,
                                                  Jobs& jobs, __nv_bfloat16* shared) {
    static_assert(QueryTile == 4 || QueryTile == 8 || QueryTile == 16 || QueryTile == 32);
    constexpr int Threads   = QueryTile > 16 ? QueryTile * 8 : 128;
    constexpr int KeyGroups = QueryTile > 16 ? 1 : 16 / QueryTile;
    constexpr int WarpKeys  = kIndexerKeyTile / KeyGroups;
    constexpr int NTiles    = WarpKeys / 8;
    auto* qs                = shared;
    auto* ks                = qs + QueryTile * 4 * 128;
    if (!jobs.template build<QueryTile, kIndexerKeyTile>(a)) return;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int per_row  = (a.width + QueryTile - 1) / QueryTile;
    int previous_group = -1;
    for (int job = worker; job < indexer_score_jobs(jobs); job += stride) {
        const int group  = jobs.group_for(job);
        const int b      = Arguments::ragged ? 0 : group / per_row;
        const int q0     = indexer_score_start(jobs, group, (group % per_row) * QueryTile);
        const int g0     = (job - indexer_score_job_begin(jobs, group)) * kIndexerKeyTile;
        const int length = [&] {
            if constexpr (Arguments::ragged)
                return indexer_score_length(jobs, group);
            else
                return jobs.tile_visible(a, b, q0, QueryTile);
        }();
        const int segment  = indexer_segment(a, q0, b);
        const int q_end    = indexer_score_end(jobs, group, a.width);
        const auto visible = [&](int slot) {
            if constexpr (Arguments::ragged)
                return jobs.tile_visible(group, slot);
            else
                return jobs.visible[slot];
        };
        for (int chunk = tid; group != previous_group && chunk < QueryTile * 4 * 16;
             chunk += Threads) {
            const int row = chunk / 16, d = (chunk % 16) * 8;
            const int t = q0 + row / 4, slot = b * a.width + t;
            auto* dst = qs + row * 128 + indexer_swizzle(row, d);
            if (t < q_end && visible(slot) > kIndexerSelected) {
                const auto* src = a.query + a.column(slot) * 512 + (row % 4) * 128 + d;
                common::cp_async<16, Cache::cg>(dst, src);
            } else
                common::store_vec(dst, make_int4(0, 0, 0, 0));
        }
        previous_group = group;
        for (int chunk = tid; chunk < kIndexerKeyTile * 16; chunk += Threads) {
            const int row = chunk / 16, d = (chunk % 16) * 8;
            auto* dst = ks + row * 128 + indexer_swizzle(row, d);
            if (g0 + row < length) {
                const auto* src = a.key(segment, g0 + row) + d;
                if constexpr (VectorCache)
                    common::cp_async<16, Cache::cg>(dst, src);
                else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) dst[j] = src[j];
                }
            } else
                common::store_vec(dst, make_int4(0, 0, 0, 0));
        }
        common::cp_commit();
        common::cp_wait<0>();
        __syncthreads();
        float acc[NTiles][4]{};
        const int qr = (warp / KeyGroups) * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        const int qc = (lane >> 4) * 8;
        const int kr = (warp % KeyGroups) * WarpKeys + (lane & 7), kc = ((lane >> 3) & 1) * 8;
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            unsigned af[4];
            common::ldmatrix_x4(
                af[0], af[1], af[2], af[3],
                common::smem_addr(qs + qr * 128 + indexer_swizzle(qr, step * 16 + qc)));
#pragma unroll
            for (int nt = 0; nt < NTiles; ++nt) {
                unsigned bf[2];
                const int row = kr + nt * 8;
                common::ldmatrix_x2(
                    bf[0], bf[1],
                    common::smem_addr(ks + row * 128 + indexer_swizzle(row, step * 16 + kc)));
                common::mma_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], af[0], af[1],
                                 af[2], af[3], bf[0], bf[1]);
            }
        }
#pragma unroll
        for (int nt = 0; nt < NTiles; ++nt)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float value = fmaxf(acc[nt][j], 0.0F);
                value += __shfl_xor_sync(0xffffffffu, value, 4);
                value += __shfl_xor_sync(0xffffffffu, value, 8);
                const int row = (warp / KeyGroups) * 16 + lane / 4 + (j / 2) * 8;
                const int t = q0 + row / 4, slot = b * a.width + t;
                const int g = g0 + (warp % KeyGroups) * WarpKeys + nt * 8 + (lane % 4) * 2 + j % 2;
                if (row % 4 == 0 && t < q_end && visible(slot) > kIndexerSelected &&
                    g < visible(slot))
                    a.scores[std::int64_t(slot) * a.columns + g] = value;
            }
        __syncthreads();
    }
}

template <int QueryTile, bool VectorCache, int MaxQueries = 64, bool BatchedLoop = false,
          class Arguments = IndexerArguments>
__global__ __launch_bounds__((QueryTile > 16 ? QueryTile * 8 : 128)) void indexer_score_mma_kernel(
    const __grid_constant__ Arguments a) {
    __shared__
        std::conditional_t<Arguments::ragged, RaggedScoreJobs<MaxQueries>, IndexerJobs<MaxQueries>>
            jobs;
    extern __shared__ __align__(16) __nv_bfloat16 shared[];
    for_each_indexer_job_group<MaxQueries, BatchedLoop>(
        a, [&](const auto& group, int worker, int stride) {
            indexer_score_mma<QueryTile, VectorCache>(group, worker, stride, jobs, shared);
        });
    if (threadIdx.x == 0) pdl::trigger_dependents();
}

template <int Capacity>
struct IndexerPipelineWorkMap {
    static_assert(Capacity % 32 == 0);
    int length[Capacity], prefix[Capacity + 1], groups;

    template <int Tile>
    __device__ bool build(const IndexerArguments& a) {
        const int tid     = threadIdx.x;
        const int per_row = (a.width + Tile - 1) / Tile;
        const int count   = per_row * a.batch;
        bool any          = false;
        for (int idx = tid; idx < count; idx += blockDim.x) {
            const int b     = idx / per_row;
            const int first = (idx % per_row) * Tile;
            const int end   = min(min(a.width, a.valid[b] - a.begin), first + Tile);
            const int vis =
                end > first
                    ? (a.positions[a.begin + end - 1 + std::int64_t(b) * a.tokens] + 1) / 4
                    : 0;
            length[idx] = vis;
            any         = any || vis > kIndexerSelected;
        }
        if (!__syncthreads_or(any)) return false;
        if (tid < 32) {
            int carry = 0;
#pragma unroll
            for (int part = 0; part < Capacity / 32; ++part) {
                const int group = part * 32 + tid;
                const int n     = group < count ? length[group] : 0;
                int sum         = n > kIndexerSelected ? (n + kIndexerKeyTile - 1) / kIndexerKeyTile : 0;
#pragma unroll
                for (int shift = 1; shift < 32; shift *= 2) {
                    const int x = __shfl_up_sync(0xffffffffu, sum, shift);
                    if (tid >= shift) sum += x;
                }
                if (group < count) prefix[group + 1] = carry + sum;
                carry += __shfl_sync(0xffffffffu, sum, 31);
            }
            if (tid == 0) {
                prefix[0] = 0;
                groups    = count;
            }
        }
        __syncthreads();
        return true;
    }

    __device__ int group_for(int job) const {
        int lo = 0, hi = groups;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) / 2;
            if (prefix[mid] <= job)
                lo = mid;
            else
                hi = mid;
        }
        return lo;
    }
};

// Double-buffered key-tile score kernel keeping query fragments in registers for wide prefill
// tiles (QueryTile = 32, 64, 128) with exact FP32 BF16-MMA accumulation and PDL trigger.
template <int Tile, bool VectorCache, int Stages, int MapCapacity = 32,
          class Arguments = IndexerArguments>
__global__ __launch_bounds__(Tile * 8) void indexer_score_pipeline_kernel(
    const __grid_constant__ Arguments a) {
    static_assert(Tile == 32 || Tile == 64 || Tile == 128);
    static_assert(Stages == 1 || Stages == 2);
    constexpr int Threads = Tile * 8;
    constexpr int NT      = kIndexerKeyTile / 8;
    __shared__ std::conditional_t<Arguments::ragged, RaggedScoreJobs<MapCapacity>,
                                  IndexerPipelineWorkMap<MapCapacity>>
        jobs;
    extern __shared__ __align__(128) __nv_bfloat16 pipe_keys[];
    if (a.columns > kIndexerSelected && jobs.template build<Tile>(a)) {
        const int tid     = threadIdx.x;
        const int lane    = tid % 32;
        const int warp    = tid / 32;
        const int per_row = (a.width + Tile - 1) / Tile;
        const auto stage  = [&](int job, int buffer) {
            const int group   = jobs.group_for(job);
            const int b       = Arguments::ragged ? 0 : group / per_row;
            const int g0      = (job - indexer_score_job_begin(jobs, group)) * kIndexerKeyTile;
            const int segment = indexer_segment(a, indexer_score_start(jobs, group, 0), b);
            auto* dst         = pipe_keys + buffer * kIndexerKeyTile * 128;
            for (int i = tid; i < kIndexerKeyTile * 16; i += Threads) {
                const int row = i / 16, d = (i % 16) * 8;
                auto* out = dst + row * 128 + indexer_swizzle(row, d);
                if (g0 + row < indexer_score_length(jobs, group)) {
                    const auto* in = a.key(segment, g0 + row) + d;
                    if constexpr (VectorCache)
                        common::cp_async<16, Cache::cg>(out, in);
                    else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) out[j] = in[j];
                    }
                } else {
                    common::store_vec(out, make_int4(0, 0, 0, 0));
                }
            }
            common::cp_commit();
        };
        const int total = indexer_score_jobs(jobs);
        if (blockIdx.x < total) {
            if constexpr (Stages == 2) stage(blockIdx.x, 0);
            unsigned qf[8][4];
            int previous = -1, limit[2], slot[2];
            for (int job = blockIdx.x, step_job = 0; job < total; job += gridDim.x, ++step_job) {
                const int group  = jobs.group_for(job);
                const int b      = Arguments::ragged ? 0 : group / per_row;
                const int q0     = indexer_score_start(jobs, group, (group % per_row) * Tile);
                const int g0     = (job - indexer_score_job_begin(jobs, group)) * kIndexerKeyTile;
                const int buffer = Stages == 2 ? step_job % 2 : 0;
                if constexpr (Stages == 1) stage(job, buffer);
                if (group != previous) {
                    const int q_end = indexer_score_end(jobs, group, a.width);
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int row = warp * 16 + lane / 4 + half * 8;
                        const int t   = q0 + row / 4;
                        slot[half]    = b * a.width + t;
                        limit[half]   = [&] {
                            if (t >= q_end) return 0;
                            if constexpr (Arguments::ragged)
                                return jobs.tile_visible(group, t);
                            else
                                return a.visible(slot[half]);
                        }();
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
#pragma unroll
                            for (int col = 0; col < 2; ++col) {
                                const int d = k * 16 + (lane % 4) * 2 + col * 8;
                                qf[k][half + 2 * col] =
                                    limit[half] > kIndexerSelected
                                        ? __ldg(reinterpret_cast<const unsigned*>(
                                              a.query + a.column(slot[half]) * 512 +
                                              (row % 4) * 128 + d))
                                        : 0;
                            }
                        }
                    }
                    previous = group;
                }
                common::cp_wait<0>();
                __syncthreads();
                if constexpr (Stages == 2) {
                    if (job + gridDim.x < total) stage(job + gridDim.x, 1 - buffer);
                }
                auto* ks = pipe_keys + buffer * kIndexerKeyTile * 128;
                float acc[NT][4]{};
#pragma unroll
                for (int k = 0; k < 8; ++k) {
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        unsigned bf[2];
                        const int row = n * 8 + (lane & 7);
                        const int d   = k * 16 + ((lane >> 3) & 1) * 8;
                        common::ldmatrix_x2(
                            bf[0], bf[1],
                            common::smem_addr(ks + row * 128 + indexer_swizzle(row, d)));
                        common::mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], qf[k][0],
                                         qf[k][1], qf[k][2], qf[k][3], bf[0], bf[1]);
                    }
                }
#pragma unroll
                for (int n = 0; n < NT; ++n) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float v = fmaxf(acc[n][j], 0.0F);
                        v += __shfl_xor_sync(0xffffffffu, v, 4);
                        v += __shfl_xor_sync(0xffffffffu, v, 8);
                        const int g = g0 + n * 8 + (lane % 4) * 2 + j % 2;
                        if ((lane / 4) % 4 == 0 && limit[j / 2] > kIndexerSelected &&
                            g < limit[j / 2])
                            a.scores[std::int64_t(slot[j / 2]) * a.columns + g] = v;
                    }
                }
                __syncthreads();
            }
        }
    }
    if (threadIdx.x == 0) pdl::trigger_dependents();
}
} // namespace ninfer::ops::detail::qsa
