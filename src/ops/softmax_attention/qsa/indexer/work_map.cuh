#pragma once

#include "ops/softmax_attention/qsa/indexer/arguments.h"

namespace ninfer::ops::detail::qsa {

// Large batches keep one kernel node per stage. Split the CTA-local work maps while
// retaining window-wide score and candidate storage.
template <int Capacity, bool BatchedLoop, class Arguments, class Run>
__device__ __forceinline__ void for_each_indexer_job_group(const Arguments& a, Run&& run) {
    if constexpr (!BatchedLoop) {
        run(a, int(blockIdx.x), int(gridDim.x));
    } else {
        const int group_rows = Capacity / a.width;
        const int groups     = 1 + (a.batch - 1) / group_rows;
        const int lanes      = min(int(gridDim.x), groups);
        const int lane       = int(blockIdx.x) % lanes;
        const int worker     = int(blockIdx.x) / lanes;
        const int stride     = 1 + (int(gridDim.x) - 1 - lane) / lanes;
        for (std::int64_t group = lane; group < groups; group += lanes) {
            const int first = int(group * group_rows);
            run(a.rows(first, min(group_rows, a.batch - first)), worker, stride);
            if (group + lanes < groups) __syncthreads();
        }
    }
}

// Per-query selection and SIMT scoring use slot indices directly.
template <int Capacity>
struct RaggedIndexerSlots {
    int visible[Capacity], prefix[Capacity + 1], groups;

    template <int QueryTile, int KeyTile>
    __device__ bool build(const RaggedIndexerArguments& a) {
        static_assert(QueryTile == 1);
        const int tid = threadIdx.x;
        bool any      = false;
        for (int s = tid; s < a.width; s += blockDim.x) {
            const int count = a.visible(s);
            visible[s]      = count;
            any             = any || count > kIndexerSelected;
        }
        if (!__syncthreads_or(any)) return false;
        if (tid < 32) {
            int carry = 0;
#pragma unroll
            for (int part = 0; part < Capacity / 32; ++part) {
                const int slot = part * 32 + tid;
                const int n    = slot < a.width ? visible[slot] : 0;
                int sum        = n > kIndexerSelected ? (n + KeyTile - 1) / KeyTile : 0;
#pragma unroll
                for (int shift = 1; shift < 32; shift *= 2) {
                    const int previous = __shfl_up_sync(0xffffffffu, sum, shift);
                    if (tid >= shift) sum += previous;
                }
                if (slot < a.width) prefix[slot + 1] = carry + sum;
                carry += __shfl_sync(0xffffffffu, sum, 31);
            }
            if (tid == 0) {
                groups    = a.width;
                prefix[0] = 0;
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

template <int Capacity, bool Compact = (Capacity <= kIndexerMaxWindowQueries)>
struct RaggedScoreJobs;

template <int Capacity>
struct RaggedScoreJobs<Capacity, true> {
    static_assert(Capacity <= kIndexerMaxWindowQueries);
    // M1 permits up to 128 * 4096 = 524,288 jobs and frontiers up to 1,048,576.
    // Packing the 20-bit frontier delta, 7-bit start, 7-bit length-1, and 20-bit job end into
    // 7 bytes/group keeps the complete map at 900 bytes (< 1024-byte dynamic-shared alignment
    // on Spark):
    //   tile_low[g]:  [0..19]  = frontier - 4 * kIndexerSelected (>= 4, <= 1,046,528)
    //                 [20..26] = start slot (0..127)
    //                 [27..31] = low 5 bits of (len - 1)
    //   end_low[g]:   [0..15]  = low 16 bits of cumulative job end
    //   meta_high[g]: [0..3]   = bits [16..19] of cumulative job end (<= 524,288)
    //                 [4..5]   = high 2 bits of (len - 1) (supports len up to 128)
    std::uint32_t tile_low[Capacity];
    std::uint16_t end_low[Capacity];
    std::uint8_t meta_high[Capacity];
    int groups;

    template <int QueryTile, int KeyTile = kIndexerKeyTile>
    __device__ bool build(const RaggedIndexerArguments& a) {
        const int tid            = threadIdx.x;
        std::uint32_t descriptor = 0;
        std::uint8_t len_high    = 0;
        if (tid < a.width) {
            const int col = a.begin + tid, seg = a.token_to_seq[col];
            const int start = max(a.begin, a.cu_seqlens[seg]);
            if ((col - start) % QueryTile == 0) {
                const int len = min(QueryTile, min(a.width - tid, a.cu_seqlens[seg + 1] - col));
                const int frontier = a.positions[col + len - 1] + 1;
                if (frontier / 4 > kIndexerSelected) {
                    const unsigned delta = unsigned(frontier - 4 * kIndexerSelected);
                    const unsigned lm1   = unsigned(len - 1);
                    descriptor           = delta | (unsigned(tid) << 20) | ((lm1 & 31u) << 27);
                    len_high             = std::uint8_t((lm1 >> 5) << 4);
                }
            }
        }
        if (tid < Capacity) {
            tile_low[tid]  = descriptor;
            meta_high[tid] = len_high;
        }
        if (!__syncthreads_or(descriptor != 0)) return false;

        if (tid < 32) {
            int groups = 0, jobs = 0;
#pragma unroll
            for (int part = 0; part < Capacity / 32; ++part) {
                const std::uint32_t desc = part == 0 ? descriptor : tile_low[part * 32 + tid];
                const std::uint8_t lh    = part == 0 ? len_high : meta_high[part * 32 + tid];
                const unsigned active    = __ballot_sync(0xffffffffu, desc != 0);
                if (!active) continue;
                const int vis = desc ? int((desc & 0xfffffu) + 4 * kIndexerSelected) / 4 : 0;
                int sum       = desc ? (vis + KeyTile - 1) / KeyTile : 0;
#pragma unroll
                for (int shift = 1; shift < 32; shift *= 2) {
                    const int previous = __shfl_up_sync(0xffffffffu, sum, shift);
                    if (tid >= shift) sum += previous;
                }
                if (desc) {
                    const int g   = groups + __popc(active & ((1u << tid) - 1));
                    tile_low[g]   = desc;
                    const int end = jobs + sum;
                    end_low[g]    = std::uint16_t(end);
                    meta_high[g]  = std::uint8_t(((end >> 16) & 0x0fu) | (lh & 0x30u));
                }
                groups += __popc(active);
                jobs += __shfl_sync(0xffffffffu, sum, 31);
            }
            if (tid == 0) this->groups = groups;
        }
        __syncthreads();
        return true;
    }

    __device__ int tile_start(int group) const { return int((tile_low[group] >> 20) & 127u); }

    __device__ int tile_end(int group) const {
        const int lm1 = int((tile_low[group] >> 27) & 31u) | int((meta_high[group] >> 4) << 5);
        return tile_start(group) + lm1 + 1;
    }

    __device__ int tile_visible(int group, int slot) const {
        const int frontier = int(tile_low[group] & 0xfffffu) + 4 * kIndexerSelected;
        return (frontier - (tile_end(group) - 1 - slot)) / 4;
    }

    __device__ int tile_visible(int group) const {
        return (int(tile_low[group] & 0xfffffu) + 4 * kIndexerSelected) / 4;
    }

    __device__ int job_end(int group) const {
        return int(end_low[group]) | (int(meta_high[group] & 0x0fu) << 16);
    }

    __device__ int job_count() const { return job_end(groups - 1); }

    __device__ int job_begin(int group) const { return group ? job_end(group - 1) : 0; }

    __device__ int group_for(int job) const {
        int lo = 0, hi = groups - 1;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (job_end(mid) <= job)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo;
    }
};

// Wide ragged work map for 256-query windows on 128 MiB L2 GPUs without 7-bit start / 20-bit
// job-end packing overflow up through M1 context buckets.
template <int Capacity>
struct RaggedScoreJobs<Capacity, false> {
    static_assert(Capacity % 32 == 0);
    std::uint32_t frontier_delta[Capacity];
    std::uint16_t starts[Capacity];
    std::uint16_t lens[Capacity];
    std::uint32_t ends[Capacity];
    int groups;

    template <int QueryTile, int KeyTile = kIndexerKeyTile>
    __device__ bool build(const RaggedIndexerArguments& a) {
        const int tid = threadIdx.x;
        bool any      = false;
        for (int s = tid; s < Capacity; s += blockDim.x) {
            std::uint32_t fd = 0;
            std::uint16_t l  = 0;
            if (s < a.width) {
                const int col = a.begin + s, seg = a.token_to_seq[col];
                const int start = max(a.begin, a.cu_seqlens[seg]);
                if ((col - start) % QueryTile == 0) {
                    const int len = min(QueryTile, min(a.width - s, a.cu_seqlens[seg + 1] - col));
                    const int frontier = a.positions[col + len - 1] + 1;
                    if (frontier / 4 > kIndexerSelected) {
                        fd  = unsigned(frontier - 4 * kIndexerSelected);
                        l   = std::uint16_t(len);
                        any = true;
                    }
                }
            }
            frontier_delta[s] = fd;
            lens[s]           = l;
        }
        if (!__syncthreads_or(any)) return false;

        if (tid < 32) {
            int groups = 0, jobs = 0;
#pragma unroll
            for (int part = 0; part < Capacity / 32; ++part) {
                const int s            = part * 32 + tid;
                const std::uint32_t fd = frontier_delta[s];
                const std::uint16_t l  = lens[s];
                const unsigned active  = __ballot_sync(0xffffffffu, fd != 0);
                if (!active) continue;
                const int vis = fd ? int(fd + 4 * kIndexerSelected) / 4 : 0;
                int sum       = fd ? (vis + KeyTile - 1) / KeyTile : 0;
#pragma unroll
                for (int shift = 1; shift < 32; shift *= 2) {
                    const int previous = __shfl_up_sync(0xffffffffu, sum, shift);
                    if (tid >= shift) sum += previous;
                }
                if (fd) {
                    const int g       = groups + __popc(active & ((1u << tid) - 1));
                    frontier_delta[g] = fd;
                    starts[g]         = std::uint16_t(s);
                    lens[g]           = l;
                    ends[g]           = std::uint32_t(jobs + sum);
                }
                __syncwarp();
                groups += __popc(active);
                jobs += __shfl_sync(0xffffffffu, sum, 31);
            }
            if (tid == 0) this->groups = groups;
        }
        __syncthreads();
        return true;
    }

    __device__ int tile_start(int group) const { return int(starts[group]); }

    __device__ int tile_end(int group) const { return int(starts[group]) + int(lens[group]); }

    __device__ int tile_visible(int group, int slot) const {
        const int frontier = int(frontier_delta[group]) + 4 * kIndexerSelected;
        return (frontier - (tile_end(group) - 1 - slot)) / 4;
    }

    __device__ int tile_visible(int group) const {
        return (int(frontier_delta[group]) + 4 * kIndexerSelected) / 4;
    }

    __device__ int job_end(int group) const { return int(ends[group]); }

    __device__ int job_count() const { return job_end(groups - 1); }

    __device__ int job_begin(int group) const { return group ? job_end(group - 1) : 0; }

    __device__ int group_for(int job) const {
        int lo = 0, hi = groups - 1;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (job_end(mid) <= job)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo;
    }
};

template <class Jobs>
__device__ __forceinline__ int indexer_score_jobs(const Jobs& jobs) {
    if constexpr (requires { jobs.job_count(); })
        return jobs.job_count();
    else
        return jobs.prefix[jobs.groups];
}

template <class Jobs>
__device__ __forceinline__ int indexer_score_job_begin(const Jobs& jobs, int group) {
    if constexpr (requires { jobs.job_begin(group); })
        return jobs.job_begin(group);
    else
        return jobs.prefix[group];
}

template <class Jobs>
__device__ __forceinline__ int indexer_score_start(const Jobs& jobs, int group, int rectangular) {
    if constexpr (requires { jobs.tile_start(group); })
        return jobs.tile_start(group);
    else
        return rectangular;
}

template <class Jobs>
__device__ __forceinline__ int indexer_score_end(const Jobs& jobs, int group, int rectangular) {
    if constexpr (requires { jobs.tile_end(group); })
        return jobs.tile_end(group);
    else
        return rectangular;
}

template <class Jobs>
__device__ __forceinline__ int indexer_score_length(const Jobs& jobs, int group) {
    if constexpr (requires { jobs.tile_visible(group); })
        return jobs.tile_visible(group);
    else
        return jobs.length[group];
}

template <int Capacity = 64>
struct IndexerJobs {
    int visible[Capacity];
    int prefix[Capacity + 1];
    int groups;

    __device__ int tile_visible(const IndexerArguments& a, int b, int first, int tile) const {
        // Live queries are a prefix with consecutive positions, so its last query has the
        // largest causal history. No position from an inert suffix is inspected.
        const int end = min(min(a.width, a.valid[b] - a.begin), first + tile);
        return end > first ? visible[b * a.width + end - 1] : 0;
    }

    // A query tile never crosses batch rows. Every CTA rebuilds this small immutable map,
    // so actual context lengths distribute work without a Host read or a global queue.
    template <int QueryTile, int KeyTile>
    __device__ bool build(const IndexerArguments& a) {
        const int tid   = threadIdx.x;
        const int slots = a.width * a.batch;
        bool any        = false;
        for (int s = tid; s < slots; s += blockDim.x) {
            const int length = a.visible(s);
            visible[s]       = length;
            any              = any || length > kIndexerSelected;
        }
        if (!__syncthreads_or(any)) return false;
        if (tid < 32) {
            const int per_row = (a.width + QueryTile - 1) / QueryTile;
            const int count   = per_row * a.batch;
            int carry         = 0;
#pragma unroll
            for (int half = 0; half < Capacity / 32; ++half) {
                const int g = tid + half * 32;
                const int n =
                    g < count ? tile_visible(a, g / per_row, (g % per_row) * QueryTile, QueryTile)
                              : 0;
                int sum = n > kIndexerSelected ? (n + KeyTile - 1) / KeyTile : 0;
#pragma unroll
                for (int offset = 1; offset < 32; offset *= 2) {
                    const int previous = __shfl_up_sync(0xffffffffu, sum, offset);
                    if (tid >= offset) sum += previous;
                }
                prefix[g + 1] = carry + sum;
                carry += __shfl_sync(0xffffffffu, sum, 31);
            }
            if (tid == 0) {
                groups    = count;
                prefix[0] = 0;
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

} // namespace ninfer::ops::detail::qsa
