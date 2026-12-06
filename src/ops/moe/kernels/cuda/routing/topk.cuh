#pragma once

#include "ops/common/numeric/math.cuh"
#include "ops/common/cuda/reduce.cuh"

#include <climits>

namespace ninfer::ops::detail::moe_cuda::routing {

struct RankedExpert {
    float score;
    int id;
};

__device__ __forceinline__ bool better(RankedExpert a, RankedExpert b) {
    return a.score > b.score || (a.score == b.score && a.id < b.id);
}

template <int Count>
__device__ __forceinline__ void merge_ranked(RankedExpert (&run)[Count]) {
#pragma unroll
    for (int partner = 1; partner < 32; partner <<= 1) {
        RankedExpert merged[Count];
#pragma unroll
        for (int rank = 0; rank < Count; ++rank) {
            const auto mirror = run[Count - 1 - rank];
            RankedExpert other{__shfl_xor_sync(0xffffffff, mirror.score, partner),
                               __shfl_xor_sync(0xffffffff, mirror.id, partner)};
            merged[rank] = better(run[rank], other) ? run[rank] : other;
        }
#pragma unroll
        for (int stride = Count / 2; stride; stride >>= 1) {
#pragma unroll
            for (int rank = 0; rank < Count; ++rank) {
                if ((rank & stride) == 0 && !better(merged[rank], merged[rank | stride])) {
                    const auto temporary  = merged[rank];
                    merged[rank]          = merged[rank | stride];
                    merged[rank | stride] = temporary;
                }
            }
        }
#pragma unroll
        for (int rank = 0; rank < Count; ++rank) { run[rank] = merged[rank]; }
    }
}

template <class Shape, bool FixedIndices = false>
__device__ __forceinline__ void select_experts(const float* scores, int* ids, float* coefficients,
                                               float* shared, float* logits, bool live) {
    constexpr int K = Shape::top_k, E = Shape::experts;
    if (!live) {
        const int lane = threadIdx.x & 31;
        if (lane < K) {
            ids[lane]          = -1;
            coefficients[lane] = 0;
        }
        if (!lane) *shared = 0;
        return;
    }
    constexpr int Count = [] {
        int n = 1;
        while (n < K) { n *= 2; }
        return n;
    }();
    constexpr int Local = (E + 31) / 32;
    static_assert(K <= E && K <= 32);
    const int lane = threadIdx.x & 31;
    RankedExpert run[Count];
    if constexpr (Local <= Count) {
#pragma unroll
        for (int item = 0; item < Count; ++item) {
            const int id = lane + item * 32;
            run[item]    = {id < E ? scores[id] : -INFINITY, id < E ? id : INT_MAX};
        }
        if constexpr ((E == 512 && K == 10) || (E == 256 && K == 8)) {
            // Fixed branchless bitonic compare-swap network for each lane's Count scores.
#pragma unroll
            for (int span = 2; span <= Count; span *= 2) {
#pragma unroll
                for (int stride = span / 2; stride; stride /= 2) {
#pragma unroll
                    for (int i = 0; i < Count; ++i) {
                        const int j = i ^ stride;
                        if (j > i) {
                            const bool descending = (i & span) == 0;
                            if (descending ? better(run[j], run[i]) : better(run[i], run[j])) {
                                const auto value = run[i];
                                run[i]           = run[j];
                                run[j]           = value;
                            }
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int i = 1; i < Count; ++i) {
                const auto value = run[i];
                int position = i;
                while (position > 0 && better(value, run[position - 1])) {
                    run[position] = run[position - 1];
                    --position;
                }
                run[position] = value;
            }
        }
    } else {
#pragma unroll
        for (int rank = 0; rank < Count; ++rank) { run[rank] = {-INFINITY, INT_MAX}; }
#pragma unroll
        for (int item = 0; item < Local; ++item) {
            const int id = lane + item * 32;
            RankedExpert value{id < E ? scores[id] : -INFINITY, id};
#pragma unroll
            for (int rank = 0; rank < Count; ++rank) {
                if (better(value, run[rank])) {
                    const auto previous = run[rank];
                    run[rank]           = value;
                    value               = previous;
                }
            }
        }
    }
    merge_ranked(run);
    if (lane == 0) {
#pragma unroll
        for (int rank = 0; rank < K; ++rank) {
            ids[rank]    = run[rank].id;
            logits[rank] = run[rank].score;
        }
    }
    __syncwarp();
    const float numerator = lane < K ? expf(logits[lane] - logits[0]) : 0;
    float denominator     = common::warp_reduce_sum(numerator);
    denominator           = __shfl_sync(0xffffffff, denominator, 0);
    if (lane < K) { coefficients[lane] = numerator / denominator; }
    if (lane == 0) { *shared = common::sigmoid(scores[E]); }
}

// Exact K-pass warp-max register top-K selection using better(a, b).
// Avoids SMEM staging and O(K^2) local/merge swaps for E=256, K=8; returns each
// lane's selected expert ID for lane < K (or -1 if !live / lane >= K).
template <class Shape>
__device__ __forceinline__ int select_experts_warp_max(const float* scores, int* ids,
                                                       float* coefficients, float* shared,
                                                       bool live) {
    constexpr int K     = Shape::top_k;
    constexpr int E     = Shape::experts;
    constexpr int Local = (E + 31) / 32;
    static_assert(K <= E && K <= 32 && Local <= 32);
    const int lane = threadIdx.x & 31;
    if (!live) {
        if (lane < K) {
            ids[lane]          = -1;
            coefficients[lane] = 0.0F;
        }
        if (!lane) *shared = 0.0F;
        return -1;
    }
    float s[Local];
    unsigned avail = 0u;
#pragma unroll
    for (int item = 0; item < Local; ++item) {
        const int id = lane + item * 32;
        if (id < E) {
            s[item] = scores[id];
            avail |= (1u << item);
        } else {
            s[item] = -INFINITY;
        }
    }
    float top0     = 0.0F;
    float my_score = 0.0F;
    int my_id      = -1;
#pragma unroll
    for (int rank = 0; rank < K; ++rank) {
        RankedExpert best{-INFINITY, INT_MAX};
#pragma unroll
        for (int item = 0; item < Local; ++item) {
            if (avail & (1u << item)) {
                const RankedExpert cand{s[item], lane + item * 32};
                if (better(cand, best)) best = cand;
            }
        }
#pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            const RankedExpert other{__shfl_xor_sync(0xffffffffu, best.score, delta),
                                     __shfl_xor_sync(0xffffffffu, best.id, delta)};
            if (better(other, best)) best = other;
        }
        if (rank == 0) top0 = best.score;
        if (lane == rank) {
            my_score = best.score;
            my_id    = best.id;
        }
        if ((best.id & 31) == lane) {
            avail &= ~(1u << (best.id >> 5));
        }
    }
    if (lane < K) ids[lane] = my_id;
    const float numerator = lane < K ? expf(my_score - top0) : 0.0F;
    float denominator     = common::warp_reduce_sum(numerator);
    denominator           = __shfl_sync(0xffffffffu, denominator, 0);
    if (lane < K) { coefficients[lane] = numerator / denominator; }
    if (lane == 0) { *shared = common::sigmoid(scores[E]); }
    return my_id;
}

} // namespace ninfer::ops::detail::moe_cuda::routing
