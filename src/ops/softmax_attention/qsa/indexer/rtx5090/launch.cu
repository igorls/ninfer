#include "ops/softmax_attention/qsa/indexer/plan.h"
#include "ops/common/host/launch.h"
#include "ops/common/host/operands.h"
#include "ops/softmax_attention/qsa/indexer/score.cuh"
#include "ops/softmax_attention/qsa/indexer/select.cuh"

#include <cooperative_groups.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <type_traits>

namespace ninfer::ops::detail::qsa {
namespace {
template <int MaxQueries, int MaxPartitions, bool Ragged>
struct PersistentIndexerSmem {
    using ScoreJobs =
        std::conditional_t<Ragged, RaggedScoreJobs<MaxQueries>, IndexerPipelineWorkMap<32>>;
    using SelectJobs =
        std::conditional_t<Ragged, RaggedIndexerSlots<MaxQueries>, IndexerJobs<MaxQueries>>;
    using Radix = Top512Storage<8, 8>;

    static constexpr std::size_t align16(std::size_t n) { return (n + 15u) & ~std::size_t(15u); }

    static constexpr std::size_t kPipeKeyBytes =
        2u * kIndexerKeyTile * 128u * sizeof(__nv_bfloat16);
    static constexpr std::size_t kScoreJobsOffset = align16(kPipeKeyBytes);
    static constexpr std::size_t kScoreBytes      = align16(kScoreJobsOffset + sizeof(ScoreJobs));

    static constexpr std::size_t kSelectJobsOffset = align16(sizeof(Radix));
    static constexpr std::size_t kSelectBytes      = MaxPartitions > 1
                                                         ? align16(kSelectJobsOffset + sizeof(SelectJobs))
                                                         : align16(sizeof(Radix));

    static constexpr int kGroupParts              = 8;
    static constexpr int kMaxGroups               = (MaxPartitions + kGroupParts - 1) / kGroupParts;
    static constexpr std::size_t kStageKeysOffset = align16(sizeof(Radix));
    static constexpr std::size_t kStageKeysBytes =
        MaxPartitions > 8 ? std::size_t(kMaxGroups) * kIndexerSelected * sizeof(std::uint64_t)
                          : 0u;
    static constexpr std::size_t kFinishBytes = align16(kStageKeysOffset + kStageKeysBytes);

    static constexpr std::size_t kSelectOrFinish =
        kSelectBytes > kFinishBytes ? kSelectBytes : kFinishBytes;
    static constexpr std::size_t kTotalBytes =
        MaxPartitions == 0 ? 0u : (kScoreBytes > kSelectOrFinish ? kScoreBytes : kSelectOrFinish);
};

// Persistent cooperative multi-window indexer for B == 1 prefills with T > window_tokens.
// Keeps scratch window_tokens L2-resident (zero extra VRAM) while collapsing all window
// score/partition/finish launches into a single cooperative launch per QSA layer.
template <bool VectorCache, int MaxQueries, int MaxPartitions, class Arguments>
__global__ __launch_bounds__(256, 2) void indexer_persistent_windows_kernel(
    const __grid_constant__ Arguments base, int window_tokens) {
    if constexpr (MaxPartitions == 0) {
        Arguments a = base;
        a.begin     = 0;
        a.width     = base.tokens;
        for (int slot = static_cast<int>(blockIdx.x); slot < base.tokens;
             slot += static_cast<int>(gridDim.x)) {
            indexer_store_all(a, slot, a.visible(slot));
        }
        return;
    } else {
        using Smem = PersistentIndexerSmem<MaxQueries, MaxPartitions, Arguments::ragged>;
        extern __shared__ __align__(128) unsigned char smem_raw[];
        const auto grid        = cooperative_groups::this_grid();
        const int tid          = static_cast<int>(threadIdx.x);
        const int lane         = tid & 31;
        const int warp         = tid >> 5;
        const int total_tokens = base.tokens;

        for (int w_begin = 0; w_begin < total_tokens; w_begin += window_tokens) {
            Arguments a = base;
            a.begin     = w_begin;
            a.width     = min(window_tokens, total_tokens - w_begin);

            // Phase 1: Score (Tile = 64 via 2 M-passes x 2 N-halves, Stages = 2 double-buffered
            // key tiles in SMEM, float2 score stores).
            {
                constexpr int Tile = 64;
                auto* pipe_keys    = reinterpret_cast<__nv_bfloat16*>(smem_raw);
                auto& score_jobs   = *reinterpret_cast<typename Smem::ScoreJobs*>(
                    smem_raw + Smem::kScoreJobsOffset);
                if (a.columns > kIndexerSelected && score_jobs.template build<Tile>(a)) {
                    const int per_row = (a.width + Tile - 1) / Tile;
                    const auto stage  = [&](int job, int buffer) {
                        const int group = score_jobs.group_for(job);
                        const int g0 =
                            (job - indexer_score_job_begin(score_jobs, group)) * kIndexerKeyTile;
                        const int segment =
                            indexer_segment(a, indexer_score_start(score_jobs, group, 0), 0);
                        auto* dst = pipe_keys + buffer * kIndexerKeyTile * 128;
                        for (int i = tid; i < kIndexerKeyTile * 16; i += 256) {
                            const int row = i / 16, d = (i % 16) * 8;
                            auto* out = dst + row * 128 + indexer_swizzle(row, d);
                            if (g0 + row < indexer_score_length(score_jobs, group)) {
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
                    const int total = indexer_score_jobs(score_jobs);
                    if (total > 0) {
                        const int nblocks = static_cast<int>(gridDim.x);
                        const int bid     = static_cast<int>(blockIdx.x);
                        // Assign contiguous job ranges for multi-partition buckets (K32..M1) so
                        // each CTA stays inside one 64-query group across consecutive key tiles
                        // (zero Q reloads + sequential L2 key-page locality across CTAs). For
                        // single-partition buckets (K8/K16) keep round-robin compile-time so the
                        // short hot loop keeps its minimal instruction count.
                        int job_begin, job_end, job_stride;
                        if constexpr (MaxPartitions > 1) {
                            const bool contiguous = total >= 2 * nblocks;
                            job_begin             = contiguous
                                                        ? static_cast<int>(
                                                              (static_cast<std::int64_t>(bid) * total) /
                                                              nblocks)
                                                        : bid;
                            job_end               = contiguous
                                                        ? static_cast<int>(
                                                              (static_cast<std::int64_t>(bid + 1) *
                                                               total) /
                                                              nblocks)
                                                        : total;
                            job_stride            = contiguous ? 1 : nblocks;
                        } else {
                            job_begin  = bid;
                            job_end    = total;
                            job_stride = nblocks;
                        }
                        if (job_begin < job_end) {
                            stage(job_begin, 0);
                            unsigned qf[2][8][4];
                            int previous = -1;
                            int limit[2][2]{};
                            int slot[2][2]{};
                            bool has_m1 = false;
                            for (int job = job_begin, step_job = 0; job < job_end;
                                 job += job_stride, ++step_job) {
                                const int group = score_jobs.group_for(job);
                                const int q0 =
                                    indexer_score_start(score_jobs, group, (group % per_row) * Tile);
                                const int g0 = (job - indexer_score_job_begin(score_jobs, group)) *
                                               kIndexerKeyTile;
                                const int buffer = step_job & 1;
                                if (group != previous) {
                                    const int q_end = indexer_score_end(score_jobs, group, a.width);
                                    has_m1          = (q0 + 32 < q_end);
#pragma unroll
                                    for (int m = 0; m < 2; ++m) {
                                        if (m == 1 && !has_m1) {
                                            limit[1][0] = 0;
                                            limit[1][1] = 0;
                                            break;
                                        }
#pragma unroll
                                        for (int half = 0; half < 2; ++half) {
                                            const int row = warp * 16 + (lane >> 2) + half * 8;
                                            const int t   = q0 + m * 32 + (row >> 2);
                                            slot[m][half] = t;
                                            const int lim = [&] {
                                                if (t >= q_end) return 0;
                                                if constexpr (Arguments::ragged)
                                                    return score_jobs.tile_visible(group, t);
                                                else
                                                    return a.visible(t);
                                            }();
                                            limit[m][half] = lim;
#pragma unroll
                                            for (int k = 0; k < 8; ++k) {
#pragma unroll
                                                for (int col = 0; col < 2; ++col) {
                                                    const int d = k * 16 + (lane & 3) * 2 + col * 8;
                                                    qf[m][k][half + 2 * col] =
                                                        lim > kIndexerSelected
                                                            ? __ldg(reinterpret_cast<const unsigned*>(
                                                                  a.query + a.column(t) * 512 +
                                                                  (row & 3) * 128 + d))
                                                            : 0u;
                                                }
                                            }
                                        }
                                    }
                                    previous = group;
                                }
                                common::cp_wait<0>();
                                __syncthreads();
                                if (job + job_stride < job_end) {
                                    stage(job + job_stride, 1 - buffer);
                                }
                                auto* ks = pipe_keys + buffer * kIndexerKeyTile * 128;
                                const auto compute_n_half = [&](int n_base) {
                                    float acc0[4][4]{};
                                    float acc1[4][4]{};
#pragma unroll
                                    for (int k = 0; k < 8; ++k) {
#pragma unroll
                                        for (int ni = 0; ni < 4; ++ni) {
                                            unsigned bf[2];
                                            const int row = (n_base + ni) * 8 + (lane & 7);
                                            const int d   = k * 16 + ((lane >> 3) & 1) * 8;
                                            common::ldmatrix_x2(
                                                bf[0], bf[1],
                                                common::smem_addr(ks + row * 128 +
                                                                  indexer_swizzle(row, d)));
                                            common::mma_bf16(acc0[ni][0], acc0[ni][1], acc0[ni][2],
                                                             acc0[ni][3], qf[0][k][0], qf[0][k][1],
                                                             qf[0][k][2], qf[0][k][3], bf[0],
                                                             bf[1]);
                                            if (has_m1) {
                                                common::mma_bf16(acc1[ni][0], acc1[ni][1],
                                                                 acc1[ni][2], acc1[ni][3],
                                                                 qf[1][k][0], qf[1][k][1],
                                                                 qf[1][k][2], qf[1][k][3], bf[0],
                                                                 bf[1]);
                                            }
                                        }
                                    }
                                    const auto store_m = [&](const float (&acc)[4][4], int m) {
#pragma unroll
                                        for (int ni = 0; ni < 4; ++ni) {
                                            const int g = g0 + (n_base + ni) * 8 + (lane & 3) * 2;
#pragma unroll
                                            for (int half = 0; half < 2; ++half) {
                                                float v0 = fmaxf(acc[ni][half * 2], 0.0F);
                                                v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
                                                v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
                                                float v1 = fmaxf(acc[ni][half * 2 + 1], 0.0F);
                                                v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
                                                v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
                                                const int lim = limit[m][half];
                                                if (((lane >> 2) & 3) == 0 &&
                                                    lim > kIndexerSelected) {
                                                    float* dst = a.scores +
                                                                 std::int64_t(slot[m][half]) *
                                                                     a.columns;
                                                    if (g + 1 < lim) {
                                                        *reinterpret_cast<float2*>(dst + g) =
                                                            make_float2(v0, v1);
                                                    } else if (g < lim) {
                                                        dst[g] = v0;
                                                    }
                                                }
                                            }
                                        }
                                    };
                                    store_m(acc0, 0);
                                    if (has_m1) store_m(acc1, 1);
                                };
                                compute_n_half(0);
                                compute_n_half(4);
                                __syncthreads();
                            }
                        }
                    }
                }
            }
            __syncthreads();
            grid.sync();

            // Phase 2 (+ Phase 3 when MaxPartitions > 1): Select Top-512.
            if constexpr (MaxPartitions == 1) {
                auto& radix = *reinterpret_cast<typename Smem::Radix*>(smem_raw);
                for (int slot = static_cast<int>(blockIdx.x); slot < a.width;
                     slot += static_cast<int>(gridDim.x)) {
                    const int visible = a.visible(slot);
                    if (visible <= kIndexerSelected) {
                        indexer_store_all(a, slot, visible);
                    } else {
                        std::uint64_t keys[kIndexerPartition / 256];
                        indexer_load_score_keys<kIndexerPartition>(
                            keys, a.scores + std::int64_t(slot) * a.columns, 0, visible);
                        const auto column = a.column(slot);
                        select_top512(keys, visible, radix,
                                      Top512StoreIds{a.ids + column * kIndexerSelected});
                        if (tid == 0) a.counts[column] = kIndexerSelected;
                    }
                    __syncthreads();
                }
            } else {
                {
                    auto& radix       = *reinterpret_cast<typename Smem::Radix*>(smem_raw);
                    auto& select_jobs = *reinterpret_cast<typename Smem::SelectJobs*>(
                        smem_raw + Smem::kSelectJobsOffset);
                    if (select_jobs.template build<1, kIndexerPartition>(a)) {
                        const int total = select_jobs.prefix[select_jobs.groups];
                        for (int job = static_cast<int>(blockIdx.x); job < total;
                             job += static_cast<int>(gridDim.x)) {
                            const int slot    = select_jobs.group_for(job);
                            const int part    = job - select_jobs.prefix[slot];
                            const int first   = part * kIndexerPartition;
                            const int visible = select_jobs.visible[slot];
                            const int count   = min(kIndexerPartition, visible - first);
                            std::uint64_t keys[kIndexerPartition / 256];
                            indexer_load_score_keys<kIndexerPartition>(
                                keys, a.scores + std::int64_t(slot) * a.columns + first, first,
                                count);
                            if (visible <= kIndexerPartition) {
                                const auto column = a.column(slot);
                                select_top512(keys, count, radix,
                                              Top512StoreIds{a.ids + column * kIndexerSelected});
                                if (tid == 0) a.counts[column] = kIndexerSelected;
                            } else {
                                auto* out = a.candidates +
                                            (std::int64_t(slot) * a.partitions + part) *
                                                kIndexerSelected;
                                select_top512(keys, count, radix, Top512StoreKeys{out});
                            }
                            __syncthreads();
                        }
                    }
                }
                __syncthreads();
                grid.sync();

                {
                    auto& radix = *reinterpret_cast<typename Smem::Radix*>(smem_raw);
                    for (int slot = static_cast<int>(blockIdx.x); slot < a.width;
                         slot += static_cast<int>(gridDim.x)) {
                        const int visible = a.visible(slot);
                        if (visible <= kIndexerSelected) {
                            indexer_store_all(a, slot, visible);
                        } else if (visible > kIndexerPartition) {
                            const int parts = (visible + kIndexerPartition - 1) / kIndexerPartition;
                            const int count = parts * kIndexerSelected;
                            const int valid =
                                count - kIndexerSelected +
                                min(kIndexerSelected, visible - (parts - 1) * kIndexerPartition);
                            const auto* input =
                                a.candidates +
                                std::int64_t(slot) * a.partitions * kIndexerSelected;
                            const auto column = a.column(slot);
                            if (tid == 0) a.counts[column] = kIndexerSelected;

                            if constexpr (MaxPartitions <= 8) {
                                constexpr int Items = MaxPartitions * kIndexerSelected / 256;
                                std::uint64_t keys[Items];
#pragma unroll
                                for (int j = 0; j < Items; ++j) {
                                    const int i = j * 256 + tid;
                                    keys[j]     = i < valid ? input[i] : 0;
                                }
                                select_top512(keys, count, radix,
                                              Top512StoreIds{a.ids + column * kIndexerSelected});
                            } else {
                                constexpr int GroupParts = Smem::kGroupParts;
                                constexpr int GroupKeys  = GroupParts * kIndexerSelected;
                                constexpr int GroupItems = GroupKeys / 256;
                                constexpr int MaxGroups  = Smem::kMaxGroups;
                                constexpr int FinalItems = MaxGroups * kIndexerSelected / 256;
                                auto* stage_keys = reinterpret_cast<std::uint64_t*>(
                                    smem_raw + Smem::kStageKeysOffset);

                                const int num_groups = (parts + GroupParts - 1) / GroupParts;
                                if (num_groups == 1) {
                                    std::uint64_t keys[GroupItems];
#pragma unroll
                                    for (int j = 0; j < GroupItems; ++j) {
                                        const int i = j * 256 + tid;
                                        keys[j]     = i < valid ? input[i] : 0;
                                    }
                                    select_top512(
                                        keys, count, radix,
                                        Top512StoreIds{a.ids + column * kIndexerSelected});
                                } else {
                                    int final_valid = 0;
                                    for (int g = 0; g < num_groups; ++g) {
                                        const int base_idx = g * GroupKeys;
                                        const int g_valid  = min(GroupKeys, valid - base_idx);
                                        const int g_parts =
                                            min(GroupParts, parts - g * GroupParts);
                                        const int g_count = g_valid <= kIndexerSelected
                                                                ? g_valid
                                                                : g_parts * kIndexerSelected;
                                        std::uint64_t keys[GroupItems];
#pragma unroll
                                        for (int j = 0; j < GroupItems; ++j) {
                                            const int i = j * 256 + tid;
                                            keys[j]     = i < g_valid ? input[base_idx + i] : 0;
                                        }
                                        select_top512(keys, g_count, radix,
                                                      Top512StoreKeys{stage_keys + final_valid});
                                        final_valid += min(kIndexerSelected, g_valid);
                                        __syncthreads();
                                    }
                                    std::uint64_t merged[FinalItems];
#pragma unroll
                                    for (int j = 0; j < FinalItems; ++j) {
                                        const int i = j * 256 + tid;
                                        merged[j]   = i < final_valid ? stage_keys[i] : 0;
                                    }
                                    select_top512(
                                        merged, final_valid, radix,
                                        Top512StoreIds{a.ids + column * kIndexerSelected});
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
            }

            if (w_begin + window_tokens < total_tokens) {
                __syncthreads();
                grid.sync();
            }
        }
    }
}

template <bool VectorCache, int MaxQueries, int MaxPartitions, class Arguments>
bool launch_persistent_windows_impl(Arguments input, int window_tokens,
                                    CudaExecutionView execution) {
    using Smem = PersistentIndexerSmem<MaxQueries, MaxPartitions, Arguments::ragged>;
    constexpr int kSharedBytes = static_cast<int>(Smem::kTotalBytes);
    constexpr auto kernel =
        indexer_persistent_windows_kernel<VectorCache, MaxQueries, MaxPartitions, Arguments>;
    const int shared = common::prepare_shared<kSharedBytes, kernel, true>();
    const int device = execution.device().index();
    static std::array<std::atomic<int>, 32> cached_blocks{};
    int blocks_per_sm = 0;
    if (device >= 0 && device < int(cached_blocks.size())) {
        blocks_per_sm = cached_blocks[device].load(std::memory_order_relaxed);
    }
    if (blocks_per_sm <= 0) {
        CUDA_CHECK(
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, 256, shared));
        if (device >= 0 && device < int(cached_blocks.size()) && blocks_per_sm > 0) {
            cached_blocks[device].store(blocks_per_sm, std::memory_order_relaxed);
        }
    }
    if (blocks_per_sm <= 0) return false;
    const int sms  = execution.multiprocessor_count();
    const int grid = MaxPartitions == 0
                         ? std::min(std::min(blocks_per_sm, 2) * sms, input.tokens)
                         : blocks_per_sm * sms;
    cudaLaunchAttribute cooperative{};
    cooperative.id              = cudaLaunchAttributeCooperative;
    cooperative.val.cooperative = 1;
    cudaLaunchConfig_t config{};
    config.gridDim          = dim3(grid);
    config.blockDim         = dim3(256);
    config.dynamicSmemBytes = static_cast<std::size_t>(shared);
    config.stream           = execution.stream();
    config.attrs            = &cooperative;
    config.numAttrs         = 1;
    CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, input, window_tokens));
    return true;
}

template <class Arguments>
bool try_launch_persistent_windows(Arguments input, IndexerPlan plan, bool vector_cache,
                                   CudaExecutionView execution) {
    if (input.batch != 1 || input.tokens <= plan.window_tokens) return false;
    if (plan.window_tokens > kIndexerLargeL2WindowQueries) return false;
    if (input.partitions == 0) {
        return launch_persistent_windows_impl<true, kIndexerMaxWindowQueries, 0>(
            input, plan.window_tokens, execution);
    }
    const auto dispatch_parts = [&]<bool VC, int MaxQueries>() {
        if (input.partitions == 1) {
            return launch_persistent_windows_impl<VC, MaxQueries, 1>(input, plan.window_tokens,
                                                                     execution);
        }
        if (input.partitions <= 4) {
            return launch_persistent_windows_impl<VC, MaxQueries, 4>(input, plan.window_tokens,
                                                                     execution);
        }
        if (input.partitions <= 8) {
            return launch_persistent_windows_impl<VC, MaxQueries, 8>(input, plan.window_tokens,
                                                                     execution);
        }
        if (input.partitions <= 16) {
            return launch_persistent_windows_impl<VC, MaxQueries, 16>(input, plan.window_tokens,
                                                                      execution);
        }
        return launch_persistent_windows_impl<VC, MaxQueries, 64>(input, plan.window_tokens,
                                                                  execution);
    };
    const auto dispatch_window = [&]<bool VC>() {
        if (plan.window_tokens <= kIndexerMaxWindowQueries) {
            return dispatch_parts.template operator()<VC, kIndexerMaxWindowQueries>();
        }
        return dispatch_parts.template operator()<VC, kIndexerLargeL2WindowQueries>();
    };
    if (vector_cache) return dispatch_window.template operator()<true>();
    return dispatch_window.template operator()<false>();
}

template <int QueryTile, bool VectorCache, int MaxQueries, bool BatchedLoop, class Arguments>
void launch_score_mma(Arguments a, IndexerWindowPlan plan, cudaStream_t stream) {
    constexpr int threads = QueryTile > 16 ? QueryTile * 8 : 128;
    constexpr int bytes   = (QueryTile * 4 + kIndexerKeyTile) * 128 * sizeof(__nv_bfloat16);
    constexpr auto kernel =
        indexer_score_mma_kernel<QueryTile, VectorCache, MaxQueries, BatchedLoop, Arguments>;
    const int shared = common::prepare_shared<bytes, kernel, true>();
    kernel<<<plan.score_workers, threads, shared, stream>>>(a);
}

template <int Tile, bool VectorCache, int Stages, int MapCapacity, class Arguments>
void launch_score_pipeline(Arguments a, IndexerWindowPlan plan, cudaStream_t stream) {
    constexpr int threads = Tile * 8;
    constexpr int bytes   = Stages * kIndexerKeyTile * 128 * sizeof(__nv_bfloat16);
    constexpr auto kernel =
        indexer_score_pipeline_kernel<Tile, VectorCache, Stages, MapCapacity, Arguments>;
    const int shared = common::prepare_shared<bytes, kernel, true>();
    kernel<<<plan.score_workers, threads, shared, stream>>>(a);
}

template <bool VectorCache, int MaxQueries, bool BatchedLoop, class Arguments>
void launch_score(Arguments a, IndexerWindowPlan plan, cudaStream_t stream) {
    constexpr int pipe_map = Arguments::ragged ? MaxQueries : 32;
    if (plan.query_tile == 4)
        launch_score_mma<4, VectorCache, MaxQueries, BatchedLoop>(a, plan, stream);
    else if (plan.query_tile == 8)
        launch_score_mma<8, VectorCache, MaxQueries, BatchedLoop>(a, plan, stream);
    else if (plan.query_tile == 16)
        launch_score_mma<16, VectorCache, MaxQueries, BatchedLoop>(a, plan, stream);
    else if (plan.query_tile == 32) {
        if constexpr (!BatchedLoop) {
            if (plan.stages == 2) {
                launch_score_pipeline<32, VectorCache, 2, pipe_map>(a, plan, stream);
                return;
            }
        }
        launch_score_mma<32, VectorCache, MaxQueries, BatchedLoop>(a, plan, stream);
    } else if (plan.query_tile == 64) {
        if constexpr (!BatchedLoop) {
            launch_score_pipeline<64, VectorCache, 2, pipe_map>(a, plan, stream);
            return;
        }
        launch_score_mma<32, VectorCache, MaxQueries, BatchedLoop>(a, plan, stream);
    } else {
        if constexpr (!BatchedLoop) {
            launch_score_pipeline<128, VectorCache, 2, pipe_map>(a, plan, stream);
            return;
        }
        launch_score_mma<32, VectorCache, MaxQueries, BatchedLoop>(a, plan, stream);
    }
}

template <class Arguments>
void launch_window(Arguments a, IndexerWindowPlan plan, bool vector_cache,
                   CudaExecutionView execution) {
    const auto stream = execution.stream();
    if (a.partitions == 0) {
        launch_indexer_select_all(a, plan.select_workers, stream);
        return;
    }
    const auto submit = [&]<int MaxQueries, bool BatchedLoop>() {
        if (vector_cache)
            launch_score<true, MaxQueries, BatchedLoop>(a, plan, stream);
        else
            launch_score<false, MaxQueries, BatchedLoop>(a, plan, stream);
        if (a.partitions == 1)
            launch_indexer_single_select<8, 8>(a, plan.select_workers, stream);
        else {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(plan.select_workers), dim3(256), 0, stream},
                indexer_partition_kernel<kIndexerPartition, 8, 8, 1, MaxQueries, false, BatchedLoop,
                                         Arguments>,
                a));
            launch_indexer_finish<8, 8>(a, stream);
        }
    };
    const int slots = a.width * a.batch;
    if constexpr (Arguments::ragged) {
        if (slots <= 64)
            submit.template operator()<64, false>();
        else if (slots <= kIndexerMaxWindowQueries)
            submit.template operator()<kIndexerMaxWindowQueries, false>();
        else
            submit.template operator()<kIndexerLargeL2WindowQueries, false>();
    } else if (slots > kIndexerLargeL2WindowQueries)
        submit.template operator()<kIndexerLargeL2WindowQueries, true>();
    else if (slots > kIndexerMaxWindowQueries)
        submit.template operator()<kIndexerLargeL2WindowQueries, false>();
    else if (slots > 64)
        submit.template operator()<kIndexerMaxWindowQueries, false>();
    else
        submit.template operator()<64, false>();
}
} // namespace

template <class Arguments>
void launch_indexer_windows(Arguments input, IndexerPlan plan, std::size_t,
                            std::size_t key_alignment, CudaExecutionView execution,
                            std::span<const std::int32_t> offsets) {
    const bool vector_cache = common::operand::aligned(input.keys, 16) &&
                              input.key_row_stride % 8 == 0 && key_alignment % 16 == 0;
    if constexpr (Arguments::ragged) {
        if (input.partitions == 0) {
            launch_indexer_select_all(
                input, indexer_workers(2, execution.multiprocessor_count(), input.tokens),
                execution.stream());
            return;
        }
    }
    if (try_launch_persistent_windows(input, plan, vector_cache, execution)) return;
    for_each_indexer_window(input, plan, [&](Arguments a) {
        auto window =
            select_indexer_window(plan, a.width, a.batch, execution.multiprocessor_count(), false);
        if constexpr (Arguments::ragged) {
            if (const auto row = single_segment_indexer_window(a, offsets)) {
                launch_window(*row, window, vector_cache, execution);
                return;
            }
            const int mean     = 1 + (a.tokens - 1) / a.segments;
            const int estimate = std::min(a.width, mean);
            window = select_indexer_window(plan, estimate, (a.width + estimate - 1) / estimate,
                                           execution.multiprocessor_count(), false);
        }
        launch_window(a, window, vector_cache, execution);
    });
}

template void launch_indexer_windows(IndexerArguments, IndexerPlan, std::size_t, std::size_t,
                                     CudaExecutionView, std::span<const std::int32_t>);
template void launch_indexer_windows(RaggedIndexerArguments, IndexerPlan, std::size_t, std::size_t,
                                     CudaExecutionView, std::span<const std::int32_t>);

} // namespace ninfer::ops::detail::qsa
