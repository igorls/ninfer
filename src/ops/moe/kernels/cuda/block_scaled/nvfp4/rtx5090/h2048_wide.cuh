#pragma once

#include "core/pdl.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/quant/nvfp4.cuh"
#include "ops/moe/kernels/cuda/block_scaled/grouping.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/compute.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_decode.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_small.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_tma.cuh"
#include "ops/moe/kernels/cuda/output.cuh"
#include "ops/moe/kernels/cuda/routing/topk.cuh"

#include <cooperative_groups.h>
#include <type_traits>

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048::wide {

using decode::E;
using decode::H;
using decode::I;
using decode::K;

// Publish expert counts, load_range, offsets, optional cursors, job metadata, and zero TMA cursors.
__device__ __forceinline__ void publish_groups(block_scaled::Groups g, int count, int columns,
                                               int* gate_cursor = nullptr,
                                               int* down_cursor = nullptr) {
    __shared__ int scan_counts[E / 32];
    __shared__ int scan_jobs[E / 32];
    const int e  = threadIdx.x;
    g.counts[e]  = count;
    block_scaled::publish_load_range<E>(g.load_range, count);
    const int end  = small_batch::inclusive_scan_256(count, scan_counts);
    const int base = end - count;
    g.offsets[e]   = base;
    if (g.cursors) g.cursors[e] = base;
    if (e == E - 1) g.offsets[E] = end;

    const int jobs    = (count + columns - 1) / columns;
    const int end_job = small_batch::inclusive_scan_256(jobs, scan_jobs);
    const int first   = end_job - jobs;
    for (int j = 0; j < jobs; ++j) {
        g.job_experts[first + j] = e;
        g.job_columns[first + j] = j * columns;
    }
    if (e == E - 1) {
        *g.jobs = end_job;
        if (gate_cursor) *gate_cursor = 0;
        if (down_cursor) *down_cursor = 0;
    }
}

// Single-CTA grouping for T = 17..64 (<= 512 assignments).
__global__ void group_small_h2048(const int* ids, ExpertSubsetKind subset, const int* mask,
                                  block_scaled::Groups g, int* gate_cursor, int* down_cursor,
                                  int assignments, int columns) {
    __shared__ int counts[E];
    __shared__ int ranks[kSingleBlock * K];
    const int tid = threadIdx.x;
    counts[tid]   = 0;
    __syncthreads();
    pdl::wait_for_dependencies();
    if (!tid) pdl::trigger_dependents();
    for (int a = tid; a < assignments; a += E) {
        const int e = ids[a];
        ranks[a]    = expert_in_subset(subset, mask, e) ? atomicAdd(counts + e, 1) : -1;
    }
    __syncthreads();
    publish_groups(g, counts[tid], columns, gate_cursor, down_cursor);
    __syncthreads();
    const int tokens   = assignments / K;
    const bool ordered = g.load_range[0] == tokens && g.load_range[1] == tokens;
    for (int a = tid; a < assignments; a += E) {
        const int r      = ranks[a];
        const int packed = r >= 0 ? g.offsets[ids[a]] + (ordered ? a / K : r) : -1;
        g.inverse[a]     = packed;
        if (packed >= 0) g.assignments[packed] = a;
    }
}

// Per-tile histogram counting for T > 64 (avoids global atomic contention across SMs).
__global__ void count_tiles(const int* ids, ExpertSubsetKind subset, const int* mask,
                            int* histograms, int assignments) {
    __shared__ int counts[E];
    const int tid   = threadIdx.x;
    const int begin = static_cast<int>(blockIdx.x) * kHistogramAssignments;
    counts[tid]     = 0;
    __syncthreads();
    const int end = min(begin + kHistogramAssignments, assignments);
    for (int a = begin + tid; a < end; a += E) {
        const int e = ids[a];
        if (expert_in_subset(subset, mask, e)) atomicAdd(counts + e, 1);
    }
    __syncthreads();
    histograms[static_cast<std::int64_t>(blockIdx.x) * E + tid] = counts[tid];
}

__global__ void scan_tiles(block_scaled::Groups g, int* gate_cursor, int* down_cursor,
                           const int* histograms, int tiles, int columns) {
    int count = 0;
    for (int t = 0; t < tiles; ++t) {
        count += histograms[static_cast<std::int64_t>(t) * E + threadIdx.x];
    }
    publish_groups(g, count, columns, gate_cursor, down_cursor);
}

__global__ void index_routes(const int* ids, ExpertSubsetKind subset, const int* mask,
                             block_scaled::Groups g, int assignments) {
    if (!threadIdx.x) pdl::trigger_dependents();
    const int a = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
    if (a >= assignments) return;
    const int e = ids[a];
    if (!expert_in_subset(subset, mask, e)) {
        g.inverse[a] = -1;
        return;
    }
    const int tokens   = assignments / K;
    const bool ordered = g.load_range[0] == tokens && g.load_range[1] == tokens;
    const int packed   = ordered ? g.offsets[e] + a / K : atomicAdd(g.cursors + e, 1);
    g.assignments[packed] = a;
    g.inverse[a]          = packed;
}

// Cooperative fused count_tiles + scan_tiles + index_routes for T > 64.
// Replaces 3 launches with 1 cooperative launch, eliminates global atomic contention on
// g.cursors, and produces deterministic tile-ordered packed assignments.
__global__ __launch_bounds__(E) void group_tiles_coop_h2048(
    const int* ids, ExpertSubsetKind subset, const int* mask, block_scaled::Groups g,
    int* gate_cursor, int* down_cursor, int* histograms, int assignments, int tiles, int columns) {
    static_assert(kHistogramAssignments <= 32767);
    __shared__ int smem_counts[E];
    __shared__ int smem_global_base[E];
    __shared__ int smem_tile_base[E];
    __shared__ int scan_counts[E / 32];
    __shared__ std::int16_t smem_ranks[kHistogramAssignments];

    const int tid      = static_cast<int>(threadIdx.x);
    const int tile_idx = static_cast<int>(blockIdx.x);
    const int begin    = tile_idx * kHistogramAssignments;
    const int tile_len = min(kHistogramAssignments, assignments - begin);
    if (!tid) pdl::trigger_dependents();

    // Phase 1: per-tile shared histogram + local intra-tile rank (zero global atomics).
    smem_counts[tid] = 0;
    __syncthreads();
    for (int i = tid; i < tile_len; i += E) {
        const int e   = ids[begin + i];
        smem_ranks[i] = expert_in_subset(subset, mask, e)
                            ? static_cast<std::int16_t>(atomicAdd(smem_counts + e, 1))
                            : static_cast<std::int16_t>(-1);
    }
    __syncthreads();
    histograms[static_cast<std::int64_t>(tile_idx) * E + tid] = smem_counts[tid];

    cooperative_groups::this_grid().sync();

    // Phase 2: reduce tile histograms into total count and exclusive per-tile prefix.
    int total  = 0;
    int before = 0;
    for (int t = 0; t < tiles; ++t) {
        const int c = histograms[static_cast<std::int64_t>(t) * E + tid];
        if (t < tile_idx) before += c;
        total += c;
    }
    const int end_off     = small_batch::inclusive_scan_256(total, scan_counts);
    const int base_off    = end_off - total;
    smem_global_base[tid] = base_off;
    smem_tile_base[tid]   = base_off + before;
    if (tile_idx == 0) {
        publish_groups(g, total, columns, gate_cursor, down_cursor);
    }
    const int tokens      = assignments / K;
    const bool any_active = __syncthreads_or(total > 0);
    const bool all_full   = __syncthreads_and(total == 0 || total == tokens);
    const bool ordered    = any_active && all_full;

    // Phase 3: deterministic scatter with zero global atomics.
    for (int i = tid; i < tile_len; i += E) {
        const int a = begin + i;
        const int r = static_cast<int>(smem_ranks[i]);
        const int packed =
            r >= 0 ? (ordered ? smem_global_base[ids[a]] + a / K : smem_tile_base[ids[a]] + r)
                   : -1;
        g.inverse[a] = packed;
        if (packed >= 0) g.assignments[packed] = a;
    }
}

// Quantize BF16 x -> NVFP4 BEFORE pdl::wait_for_dependencies(), hiding quantization behind
// route+group; trigger Gate PDL only after wait so groups & work_cursor are visible.
__global__ void prepare_tma_a4_input(const __nv_bfloat16* x, std::uint8_t* input_codes,
                                     std::uint8_t* input_scales, block_scaled::Groups g,
                                     float divisor, int tokens) {
    const int token = blockIdx.x;
    const int group = threadIdx.x;
    const auto q    = common::quantize_nvfp4_k16(x + std::int64_t(token) * H + group * 16, divisor);
    pdl::wait_for_dependencies();
    if (!threadIdx.x) pdl::trigger_dependents();
    const bool broadcast = g.load_range[0] == tokens && g.load_range[1] == tokens;
    const auto store     = [&](int packed) {
        const std::int64_t idx = std::int64_t(packed) * (H / 16) + group;
        common::store_vec(input_codes + idx * 8, make_uint2(q.codes_lo, q.codes_hi));
        input_scales[idx] = q.scale;
    };
    if (broadcast) {
        store(token);
    } else {
#pragma unroll
        for (int slot = 0; slot < K; ++slot) {
            const int packed = g.inverse[token * K + slot];
            if (packed >= 0) store(packed);
        }
    }
}

// Token-major NVFP4 input quantize for the indexed-bank fallback grouped_mma path.
__global__ void quantize_token_a4_input(const __nv_bfloat16* x, std::uint8_t* codes,
                                        std::uint8_t* scales, float divisor, int tokens) {
    const int group = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
    if (group < tokens * (H / 16)) {
        const auto q = common::quantize_nvfp4_k16(x + std::int64_t(group) * 16, divisor);
        common::store_vec(codes + std::int64_t(group) * 8, make_uint2(q.codes_lo, q.codes_hi));
        scales[group] = q.scale;
    }
}

// Regime 3 A16 compatibility path (A16Only policy, T >= 17):
// Expert-grouped gate+up using CUDA 13.3 native PTX cvt.rn.bf16x2.e2m1x2 + fma.rn.f32.bf16.
// Loads each expert's gate+up weight rows ONCE per job tile across up to `columns` assignments!
__global__ __launch_bounds__(256, 2) void grouped_a16_gate(
    const __nv_bfloat16* x, ExpertMatrixDeviceView bank, block_scaled::Groups g, float* product_f32,
    int job_cols) {
    constexpr int kWarps    = 8;
    constexpr int kRowTiles = I / kWarps;
    const int warp          = threadIdx.x >> 5;
    const int lane          = threadIdx.x & 31;
    const int total         = (*g.jobs) * kRowTiles;

    for (int task = static_cast<int>(blockIdx.x); task < total;
         task += static_cast<int>(gridDim.x)) {
        const int j      = task / kRowTiles;
        const int row    = (task % kRowTiles) * kWarps + warp;
        const int expert = g.job_experts[j];
        const int offset = g.offsets[expert];
        const int end    = g.offsets[expert + 1];
        const int begin  = offset + g.job_columns[j];
        const int limit  = min(begin + job_cols, end);
        if (begin >= limit) continue;

        const auto w = decode::resolve_matrix(bank, expert);
        decode::GroupPair gp[2], up[2];
        if (w.codes) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int group = lane * 2 + i * 64;
                gp[i]           = decode::load_pairs<H>(w, row, group);
                up[i]           = decode::load_pairs<H>(w, row + I, group);
            }
        }
        for (int c = begin; c < limit; ++c) {
            float val = 0.0F;
            if (w.codes) {
                const int token = g.assignments[c] / K;
                float ge = 0.0F, go = 0.0F, ue = 0.0F, uo = 0.0F;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const auto* in = x + std::int64_t(token) * H + (lane * 2 + i * 64) * 16;
                    const uint4 x0 = common::load_vec<uint4>(in);
                    const uint4 x1 = common::load_vec<uint4>(in + 8);
                    const uint4 x2 = common::load_vec<uint4>(in + 16);
                    const uint4 x3 = common::load_vec<uint4>(in + 24);
                    decode::dot_group_bf16<0>(gp[i], x0, x1, ge, go);
                    decode::dot_group_bf16<1>(gp[i], x2, x3, ge, go);
                    decode::dot_group_bf16<0>(up[i], x0, x1, ue, uo);
                    decode::dot_group_bf16<1>(up[i], x2, x3, ue, uo);
                }
                const float gv = common::warp_reduce_sum(ge + go) / w.divisor;
                const float uv = common::warp_reduce_sum(ue + uo) / w.divisor;
                val            = common::silu(gv) * uv;
            }
            if (!lane) product_f32[std::int64_t(c) * I + row] = val;
        }
    }
}

// Regime 3 A16 compatibility path (A16Only policy, T >= 17):
// Expert-grouped down using vectorized float4 activation loads + native PTX weight dequant.
// Writes deterministically to contributions[c * H + row] (ZERO atomics!).
__global__ __launch_bounds__(256, 2) void grouped_a16_down(
    const float* product_f32, ExpertMatrixDeviceView bank, block_scaled::Groups g,
    float* contributions, int job_cols) {
    constexpr int kRowsPerCta = 16; // 8 warps * 2 rows/warp (half-warp per row)
    constexpr int kRowTiles   = H / kRowsPerCta;
    const int warp            = threadIdx.x >> 5;
    const int lane            = threadIdx.x & 31;
    const int half            = lane >> 4;
    const int group           = 2 * (lane & 15);
    const int total           = (*g.jobs) * kRowTiles;

    for (int task = static_cast<int>(blockIdx.x); task < total;
         task += static_cast<int>(gridDim.x)) {
        const int j      = task / kRowTiles;
        const int row    = (task % kRowTiles) * kRowsPerCta + warp * 2 + half;
        const int expert = g.job_experts[j];
        const int offset = g.offsets[expert];
        const int end    = g.offsets[expert + 1];
        const int begin  = offset + g.job_columns[j];
        const int limit  = min(begin + job_cols, end);
        if (begin >= limit) continue;

        const auto w = decode::resolve_matrix(bank, expert);
        decode::GroupPair wp{};
        if (w.codes) {
            wp = decode::load_pairs<I>(w, row, group);
        }
        for (int c = begin; c < limit; ++c) {
            float val = 0.0F;
            if (w.codes) {
                const float* act = product_f32 + std::int64_t(c) * I + group * 16;
                const float4 a0  = common::load_vec<float4>(act);
                const float4 a1  = common::load_vec<float4>(act + 4);
                const float4 a2  = common::load_vec<float4>(act + 8);
                const float4 a3  = common::load_vec<float4>(act + 12);
                const float4 b0  = common::load_vec<float4>(act + 16);
                const float4 b1  = common::load_vec<float4>(act + 20);
                const float4 b2  = common::load_vec<float4>(act + 24);
                const float4 b3  = common::load_vec<float4>(act + 28);
                float even = 0.0F, odd = 0.0F;
                decode::dot_group_f32<0>(wp, a0, a1, a2, a3, even, odd);
                decode::dot_group_f32<1>(wp, b0, b1, b2, b3, even, odd);
                val = common::warp_sum<16>(even + odd) / w.divisor;
            }
            if ((lane & 15) == 0) contributions[std::int64_t(c) * H + row] = val;
        }
    }
}

// Deterministic fixed-expert-rank (j = 0..7) reduction helper.
template <bool Bf16Contributions = false>
__device__ __forceinline__ float routed_sum_deterministic(int token, int row, const Storage& s,
                                                          const float* coefficients) {
    if constexpr (Bf16Contributions) {
        if (!s.contributions_bf16) return 0.0F;
    } else {
        if (!s.contributions) return 0.0F;
    }
    float value = 0.0F;
#pragma unroll
    for (int j = 0; j < K; ++j) {
        const int a = token * K + j;
        const int c = s.groups.inverse[a];
        if (c >= 0) {
            const float contrib =
                Bf16Contributions
                    ? __bfloat162float(s.contributions_bf16[std::int64_t(c) * H + row])
                    : s.contributions[std::int64_t(c) * H + row];
            value = fmaf(coefficients[a], contrib, value);
        }
    }
    return value;
}

template <class Output, bool Bf16Contributions = false>
__global__ void reduce_contributions(Storage s, const float* coefficients, Output output,
                                     int elements) {
    pdl::wait_for_dependencies();
    if (!threadIdx.x) pdl::trigger_dependents();
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
    if (i < elements) {
        const int token = i / H;
        const int row   = i % H;
        const bool live = output.is_live(token);
        output.store(i,
                     output.initial(i, live) +
                         routed_sum_deterministic<Bf16Contributions>(token, row, s, coefficients),
                     live);
    }
}

// Regime 3 (T >= 17) unified BF16 / FP8-row Shared MMA + BF16 Router + Deterministic Reduction.
// Uses fixed mma_bf16 K-order (k = 0, 16, 32, ...) with 2-plane split-BF16 intermediate so every
// token's output is bit-exact invariant across tile widths (Rows/Columns/BK) and prefill chunks.
// For Fp8RowSharedMatrix, stages raw FP8 codes asynchronously via 16-byte cp.async into SMEM and
// widens in registers via CUDA 13.3 native PTX cvt.rn.bf16x2.e4m3x2 right before mma_bf16.
template <bool Gate, int Columns, int Rows, int BK, int Stages, class SharedMatrix, class Output,
          bool Bf16Contributions = false, int RowWarpsOverride = 0, int ColWarpsOverride = 0,
          int MinBlocksOverride = 0>
__global__ __launch_bounds__(
    (RowWarpsOverride > 0 ? RowWarpsOverride * ColWarpsOverride : 4) * 32,
    MinBlocksOverride > 0 ? MinBlocksOverride : 2)
void wide_shared_mma(
    const __nv_bfloat16* x, SharedMatrix weights, Storage storage, const float* coefficients,
    const float* beta, Output output, int tokens, const __nv_bfloat16* control = nullptr,
    float* scores = nullptr, float* shared_gate = nullptr, TokenValidity validity = {}) {
    constexpr bool IsBf16     = std::is_same_v<SharedMatrix, decode::Bf16SharedMatrix>;
    constexpr int BN          = Columns;
    constexpr int KDim        = Gate ? H : I;
    constexpr int Planes      = Gate ? 1 : 2;
    constexpr int RowWarps    = RowWarpsOverride > 0
                                    ? RowWarpsOverride
                                    : (Gate ? (Rows / 16) : (Rows == 16 ? 1 : 2));
    constexpr int ColWarps    = ColWarpsOverride > 0 ? ColWarpsOverride : (4 / RowWarps);
    constexpr int kWarps      = RowWarps * ColWarps;
    constexpr int kThreads    = kWarps * 32;
    constexpr int WarpColumns = BN / ColWarps;
    constexpr int NT          = WarpColumns / 8;
    constexpr int MPerWarp    = Gate ? (2 * (Rows / (RowWarps * 16))) : (Rows / (RowWarps * 16));
    constexpr int MBranch     = Gate ? (Rows / (RowWarps * 16)) : MPerWarp;
    constexpr int WeightRows  = Gate ? (2 * Rows) : Rows;
    constexpr int RouteRows   = IsBf16 ? WeightRows : Rows;
    constexpr int MRoute      = IsBf16 ? (2 * MBranch) : MBranch;
    constexpr int kSteps      = KDim / BK;
    constexpr int kFp8Stride  = BK;
    constexpr int kWsStageBytes =
        IsBf16 ? (WeightRows * BK * static_cast<int>(sizeof(__nv_bfloat16)))
               : (Gate ? ((WeightRows * kFp8Stride > RouteRows * BK * 2) ? (WeightRows * kFp8Stride)
                                                                         : (RouteRows * BK * 2))
                       : (WeightRows * kFp8Stride));

    static_assert(BK == 64 || BK == 128);
    static_assert(KDim % BK == 0 && kSteps >= Stages && Stages >= 2);
    static_assert(Rows % (RowWarps * 16) == 0);
    static_assert(BN % ColWarps == 0 && WarpColumns % 8 == 0);
    static_assert(Stages * (kWsStageBytes + Planes * BN * BK * 2) <= 49152,
                  "wide_shared_mma static SMEM must stay within 48 KiB");

    __shared__ __align__(128) std::uint8_t ws_raw[Stages][kWsStageBytes];
    __shared__ __align__(128) __nv_bfloat16 xs[Stages][Planes][BN * BK];

    const auto swizzle_bf16 = [](int row, int col) { return col ^ ((row & 7) << 3); };
    const auto swizzle_fp8  = [](int row, int byte_col) {
        if constexpr (BK == 128) {
            return byte_col ^ ((row & 7) << 4);
        } else {
            return byte_col ^ (((row >> 1) & 3) << 4);
        }
    };

    const int lane         = threadIdx.x & 31;
    const int warp         = threadIdx.x >> 5;
    const int wm           = warp % RowWarps;
    const int wn           = warp / RowWarps;
    const bool shared_only = control && !scores;
    const int route_blocks = Gate && control ? (shared_only ? 1 : (E + RouteRows) / RouteRows) : 0;
    const bool route       = static_cast<int>(blockIdx.x) < route_blocks;
    const int row0 =
        route ? (shared_only ? E : static_cast<int>(blockIdx.x) * RouteRows)
              : (static_cast<int>(blockIdx.x) - route_blocks) * Rows;
    const int token0 = static_cast<int>(blockIdx.y) * BN;

    auto* h = storage.shared_activation_bf16;

    const auto stage = [&](int s, int kt) {
        if (Gate && route) {
            auto* ws_bf16 = reinterpret_cast<__nv_bfloat16*>(ws_raw[s]);
            for (int task = threadIdx.x; task < RouteRows * (BK / 8); task += kThreads) {
                const int row    = task / (BK / 8);
                const int k      = (task % (BK / 8)) * 8;
                const int wr     = row0 + row;
                const bool valid = wr < E + 1;
                auto* dst        = ws_bf16 + row * BK + swizzle_bf16(row, k);
                const auto* src  = control + std::int64_t(valid ? wr : 0) * KDim + kt * BK + k;
                common::cp_async_zfill<16>(dst, src, valid ? 16 : 0);
            }
        } else if constexpr (IsBf16) {
            auto* ws_bf16 = reinterpret_cast<__nv_bfloat16*>(ws_raw[s]);
            for (int task = threadIdx.x; task < WeightRows * (BK / 8); task += kThreads) {
                const int row   = task / (BK / 8);
                const int k     = (task % (BK / 8)) * 8;
                const int wr    = row0 + (Gate ? (row < Rows ? row : row - Rows + I) : row);
                auto* dst       = ws_bf16 + row * BK + swizzle_bf16(row, k);
                const auto* src = weights.data + std::int64_t(wr) * KDim + kt * BK + k;
                common::cp_async_zfill<16>(dst, src, 16);
            }
        } else {
            auto* ws_fp8 = ws_raw[s];
            for (int task = threadIdx.x; task < WeightRows * (BK / 16); task += kThreads) {
                const int row   = task / (BK / 16);
                const int k     = (task % (BK / 16)) * 16;
                const int wr    = row0 + (Gate ? (row < Rows ? row : row - Rows + I) : row);
                auto* dst       = ws_fp8 + row * kFp8Stride + swizzle_fp8(row, k);
                const auto* src = weights.codes + std::int64_t(wr) * KDim + kt * BK + k;
                common::cp_async_zfill<16>(dst, src, 16);
            }
        }

        for (int task = threadIdx.x; task < BN * (BK / 8); task += kThreads) {
            const int row   = task / (BK / 8);
            const int k     = (task % (BK / 8)) * 8;
            const int token = token0 + row;
#pragma unroll
            for (int p = 0; p < Planes; ++p) {
                const auto* src = Gate ? x : (h + std::int64_t(p) * tokens * I);
                src += std::int64_t(token < tokens ? token : 0) * KDim + kt * BK + k;
                common::cp_async_zfill<16>(xs[s][p] + row * BK + swizzle_bf16(row, k), src,
                                           token < tokens ? 16 : 0);
            }
        }
        common::cp_commit();
    };

#pragma unroll
    for (int s = 0; s < Stages - 1; ++s) {
        stage(s, s);
    }

    float acc[MPerWarp][NT][4]{};

    for (int kt = 0; kt < kSteps; ++kt) {
        const int s = kt % Stages;
        common::cp_wait<Stages - 2>();
        __syncthreads();
#pragma unroll
        for (int ki = 0; ki < BK / 16; ++ki) {
            unsigned a[MPerWarp][4];
            if constexpr (IsBf16) {
                const auto* ws_bf16 = reinterpret_cast<const __nv_bfloat16*>(ws_raw[s]);
#pragma unroll
                for (int m = 0; m < MPerWarp; ++m) {
                    const int base_row =
                        Gate ? ((m / MBranch) * Rows + (wm * MBranch + (m % MBranch)) * 16)
                             : (wm * (MPerWarp * 16) + m * 16);
                    const int row = base_row + (lane & 7) + (((lane >> 3) & 1) * 8);
                    const int k   = ki * 16 + (lane >> 4) * 8;
                    common::ldmatrix_x4(
                        a[m][0], a[m][1], a[m][2], a[m][3],
                        common::smem_addr(ws_bf16 + row * BK + swizzle_bf16(row, k)));
                }
            } else if (Gate && route) {
                const auto* ws_bf16 = reinterpret_cast<const __nv_bfloat16*>(ws_raw[s]);
#pragma unroll
                for (int m = 0; m < MRoute; ++m) {
                    const int base_row = (m / MBranch) * Rows + (wm * MBranch + (m % MBranch)) * 16;
                    const int row      = base_row + (lane & 7) + (((lane >> 3) & 1) * 8);
                    const int k        = ki * 16 + (lane >> 4) * 8;
                    common::ldmatrix_x4(
                        a[m][0], a[m][1], a[m][2], a[m][3],
                        common::smem_addr(ws_bf16 + row * BK + swizzle_bf16(row, k)));
                }
            } else {
                const auto* ws_fp8 = ws_raw[s];
                const int k0       = ki * 16;
                const int src_lo   = (lane & 3) >> 1;
                const int src_hi   = src_lo | 2;
                const int shift    = (lane & 1) << 4;
                unsigned u0[MPerWarp], u1[MPerWarp];
                if constexpr (MPerWarp == 2) {
                    const int base0 = Gate ? (wm * 16) : (wm * 32);
                    const int base1 = Gate ? (wm * 16 + Rows) : (wm * 32 + 16);
                    const int row =
                        ((lane & 16) ? base1 : base0) + (lane & 7) + (((lane >> 3) & 1) * 8);
                    common::ldmatrix_x4(
                        u0[0], u1[0], u0[1], u1[1],
                        common::smem_addr(ws_fp8 + row * kFp8Stride + swizzle_fp8(row, k0)));
                } else {
#pragma unroll
                    for (int m = 0; m < MPerWarp; ++m) {
                        const int base_row =
                            Gate ? ((m / MBranch) * Rows + (wm * MBranch + (m % MBranch)) * 16)
                                 : (wm * (MPerWarp * 16) + m * 16);
                        const int row = base_row + (lane & 7) + (((lane >> 3) & 1) * 8);
                        common::ldmatrix_x2(
                            u0[m], u1[m],
                            common::smem_addr(ws_fp8 + row * kFp8Stride + swizzle_fp8(row, k0)));
                    }
                }
#pragma unroll
                for (int m = 0; m < MPerWarp; ++m) {
                    const unsigned p0_lo = __shfl_sync(0xffffffffu, u0[m], src_lo, 4);
                    const unsigned p0_hi = __shfl_sync(0xffffffffu, u0[m], src_hi, 4);
                    const unsigned p1_lo = __shfl_sync(0xffffffffu, u1[m], src_lo, 4);
                    const unsigned p1_hi = __shfl_sync(0xffffffffu, u1[m], src_hi, 4);
                    a[m][0] = common::fp8_e4m3x2_to_bf16x2_bits(p0_lo >> shift);
                    a[m][1] = common::fp8_e4m3x2_to_bf16x2_bits(p1_lo >> shift);
                    a[m][2] = common::fp8_e4m3x2_to_bf16x2_bits(p0_hi >> shift);
                    a[m][3] = common::fp8_e4m3x2_to_bf16x2_bits(p1_hi >> shift);
                }
            }
            if constexpr (NT % 2 == 0) {
                // Pair two adjacent 8-column B tiles into a single ldmatrix_x4 (halving B SMEM loads).
#pragma unroll
                for (int n = 0; n < NT; n += 2) {
                    const int row = wn * WarpColumns + n * 8 + (lane & 7) + ((lane >> 4) * 8);
                    const int k   = ki * 16 + ((lane >> 3) & 1) * 8;
#pragma unroll
                    for (int p = 0; p < Planes; ++p) {
                        unsigned b0[2], b1[2];
                        common::ldmatrix_x4(
                            b0[0], b0[1], b1[0], b1[1],
                            common::smem_addr(xs[s][p] + row * BK + swizzle_bf16(row, k)));
                        if (!IsBf16 && Gate && route) {
#pragma unroll
                            for (int m = 0; m < MRoute; ++m) {
                                common::mma_bf16(acc[m][n][0], acc[m][n][1], acc[m][n][2],
                                                 acc[m][n][3], a[m][0], a[m][1], a[m][2], a[m][3],
                                                 b0[0], b0[1]);
                                common::mma_bf16(acc[m][n + 1][0], acc[m][n + 1][1],
                                                 acc[m][n + 1][2], acc[m][n + 1][3], a[m][0],
                                                 a[m][1], a[m][2], a[m][3], b1[0], b1[1]);
                            }
                        } else {
#pragma unroll
                            for (int m = 0; m < MPerWarp; ++m) {
                                common::mma_bf16(acc[m][n][0], acc[m][n][1], acc[m][n][2],
                                                 acc[m][n][3], a[m][0], a[m][1], a[m][2], a[m][3],
                                                 b0[0], b0[1]);
                                common::mma_bf16(acc[m][n + 1][0], acc[m][n + 1][1],
                                                 acc[m][n + 1][2], acc[m][n + 1][3], a[m][0],
                                                 a[m][1], a[m][2], a[m][3], b1[0], b1[1]);
                            }
                        }
                    }
                }
            } else {
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int row = wn * WarpColumns + n * 8 + (lane & 7);
                    const int k   = ki * 16 + ((lane >> 3) & 1) * 8;
#pragma unroll
                    for (int p = 0; p < Planes; ++p) {
                        unsigned b[2];
                        common::ldmatrix_x2(
                            b[0], b[1],
                            common::smem_addr(xs[s][p] + row * BK + swizzle_bf16(row, k)));
                        if (!IsBf16 && Gate && route) {
#pragma unroll
                            for (int m = 0; m < MRoute; ++m) {
                                common::mma_bf16(acc[m][n][0], acc[m][n][1], acc[m][n][2],
                                                 acc[m][n][3], a[m][0], a[m][1], a[m][2], a[m][3],
                                                 b[0], b[1]);
                            }
                        } else {
#pragma unroll
                            for (int m = 0; m < MPerWarp; ++m) {
                                common::mma_bf16(acc[m][n][0], acc[m][n][1], acc[m][n][2],
                                                 acc[m][n][3], a[m][0], a[m][1], a[m][2], a[m][3],
                                                 b[0], b[1]);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (kt + Stages - 1 < kSteps) {
            stage((kt + Stages - 1) % Stages, kt + Stages - 1);
        } else {
            common::cp_commit();
        }
    }
    common::cp_wait<0>();

    if constexpr (Gate) {
        // Trigger downstream route selection after the GEMM mainloop so idle dependent CTAs
        // do not compete for SM residency during the K-loop while still hiding launch latency
        // behind the epilogue stores.
        if (!threadIdx.x) pdl::trigger_dependents();
        if (route) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const int token = token0 + wn * WarpColumns + n * 8 + (lane & 3) * 2 + (v & 1);
                    if (token >= tokens) continue;
#pragma unroll
                    for (int m = 0; m < MRoute; ++m) {
                        const int row = row0 + (m / MBranch) * Rows +
                                        (wm * MBranch + (m % MBranch)) * 16 + (lane >> 2) +
                                        (v / 2) * 8;
                        if (row < E + 1) {
                            if (shared_only) {
                                shared_gate[token] =
                                    validity.contains(token)
                                        ? 1.0F / (1.0F + __expf(-acc[m][n][v]))
                                        : 0.0F;
                            } else {
                                scores[std::int64_t(token) * Shape::score_rows + row] =
                                    acc[m][n][v];
                            }
                        }
                    }
                }
            }
            return;
        }
        // Hoist per-row scales once outside the token loop.
        float sg_lo[MBranch], su_lo[MBranch], sg_hi[MBranch], su_hi[MBranch];
#pragma unroll
        for (int mb = 0; mb < MBranch; ++mb) {
            const int r_lo = row0 + (wm * MBranch + mb) * 16 + (lane >> 2);
            sg_lo[mb]      = weights.row_scale(r_lo);
            su_lo[mb]      = weights.row_scale(r_lo + I);
            sg_hi[mb]      = weights.row_scale(r_lo + 8);
            su_hi[mb]      = weights.row_scale(r_lo + 8 + I);
        }
#pragma unroll
        for (int n = 0; n < NT; ++n) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int token = token0 + wn * WarpColumns + n * 8 + (lane & 3) * 2 + (v & 1);
                if (token >= tokens) continue;
                const bool hi_row = (v >= 2);
#pragma unroll
                for (int mb = 0; mb < MBranch; ++mb) {
                    const int row =
                        row0 + (wm * MBranch + mb) * 16 + (lane >> 2) + (hi_row ? 8 : 0);
                    const float g_val = acc[mb][n][v] * (hi_row ? sg_hi[mb] : sg_lo[mb]);
                    const float u_val = acc[MBranch + mb][n][v] * (hi_row ? su_hi[mb] : su_lo[mb]);
                    const float value = common::silu(g_val) * u_val;
                    const auto hi     = __float2bfloat16_rn(value);
                    const int index   = token * I + row;
                    h[index]          = hi;
                    h[std::int64_t(tokens) * I + index] =
                        __float2bfloat16_rn(value - __bfloat162float(hi));
                }
            }
        }
    } else {
        // Shared-down GEMM mainloop ran before PDL wait (using shared_activation_bf16 from
        // Kernel 1); now wait for routed Down TMA to finish writing storage.contributions and
        // trigger downstream HC!
        pdl::wait_for_dependencies();
        if (!threadIdx.x) pdl::trigger_dependents();
        // Hoist per-row scales once outside the token loop.
        float scale_lo[MPerWarp], scale_hi[MPerWarp];
#pragma unroll
        for (int m = 0; m < MPerWarp; ++m) {
            const int r_lo = row0 + wm * (MPerWarp * 16) + m * 16 + (lane >> 2);
            scale_lo[m]    = weights.row_scale(r_lo);
            scale_hi[m]    = weights.row_scale(r_lo + 8);
        }
#pragma unroll
        for (int n = 0; n < NT; ++n) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int token = token0 + wn * WarpColumns + n * 8 + (lane & 3) * 2 + c;
                if (token >= tokens) continue;
                const bool live        = output.is_live(token);
                const float bt         = beta[token];
                const bool has_contrib = Bf16Contributions
                                             ? (storage.contributions_bf16 != nullptr)
                                             : (storage.contributions != nullptr);
                // Load this token's K=8 route indices & coefficients ONCE across all owned rows.
                int inv[K];
                float coeff[K];
                unsigned mask_bits = 0U;
                if (has_contrib) {
#pragma unroll
                    for (int j = 0; j < K; ++j) {
                        const int a = token * K + j;
                        inv[j]      = storage.groups.inverse[a];
                        coeff[j]    = coefficients[a];
                        if constexpr (std::is_same_v<Output, Split3BfloatResult>) {
                            if (output.expert_is_one(output.ids[a])) mask_bits |= (1U << j);
                        }
                    }
                }
                // Iterate j outside (m, half) so all 4 contiguous 16B rows of
                // contributions[inv[j] * H + ...] hit the same cache line back-to-back while
                // preserving exact j = 0..K-1 accumulation order per output element.
                if constexpr (std::is_same_v<Output, Split3BfloatResult>) {
                    float r1[MPerWarp][2]{};
                    float r0[MPerWarp][2]{};
                    if (has_contrib) {
#pragma unroll
                        for (int j = 0; j < K; ++j) {
                            if (inv[j] < 0) continue;
                            const std::int64_t base =
                                std::int64_t(inv[j]) * H + row0 + wm * (MPerWarp * 16) +
                                (lane >> 2);
                            const float wj    = coeff[j];
                            const bool is_one = ((mask_bits >> j) & 1U) != 0U;
#pragma unroll
                            for (int m = 0; m < MPerWarp; ++m) {
#pragma unroll
                                for (int half = 0; half < 2; ++half) {
                                    const std::int64_t idx = base + m * 16 + half * 8;
                                    const float contrib =
                                        Bf16Contributions
                                            ? __bfloat162float(storage.contributions_bf16[idx])
                                            : storage.contributions[idx];
                                    if (is_one) {
                                        r1[m][half] = fmaf(wj, contrib, r1[m][half]);
                                    } else {
                                        r0[m][half] = fmaf(wj, contrib, r0[m][half]);
                                    }
                                }
                            }
                        }
                    }
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int v = half * 2 + c;
#pragma unroll
                        for (int m = 0; m < MPerWarp; ++m) {
                            const int row =
                                row0 + wm * (MPerWarp * 16) + m * 16 + (lane >> 2) + half * 8;
                            const std::int64_t i = std::int64_t(token) * H + row;
                            const float sc       = half ? scale_hi[m] : scale_lo[m];
                            output.store3(i, bt * (acc[m][n][v] * sc), r1[m][half], r0[m][half],
                                          live);
                        }
                    }
                } else {
                    float routed[MPerWarp][2]{};
                    if (has_contrib) {
#pragma unroll
                        for (int j = 0; j < K; ++j) {
                            if (inv[j] < 0) continue;
                            const std::int64_t base =
                                std::int64_t(inv[j]) * H + row0 + wm * (MPerWarp * 16) +
                                (lane >> 2);
                            const float wj = coeff[j];
#pragma unroll
                            for (int m = 0; m < MPerWarp; ++m) {
#pragma unroll
                                for (int half = 0; half < 2; ++half) {
                                    const std::int64_t idx = base + m * 16 + half * 8;
                                    const float contrib =
                                        Bf16Contributions
                                            ? __bfloat162float(storage.contributions_bf16[idx])
                                            : storage.contributions[idx];
                                    routed[m][half] = fmaf(wj, contrib, routed[m][half]);
                                }
                            }
                        }
                    }
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int v = half * 2 + c;
#pragma unroll
                        for (int m = 0; m < MPerWarp; ++m) {
                            const int row =
                                row0 + wm * (MPerWarp * 16) + m * 16 + (lane >> 2) + half * 8;
                            const std::int64_t i = std::int64_t(token) * H + row;
                            const float sc       = half ? scale_hi[m] : scale_lo[m];
                            output.store(i,
                                         output.initial(i, live) + routed[m][half] +
                                             bt * (acc[m][n][v] * sc),
                                         live);
                        }
                    }
                }
            }
        }
    }
}

__global__ void wide_route_selection(const float* scores, int* ids, float* alpha, float* beta,
                                     int tokens, TokenValidity validity) {
    __shared__ float logits[8][K];
    pdl::wait_for_dependencies();
    if (!threadIdx.x) pdl::trigger_dependents();
    const int warp  = threadIdx.x >> 5;
    const int token = static_cast<int>(blockIdx.x) * 8 + warp;
    if (token < tokens) {
        routing::select_experts<Shape, true>(
            scores + std::int64_t(token) * Shape::score_rows, ids + token * K, alpha + token * K,
            beta + token, logits[warp], validity.contains(token));
    }
}

// Fused Blackwell multi-CTA DSMEM cluster route selection + expert grouping for T = 17..64.
// Launches clusterDim = (tokens + 7) / 8 (3..8 CTAs), 256 threads (8 warps = 8 tokens) per CTA.
// Zeroes local_counts before PDL wait, then triggers prepare_tma_a4_input after PDL wait!
__global__ __launch_bounds__(E, 1) void wide_route_select_and_group(
    const float* scores, int* ids, float* alpha, float* beta, ExpertSubsetKind subset,
    const int* mask, block_scaled::Groups g, int* gate_cursor, int* down_cursor, int tokens,
    int columns, TokenValidity validity) {
    namespace cg = cooperative_groups;
    const auto cluster = cg::this_cluster();
    const int rank     = static_cast<int>(cluster.block_rank());
    const int num_ctas = static_cast<int>(cluster.dim_blocks().x);
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;

    __shared__ int local_counts[E];
    __shared__ int local_ids[8 * K];
    __shared__ int local_ranks[8 * K];
    __shared__ int expert_offsets[E];
    __shared__ int cta_expert_base[E];
    __shared__ int scan[E / 32];

    local_counts[tid] = 0;
    __syncthreads();
    pdl::wait_for_dependencies();
    if (!tid) pdl::trigger_dependents();

    const int token = rank * 8 + warp;
    if (token < tokens) {
        const int my_id = routing::select_experts_warp_max<Shape>(
            scores + std::int64_t(token) * Shape::score_rows, ids + token * K, alpha + token * K,
            beta + token, validity.contains(token));
        if (lane < K) {
            const int slot  = warp * K + lane;
            local_ids[slot] = my_id;
            local_ranks[slot] =
                expert_in_subset(subset, mask, my_id) ? atomicAdd(local_counts + my_id, 1) : -1;
        }
    }
    __syncthreads();
    cluster.sync();

    int prefix_before = 0;
    int total_count   = 0;
    for (int r = 0; r < num_ctas; ++r) {
        const int c = (r == rank) ? local_counts[tid]
                                  : *cluster.map_shared_rank(&local_counts[tid], r);
        if (r < rank) prefix_before += c;
        total_count += c;
    }
    // Wait for every peer CTA to finish DSMEM reads before any CTA exits or reuses SMEM.
    cluster.sync();

    if (rank == 0) { publish_groups(g, total_count, columns, gate_cursor, down_cursor); }
    const int end               = small_batch::inclusive_scan_256(total_count, scan);
    const int base              = end - total_count;
    expert_offsets[tid]         = base;
    cta_expert_base[tid]        = base + prefix_before;
    const bool all_full_or_zero = __syncthreads_and(total_count == 0 || total_count == tokens) != 0;
    const bool any_full         = __syncthreads_or(total_count == tokens) != 0;
    const bool ordered          = all_full_or_zero && any_full;

    const int cta_tokens = min(8, tokens - rank * 8);
    if (tid < cta_tokens * K) {
        const int a = rank * 8 * K + tid;
        const int r = local_ranks[tid];
        const int e = local_ids[tid];
        const int packed =
            r >= 0 ? (ordered ? (expert_offsets[e] + a / K) : (cta_expert_base[e] + r)) : -1;
        g.inverse[a] = packed;
        if (packed >= 0) g.assignments[packed] = a;
    }
}

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048::wide
