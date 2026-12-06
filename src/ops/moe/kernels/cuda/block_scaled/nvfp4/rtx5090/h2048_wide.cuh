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

#include <type_traits>

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048::wide {

using decode::E;
using decode::H;
using decode::I;
using decode::K;

// Publish expert counts, load_range, offsets, optional cursors, and job metadata (1 CTA of 256).
__device__ __forceinline__ void publish_groups(block_scaled::Groups g, int count, int columns) {
    __shared__ int scan[E / 32];
    const int e  = threadIdx.x;
    g.counts[e]  = count;
    block_scaled::publish_load_range<E>(g.load_range, count);
    const int end  = small_batch::inclusive_scan_256(count, scan);
    const int base = end - count;
    g.offsets[e]   = base;
    if (g.cursors) g.cursors[e] = base;
    if (e == E - 1) g.offsets[E] = end;

    const int jobs    = (count + columns - 1) / columns;
    const int end_job = small_batch::inclusive_scan_256(jobs, scan);
    const int first   = end_job - jobs;
    for (int j = 0; j < jobs; ++j) {
        g.job_experts[first + j] = e;
        g.job_columns[first + j] = j * columns;
    }
    if (e == E - 1) *g.jobs = end_job;
}

// Single-CTA grouping for T = 17..64 (<= 512 assignments).
__global__ void group_small_h2048(const int* ids, ExpertSubsetKind subset, const int* mask,
                                  block_scaled::Groups g, int assignments, int columns) {
    __shared__ int counts[E];
    __shared__ int ranks[kSingleBlock * K];
    const int tid = threadIdx.x;
    counts[tid]   = 0;
    __syncthreads();
    for (int a = tid; a < assignments; a += E) {
        const int e = ids[a];
        ranks[a]    = expert_in_subset(subset, mask, e) ? atomicAdd(counts + e, 1) : -1;
    }
    __syncthreads();
    publish_groups(g, counts[tid], columns);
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

__global__ void scan_tiles(block_scaled::Groups g, const int* histograms, int tiles, int columns) {
    int count = 0;
    for (int t = 0; t < tiles; ++t) {
        count += histograms[static_cast<std::int64_t>(t) * E + threadIdx.x];
    }
    publish_groups(g, count, columns);
}

__global__ void index_routes(const int* ids, ExpertSubsetKind subset, const int* mask,
                             block_scaled::Groups g, int assignments) {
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

// Quantize BF16 x -> NVFP4 once per token and scatter to packed TMA input rows (or broadcast
// token-major when every active expert covers all tokens).
__global__ void prepare_tma_a4_input(const __nv_bfloat16* x, std::uint8_t* input_codes,
                                     std::uint8_t* input_scales, block_scaled::Groups g,
                                     float divisor, int tokens) {
    const int token      = blockIdx.x;
    const int group      = threadIdx.x;
    const bool broadcast = g.load_range[0] == tokens && g.load_range[1] == tokens;
    const auto q         = common::quantize_nvfp4_k16(x + std::int64_t(token) * H + group * 16,
                                                      divisor);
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
__device__ __forceinline__ float routed_sum_deterministic(int token, int row, const Storage& s,
                                                          const float* coefficients) {
    if (!s.contributions) return 0.0F;
    float value = 0.0F;
#pragma unroll
    for (int j = 0; j < K; ++j) {
        const int a = token * K + j;
        const int c = s.groups.inverse[a];
        if (c >= 0) {
            value = fmaf(coefficients[a], s.contributions[std::int64_t(c) * H + row], value);
        }
    }
    return value;
}

template <class Output>
__global__ void reduce_contributions(Storage s, const float* coefficients, Output output,
                                     int elements) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
    if (i < elements) {
        const int token = i / H;
        const int row   = i % H;
        const bool live = output.is_live(token);
        output.store(i, output.initial(i, live) + routed_sum_deterministic(token, row, s,
                                                                           coefficients),
                     live);
    }
}

// Regime 3 (T >= 17) unified BF16 / FP8-row Shared MMA + BF16 Router + Deterministic Reduction.
// Uses fixed BK=64 Tensor Core mma_bf16 with 2-plane split-BF16 intermediate so every token's
// output is bit-exact invariant across tile widths (Columns=32 vs 64) and prefill chunks!
template <bool Gate, int Columns, class SharedMatrix, class Output>
__global__ __launch_bounds__(128) void wide_shared_mma(
    const __nv_bfloat16* x, SharedMatrix weights, Storage storage, const float* coefficients,
    const float* beta, Output output, int tokens, const __nv_bfloat16* control = nullptr,
    float* scores = nullptr, float* shared_gate = nullptr, TokenValidity validity = {}) {
    constexpr int BK          = 64;
    constexpr int BN          = Columns;
    constexpr int Rows        = Gate ? 32 : 64;
    constexpr int KDim        = Gate ? H : I;
    constexpr int WarpColumns = BN / 2;
    constexpr int NT          = WarpColumns / 8;
    constexpr int Planes      = Gate ? 1 : 2;
    constexpr bool IsBf16     = std::is_same_v<SharedMatrix, decode::Bf16SharedMatrix>;

    __shared__ __align__(16) __nv_bfloat16 ws[2][64 * BK];
    __shared__ __align__(16) __nv_bfloat16 xs[2][Planes][BN * BK];

    const int lane         = threadIdx.x & 31;
    const int warp         = threadIdx.x >> 5;
    const int wm           = warp & 1;
    const int wn           = warp >> 1;
    const bool shared_only = control && !scores;
    const int route_blocks = Gate && control ? (shared_only ? 1 : (E + 64) / 64) : 0;
    const bool route       = static_cast<int>(blockIdx.x) < route_blocks;
    const int row0 =
        route ? (shared_only ? E : static_cast<int>(blockIdx.x) * 64)
              : (static_cast<int>(blockIdx.x) - route_blocks) * Rows;
    const int token0 = static_cast<int>(blockIdx.y) * BN;

    auto* h = storage.shared_activation_bf16;

    const auto stage = [&](int s, int kt) {
        for (int task = threadIdx.x; task < 64 * (BK / 8); task += 128) {
            const int row    = task / (BK / 8);
            const int k      = (task % (BK / 8)) * 8;
            const int wr     = row0 + (Gate && !route ? (row < 32 ? row : row - 32 + I) : row);
            const bool valid = !route || wr < E + 1;
            auto* dst        = ws[s] + row * BK + common::swizzle_xor_64(row, k);
            if (route) {
                const auto* src = control + std::int64_t(valid ? wr : 0) * KDim + kt * BK + k;
                common::cp_async_zfill<16>(dst, src, valid ? 16 : 0);
            } else if constexpr (IsBf16) {
                const auto* src = weights.data + std::int64_t(wr) * KDim + kt * BK + k;
                common::cp_async_zfill<16>(dst, src, 16);
            } else {
                const uint4 widened = weights.load8(wr, kt * BK + k, KDim);
                common::store_vec(dst, widened);
            }
        }
        for (int task = threadIdx.x; task < BN * (BK / 8); task += 128) {
            const int row   = task / (BK / 8);
            const int k     = (task % (BK / 8)) * 8;
            const int token = token0 + row;
#pragma unroll
            for (int p = 0; p < Planes; ++p) {
                const auto* src = Gate ? x : (h + std::int64_t(p) * tokens * I);
                src += std::int64_t(token < tokens ? token : 0) * KDim + kt * BK + k;
                common::cp_async_zfill<16>(xs[s][p] + row * BK + common::swizzle_xor_64(row, k),
                                           src, token < tokens ? 16 : 0);
            }
        }
        common::cp_commit();
    };

    stage(0, 0);
    stage(1, 1);
    float acc[2][NT][4]{};

    for (int kt = 0; kt < KDim / BK; ++kt) {
        const int s = kt & 1;
        common::cp_wait<1>();
        __syncthreads();
#pragma unroll
        for (int ki = 0; ki < BK / 16; ++ki) {
            unsigned a[2][4];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int row = (Gate ? wm * 16 + m * 32 : wm * 32 + m * 16) + (lane & 7) +
                                (((lane >> 3) & 1) * 8);
                const int k = ki * 16 + (lane >> 4) * 8;
                common::ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                                    common::smem_addr(ws[s] + row * BK +
                                                      common::swizzle_xor_64(row, k)));
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int row = wn * WarpColumns + n * 8 + (lane & 7);
                const int k   = ki * 16 + ((lane >> 3) & 1) * 8;
#pragma unroll
                for (int p = 0; p < Planes; ++p) {
                    unsigned b[2];
                    common::ldmatrix_x2(
                        b[0], b[1],
                        common::smem_addr(xs[s][p] + row * BK + common::swizzle_xor_64(row, k)));
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        common::mma_bf16(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3],
                                         a[m][0], a[m][1], a[m][2], a[m][3], b[0], b[1]);
                    }
                }
            }
        }
        __syncthreads();
        if (kt + 2 < KDim / BK) {
            stage(s, kt + 2);
        } else {
            common::cp_commit();
        }
    }
    common::cp_wait<0>();

#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int token = token0 + wn * WarpColumns + n * 8 + (lane & 3) * 2 + (v & 1);
            if (token >= tokens) continue;
            if constexpr (Gate) {
                if (route) {
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        const int row = row0 + wm * 16 + m * 32 + (lane >> 2) + (v / 2) * 8;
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
                    continue;
                }
                const int row     = row0 + wm * 16 + (lane >> 2) + (v / 2) * 8;
                const float g_val = acc[0][n][v] * weights.row_scale(row);
                const float u_val = acc[1][n][v] * weights.row_scale(row + I);
                const float value = common::silu(g_val) * u_val;
                const auto hi     = __float2bfloat16_rn(value);
                const int index   = token * I + row;
                h[index]          = hi;
                h[std::int64_t(tokens) * I + index] =
                    __float2bfloat16_rn(value - __bfloat162float(hi));
            } else {
                const bool live = output.is_live(token);
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const int row        = row0 + wm * 32 + m * 16 + (lane >> 2) + (v / 2) * 8;
                    const std::int64_t i = std::int64_t(token) * H + row;
                    const float shared_v = acc[m][n][v] * weights.row_scale(row);
                    output.store(i,
                                 output.initial(i, live) +
                                     routed_sum_deterministic(token, row, storage, coefficients) +
                                     beta[token] * shared_v,
                                 live);
                }
            }
        }
    }
}

__global__ void wide_route_selection(const float* scores, int* ids, float* alpha, float* beta,
                                     int tokens, TokenValidity validity) {
    __shared__ float logits[8][K];
    const int warp  = threadIdx.x >> 5;
    const int token = static_cast<int>(blockIdx.x) * 8 + warp;
    if (token < tokens) {
        routing::select_experts<Shape, true>(
            scores + std::int64_t(token) * Shape::score_rows, ids + token * K, alpha + token * K,
            beta + token, logits[warp], validity.contains(token));
    }
}

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048::wide
