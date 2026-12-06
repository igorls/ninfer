#include "ninfer/ops/dflash2_conv.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/launch.h"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/dflash2/common/weight_mma.cuh"
#include "ops/rope/kernels/phase.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops::dflash2 {
namespace {

using namespace ninfer::ops::common;
using detail::MatrixWeightView;
using detail::WarpMmaDirect;
using detail::WeightKind;

inline std::size_t align_up(std::size_t bytes, std::size_t alignment = 256) {
    return (bytes + alignment - 1) & ~(alignment - 1);
}

// Helper: partition [0, cols_k) across KWarps, aligning to 64-element pairs whenever possible
// so every warp executes pure step64 loops with 4-byte-aligned Q8 scale loads and zero step32 tail.
__device__ __forceinline__ void compute_warp_k_slice(int cols_k, int warp, int k_warps,
                                                     int& k_begin, int& k_end) {
    const int total_pairs = cols_k >> 6;
    if (total_pairs >= k_warps) {
        k_begin = ((total_pairs * warp) / k_warps) << 6;
        k_end   = (warp == k_warps - 1) ? cols_k : (((total_pairs * (warp + 1)) / k_warps) << 6);
    } else {
        const int total_g = cols_k >> 5;
        k_begin           = ((total_g * warp) / k_warps) << 5;
        k_end             = ((total_g * (warp + 1)) / k_warps) << 5;
    }
}

// Helper: execute a warp's K-slice [k_begin, k_end) using 64-element unrolled steps + optional 32 tail.
template <WeightKind Kind, int ColTiles>
__device__ __forceinline__ void run_k_slice(WarpMmaDirect<Kind, ColTiles>& mma, const void* qdata,
                                            const void* scales, int row_base, int rows_total,
                                            int k_begin, int k_end, int cols_k,
                                            const __nv_bfloat16* __restrict__ x, int col_base,
                                            int tokens) {
    int k = k_begin;
    for (; k + 64 <= k_end; k += 64) {
        mma.step64(qdata, scales, row_base, rows_total, k, cols_k, x, col_base, tokens);
    }
    if (k + 32 <= k_end) {
        mma.step32(qdata, scales, row_base, rows_total, k, cols_k, x, col_base, tokens);
    }
}

// Helper: reduce KWarps partial m16n8 accumulators (per ColTiles) into warp 0 via shared memory.
template <int KWarps, int ColTiles>
__device__ __forceinline__ void reduce_sliced_k(float (&acc)[ColTiles][4],
                                                float (&smem)[KWarps][ColTiles][32][4], int warp,
                                                int lane) {
    if constexpr (KWarps == 1) return;
#pragma unroll
    for (int c = 0; c < ColTiles; ++c) {
        smem[warp][c][lane][0] = acc[c][0];
        smem[warp][c][lane][1] = acc[c][1];
        smem[warp][c][lane][2] = acc[c][2];
        smem[warp][c][lane][3] = acc[c][3];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int c = 0; c < ColTiles; ++c) {
            float v0 = smem[0][c][lane][0];
            float v1 = smem[0][c][lane][1];
            float v2 = smem[0][c][lane][2];
            float v3 = smem[0][c][lane][3];
#pragma unroll
            for (int w = 1; w < KWarps; ++w) {
                v0 += smem[w][c][lane][0];
                v1 += smem[w][c][lane][1];
                v2 += smem[w][c][lane][2];
                v3 += smem[w][c][lane][3];
            }
            acc[c][0] = v0;
            acc[c][1] = v1;
            acc[c][2] = v2;
            acc[c][3] = v3;
        }
    }
}

// ============================================================================
// 1. Plain RMSNorm stage (PDL-dependent + hoisted norm_weight + PDL trigger)
// ============================================================================
template <int Threads>
__global__ __launch_bounds__(Threads) void rmsnorm_stage_kernel(
    const __nv_bfloat16* __restrict__ input, const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ output, int hidden, float eps) {
    const int col  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int vecs = hidden >> 3;

    // Hoist read-only norm_weight load before PDL dependency wait (exact 1 uint4/thread for H=2048).
    uint4 preloaded_w = make_uint4(0, 0, 0, 0);
    if (vecs == Threads) {
        preloaded_w = __ldg(reinterpret_cast<const uint4*>(norm_weight) + tid);
    }

    pdl::wait_for_dependencies();

    const auto* x = input + std::int64_t(col) * hidden;
    auto* y       = output + std::int64_t(col) * hidden;

    __shared__ float smem_sums[Threads / 32];
    __shared__ float smem_inv_rms;

    if (vecs == Threads) {
        const uint4 raw_x = reinterpret_cast<const uint4*>(x)[tid];
        const auto px     = load_vec<Bf16x8Pack>(&raw_x);
        float sum_sq      = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(px.pair[i]);
            sum_sq         = fmaf(f.x, f.x, sum_sq);
            sum_sq         = fmaf(f.y, f.y, sum_sq);
        }
        const float total_sq = block_reduce_sum<Threads>(sum_sq, smem_sums);
        if (tid == 0) smem_inv_rms = rsqrtf(total_sq / float(hidden) + eps);
        __syncthreads();
        const float inv_rms = smem_inv_rms;
        const auto pw       = load_vec<Bf16x8Pack>(&preloaded_w);
        Bf16x8Pack out{};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fx = __bfloat1622float2(px.pair[i]);
            const float2 fw = __bfloat1622float2(pw.pair[i]);
            out.pair[i]     = __floats2bfloat162_rn(fx.x * inv_rms * fw.x, fx.y * inv_rms * fw.y);
        }
        reinterpret_cast<uint4*>(y)[tid] = load_vec<uint4>(&out);
    } else {
        float sum_sq = 0.0f;
        for (int v = tid; v < vecs; v += Threads) {
            const uint4 raw = reinterpret_cast<const uint4*>(x)[v];
            const auto pack = load_vec<Bf16x8Pack>(&raw);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(pack.pair[i]);
                sum_sq         = fmaf(f.x, f.x, sum_sq);
                sum_sq         = fmaf(f.y, f.y, sum_sq);
            }
        }
        const float total_sq = block_reduce_sum<Threads>(sum_sq, smem_sums);
        if (tid == 0) smem_inv_rms = rsqrtf(total_sq / float(hidden) + eps);
        __syncthreads();
        const float inv_rms = smem_inv_rms;

        for (int v = tid; v < vecs; v += Threads) {
            const uint4 raw_x = reinterpret_cast<const uint4*>(x)[v];
            const uint4 raw_w = __ldg(reinterpret_cast<const uint4*>(norm_weight) + v);
            const auto px     = load_vec<Bf16x8Pack>(&raw_x);
            const auto pw     = load_vec<Bf16x8Pack>(&raw_w);
            Bf16x8Pack out{};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 fx = __bfloat1622float2(px.pair[i]);
                const float2 fw = __bfloat1622float2(pw.pair[i]);
                out.pair[i] =
                    __floats2bfloat162_rn(fx.x * inv_rms * fw.x, fx.y * inv_rms * fw.y);
            }
            reinterpret_cast<uint4*>(y)[v] = load_vec<uint4>(&out);
        }
    }
    if (tid == 0) pdl::trigger_dependents();
}

// ============================================================================
// 2. Zero-Barrier Sliced-K & Wide-Batch Direct MMA linear kernels
// ============================================================================
template <WeightKind Kind, int KWarps, int ColTiles, bool DependentPdl>
__global__ __launch_bounds__(KWarps * 32) void mma_linear_sliced_k_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ qdata,
    const void* __restrict__ scales, __nv_bfloat16* __restrict__ y, int rows, int cols_k,
    int tokens) {
    __shared__ float smem_red[KWarps][ColTiles][32][4];

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int row_base = blockIdx.x * 16;
    const int col_base = blockIdx.y * (ColTiles * 8);

    if constexpr (DependentPdl) pdl::wait_for_dependencies();

    int k_begin = 0, k_end = 0;
    compute_warp_k_slice(cols_k, warp, KWarps, k_begin, k_end);

    WarpMmaDirect<Kind, ColTiles> mma;
    mma.zero();
    if (row_base < rows) {
        run_k_slice(mma, qdata, scales, row_base, rows, k_begin, k_end, cols_k, x, col_base,
                    tokens);
    }
    reduce_sliced_k<KWarps, ColTiles>(mma.acc, smem_red, warp, lane);

    if (warp == 0 && row_base < rows) {
        mma.apply_row_scales(scales, row_base, rows);
        const int gid = lane >> 2;
        const int t   = lane & 3;
        const int r0  = row_base + gid;
        const int r1  = r0 + 8;
#pragma unroll
        for (int c = 0; c < ColTiles; ++c) {
            const int c0 = col_base + c * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (r0 < rows) {
                if (c0 < tokens) y[std::int64_t(c0) * rows + r0] = __float2bfloat16_rn(mma.acc[c][0]);
                if (c1 < tokens) y[std::int64_t(c1) * rows + r0] = __float2bfloat16_rn(mma.acc[c][1]);
            }
            if (r1 < rows) {
                if (c0 < tokens) y[std::int64_t(c0) * rows + r1] = __float2bfloat16_rn(mma.acc[c][2]);
                if (c1 < tokens) y[std::int64_t(c1) * rows + r1] = __float2bfloat16_rn(mma.acc[c][3]);
            }
        }
    }
    if (tid == 0) pdl::trigger_dependents();
}

template <WeightKind Kind, int RowWarps, int ColTiles, bool DependentPdl>
__global__ __launch_bounds__(RowWarps * 32) void mma_linear_wide_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ qdata,
    const void* __restrict__ scales, __nv_bfloat16* __restrict__ y, int rows, int cols_k,
    int tokens) {
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int row_base = (blockIdx.x * RowWarps + warp) * 16;
    const int col_base = blockIdx.y * (ColTiles * 8);

    if constexpr (DependentPdl) pdl::wait_for_dependencies();

    if (row_base < rows) {
        WarpMmaDirect<Kind, ColTiles> mma;
        mma.zero();
        run_k_slice(mma, qdata, scales, row_base, rows, 0, cols_k, cols_k, x, col_base, tokens);
        mma.apply_row_scales(scales, row_base, rows);

        const int gid = lane >> 2;
        const int t   = lane & 3;
        const int r0  = row_base + gid;
        const int r1  = r0 + 8;
#pragma unroll
        for (int c = 0; c < ColTiles; ++c) {
            const int c0 = col_base + c * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (r0 < rows) {
                if (c0 < tokens) y[std::int64_t(c0) * rows + r0] = __float2bfloat16_rn(mma.acc[c][0]);
                if (c1 < tokens) y[std::int64_t(c1) * rows + r0] = __float2bfloat16_rn(mma.acc[c][1]);
            }
            if (r1 < rows) {
                if (c0 < tokens) y[std::int64_t(c0) * rows + r1] = __float2bfloat16_rn(mma.acc[c][2]);
                if (c1 < tokens) y[std::int64_t(c1) * rows + r1] = __float2bfloat16_rn(mma.acc[c][3]);
            }
        }
    }
    if (tid == 0) pdl::trigger_dependents();
}

// ============================================================================
// 3. Input-side 2-tap causal grouped conv + finish_delta emit
// ============================================================================
template <int Threads>
__global__ __launch_bounds__(Threads) void conv_apply_input_kernel(
    const __nv_bfloat16* __restrict__ norm_buf, const __nv_bfloat16* __restrict__ delta_raw,
    const __nv_bfloat16* __restrict__ base_kernel, __nv_bfloat16* __restrict__ prepared,
    __nv_bfloat16* __restrict__ finish_delta, int hidden, int width) {
    const int col    = blockIdx.x;
    const int tid    = threadIdx.x;
    const int i      = col % width;
    const int groups = hidden >> 4;
    const int d_rows = 4 * groups;
    const int vecs   = hidden >> 3;

    // Hoist read-only base_kernel loads ahead of PDL wait when H=2048 (vecs == Threads).
    uint4 preload_b0 = make_uint4(0, 0, 0, 0);
    uint4 preload_b1 = make_uint4(0, 0, 0, 0);
    if (vecs == Threads) {
        const int h0 = tid << 3;
        preload_b0   = __ldg(reinterpret_cast<const uint4*>(base_kernel + h0));
        if (i > 0) preload_b1 = __ldg(reinterpret_cast<const uint4*>(base_kernel + hidden + h0));
    }

    pdl::wait_for_dependencies();

    const auto* n_cur = norm_buf + std::int64_t(col) * hidden;
    const auto* n_prv = i > 0 ? (norm_buf + std::int64_t(col - 1) * hidden) : nullptr;
    const auto* d_col = delta_raw + std::int64_t(col) * d_rows;
    auto* p_out       = prepared + std::int64_t(col) * hidden;
    auto* fd_out      = finish_delta + std::int64_t(col) * (2 * groups);

    const int fd_vecs = (2 * groups) >> 3;
    const auto* fd_in = d_col + 2 * groups;
    for (int v = tid; v < fd_vecs; v += Threads) {
        reinterpret_cast<uint4*>(fd_out)[v] = reinterpret_cast<const uint4*>(fd_in)[v];
    }

    for (int v = tid; v < vecs; v += Threads) {
        const int g    = v >> 1;
        const int h0   = v << 3;
        const float d0 = __bfloat162float(d_col[g]);
        const float d1 = i > 0 ? __bfloat162float(d_col[groups + g]) : 0.0f;

        const uint4 raw_nc = reinterpret_cast<const uint4*>(n_cur)[v];
        const uint4 raw_b0 =
            (vecs == Threads) ? preload_b0 : __ldg(reinterpret_cast<const uint4*>(base_kernel + h0));
        const auto pnc = load_vec<Bf16x8Pack>(&raw_nc);
        const auto pb0 = load_vec<Bf16x8Pack>(&raw_b0);

        Bf16x8Pack out{};
        if (i > 0) {
            const uint4 raw_np = reinterpret_cast<const uint4*>(n_prv)[v];
            const uint4 raw_b1 =
                (vecs == Threads) ? preload_b1
                                  : __ldg(reinterpret_cast<const uint4*>(base_kernel + hidden + h0));
            const auto pnp     = load_vec<Bf16x8Pack>(&raw_np);
            const auto pb1     = load_vec<Bf16x8Pack>(&raw_b1);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 nc = __bfloat1622float2(pnc.pair[k]);
                const float2 np = __bfloat1622float2(pnp.pair[k]);
                const float2 b0 = __bfloat1622float2(pb0.pair[k]);
                const float2 b1 = __bfloat1622float2(pb1.pair[k]);
                const float y0  = fmaf(b1.x + d1, np.x, (b0.x + d0) * nc.x);
                const float y1  = fmaf(b1.y + d1, np.y, (b0.y + d0) * nc.y);
                out.pair[k]     = __floats2bfloat162_rn(y0, y1);
            }
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 nc = __bfloat1622float2(pnc.pair[k]);
                const float2 b0 = __bfloat1622float2(pb0.pair[k]);
                out.pair[k]     = __floats2bfloat162_rn((b0.x + d0) * nc.x, (b0.y + d0) * nc.y);
            }
        }
        reinterpret_cast<uint4*>(p_out)[v] = load_vec<uint4>(&out);
    }
    if (tid == 0) pdl::trigger_dependents();
}

// ============================================================================
// 4. Standalone output-side causal grouped conv + residual add (PDL-chained)
// ============================================================================
template <int Threads>
__global__ __launch_bounds__(Threads) void conv_finish_residual_add_kernel(
    const __nv_bfloat16* __restrict__ branch_out, const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ finish_delta, __nv_bfloat16* __restrict__ residual,
    int hidden, int width) {
    const int col    = blockIdx.x;
    const int tid    = threadIdx.x;
    const int i      = col % width;
    const int groups = hidden >> 4;

    pdl::wait_for_dependencies();

    const auto* z_cur = branch_out + std::int64_t(col) * hidden;
    const auto* z_prv = i > 0 ? (branch_out + std::int64_t(col - 1) * hidden) : nullptr;
    const auto* fd    = finish_delta + std::int64_t(col) * (2 * groups);
    auto* res         = residual + std::int64_t(col) * hidden;

    const int vecs = hidden >> 3;
    for (int v = tid; v < vecs; v += Threads) {
        const int g    = v >> 1;
        const int h0   = v << 3;
        const float d0 = __bfloat162float(fd[g]);
        const float d1 = i > 0 ? __bfloat162float(fd[groups + g]) : 0.0f;

        const uint4 raw_zc = reinterpret_cast<const uint4*>(z_cur)[v];
        const uint4 raw_r  = reinterpret_cast<const uint4*>(res)[v];
        const uint4 raw_b0 = reinterpret_cast<const uint4*>(base_kernel + 2 * hidden + h0)[0];
        const auto pzc     = load_vec<Bf16x8Pack>(&raw_zc);
        const auto pr      = load_vec<Bf16x8Pack>(&raw_r);
        const auto pb0     = load_vec<Bf16x8Pack>(&raw_b0);

        Bf16x8Pack out{};
        if (i > 0) {
            const uint4 raw_zp = reinterpret_cast<const uint4*>(z_prv)[v];
            const uint4 raw_b1 = reinterpret_cast<const uint4*>(base_kernel + 3 * hidden + h0)[0];
            const auto pzp     = load_vec<Bf16x8Pack>(&raw_zp);
            const auto pb1     = load_vec<Bf16x8Pack>(&raw_b1);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 zc = __bfloat1622float2(pzc.pair[k]);
                const float2 zp = __bfloat1622float2(pzp.pair[k]);
                const float2 r  = __bfloat1622float2(pr.pair[k]);
                const float2 b0 = __bfloat1622float2(pb0.pair[k]);
                const float2 b1 = __bfloat1622float2(pb1.pair[k]);
                const float y0  = fmaf(b1.x + d1, zp.x, fmaf(b0.x + d0, zc.x, r.x));
                const float y1  = fmaf(b1.y + d1, zp.y, fmaf(b0.y + d0, zc.y, r.y));
                out.pair[k]     = __floats2bfloat162_rn(y0, y1);
            }
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 zc = __bfloat1622float2(pzc.pair[k]);
                const float2 r  = __bfloat1622float2(pr.pair[k]);
                const float2 b0 = __bfloat1622float2(pb0.pair[k]);
                out.pair[k] =
                    __floats2bfloat162_rn(fmaf(b0.x + d0, zc.x, r.x), fmaf(b0.y + d0, zc.y, r.y));
            }
        }
        reinterpret_cast<uint4*>(res)[v] = load_vec<uint4>(&out);
    }
    if (tid == 0) pdl::trigger_dependents();
}

// ============================================================================
// 5. FUSED REGISTER-TO-REGISTER linear_conv_finish_residual_add!
//    - Sliced-K variant (KWarps=8) for B=1..2 -> 1,024+ active warps across 188 SMs!
//    - Wide-Batch variant (RowWarps=4, zero K-barriers) for B>=3!
// ============================================================================
template <int ColTiles>
__device__ __forceinline__ void emit_fused_conv_finish(
    const float (&acc)[ColTiles][4], int row_base, int hidden, int col_off, int width,
    const __nv_bfloat16* __restrict__ base_kernel, const __nv_bfloat16* __restrict__ finish_delta,
    __nv_bfloat16* __restrict__ residual) {
    const int lane   = threadIdx.x & 31;
    const int gid    = lane >> 2;
    const int t      = lane & 3;
    const int r0     = row_base + gid;
    const int r1     = r0 + 8;
    const int g      = row_base >> 4;
    const int groups = hidden >> 4;

    const float b0_r0 = __bfloat162float(__ldg(base_kernel + 2 * hidden + r0));
    const float b1_r0 = __bfloat162float(__ldg(base_kernel + 3 * hidden + r0));
    const float b0_r1 = __bfloat162float(__ldg(base_kernel + 2 * hidden + r1));
    const float b1_r1 = __bfloat162float(__ldg(base_kernel + 3 * hidden + r1));

    const auto apply_and_store = [&](int w_idx, float z_cur, float z_prv, int r, float b0,
                                     float b1) {
        if (w_idx >= width) return;
        const std::int64_t gcol = std::int64_t(col_off + w_idx);
        const auto* fd          = finish_delta + gcol * (2 * groups);
        const float d0          = __bfloat162float(__ldg(fd + g));
        const float r_in        = __bfloat162float(residual[gcol * hidden + r]);
        float val               = fmaf(b0 + d0, z_cur, r_in);
        if (w_idx > 0) {
            const float d1 = __bfloat162float(__ldg(fd + groups + g));
            val            = fmaf(b1 + d1, z_prv, val);
        }
        residual[gcol * hidden + r] = __float2bfloat16_rn(val);
    };

    {
        const int src_lane_prv = gid * 4 + (t > 0 ? t - 1 : 0);
        const float prev_r0_c0 = __shfl_sync(kFullWarpMask, acc[0][1], src_lane_prv);
        const float prev_r1_c0 = __shfl_sync(kFullWarpMask, acc[0][3], src_lane_prv);

        const int w0 = 2 * t;
        const int w1 = w0 + 1;
        apply_and_store(w0, acc[0][0], prev_r0_c0, r0, b0_r0, b1_r0);
        apply_and_store(w1, acc[0][1], acc[0][0], r0, b0_r0, b1_r0);
        apply_and_store(w0, acc[0][2], prev_r1_c0, r1, b0_r1, b1_r1);
        apply_and_store(w1, acc[0][3], acc[0][2], r1, b0_r1, b1_r1);
    }

    if constexpr (ColTiles == 2) {
        const int lane_col7    = gid * 4 + 3;
        const float col7_r0    = __shfl_sync(kFullWarpMask, acc[0][1], lane_col7);
        const float col7_r1    = __shfl_sync(kFullWarpMask, acc[0][3], lane_col7);
        const int src_lane_prv = gid * 4 + (t > 0 ? t - 1 : 0);
        const float intra_r0   = __shfl_sync(kFullWarpMask, acc[1][1], src_lane_prv);
        const float intra_r1   = __shfl_sync(kFullWarpMask, acc[1][3], src_lane_prv);
        const float prev_r0_c0 = t == 0 ? col7_r0 : intra_r0;
        const float prev_r1_c0 = t == 0 ? col7_r1 : intra_r1;

        const int w0 = 8 + 2 * t;
        const int w1 = w0 + 1;
        apply_and_store(w0, acc[1][0], prev_r0_c0, r0, b0_r0, b1_r0);
        apply_and_store(w1, acc[1][1], acc[1][0], r0, b0_r0, b1_r0);
        apply_and_store(w0, acc[1][2], prev_r1_c0, r1, b0_r1, b1_r1);
        apply_and_store(w1, acc[1][3], acc[1][2], r1, b0_r1, b1_r1);
    }
}

template <WeightKind Kind, int KWarps, int ColTiles>
__global__ __launch_bounds__(KWarps * 32) void fused_linear_conv_finish_sliced_k_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ qdata,
    const void* __restrict__ scales, const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ finish_delta, __nv_bfloat16* __restrict__ residual,
    int hidden, int cols_k, int width) {
    __shared__ float smem_red[KWarps][ColTiles][32][4];

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int row_base = blockIdx.x * 16;
    const int batch_b  = blockIdx.y;
    const int col_off  = batch_b * width;

    pdl::wait_for_dependencies();

    int k_begin = 0, k_end = 0;
    compute_warp_k_slice(cols_k, warp, KWarps, k_begin, k_end);

    WarpMmaDirect<Kind, ColTiles> mma;
    mma.zero();
    if (row_base < hidden) {
        run_k_slice(mma, qdata, scales, row_base, hidden, k_begin, k_end, cols_k, x, col_off,
                    col_off + width);
    }
    reduce_sliced_k<KWarps, ColTiles>(mma.acc, smem_red, warp, lane);

    if (warp == 0 && row_base < hidden) {
        mma.apply_row_scales(scales, row_base, hidden);
        emit_fused_conv_finish<ColTiles>(mma.acc, row_base, hidden, col_off, width, base_kernel,
                                         finish_delta, residual);
    }
    if (tid == 0) pdl::trigger_dependents();
}

template <WeightKind Kind, int RowWarps, int ColTiles>
__global__ __launch_bounds__(RowWarps * 32) void fused_linear_conv_finish_wide_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ qdata,
    const void* __restrict__ scales, const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ finish_delta, __nv_bfloat16* __restrict__ residual,
    int hidden, int cols_k, int width) {
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int row_base = (blockIdx.x * RowWarps + warp) * 16;
    const int batch_b  = blockIdx.y;
    const int col_off  = batch_b * width;

    pdl::wait_for_dependencies();

    if (row_base < hidden) {
        WarpMmaDirect<Kind, ColTiles> mma;
        mma.zero();
        run_k_slice(mma, qdata, scales, row_base, hidden, 0, cols_k, cols_k, x, col_off,
                    col_off + width);
        mma.apply_row_scales(scales, row_base, hidden);
        emit_fused_conv_finish<ColTiles>(mma.acc, row_base, hidden, col_off, width, base_kernel,
                                         finish_delta, residual);
    }
    if (tid == 0) pdl::trigger_dependents();
}

template <WeightKind Kind, int KWarps, int BatchPerCta>
__global__ __launch_bounds__(KWarps * 32) void fused_linear_conv_finish_multibatch_w8_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ qdata,
    const void* __restrict__ scales, const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ finish_delta, __nv_bfloat16* __restrict__ residual,
    int hidden, int cols_k, int batch) {
    __shared__ float smem_red[KWarps][BatchPerCta][32][4];

    const int tid         = threadIdx.x;
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int row_base    = blockIdx.x * 16;
    const int batch_base  = blockIdx.y * BatchPerCta;
    const int col_base    = batch_base * 8;
    const int total_toks  = batch * 8;

    pdl::wait_for_dependencies();

    int k_begin = 0, k_end = 0;
    compute_warp_k_slice(cols_k, warp, KWarps, k_begin, k_end);

    WarpMmaDirect<Kind, BatchPerCta> mma;
    mma.zero();
    if (row_base < hidden) {
        run_k_slice(mma, qdata, scales, row_base, hidden, k_begin, k_end, cols_k, x, col_base,
                    total_toks);
    }
    reduce_sliced_k<KWarps, BatchPerCta>(mma.acc, smem_red, warp, lane);

    if (warp == 0 && row_base < hidden) {
        mma.apply_row_scales(scales, row_base, hidden);
        const int gid          = lane >> 2;
        const int t            = lane & 3;
        const int r0           = row_base + gid;
        const int r1           = r0 + 8;
        const int g            = row_base >> 4;
        const int groups       = hidden >> 4;
        const int src_lane_prv = gid * 4 + (t > 0 ? t - 1 : 0);

        const float b0_r0 = __bfloat162float(__ldg(base_kernel + 2 * hidden + r0));
        const float b1_r0 = __bfloat162float(__ldg(base_kernel + 3 * hidden + r0));
        const float b0_r1 = __bfloat162float(__ldg(base_kernel + 2 * hidden + r1));
        const float b1_r1 = __bfloat162float(__ldg(base_kernel + 3 * hidden + r1));

#pragma unroll
        for (int b_local = 0; b_local < BatchPerCta; ++b_local) {
            const int batch_b = batch_base + b_local;
            if (batch_b < batch) {
                const float prev_r0_c0 =
                    __shfl_sync(kFullWarpMask, mma.acc[b_local][1], src_lane_prv);
                const float prev_r1_c0 =
                    __shfl_sync(kFullWarpMask, mma.acc[b_local][3], src_lane_prv);
                const int col_off = batch_b * 8;
                const int w0      = 2 * t;
                const int w1      = w0 + 1;

                const auto apply_one = [&](int w_idx, float z_cur, float z_prv, int r, float b0,
                                           float b1) {
                    const std::int64_t gcol = std::int64_t(col_off + w_idx);
                    const auto* fd          = finish_delta + gcol * (2 * groups);
                    const float d0          = __bfloat162float(__ldg(fd + g));
                    const float r_in        = __bfloat162float(residual[gcol * hidden + r]);
                    float val               = fmaf(b0 + d0, z_cur, r_in);
                    if (w_idx > 0) {
                        const float d1 = __bfloat162float(__ldg(fd + groups + g));
                        val            = fmaf(b1 + d1, z_prv, val);
                    }
                    residual[gcol * hidden + r] = __float2bfloat16_rn(val);
                };

                apply_one(w0, mma.acc[b_local][0], prev_r0_c0, r0, b0_r0, b1_r0);
                apply_one(w1, mma.acc[b_local][1], mma.acc[b_local][0], r0, b0_r0, b1_r0);
                apply_one(w0, mma.acc[b_local][2], prev_r1_c0, r1, b0_r1, b1_r1);
                apply_one(w1, mma.acc[b_local][3], mma.acc[b_local][2], r1, b0_r1, b1_r1);
            }
        }
    }
    if (tid == 0) pdl::trigger_dependents();
}

// 256-CTA Blackwell 2-CTA DSMEM Cluster Split-K fused conv_finish + residual add for W=8 & W=4.
// Keeps exact 1x weight reads across B=1..8 (including Adaptive W=4!) while doubling CTA grid
// from 128 -> 256 to saturate 188-SM PRO 6000 and 170-SM RTX 5090 with zero global workspace.
template <WeightKind Kind, int KWarps, int ColTiles, int Width, int Cluster>
__global__ __launch_bounds__(KWarps * 32) void fused_linear_conv_finish_cluster_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ qdata,
    const void* __restrict__ scales, const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ finish_delta, __nv_bfloat16* __restrict__ residual,
    int hidden, int cols_k, int batch) {
    static_assert(Width == 8 || Width == 4);
    static_assert(Cluster == 2);
    constexpr int kBatchesPerTile = (Width == 4) ? 2 : 1;
    constexpr int kBatchesPerCta  = ColTiles * kBatchesPerTile;

    __shared__ __align__(16) float smem_red[KWarps][ColTiles][32][4];

    const int tid        = threadIdx.x;
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const auto cluster   = cooperative_groups::this_cluster();
    const int rank       = static_cast<int>(cluster.block_rank());
    const int row_base   = (static_cast<int>(blockIdx.x) / Cluster) * 16;
    const int batch_base = static_cast<int>(blockIdx.y) * kBatchesPerCta;
    const int col_base   = batch_base * Width;
    const int total_toks = batch * Width;

    int k_begin = 0, k_end = 0;
    compute_warp_k_slice(cols_k, rank * KWarps + warp, Cluster * KWarps, k_begin, k_end);

    WarpMmaDirect<Kind, ColTiles> mma;
    mma.zero();
    if (row_base < hidden) {
        run_k_slice(mma, qdata, scales, row_base, hidden, k_begin, k_end, cols_k, x, col_base,
                    total_toks);
    }

#pragma unroll
    for (int c = 0; c < ColTiles; ++c) {
        smem_red[warp][c][lane][0] = mma.acc[c][0];
        smem_red[warp][c][lane][1] = mma.acc[c][1];
        smem_red[warp][c][lane][2] = mma.acc[c][2];
        smem_red[warp][c][lane][3] = mma.acc[c][3];
    }
    __syncthreads();

    // Local CTA reduction across KWarps into smem_red[0][c][lane][0..3] (parallel across warps).
    for (int c = warp; c < ColTiles; c += KWarps) {
        float v0 = smem_red[0][c][lane][0];
        float v1 = smem_red[0][c][lane][1];
        float v2 = smem_red[0][c][lane][2];
        float v3 = smem_red[0][c][lane][3];
#pragma unroll
        for (int w = 1; w < KWarps; ++w) {
            v0 += smem_red[w][c][lane][0];
            v1 += smem_red[w][c][lane][1];
            v2 += smem_red[w][c][lane][2];
            v3 += smem_red[w][c][lane][3];
        }
        smem_red[0][c][lane][0] = v0;
        smem_red[0][c][lane][1] = v1;
        smem_red[0][c][lane][2] = v2;
        smem_red[0][c][lane][3] = v3;
    }
    __syncthreads();
    cluster.sync();

    const int work_idx = warp * Cluster + rank;
    if (work_idx < ColTiles && row_base < hidden) {
        const int gid          = lane >> 2;
        const int t            = lane & 3;
        const int r0           = row_base + gid;
        const int r1           = r0 + 8;
        const int g            = row_base >> 4;
        const int groups       = hidden >> 4;
        const int src_lane_prv = gid * 4 + (t > 0 ? t - 1 : 0);

        float s0 = 1.0f, s1 = 1.0f;
        if constexpr (Kind == WeightKind::Fp8RowBf16) {
            const auto* sc = static_cast<const __nv_bfloat16*>(scales);
            if (r0 < hidden) s0 = __bfloat162float(__ldg(sc + r0));
            if (r1 < hidden) s1 = __bfloat162float(__ldg(sc + r1));
        } else if constexpr (Kind == WeightKind::Fp8RowFp32) {
            const auto* sc = static_cast<const float*>(scales);
            if (r0 < hidden) s0 = __ldg(sc + r0);
            if (r1 < hidden) s1 = __ldg(sc + r1);
        }

        const float b0_r0 = __bfloat162float(__ldg(base_kernel + 2 * hidden + r0));
        const float b1_r0 = __bfloat162float(__ldg(base_kernel + 3 * hidden + r0));
        const float b0_r1 = __bfloat162float(__ldg(base_kernel + 2 * hidden + r1));
        const float b1_r1 = __bfloat162float(__ldg(base_kernel + 3 * hidden + r1));
        const float* peer = cluster.map_shared_rank(&smem_red[0][0][0][0], rank ^ 1);

        for (int c = work_idx; c < ColTiles; c += Cluster * KWarps) {
            const int peer_off = (c * 32 + lane) * 4;
            const float v0     = (smem_red[0][c][lane][0] + peer[peer_off + 0]) * s0;
            const float v1     = (smem_red[0][c][lane][1] + peer[peer_off + 1]) * s0;
            const float v2     = (smem_red[0][c][lane][2] + peer[peer_off + 2]) * s1;
            const float v3     = (smem_red[0][c][lane][3] + peer[peer_off + 3]) * s1;

            const float prev_r0_c0 = __shfl_sync(kFullWarpMask, v1, src_lane_prv);
            const float prev_r1_c0 = __shfl_sync(kFullWarpMask, v3, src_lane_prv);

            const int batch_b = (Width == 4) ? (batch_base + c * 2 + (t >> 1)) : (batch_base + c);
            if (batch_b < batch) {
                const int col_off = batch_b * Width;
                const int w0      = (Width == 4) ? ((2 * t) & 3) : (2 * t);
                const int w1      = w0 + 1;

                const auto apply_one = [&](int w_idx, float z_cur, float z_prv, int r, float b0,
                                           float b1) {
                    const std::int64_t gcol = std::int64_t(col_off + w_idx);
                    const auto* fd          = finish_delta + gcol * (2 * groups);
                    const float d0          = __bfloat162float(__ldg(fd + g));
                    const float r_in        = __bfloat162float(residual[gcol * hidden + r]);
                    float val               = fmaf(b0 + d0, z_cur, r_in);
                    if (w_idx > 0) {
                        const float d1 = __bfloat162float(__ldg(fd + groups + g));
                        val            = fmaf(b1 + d1, z_prv, val);
                    }
                    residual[gcol * hidden + r] = __float2bfloat16_rn(val);
                };

                apply_one(w0, v0, prev_r0_c0, r0, b0_r0, b1_r0);
                apply_one(w1, v1, v0, r0, b0_r0, b1_r0);
                apply_one(w0, v2, prev_r1_c0, r1, b0_r1, b1_r1);
                apply_one(w1, v3, v2, r1, b0_r1, b1_r1);
            }
        }
    }
    cluster.sync();
    if (tid == 0) pdl::trigger_dependents();
}

// ============================================================================
// 6. Fused rmsnorm_pack_tail (skips anchor w=0, norms & packs w=1..W-1)
// ============================================================================
template <int Threads>
__global__ __launch_bounds__(Threads) void rmsnorm_pack_tail_kernel(
    const __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ output, int hidden, int width, float eps) {
    const int steps   = width - 1;
    const int out_col = blockIdx.x;
    const int b       = out_col / steps;
    const int s       = out_col % steps;
    const int in_col  = b * width + (s + 1);
    const int tid     = threadIdx.x;

    pdl::wait_for_dependencies();

    const auto* x = residual + std::int64_t(in_col) * hidden;
    auto* y       = output + std::int64_t(out_col) * hidden;

    const int vecs = hidden >> 3;
    float sum_sq   = 0.0f;
    for (int v = tid; v < vecs; v += Threads) {
        const uint4 raw = reinterpret_cast<const uint4*>(x)[v];
        const auto pack = load_vec<Bf16x8Pack>(&raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(pack.pair[i]);
            sum_sq         = fmaf(f.x, f.x, sum_sq);
            sum_sq         = fmaf(f.y, f.y, sum_sq);
        }
    }
    __shared__ float smem_sums[Threads / 32];
    __shared__ float smem_inv_rms;
    const float total_sq = block_reduce_sum<Threads>(sum_sq, smem_sums);
    if (tid == 0) smem_inv_rms = rsqrtf(total_sq / float(hidden) + eps);
    __syncthreads();
    const float inv_rms = smem_inv_rms;

    for (int v = tid; v < vecs; v += Threads) {
        const uint4 raw_x = reinterpret_cast<const uint4*>(x)[v];
        const uint4 raw_w = reinterpret_cast<const uint4*>(norm_weight)[v];
        const auto px     = load_vec<Bf16x8Pack>(&raw_x);
        const auto pw     = load_vec<Bf16x8Pack>(&raw_w);
        Bf16x8Pack out{};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fx = __bfloat1622float2(px.pair[i]);
            const float2 fw = __bfloat1622float2(pw.pair[i]);
            out.pair[i]     = __floats2bfloat162_rn(fx.x * inv_rms * fw.x, fx.y * inv_rms * fw.y);
        }
        reinterpret_cast<uint4*>(y)[v] = load_vec<uint4>(&out);
    }
    if (tid == 0) pdl::trigger_dependents();
}

// ============================================================================
// 7. Fused QKV 3-way split projection (Zero-Barrier Sliced-K + Wide Direct MMA)
// ============================================================================
template <WeightKind Kind, int KWarps, int ColTiles>
__global__ __launch_bounds__(KWarps * 32) void mma_qkv_split_sliced_k_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ qdata,
    const void* __restrict__ scales, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ v_out, int q_rows, int k_rows,
    int v_rows, int cols_k, int tokens) {
    __shared__ float smem_red[KWarps][ColTiles][32][4];

    const int tid        = threadIdx.x;
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int row_base   = blockIdx.x * 16;
    const int col_base   = blockIdx.y * (ColTiles * 8);
    const int total_rows = q_rows + k_rows + v_rows;

    pdl::wait_for_dependencies();

    int k_begin = 0, k_end = 0;
    compute_warp_k_slice(cols_k, warp, KWarps, k_begin, k_end);

    WarpMmaDirect<Kind, ColTiles> mma;
    mma.zero();
    if (row_base < total_rows) {
        run_k_slice(mma, qdata, scales, row_base, total_rows, k_begin, k_end, cols_k, x, col_base,
                    tokens);
    }
    reduce_sliced_k<KWarps, ColTiles>(mma.acc, smem_red, warp, lane);

    if (warp == 0 && row_base < total_rows) {
        mma.apply_row_scales(scales, row_base, total_rows);
        const int gid = lane >> 2;
        const int t   = lane & 3;
        const auto store_split = [&](int r, int col, float val) {
            if (r >= total_rows || col >= tokens) return;
            const __nv_bfloat16 bf = __float2bfloat16_rn(val);
            if (r < q_rows) {
                q_out[std::int64_t(col) * q_rows + r] = bf;
            } else if (r < q_rows + k_rows) {
                k_out[std::int64_t(col) * k_rows + (r - q_rows)] = bf;
            } else {
                v_out[std::int64_t(col) * v_rows + (r - q_rows - k_rows)] = bf;
            }
        };
        const int r0 = row_base + gid;
        const int r1 = r0 + 8;
#pragma unroll
        for (int c = 0; c < ColTiles; ++c) {
            const int c0 = col_base + c * 8 + 2 * t;
            const int c1 = c0 + 1;
            store_split(r0, c0, mma.acc[c][0]);
            store_split(r0, c1, mma.acc[c][1]);
            store_split(r1, c0, mma.acc[c][2]);
            store_split(r1, c1, mma.acc[c][3]);
        }
    }
    if (tid == 0) pdl::trigger_dependents();
}

template <WeightKind Kind, int RowWarps, int ColTiles>
__global__ __launch_bounds__(RowWarps * 32) void mma_qkv_split_wide_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ qdata,
    const void* __restrict__ scales, __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ v_out, int q_rows, int k_rows,
    int v_rows, int cols_k, int tokens) {
    const int tid        = threadIdx.x;
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int row_base   = (blockIdx.x * RowWarps + warp) * 16;
    const int col_base   = blockIdx.y * (ColTiles * 8);
    const int total_rows = q_rows + k_rows + v_rows;

    pdl::wait_for_dependencies();

    if (row_base < total_rows) {
        WarpMmaDirect<Kind, ColTiles> mma;
        mma.zero();
        run_k_slice(mma, qdata, scales, row_base, total_rows, 0, cols_k, cols_k, x, col_base,
                    tokens);
        mma.apply_row_scales(scales, row_base, total_rows);

        const int gid = lane >> 2;
        const int t   = lane & 3;
        const auto store_split = [&](int r, int col, float val) {
            if (r >= total_rows || col >= tokens) return;
            const __nv_bfloat16 bf = __float2bfloat16_rn(val);
            if (r < q_rows) {
                q_out[std::int64_t(col) * q_rows + r] = bf;
            } else if (r < q_rows + k_rows) {
                k_out[std::int64_t(col) * k_rows + (r - q_rows)] = bf;
            } else {
                v_out[std::int64_t(col) * v_rows + (r - q_rows - k_rows)] = bf;
            }
        };
        const int r0 = row_base + gid;
        const int r1 = r0 + 8;
#pragma unroll
        for (int c = 0; c < ColTiles; ++c) {
            const int c0 = col_base + c * 8 + 2 * t;
            const int c1 = c0 + 1;
            store_split(r0, c0, mma.acc[c][0]);
            store_split(r0, c1, mma.acc[c][1]);
            store_split(r1, c0, mma.acc[c][2]);
            store_split(r1, c1, mma.acc[c][3]);
        }
    }
    if (tid == 0) pdl::trigger_dependents();
}

// ============================================================================
// 8. Fused Gate/Up SwiGLU projection (Zero-Barrier Sliced-K + Wide Direct MMA)
// ============================================================================
template <WeightKind Kind, int KWarps, int ColTiles>
__global__ __launch_bounds__(KWarps * 32) void mma_swiglu_sliced_k_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ qdata,
    const void* __restrict__ scales, __nv_bfloat16* __restrict__ out, int inter_rows, int cols_k,
    int tokens) {
    __shared__ float smem_red[KWarps][ColTiles][32][4];

    const int tid        = threadIdx.x;
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int row_base   = blockIdx.x * 16;
    const int col_base   = blockIdx.y * (ColTiles * 8);
    const int total_rows = 2 * inter_rows;

    pdl::wait_for_dependencies();

    int k_begin = 0, k_end = 0;
    compute_warp_k_slice(cols_k, warp, KWarps, k_begin, k_end);

    WarpMmaDirect<Kind, ColTiles> gate_mma;
    WarpMmaDirect<Kind, ColTiles> up_mma;
    gate_mma.zero();
    up_mma.zero();

    if (row_base < inter_rows) {
        int k = k_begin;
        for (; k + 64 <= k_end; k += 64) {
            gate_mma.step64(qdata, scales, row_base, total_rows, k, cols_k, x, col_base, tokens);
            up_mma.step64(qdata, scales, inter_rows + row_base, total_rows, k, cols_k, x, col_base,
                          tokens);
        }
        if (k + 32 <= k_end) {
            gate_mma.step32(qdata, scales, row_base, total_rows, k, cols_k, x, col_base, tokens);
            up_mma.step32(qdata, scales, inter_rows + row_base, total_rows, k, cols_k, x, col_base,
                          tokens);
        }
    }
    reduce_sliced_k<KWarps, ColTiles>(gate_mma.acc, smem_red, warp, lane);
    if constexpr (KWarps > 1) __syncthreads();
    reduce_sliced_k<KWarps, ColTiles>(up_mma.acc, smem_red, warp, lane);

    if (warp == 0 && row_base < inter_rows) {
        gate_mma.apply_row_scales(scales, row_base, total_rows);
        up_mma.apply_row_scales(scales, inter_rows + row_base, total_rows);
        const int gid       = lane >> 2;
        const int t         = lane & 3;
        const int r0        = row_base + gid;
        const int r1        = r0 + 8;
        const auto silu_mul = [](float g, float u) -> __nv_bfloat16 {
            return __float2bfloat16_rn((g / (1.0f + __expf(-g))) * u);
        };
#pragma unroll
        for (int c = 0; c < ColTiles; ++c) {
            const int c0 = col_base + c * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (r0 < inter_rows) {
                if (c0 < tokens)
                    out[std::int64_t(c0) * inter_rows + r0] =
                        silu_mul(gate_mma.acc[c][0], up_mma.acc[c][0]);
                if (c1 < tokens)
                    out[std::int64_t(c1) * inter_rows + r0] =
                        silu_mul(gate_mma.acc[c][1], up_mma.acc[c][1]);
            }
            if (r1 < inter_rows) {
                if (c0 < tokens)
                    out[std::int64_t(c0) * inter_rows + r1] =
                        silu_mul(gate_mma.acc[c][2], up_mma.acc[c][2]);
                if (c1 < tokens)
                    out[std::int64_t(c1) * inter_rows + r1] =
                        silu_mul(gate_mma.acc[c][3], up_mma.acc[c][3]);
            }
        }
    }
    if (tid == 0) pdl::trigger_dependents();
}

// 8-warp gate/up split SwiGLU for wide token blocks (ColTiles=4..8):
// Warps 0..KWarps-1 compute gate, warps KWarps..2*KWarps-1 compute up -> halves accumulator
// registers (64 -> 32 FP32 regs/thread), keeps exact 1x weight read, and reduces/writes all
// ColTiles in parallel with a single CTA barrier.
template <WeightKind Kind, int KWarps, int ColTiles>
__global__ __launch_bounds__(2 * KWarps * 32) void mma_swiglu_split_warps_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ qdata,
    const void* __restrict__ scales, __nv_bfloat16* __restrict__ out, int inter_rows, int cols_k,
    int tokens) {
    static_assert(ColTiles <= 2 * KWarps);
    __shared__ float smem_red[2][KWarps][ColTiles][32][4];

    const int tid        = threadIdx.x;
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int is_up      = warp >= KWarps ? 1 : 0;
    const int kw         = warp - (is_up ? KWarps : 0);
    const int row_base   = blockIdx.x * 16;
    const int col_base   = blockIdx.y * (ColTiles * 8);
    const int total_rows = 2 * inter_rows;

    pdl::wait_for_dependencies();

    int k_begin = 0, k_end = 0;
    compute_warp_k_slice(cols_k, kw, KWarps, k_begin, k_end);

    WarpMmaDirect<Kind, ColTiles> mma;
    mma.zero();
    if (row_base < inter_rows) {
        const int target_row = is_up ? (inter_rows + row_base) : row_base;
        run_k_slice(mma, qdata, scales, target_row, total_rows, k_begin, k_end, cols_k, x, col_base,
                    tokens);
    }

#pragma unroll
    for (int c = 0; c < ColTiles; ++c) {
        smem_red[is_up][kw][c][lane][0] = mma.acc[c][0];
        smem_red[is_up][kw][c][lane][1] = mma.acc[c][1];
        smem_red[is_up][kw][c][lane][2] = mma.acc[c][2];
        smem_red[is_up][kw][c][lane][3] = mma.acc[c][3];
    }
    __syncthreads();

    if (warp < ColTiles && row_base < inter_rows) {
        const int c   = warp;
        const int gid = lane >> 2;
        const int t   = lane & 3;
        const int r0  = row_base + gid;
        const int r1  = r0 + 8;

        float g0 = smem_red[0][0][c][lane][0], g1 = smem_red[0][0][c][lane][1];
        float g2 = smem_red[0][0][c][lane][2], g3 = smem_red[0][0][c][lane][3];
        float u0 = smem_red[1][0][c][lane][0], u1 = smem_red[1][0][c][lane][1];
        float u2 = smem_red[1][0][c][lane][2], u3 = smem_red[1][0][c][lane][3];
#pragma unroll
        for (int w = 1; w < KWarps; ++w) {
            g0 += smem_red[0][w][c][lane][0];
            g1 += smem_red[0][w][c][lane][1];
            g2 += smem_red[0][w][c][lane][2];
            g3 += smem_red[0][w][c][lane][3];
            u0 += smem_red[1][w][c][lane][0];
            u1 += smem_red[1][w][c][lane][1];
            u2 += smem_red[1][w][c][lane][2];
            u3 += smem_red[1][w][c][lane][3];
        }

        if constexpr (Kind == WeightKind::Fp8RowBf16 || Kind == WeightKind::Fp8RowFp32) {
            float gs0 = 1.0f, gs1 = 1.0f, us0 = 1.0f, us1 = 1.0f;
            if constexpr (Kind == WeightKind::Fp8RowBf16) {
                const auto* sc = static_cast<const __nv_bfloat16*>(scales);
                if (r0 < inter_rows) {
                    gs0 = __bfloat162float(__ldg(sc + r0));
                    us0 = __bfloat162float(__ldg(sc + inter_rows + r0));
                }
                if (r1 < inter_rows) {
                    gs1 = __bfloat162float(__ldg(sc + r1));
                    us1 = __bfloat162float(__ldg(sc + inter_rows + r1));
                }
            } else {
                const auto* sc = static_cast<const float*>(scales);
                if (r0 < inter_rows) {
                    gs0 = __ldg(sc + r0);
                    us0 = __ldg(sc + inter_rows + r0);
                }
                if (r1 < inter_rows) {
                    gs1 = __ldg(sc + r1);
                    us1 = __ldg(sc + inter_rows + r1);
                }
            }
            g0 *= gs0;
            g1 *= gs0;
            g2 *= gs1;
            g3 *= gs1;
            u0 *= us0;
            u1 *= us0;
            u2 *= us1;
            u3 *= us1;
        }

        const auto silu_mul = [](float g, float u) -> __nv_bfloat16 {
            return __float2bfloat16_rn((g / (1.0f + __expf(-g))) * u);
        };
        const int c0 = col_base + c * 8 + 2 * t;
        const int c1 = c0 + 1;
        if (r0 < inter_rows) {
            if (c0 < tokens) out[std::int64_t(c0) * inter_rows + r0] = silu_mul(g0, u0);
            if (c1 < tokens) out[std::int64_t(c1) * inter_rows + r0] = silu_mul(g1, u1);
        }
        if (r1 < inter_rows) {
            if (c0 < tokens) out[std::int64_t(c0) * inter_rows + r1] = silu_mul(g2, u2);
            if (c1 < tokens) out[std::int64_t(c1) * inter_rows + r1] = silu_mul(g3, u3);
        }
    }
    if (tid == 0) pdl::trigger_dependents();
}

template <WeightKind Kind, int RowWarps, int ColTiles>
__global__ __launch_bounds__(RowWarps * 32) void mma_swiglu_wide_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ qdata,
    const void* __restrict__ scales, __nv_bfloat16* __restrict__ out, int inter_rows, int cols_k,
    int tokens) {
    const int tid        = threadIdx.x;
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int row_base   = (blockIdx.x * RowWarps + warp) * 16;
    const int col_base   = blockIdx.y * (ColTiles * 8);
    const int total_rows = 2 * inter_rows;

    pdl::wait_for_dependencies();

    if (row_base < inter_rows) {
        WarpMmaDirect<Kind, ColTiles> gate_mma;
        WarpMmaDirect<Kind, ColTiles> up_mma;
        gate_mma.zero();
        up_mma.zero();
        int k = 0;
        for (; k + 64 <= cols_k; k += 64) {
            gate_mma.step64(qdata, scales, row_base, total_rows, k, cols_k, x, col_base, tokens);
            up_mma.step64(qdata, scales, inter_rows + row_base, total_rows, k, cols_k, x, col_base,
                          tokens);
        }
        if (k + 32 <= cols_k) {
            gate_mma.step32(qdata, scales, row_base, total_rows, k, cols_k, x, col_base, tokens);
            up_mma.step32(qdata, scales, inter_rows + row_base, total_rows, k, cols_k, x, col_base,
                          tokens);
        }
        gate_mma.apply_row_scales(scales, row_base, total_rows);
        up_mma.apply_row_scales(scales, inter_rows + row_base, total_rows);

        const int gid       = lane >> 2;
        const int t         = lane & 3;
        const int r0        = row_base + gid;
        const int r1        = r0 + 8;
        const auto silu_mul = [](float g, float u) -> __nv_bfloat16 {
            return __float2bfloat16_rn((g / (1.0f + __expf(-g))) * u);
        };
#pragma unroll
        for (int c = 0; c < ColTiles; ++c) {
            const int c0 = col_base + c * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (r0 < inter_rows) {
                if (c0 < tokens)
                    out[std::int64_t(c0) * inter_rows + r0] =
                        silu_mul(gate_mma.acc[c][0], up_mma.acc[c][0]);
                if (c1 < tokens)
                    out[std::int64_t(c1) * inter_rows + r0] =
                        silu_mul(gate_mma.acc[c][1], up_mma.acc[c][1]);
            }
            if (r1 < inter_rows) {
                if (c0 < tokens)
                    out[std::int64_t(c0) * inter_rows + r1] =
                        silu_mul(gate_mma.acc[c][2], up_mma.acc[c][2]);
                if (c1 < tokens)
                    out[std::int64_t(c1) * inter_rows + r1] =
                        silu_mul(gate_mma.acc[c][3], up_mma.acc[c][3]);
            }
        }
    }
    if (tid == 0) pdl::trigger_dependents();
}

void validate_conv_dims(int hidden, int width, int batch, const char* op) {
    if (hidden <= 0 || (hidden % 32) != 0) {
        throw std::invalid_argument(std::string(op) + ": hidden must be a positive multiple of 32");
    }
    if (width < kMinBlockWidth || width > kMaxBlockWidth || batch <= 0) {
        throw std::invalid_argument(std::string(op) + ": width must be in [2,16] and batch > 0");
    }
}

template <WeightKind Kind, int KWarps, int ColTiles, bool DependentPdl>
void launch_mma_linear_sliced(const Tensor& x, const MatrixWeightView& w, Tensor& y,
                              cudaStream_t stream) {
    const int rows   = w.rows;
    const int cols_k = w.cols;
    const int tokens = x.ne[1];
    const dim3 grid((rows + 15) / 16, (tokens + ColTiles * 8 - 1) / (ColTiles * 8));
    const dim3 block(KWarps * 32);
    if constexpr (DependentPdl) {
        CUDA_CHECK(pdl::launch_dependent(
            {grid, block, 0, stream}, &mma_linear_sliced_k_kernel<Kind, KWarps, ColTiles, true>,
            static_cast<const __nv_bfloat16*>(x.data), w.qdata, w.scales,
            static_cast<__nv_bfloat16*>(y.data), rows, cols_k, tokens));
    } else {
        mma_linear_sliced_k_kernel<Kind, KWarps, ColTiles, false><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), w.qdata, w.scales,
            static_cast<__nv_bfloat16*>(y.data), rows, cols_k, tokens);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <WeightKind Kind, int RowWarps, int ColTiles, bool DependentPdl>
void launch_mma_linear_wide(const Tensor& x, const MatrixWeightView& w, Tensor& y,
                            cudaStream_t stream) {
    const int rows   = w.rows;
    const int cols_k = w.cols;
    const int tokens = x.ne[1];
    const dim3 grid((rows + RowWarps * 16 - 1) / (RowWarps * 16),
                    (tokens + ColTiles * 8 - 1) / (ColTiles * 8));
    const dim3 block(RowWarps * 32);
    if constexpr (DependentPdl) {
        CUDA_CHECK(pdl::launch_dependent(
            {grid, block, 0, stream}, &mma_linear_wide_kernel<Kind, RowWarps, ColTiles, true>,
            static_cast<const __nv_bfloat16*>(x.data), w.qdata, w.scales,
            static_cast<__nv_bfloat16*>(y.data), rows, cols_k, tokens));
    } else {
        mma_linear_wide_kernel<Kind, RowWarps, ColTiles, false><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), w.qdata, w.scales,
            static_cast<__nv_bfloat16*>(y.data), rows, cols_k, tokens);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <WeightKind Kind, bool DependentPdl>
void launch_mma_linear_dispatch(const Tensor& x, const MatrixWeightView& w, Tensor& y,
                                cudaStream_t stream) {
    const int rows   = w.rows;
    const int cols_k = w.cols;
    const int tokens = x.ne[1];
    if (tokens <= 8 && cols_k >= 512) {
        if (rows <= 512 || cols_k >= 4096)
            launch_mma_linear_sliced<Kind, 16, 1, DependentPdl>(x, w, y, stream);
        else
            launch_mma_linear_sliced<Kind, 8, 1, DependentPdl>(x, w, y, stream);
    } else if (tokens <= 16 && cols_k >= 512) {
        launch_mma_linear_sliced<Kind, 8, 2, DependentPdl>(x, w, y, stream);
    } else if (tokens <= 32 && cols_k >= 512) {
        launch_mma_linear_sliced<Kind, 8, 4, DependentPdl>(x, w, y, stream);
    } else if (tokens <= 64 && cols_k >= 512) {
        launch_mma_linear_sliced<Kind, 8, 8, DependentPdl>(x, w, y, stream);
    } else {
        launch_mma_linear_wide<Kind, 2, 8, DependentPdl>(x, w, y, stream);
    }
}

template <WeightKind Kind, int KWarps, int ColTiles>
void launch_conv_finish_sliced(const Tensor& x, const MatrixWeightView& w,
                               const Tensor& base_kernel, const Tensor& finish_delta,
                               Tensor& residual, int hidden, int input_rows, int width, int batch,
                               cudaStream_t stream) {
    const dim3 grid((hidden + 15) / 16, batch);
    CUDA_CHECK(pdl::launch_dependent(
        {grid, dim3(KWarps * 32), 0, stream},
        &fused_linear_conv_finish_sliced_k_kernel<Kind, KWarps, ColTiles>,
        static_cast<const __nv_bfloat16*>(x.data), w.qdata, w.scales,
        static_cast<const __nv_bfloat16*>(base_kernel.data),
        static_cast<const __nv_bfloat16*>(finish_delta.data),
        static_cast<__nv_bfloat16*>(residual.data), hidden, input_rows, width));
}

template <WeightKind Kind, int RowWarps, int ColTiles>
void launch_conv_finish_wide(const Tensor& x, const MatrixWeightView& w, const Tensor& base_kernel,
                             const Tensor& finish_delta, Tensor& residual, int hidden,
                             int input_rows, int width, int batch, cudaStream_t stream) {
    const dim3 grid((hidden + RowWarps * 16 - 1) / (RowWarps * 16), batch);
    CUDA_CHECK(pdl::launch_dependent(
        {grid, dim3(RowWarps * 32), 0, stream},
        &fused_linear_conv_finish_wide_kernel<Kind, RowWarps, ColTiles>,
        static_cast<const __nv_bfloat16*>(x.data), w.qdata, w.scales,
        static_cast<const __nv_bfloat16*>(base_kernel.data),
        static_cast<const __nv_bfloat16*>(finish_delta.data),
        static_cast<__nv_bfloat16*>(residual.data), hidden, input_rows, width));
}

template <WeightKind Kind, int KWarps, int BatchPerCta>
void launch_conv_finish_multibatch(const Tensor& x, const MatrixWeightView& w,
                                   const Tensor& base_kernel, const Tensor& finish_delta,
                                   Tensor& residual, int hidden, int input_rows, int batch,
                                   cudaStream_t stream) {
    const dim3 grid((hidden + 15) / 16, (batch + BatchPerCta - 1) / BatchPerCta);
    CUDA_CHECK(pdl::launch_dependent(
        {grid, dim3(KWarps * 32), 0, stream},
        &fused_linear_conv_finish_multibatch_w8_kernel<Kind, KWarps, BatchPerCta>,
        static_cast<const __nv_bfloat16*>(x.data), w.qdata, w.scales,
        static_cast<const __nv_bfloat16*>(base_kernel.data),
        static_cast<const __nv_bfloat16*>(finish_delta.data),
        static_cast<__nv_bfloat16*>(residual.data), hidden, input_rows, batch));
}

template <WeightKind Kind, int KWarps, int ColTiles, int Width, int Cluster>
void launch_conv_finish_cluster(const Tensor& x, const MatrixWeightView& w,
                                const Tensor& base_kernel, const Tensor& finish_delta,
                                Tensor& residual, int hidden, int input_rows, int batch,
                                cudaStream_t stream) {
    constexpr int kBatchesPerCta = ColTiles * ((Width == 4) ? 2 : 1);
    const dim3 grid(((hidden + 15) / 16) * Cluster, (batch + kBatchesPerCta - 1) / kBatchesPerCta,
                    1U);
    const dim3 block(KWarps * 32);
    cudaLaunchAttribute attrs[1]{};
    attrs[0].id               = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = Cluster;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    cudaLaunchConfig_t config{};
    config.gridDim          = grid;
    config.blockDim         = block;
    config.dynamicSmemBytes = 0;
    config.stream           = stream;
    config.attrs            = attrs;
    config.numAttrs         = 1;
    CUDA_CHECK(cudaLaunchKernelEx(
        &config, &fused_linear_conv_finish_cluster_kernel<Kind, KWarps, ColTiles, Width, Cluster>,
        static_cast<const __nv_bfloat16*>(x.data), w.qdata, w.scales,
        static_cast<const __nv_bfloat16*>(base_kernel.data),
        static_cast<const __nv_bfloat16*>(finish_delta.data),
        static_cast<__nv_bfloat16*>(residual.data), hidden, input_rows, batch));
}

template <WeightKind Kind>
void dispatch_linear_conv_finish(const Tensor& x, const MatrixWeightView& w,
                                 const Tensor& base_kernel, const Tensor& finish_delta,
                                 Tensor& residual, int hidden, int input_rows, int width, int batch,
                                 cudaStream_t stream) {
    const bool can_cluster = ((input_rows % 512) == 0) && batch <= 8;
    if (width == 8 && can_cluster) {
        if (batch == 1)
            launch_conv_finish_cluster<Kind, 4, 1, 8, 2>(x, w, base_kernel, finish_delta, residual,
                                                         hidden, input_rows, batch, stream);
        else if (batch <= 2)
            launch_conv_finish_cluster<Kind, 4, 2, 8, 2>(x, w, base_kernel, finish_delta, residual,
                                                         hidden, input_rows, batch, stream);
        else if (batch <= 4)
            launch_conv_finish_cluster<Kind, 4, 4, 8, 2>(x, w, base_kernel, finish_delta, residual,
                                                         hidden, input_rows, batch, stream);
        else
            launch_conv_finish_cluster<Kind, 4, 8, 8, 2>(x, w, base_kernel, finish_delta, residual,
                                                         hidden, input_rows, batch, stream);
    } else if (width == 4 && can_cluster) {
        if (batch <= 2)
            launch_conv_finish_cluster<Kind, 4, 1, 4, 2>(x, w, base_kernel, finish_delta, residual,
                                                         hidden, input_rows, batch, stream);
        else if (batch <= 4)
            launch_conv_finish_cluster<Kind, 4, 2, 4, 2>(x, w, base_kernel, finish_delta, residual,
                                                         hidden, input_rows, batch, stream);
        else
            launch_conv_finish_cluster<Kind, 4, 4, 4, 2>(x, w, base_kernel, finish_delta, residual,
                                                         hidden, input_rows, batch, stream);
    } else if (width == 8 && batch >= 2 && input_rows >= 512) {
        if (batch <= 4)
            launch_conv_finish_multibatch<Kind, 8, 4>(x, w, base_kernel, finish_delta, residual,
                                                      hidden, input_rows, batch, stream);
        else if (batch <= 8)
            launch_conv_finish_multibatch<Kind, 8, 8>(x, w, base_kernel, finish_delta, residual,
                                                      hidden, input_rows, batch, stream);
        else
            launch_conv_finish_multibatch<Kind, 4, 8>(x, w, base_kernel, finish_delta, residual,
                                                      hidden, input_rows, batch, stream);
    } else if (width <= 8) {
        if (batch == 1 && input_rows >= 2048)
            launch_conv_finish_sliced<Kind, 16, 1>(x, w, base_kernel, finish_delta, residual,
                                                   hidden, input_rows, width, batch, stream);
        else if (batch <= 2 && input_rows >= 512)
            launch_conv_finish_sliced<Kind, 8, 1>(x, w, base_kernel, finish_delta, residual, hidden,
                                                  input_rows, width, batch, stream);
        else
            launch_conv_finish_wide<Kind, 4, 1>(x, w, base_kernel, finish_delta, residual, hidden,
                                                input_rows, width, batch, stream);
    } else {
        if (batch <= 2 && input_rows >= 512)
            launch_conv_finish_sliced<Kind, 8, 2>(x, w, base_kernel, finish_delta, residual, hidden,
                                                  input_rows, width, batch, stream);
        else
            launch_conv_finish_wide<Kind, 4, 2>(x, w, base_kernel, finish_delta, residual, hidden,
                                                input_rows, width, batch, stream);
    }
}

template <WeightKind Kind, int KWarps, int ColTiles>
void launch_qkv_split_sliced(const Tensor& x, const MatrixWeightView& w, Tensor& q_out,
                             Tensor& k_out, Tensor& v_out, int q_rows, int k_rows, int v_rows,
                             int cols_k, int tokens, cudaStream_t stream) {
    const dim3 grid((w.rows + 15) / 16, (tokens + ColTiles * 8 - 1) / (ColTiles * 8));
    CUDA_CHECK(pdl::launch_dependent(
        {grid, dim3(KWarps * 32), 0, stream}, &mma_qkv_split_sliced_k_kernel<Kind, KWarps, ColTiles>,
        static_cast<const __nv_bfloat16*>(x.data), w.qdata, w.scales,
        static_cast<__nv_bfloat16*>(q_out.data), static_cast<__nv_bfloat16*>(k_out.data),
        static_cast<__nv_bfloat16*>(v_out.data), q_rows, k_rows, v_rows, cols_k, tokens));
}

template <WeightKind Kind, int RowWarps, int ColTiles>
void launch_qkv_split_wide(const Tensor& x, const MatrixWeightView& w, Tensor& q_out, Tensor& k_out,
                           Tensor& v_out, int q_rows, int k_rows, int v_rows, int cols_k,
                           int tokens, cudaStream_t stream) {
    const dim3 grid((w.rows + RowWarps * 16 - 1) / (RowWarps * 16),
                    (tokens + ColTiles * 8 - 1) / (ColTiles * 8));
    CUDA_CHECK(pdl::launch_dependent(
        {grid, dim3(RowWarps * 32), 0, stream}, &mma_qkv_split_wide_kernel<Kind, RowWarps, ColTiles>,
        static_cast<const __nv_bfloat16*>(x.data), w.qdata, w.scales,
        static_cast<__nv_bfloat16*>(q_out.data), static_cast<__nv_bfloat16*>(k_out.data),
        static_cast<__nv_bfloat16*>(v_out.data), q_rows, k_rows, v_rows, cols_k, tokens));
}

template <WeightKind Kind>
void dispatch_qkv_split(const Tensor& x, const MatrixWeightView& w, Tensor& q_out, Tensor& k_out,
                        Tensor& v_out, int q_rows, int k_rows, int v_rows, int cols_k, int tokens,
                        cudaStream_t stream) {
    if (tokens <= 8 && cols_k >= 512)
        launch_qkv_split_sliced<Kind, 8, 1>(x, w, q_out, k_out, v_out, q_rows, k_rows, v_rows,
                                            cols_k, tokens, stream);
    else if (tokens <= 16 && cols_k >= 512)
        launch_qkv_split_sliced<Kind, 8, 2>(x, w, q_out, k_out, v_out, q_rows, k_rows, v_rows,
                                            cols_k, tokens, stream);
    else if (tokens <= 32 && cols_k >= 512)
        launch_qkv_split_sliced<Kind, 8, 4>(x, w, q_out, k_out, v_out, q_rows, k_rows, v_rows,
                                            cols_k, tokens, stream);
    else if (tokens <= 64 && cols_k >= 512)
        launch_qkv_split_sliced<Kind, 8, 8>(x, w, q_out, k_out, v_out, q_rows, k_rows, v_rows,
                                            cols_k, tokens, stream);
    else
        launch_qkv_split_wide<Kind, 2, 8>(x, w, q_out, k_out, v_out, q_rows, k_rows, v_rows, cols_k,
                                          tokens, stream);
}

template <WeightKind Kind, int KWarps, int ColTiles>
void launch_swiglu_sliced(const Tensor& x, const MatrixWeightView& w, Tensor& output,
                          int inter_rows, int cols_k, int tokens, cudaStream_t stream) {
    const dim3 grid((inter_rows + 15) / 16, (tokens + ColTiles * 8 - 1) / (ColTiles * 8));
    CUDA_CHECK(pdl::launch_dependent(
        {grid, dim3(KWarps * 32), 0, stream}, &mma_swiglu_sliced_k_kernel<Kind, KWarps, ColTiles>,
        static_cast<const __nv_bfloat16*>(x.data), w.qdata, w.scales,
        static_cast<__nv_bfloat16*>(output.data), inter_rows, cols_k, tokens));
}

template <WeightKind Kind, int RowWarps, int ColTiles>
void launch_swiglu_wide(const Tensor& x, const MatrixWeightView& w, Tensor& output, int inter_rows,
                        int cols_k, int tokens, cudaStream_t stream) {
    const dim3 grid((inter_rows + RowWarps * 16 - 1) / (RowWarps * 16),
                    (tokens + ColTiles * 8 - 1) / (ColTiles * 8));
    CUDA_CHECK(pdl::launch_dependent(
        {grid, dim3(RowWarps * 32), 0, stream}, &mma_swiglu_wide_kernel<Kind, RowWarps, ColTiles>,
        static_cast<const __nv_bfloat16*>(x.data), w.qdata, w.scales,
        static_cast<__nv_bfloat16*>(output.data), inter_rows, cols_k, tokens));
}

template <WeightKind Kind, int KWarps, int ColTiles>
void launch_swiglu_split_warps(const Tensor& x, const MatrixWeightView& w, Tensor& output,
                               int inter_rows, int cols_k, int tokens, cudaStream_t stream) {
    const dim3 grid((inter_rows + 15) / 16, (tokens + ColTiles * 8 - 1) / (ColTiles * 8));
    CUDA_CHECK(pdl::launch_dependent(
        {grid, dim3(2 * KWarps * 32), 0, stream},
        &mma_swiglu_split_warps_kernel<Kind, KWarps, ColTiles>,
        static_cast<const __nv_bfloat16*>(x.data), w.qdata, w.scales,
        static_cast<__nv_bfloat16*>(output.data), inter_rows, cols_k, tokens));
}

template <WeightKind Kind>
void dispatch_swiglu(const Tensor& x, const MatrixWeightView& w, Tensor& output, int inter_rows,
                     int cols_k, int tokens, cudaStream_t stream) {
    // 6144 / 16 = 384 CTAs (~2.04 waves on 188 SMs); single weight pass for B<=8!
    if (tokens <= 8 && cols_k >= 512)
        launch_swiglu_sliced<Kind, 8, 1>(x, w, output, inter_rows, cols_k, tokens, stream);
    else if (tokens <= 16 && cols_k >= 512)
        launch_swiglu_sliced<Kind, 8, 2>(x, w, output, inter_rows, cols_k, tokens, stream);
    else if (tokens <= 32 && cols_k >= 512)
        launch_swiglu_split_warps<Kind, 4, 4>(x, w, output, inter_rows, cols_k, tokens, stream);
    else if (tokens <= 64 && cols_k >= 512)
        launch_swiglu_split_warps<Kind, 4, 8>(x, w, output, inter_rows, cols_k, tokens, stream);
    else
        launch_swiglu_wide<Kind, 2, 8>(x, w, output, inter_rows, cols_k, tokens, stream);
}

} // namespace

std::size_t rmsnorm_conv_prepare_workspace_capacity_bytes(std::int32_t hidden,
                                                          std::int32_t min_width,
                                                          std::int32_t max_width,
                                                          std::int32_t min_batch_size,
                                                          std::int32_t max_batch_size) {
    if (hidden <= 0 || (hidden % 32) != 0 || min_width < kMinBlockWidth ||
        max_width > kMaxBlockWidth || min_width > max_width || min_batch_size <= 0 ||
        min_batch_size > max_batch_size) {
        throw std::invalid_argument("dflash2::rmsnorm_conv_prepare: invalid workspace query");
    }
    const std::size_t max_tokens  = std::size_t(max_width) * std::size_t(max_batch_size);
    const std::size_t groups      = std::size_t(hidden / kConvGroupWidth);
    const std::size_t norm_bytes  = align_up(std::size_t(hidden) * max_tokens * sizeof(__nv_bfloat16));
    const std::size_t delta_bytes = align_up(4 * groups * max_tokens * sizeof(__nv_bfloat16));
    return norm_bytes + delta_bytes;
}

void rmsnorm_conv_prepare(const Tensor& residual, const Tensor& norm_weight, float eps,
                          const Tensor& base_kernel, const Weight& kernel_projection,
                          Tensor& prepared, Tensor& finish_delta, MemoryArena& workspace,
                          CudaExecutionView execution) {
    constexpr char kOp[] = "dflash2::rmsnorm_conv_prepare";
    const int hidden     = residual.ne[0];
    const int width      = residual.ne[1];
    const int batch      = residual.ne[2];
    validate_conv_dims(hidden, width, batch, kOp);
    if (!std::isfinite(eps) || eps <= 0.0f) {
        throw std::invalid_argument("dflash2::rmsnorm_conv_prepare: eps must be positive finite");
    }
    const int groups = hidden / kConvGroupWidth;
    const auto dev   = execution.device();
    operand::tensor(residual, DType::BF16, {hidden, width, batch}, 16, kOp, "residual", dev);
    operand::tensor(norm_weight, DType::BF16, {hidden}, 16, kOp, "norm_weight", dev);
    operand::tensor(base_kernel, DType::BF16, {hidden, kConvTaps, kConvSides}, 16, kOp,
                    "base_kernel", dev);
    operand::tensor(prepared, DType::BF16, {hidden, width, batch}, 16, kOp, "prepared", dev);
    operand::tensor(finish_delta, DType::BF16, {groups, kConvTaps, width, batch}, 16, kOp,
                    "finish_delta", dev);
    const auto w = detail::validate_matrix_weight(kernel_projection, dev, kOp, "kernel_projection");
    if (w.rows != 4 * groups || w.cols != hidden) {
        throw std::invalid_argument("dflash2::rmsnorm_conv_prepare: kernel_projection shape mismatch");
    }

    auto scope        = workspace.scope();
    const int tokens  = width * batch;
    Tensor norm_buf   = workspace.alloc(DType::BF16, {hidden, tokens});
    Tensor delta_raw  = workspace.alloc(DType::BF16, {4 * groups, tokens});
    const auto stream = execution.stream();

    CUDA_CHECK(pdl::launch_dependent(
        {dim3(tokens), dim3(256), 0, stream}, &rmsnorm_stage_kernel<256>,
        static_cast<const __nv_bfloat16*>(residual.data),
        static_cast<const __nv_bfloat16*>(norm_weight.data),
        static_cast<__nv_bfloat16*>(norm_buf.data), hidden, eps));

    switch (w.kind) {
    case WeightKind::Bf16:
        launch_mma_linear_dispatch<WeightKind::Bf16, true>(norm_buf, w, delta_raw, stream);
        break;
    case WeightKind::Fp8RowBf16:
        launch_mma_linear_dispatch<WeightKind::Fp8RowBf16, true>(norm_buf, w, delta_raw, stream);
        break;
    case WeightKind::Fp8RowFp32:
        launch_mma_linear_dispatch<WeightKind::Fp8RowFp32, true>(norm_buf, w, delta_raw, stream);
        break;
    case WeightKind::Q8G32Fp16:
        launch_mma_linear_dispatch<WeightKind::Q8G32Fp16, true>(norm_buf, w, delta_raw, stream);
        break;
    }

    CUDA_CHECK(pdl::launch_dependent(
        {dim3(tokens), dim3(256), 0, stream}, &conv_apply_input_kernel<256>,
        static_cast<const __nv_bfloat16*>(norm_buf.data),
        static_cast<const __nv_bfloat16*>(delta_raw.data),
        static_cast<const __nv_bfloat16*>(base_kernel.data),
        static_cast<__nv_bfloat16*>(prepared.data),
        static_cast<__nv_bfloat16*>(finish_delta.data), hidden, width));
}

void conv_finish_residual_add(const Tensor& branch_out, const Tensor& base_kernel,
                              const Tensor& finish_delta, Tensor& residual,
                              CudaExecutionView execution) {
    constexpr char kOp[] = "dflash2::conv_finish_residual_add";
    const int hidden     = residual.ne[0];
    const int width      = residual.ne[1];
    const int batch      = residual.ne[2];
    validate_conv_dims(hidden, width, batch, kOp);
    const int groups = hidden / kConvGroupWidth;
    const auto dev   = execution.device();
    operand::tensor(branch_out, DType::BF16, {hidden, width, batch}, 16, kOp, "branch_out", dev);
    operand::tensor(base_kernel, DType::BF16, {hidden, kConvTaps, kConvSides}, 16, kOp,
                    "base_kernel", dev);
    operand::tensor(finish_delta, DType::BF16, {groups, kConvTaps, width, batch}, 16, kOp,
                    "finish_delta", dev);
    operand::tensor(residual, DType::BF16, {hidden, width, batch}, 16, kOp, "residual", dev);

    const int tokens  = width * batch;
    const auto stream = execution.stream();
    CUDA_CHECK(pdl::launch_dependent(
        {dim3(tokens), dim3(256), 0, stream}, &conv_finish_residual_add_kernel<256>,
        static_cast<const __nv_bfloat16*>(branch_out.data),
        static_cast<const __nv_bfloat16*>(base_kernel.data),
        static_cast<const __nv_bfloat16*>(finish_delta.data),
        static_cast<__nv_bfloat16*>(residual.data), hidden, width));
}

std::size_t linear_conv_finish_residual_add_workspace_capacity_bytes(
    std::int32_t hidden, std::int32_t input_rows, std::int32_t min_width, std::int32_t max_width,
    std::int32_t min_batch_size, std::int32_t max_batch_size) {
    if (hidden <= 0 || (hidden % 32) != 0 || input_rows <= 0 || (input_rows % 32) != 0 ||
        min_width < kMinBlockWidth || max_width > kMaxBlockWidth || min_width > max_width ||
        min_batch_size <= 0 || min_batch_size > max_batch_size) {
        throw std::invalid_argument(
            "dflash2::linear_conv_finish_residual_add: invalid workspace query");
    }
    return 0;
}

void linear_conv_finish_residual_add(const Tensor& x, const Weight& projection_weight,
                                     const Tensor& base_kernel, const Tensor& finish_delta,
                                     Tensor& residual, MemoryArena& /*workspace*/,
                                     CudaExecutionView execution) {
    constexpr char kOp[] = "dflash2::linear_conv_finish_residual_add";
    const int hidden     = residual.ne[0];
    const int width      = residual.ne[1];
    const int batch      = residual.ne[2];
    const int input_rows = x.ne[0];
    validate_conv_dims(hidden, width, batch, kOp);
    const int groups = hidden / kConvGroupWidth;
    const auto dev   = execution.device();
    operand::tensor(x, DType::BF16, {input_rows, width, batch}, 16, kOp, "x", dev);
    operand::tensor(base_kernel, DType::BF16, {hidden, kConvTaps, kConvSides}, 16, kOp,
                    "base_kernel", dev);
    operand::tensor(finish_delta, DType::BF16, {groups, kConvTaps, width, batch}, 16, kOp,
                    "finish_delta", dev);
    operand::tensor(residual, DType::BF16, {hidden, width, batch}, 16, kOp, "residual", dev);
    const auto w = detail::validate_matrix_weight(projection_weight, dev, kOp, "projection_weight");
    if (w.rows != hidden || w.cols != input_rows) {
        throw std::invalid_argument(
            "dflash2::linear_conv_finish_residual_add: projection_weight shape mismatch");
    }

    const auto stream = execution.stream();
    switch (w.kind) {
    case WeightKind::Bf16:
        dispatch_linear_conv_finish<WeightKind::Bf16>(x, w, base_kernel, finish_delta, residual,
                                                      hidden, input_rows, width, batch, stream);
        break;
    case WeightKind::Fp8RowBf16:
        dispatch_linear_conv_finish<WeightKind::Fp8RowBf16>(
            x, w, base_kernel, finish_delta, residual, hidden, input_rows, width, batch, stream);
        break;
    case WeightKind::Fp8RowFp32:
        dispatch_linear_conv_finish<WeightKind::Fp8RowFp32>(
            x, w, base_kernel, finish_delta, residual, hidden, input_rows, width, batch, stream);
        break;
    case WeightKind::Q8G32Fp16:
        dispatch_linear_conv_finish<WeightKind::Q8G32Fp16>(
            x, w, base_kernel, finish_delta, residual, hidden, input_rows, width, batch, stream);
        break;
    }
}

void rmsnorm_pack_tail(const Tensor& residual, const Tensor& norm_weight, float eps,
                       Tensor& output, CudaExecutionView execution) {
    constexpr char kOp[] = "dflash2::rmsnorm_pack_tail";
    const int hidden     = residual.ne[0];
    const int width      = residual.ne[1];
    const int batch      = residual.ne[2];
    validate_conv_dims(hidden, width, batch, kOp);
    if (!std::isfinite(eps) || eps <= 0.0f) {
        throw std::invalid_argument("dflash2::rmsnorm_pack_tail: eps must be positive finite");
    }
    const int tail_cols = (width - 1) * batch;
    const auto dev      = execution.device();
    operand::tensor(residual, DType::BF16, {hidden, width, batch}, 16, kOp, "residual", dev);
    operand::tensor(norm_weight, DType::BF16, {hidden}, 16, kOp, "norm_weight", dev);
    operand::tensor(output, DType::BF16, {hidden, tail_cols}, 16, kOp, "output", dev);

    CUDA_CHECK(pdl::launch_dependent(
        {dim3(tail_cols), dim3(256), 0, execution.stream()}, &rmsnorm_pack_tail_kernel<256>,
        static_cast<const __nv_bfloat16*>(residual.data),
        static_cast<const __nv_bfloat16*>(norm_weight.data),
        static_cast<__nv_bfloat16*>(output.data), hidden, width, eps));
}

void linear_qkv_split(const Tensor& x, const Weight& weight, Tensor& q_out, Tensor& k_out,
                      Tensor& v_out, CudaExecutionView execution) {
    constexpr char kOp[] = "dflash2::linear_qkv_split";
    const int cols_k     = x.ne[0];
    const int tokens     = x.ne[1];
    const int q_rows     = q_out.ne[0];
    const int k_rows     = k_out.ne[0];
    const int v_rows     = v_out.ne[0];
    const auto dev       = execution.device();
    if (cols_k <= 0 || (cols_k % 32) != 0 || tokens <= 0 || q_rows <= 0 || k_rows <= 0 ||
        v_rows <= 0) {
        throw std::invalid_argument("dflash2::linear_qkv_split: invalid dimensions");
    }
    operand::tensor(x, DType::BF16, {cols_k, tokens}, 16, kOp, "x", dev);
    operand::tensor(q_out, DType::BF16, {q_rows, tokens}, 16, kOp, "q_out", dev);
    operand::tensor(k_out, DType::BF16, {k_rows, tokens}, 16, kOp, "k_out", dev);
    operand::tensor(v_out, DType::BF16, {v_rows, tokens}, 16, kOp, "v_out", dev);
    const auto w = detail::validate_matrix_weight(weight, dev, kOp, "weight");
    if (w.rows != q_rows + k_rows + v_rows || w.cols != cols_k) {
        throw std::invalid_argument("dflash2::linear_qkv_split: weight shape mismatch");
    }

    const auto stream = execution.stream();
    switch (w.kind) {
    case WeightKind::Bf16:
        dispatch_qkv_split<WeightKind::Bf16>(x, w, q_out, k_out, v_out, q_rows, k_rows, v_rows,
                                             cols_k, tokens, stream);
        break;
    case WeightKind::Fp8RowBf16:
        dispatch_qkv_split<WeightKind::Fp8RowBf16>(x, w, q_out, k_out, v_out, q_rows, k_rows,
                                                   v_rows, cols_k, tokens, stream);
        break;
    case WeightKind::Fp8RowFp32:
        dispatch_qkv_split<WeightKind::Fp8RowFp32>(x, w, q_out, k_out, v_out, q_rows, k_rows,
                                                   v_rows, cols_k, tokens, stream);
        break;
    case WeightKind::Q8G32Fp16:
        dispatch_qkv_split<WeightKind::Q8G32Fp16>(x, w, q_out, k_out, v_out, q_rows, k_rows, v_rows,
                                                  cols_k, tokens, stream);
        break;
    }
}

void linear_swiglu(const Tensor& x, const Weight& weight, Tensor& output,
                   CudaExecutionView execution) {
    constexpr char kOp[] = "dflash2::linear_swiglu";
    const int cols_k     = x.ne[0];
    const int tokens     = x.ne[1];
    const int inter_rows = output.ne[0];
    const auto dev       = execution.device();
    if (cols_k <= 0 || (cols_k % 32) != 0 || tokens <= 0 || inter_rows <= 0) {
        throw std::invalid_argument("dflash2::linear_swiglu: invalid dimensions");
    }
    operand::tensor(x, DType::BF16, {cols_k, tokens}, 16, kOp, "x", dev);
    operand::tensor(output, DType::BF16, {inter_rows, tokens}, 16, kOp, "output", dev);
    const auto w = detail::validate_matrix_weight(weight, dev, kOp, "weight");
    if (w.rows != 2 * inter_rows || w.cols != cols_k) {
        throw std::invalid_argument("dflash2::linear_swiglu: weight shape mismatch");
    }

    const auto stream = execution.stream();
    switch (w.kind) {
    case WeightKind::Bf16:
        dispatch_swiglu<WeightKind::Bf16>(x, w, output, inter_rows, cols_k, tokens, stream);
        break;
    case WeightKind::Fp8RowBf16:
        dispatch_swiglu<WeightKind::Fp8RowBf16>(x, w, output, inter_rows, cols_k, tokens, stream);
        break;
    case WeightKind::Fp8RowFp32:
        dispatch_swiglu<WeightKind::Fp8RowFp32>(x, w, output, inter_rows, cols_k, tokens, stream);
        break;
    case WeightKind::Q8G32Fp16:
        dispatch_swiglu<WeightKind::Q8G32Fp16>(x, w, output, inter_rows, cols_k, tokens, stream);
        break;
    }
}

void linear_proj(const Tensor& x, const Weight& weight, Tensor& output,
                 CudaExecutionView execution) {
    constexpr char kOp[] = "dflash2::linear_proj";
    const int cols_k     = x.ne[0];
    const int tokens     = x.ne[1];
    const int out_rows   = output.ne[0];
    const auto dev       = execution.device();
    if (cols_k <= 0 || (cols_k % 32) != 0 || tokens <= 0 || out_rows <= 0) {
        throw std::invalid_argument("dflash2::linear_proj: invalid dimensions");
    }
    operand::tensor(x, DType::BF16, {cols_k, tokens}, 16, kOp, "x", dev);
    operand::tensor(output, DType::BF16, {out_rows, tokens}, 16, kOp, "output", dev);
    const auto w = detail::validate_matrix_weight(weight, dev, kOp, "weight");
    if (w.rows != out_rows || w.cols != cols_k) {
        throw std::invalid_argument("dflash2::linear_proj: weight shape mismatch");
    }

    const auto stream = execution.stream();
    switch (w.kind) {
    case WeightKind::Bf16:
        launch_mma_linear_dispatch<WeightKind::Bf16, true>(x, w, output, stream);
        break;
    case WeightKind::Fp8RowBf16:
        launch_mma_linear_dispatch<WeightKind::Fp8RowBf16, true>(x, w, output, stream);
        break;
    case WeightKind::Fp8RowFp32:
        launch_mma_linear_dispatch<WeightKind::Fp8RowFp32, true>(x, w, output, stream);
        break;
    case WeightKind::Q8G32Fp16:
        launch_mma_linear_dispatch<WeightKind::Q8G32Fp16, true>(x, w, output, stream);
        break;
    }
}

namespace {
inline ops::detail::RopeD128Frequencies make_rope_frequencies(float theta, int head_dim) {
    if (head_dim == 128) return ops::detail::rope_d128_frequencies(theta);
    ops::detail::RopeD128Frequencies result{};
    const int half = head_dim >> 1;
    for (int i = 0; i < half; ++i) {
        result.value[i] = std::pow(static_cast<double>(theta), -2.0 * static_cast<double>(i) /
                                                                   static_cast<double>(head_dim));
    }
    return result;
}

// ============================================================================
// 9. Fused in-place per-head plain RMSNorm + full-head split-half 1D RoPE (Q & K)
// ============================================================================
__global__ __launch_bounds__(128) void rmsnorm_rope_qk_kernel(
    const std::int32_t* __restrict__ positions, const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm, __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k, ops::detail::RopeD128Frequencies freqs, int head_dim, int hq,
    int hkv, float eps) {
    const int tid      = threadIdx.x;
    const int head_idx = blockIdx.x;
    const int col      = blockIdx.y;
    const bool is_q    = head_idx < hq;
    const int h        = is_q ? head_idx : (head_idx - hq);

    __nv_bfloat16* vec = is_q ? (q + (std::int64_t(col) * hq + h) * head_dim)
                              : (k + (std::int64_t(col) * hkv + h) * head_dim);
    const __nv_bfloat16* w = is_q ? q_norm : k_norm;
    const int half_dim     = head_dim >> 1;
    float w0 = 0.0f, w1 = 0.0f;
    if (tid < half_dim) {
        w0 = __bfloat162float(__ldg(w + tid));
        w1 = __bfloat162float(__ldg(w + tid + half_dim));
    }

    pdl::wait_for_dependencies();

    __shared__ float smem_x[128];
    __shared__ float smem_sums[4];
    __shared__ float smem_inv_rms;

    const float xv = tid < head_dim ? __bfloat162float(vec[tid]) : 0.0f;
    if (tid < head_dim) smem_x[tid] = xv;
    const float sq = block_reduce_sum<128>(xv * xv, smem_sums);
    if (tid == 0) smem_inv_rms = rsqrtf(sq / float(head_dim) + eps);
    __syncthreads();

    if (tid < half_dim) {
        const float inv_rms = smem_inv_rms;
        const float n0      = smem_x[tid] * inv_rms * w0;
        const float n1      = smem_x[tid + half_dim] * inv_rms * w1;
        const int pos       = __ldg(positions + col);
        float s_ang = 0.0f, c_ang = 0.0f;
        ops::detail::rope_d128_sincos(freqs, pos, tid, &s_ang, &c_ang);
        vec[tid]            = __float2bfloat16_rn(n0 * c_ang - n1 * s_ang);
        vec[tid + half_dim] = __float2bfloat16_rn(n1 * c_ang + n0 * s_ang);
    }
    if (tid == 0) pdl::trigger_dependents();
}
} // namespace

void rmsnorm_rope_qk(const Tensor& positions, const Tensor& q_norm, const Tensor& k_norm,
                     float eps, float theta, Tensor& q, Tensor& k, CudaExecutionView execution) {
    constexpr char kOp[] = "dflash2::rmsnorm_rope_qk";
    const int head_dim   = q.ne[0];
    const int hq         = q.ne[1];
    const int width      = q.ne[2];
    const int batch      = q.ne[3];
    const int hkv        = k.ne[1];
    const auto dev       = execution.device();
    if (head_dim <= 0 || head_dim > 128 || (head_dim % 2) != 0 || hq <= 0 || hkv <= 0 ||
        width < 1 || width > 16 || batch <= 0 || !std::isfinite(eps) || eps <= 0.0f ||
        !std::isfinite(theta) || theta <= 0.0f) {
        throw std::invalid_argument("dflash2::rmsnorm_rope_qk: invalid geometry or parameters");
    }
    operand::tensor(positions, DType::I32, {width, batch}, 4, kOp, "positions", dev);
    operand::tensor(q_norm, DType::BF16, {head_dim}, 4, kOp, "q_norm", dev);
    operand::tensor(k_norm, DType::BF16, {head_dim}, 4, kOp, "k_norm", dev);
    operand::tensor(q, DType::BF16, {head_dim, hq, width, batch}, 16, kOp, "q", dev);
    operand::tensor(k, DType::BF16, {head_dim, hkv, width, batch}, 16, kOp, "k", dev);

    const auto freqs = make_rope_frequencies(theta, head_dim);
    const int tokens = width * batch;
    const dim3 grid(hq + hkv, tokens);
    CUDA_CHECK(pdl::launch_dependent(
        {grid, dim3(128), 0, execution.stream()}, &rmsnorm_rope_qk_kernel,
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const __nv_bfloat16*>(q_norm.data),
        static_cast<const __nv_bfloat16*>(k_norm.data), static_cast<__nv_bfloat16*>(q.data),
        static_cast<__nv_bfloat16*>(k.data), freqs, head_dim, hq, hkv, eps));
}

} // namespace ninfer::ops::dflash2
