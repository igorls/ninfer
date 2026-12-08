#include "ninfer/ops/dflash2_context.h"
#include "ninfer/ops/dflash2_conv.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/cuda/memory.cuh"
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
#include <cstddef>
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

constexpr int kWarps      = 8; // 8 warps x 16 rows = 128 dims in 1 single pass
constexpr int kMaxHeadDim = 128;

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

struct LayerDeviceDesc {
    const void* k_qdata;
    const void* k_scales;
    const void* v_qdata;
    const void* v_scales;
    const __nv_bfloat16* k_norm;
    std::byte* k_cache_base;
    const std::int64_t* k_offsets;
    std::size_t k_field_offset;
    std::byte* v_cache_base;
    const std::int64_t* v_offsets;
    std::size_t v_field_offset;
    bool v_is_fp16;
};

struct ContextDescArray {
    LayerDeviceDesc layers[kContextLayers];
};

// ============================================================================
// High-occupancy 160-CTA Batched Split-K Context KV Materializer
// (Blackwell DSMEM Cluster Reduce + zero-barrier WarpMmaDirect::step64 + FP32 phase.cuh RoPE)
//
// Grid:
//   - grid.x = kContextLayers * kv_heads * 2 (K and V split) * Cluster
//              (5L x 2kv x 2 x Cluster=8 = 160 CTAs -> 85% PRO 6000 / 94% RTX 5090 in 1 wave!)
//   - grid.y = num_chunks (1 chunk of <=64 compacted live tokens covers B=1..8, W<=8 in 1 pass,
//              reading the 5.24 MB K/V weights ONCE across all batch rows instead of 8x!)
//   - grid.z = 1
// Block: 8 warps = 256 threads (covers full head_dim=128 in 1 pass, 0 global workspace!).
// ============================================================================
template <WeightKind Kind, int MaxColTiles, int Cluster>
__global__ __launch_bounds__(kWarps * 32) void context_kv_materialize_cluster_kernel(
    const __nv_bfloat16* __restrict__ context, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ counts_or_tok2seq, ContextDescArray desc,
    ops::detail::RopeD128Frequencies freqs, int hidden, int head_dim, int kv_heads,
    int width_or_total, int batch_or_one, int max_count, std::uint32_t capacity,
    std::uint32_t padded_capacity, float eps, bool ragged) {
    constexpr int kChunkCols = MaxColTiles * 8;

    __shared__ __align__(16) float smem_partial[kChunkCols][kMaxHeadDim];
    __shared__ __align__(16) float smem_k_tmp[2][kMaxHeadDim];
    __shared__ float smem_half_sums[2][4];
    __shared__ int smem_col[kChunkCols];
    __shared__ int smem_pos[kChunkCols];
    __shared__ int smem_seq[kChunkCols];
    __shared__ int smem_live;

    const int tid        = threadIdx.x;
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int gid        = lane >> 2; // 0..7
    const int t          = lane & 3;  // 0..3
    const int matrix_idx = static_cast<int>(blockIdx.x) / Cluster;
    const int is_v       = matrix_idx & 1;
    const int layer_kv   = matrix_idx >> 1;
    const int layer_id   = layer_kv / kv_heads;
    const int kv_h       = layer_kv % kv_heads;
    const int chunk_idx  = static_cast<int>(blockIdx.y);

    int rank = 0;
    if constexpr (Cluster > 1) {
        rank = static_cast<int>(cooperative_groups::this_cluster().block_rank());
    } else {
        pdl::wait_for_dependencies();
    }

    // Compact live columns for this chunk across all batch rows (batched) or slice [tok0..tok1)
    // (ragged). Uniform across every CTA in the cluster so all cluster ranks take identical paths.
    if (!ragged) {
        if (tid == 0) {
            const int start_idx = chunk_idx * kChunkCols;
            int seen            = 0;
            int collected       = 0;
            for (int b = 0; b < batch_or_one; ++b) {
                int cnt = counts_or_tok2seq[b];
                if (cnt < 0) cnt = 0;
                if (cnt > max_count) cnt = max_count;
                const int b_end = seen + cnt;
                if (b_end > start_idx && collected < kChunkCols) {
                    const int c_begin = max(0, start_idx - seen);
                    const int c_end   = min(cnt, start_idx + kChunkCols - seen);
                    for (int c = c_begin; c < c_end; ++c) {
                        const int col       = b * width_or_total + c;
                        smem_col[collected] = col;
                        smem_pos[collected] = positions[col];
                        smem_seq[collected] = b;
                        ++collected;
                    }
                }
                seen = b_end;
            }
            smem_live = collected;
        }
    } else {
        const int tok0 = chunk_idx * kChunkCols;
        const int live = max(0, min(kChunkCols, width_or_total - tok0));
        if (tid == 0) smem_live = live;
        if (tid < live) {
            const int col = tok0 + tid;
            smem_col[tid] = col;
            smem_pos[tid] = positions[col];
            smem_seq[tid] = counts_or_tok2seq[col];
        }
    }
    __syncthreads();

    const int live = smem_live;
    if (live <= 0) {
        if (tid == 0) pdl::trigger_dependents();
        return;
    }

    const LayerDeviceDesc& L = desc.layers[layer_id];
    const int total_kv_rows  = kv_heads * head_dim;
    const int head_row_base  = kv_h * head_dim;
    const void* w_qdata      = is_v ? L.v_qdata : L.k_qdata;
    const void* w_scales     = is_v ? L.v_scales : L.k_scales;

    // Stage 1: Split-K projection via zero-barrier 128-bit WarpMmaDirect::step64_indexed.
    const int local_row_base = warp * 16;
    const int abs_row_base   = head_row_base + local_row_base;
    const bool active_warp   = local_row_base < head_dim;

    const int k_per_rank = hidden / Cluster;
    const int k_begin    = rank * k_per_rank;
    const int k_end      = k_begin + k_per_rank;

    if (active_warp) {
        WarpMmaDirect<Kind, MaxColTiles> mma;
        mma.zero();
        int k = k_begin;
        for (; k + 64 <= k_end; k += 64) {
            mma.step64_indexed(w_qdata, w_scales, abs_row_base, total_kv_rows, k, hidden, context,
                               smem_col, live);
        }
        if (k + 32 <= k_end) {
            mma.step32_indexed(w_qdata, w_scales, abs_row_base, total_kv_rows, k, hidden, context,
                               smem_col, live);
        }

        const int d0 = local_row_base + gid;
        const int d1 = d0 + 8;
#pragma unroll
        for (int ct = 0; ct < MaxColTiles; ++ct) {
            if (ct * 8 >= live) break;
            const int c0 = ct * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (d0 < head_dim) {
                if (c0 < live) smem_partial[c0][d0] = mma.acc[ct][0];
                if (c1 < live) smem_partial[c1][d0] = mma.acc[ct][1];
            }
            if (d1 < head_dim) {
                if (c0 < live) smem_partial[c0][d1] = mma.acc[ct][2];
                if (c1 < live) smem_partial[c1][d1] = mma.acc[ct][3];
            }
        }
    }
    __syncthreads();
    if constexpr (Cluster > 1) {
        cooperative_groups::this_cluster().sync();
    }

    // Stage 2: Distributed Cluster Reduce + Row Scale + (RMSNorm + phase.cuh RoPE for K | BF16->FP16 for V).
    // Two 128-thread half-blocks per CTA x Cluster ranks process 2*Cluster tokens in parallel per step!
    const int sub        = tid >> 7;        // 0 or 1
    const int d          = tid & 127;       // 0..127
    const int local_warp = (tid >> 5) & 3;  // 0..3 within half-block
    const int half_dim   = head_dim >> 1;

    float row_scale = 1.0f;
    if (d < head_dim) {
        const int abs_row = head_row_base + d;
        if constexpr (Kind == WeightKind::Fp8RowBf16) {
            row_scale =
                __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(w_scales) + abs_row));
        } else if constexpr (Kind == WeightKind::Fp8RowFp32) {
            row_scale = __ldg(static_cast<const float*>(w_scales) + abs_row);
        }
    }
    float kn0 = 0.0f, kn1 = 0.0f;
    if (!is_v && d < half_dim) {
        kn0 = __bfloat162float(__ldg(L.k_norm + d));
        kn1 = __bfloat162float(__ldg(L.k_norm + d + half_dim));
    }

    const int stride      = 2 * Cluster;
    const int total_steps = (live + stride - 1) / stride;
    for (int step = 0; step < total_steps; ++step) {
        const int c = step * stride + rank * 2 + sub;
        float val   = 0.0f;
        if (c < live && d < head_dim) {
            val = smem_partial[c][d];
            if constexpr (Cluster > 1) {
                const auto cluster = cooperative_groups::this_cluster();
#pragma unroll
                for (int src = 0; src < Cluster; ++src) {
                    if (src != rank) {
                        val += cluster.map_shared_rank(&smem_partial[0][0],
                                                       src)[c * kMaxHeadDim + d];
                    }
                }
            }
            if constexpr (Kind == WeightKind::Fp8RowBf16 || Kind == WeightKind::Fp8RowFp32) {
                val *= row_scale;
            }
        }

        if (is_v) {
            if (c < live && d < head_dim) {
                const int pos            = smem_pos[c];
                const int seq            = smem_seq[c];
                const std::uint32_t slot = static_cast<std::uint32_t>(pos) % capacity;
                const std::int64_t v_off = L.v_offsets[seq];
                const std::int64_t elem_off =
                    (std::int64_t(kv_h) * padded_capacity + std::int64_t(slot)) * head_dim;
                auto* dst_v_base = L.v_cache_base + v_off + L.v_field_offset;
                // Semantic BF16 rounding boundary for V before FP16 storage.
                const __nv_bfloat16 v_bf = __float2bfloat16_rn(val);
                if (L.v_is_fp16) {
                    reinterpret_cast<__half*>(dst_v_base)[elem_off + d] =
                        __float2half_rn(__bfloat162float(v_bf));
                } else {
                    reinterpret_cast<__nv_bfloat16*>(dst_v_base)[elem_off + d] = v_bf;
                }
            }
        } else {
            smem_k_tmp[sub][d] = val;
            const float wsum   = warp_reduce_sum(val * val);
            if (lane == 0) smem_half_sums[sub][local_warp] = wsum;
            __syncthreads();

            if (c < live && d < half_dim) {
                const float sq = smem_half_sums[sub][0] + smem_half_sums[sub][1] +
                                 smem_half_sums[sub][2] + smem_half_sums[sub][3];
                const float inv_rms = rsqrtf(sq / float(head_dim) + eps);
                const float n0      = smem_k_tmp[sub][d] * inv_rms * kn0;
                const float n1      = smem_k_tmp[sub][d + half_dim] * inv_rms * kn1;
                const int pos       = smem_pos[c];
                const int seq       = smem_seq[c];
                float s_ang = 0.0f, c_ang = 0.0f;
                ops::detail::rope_d128_sincos(freqs, pos, d, &s_ang, &c_ang);
                const std::uint32_t slot = static_cast<std::uint32_t>(pos) % capacity;
                const std::int64_t k_off = L.k_offsets[seq];
                const std::int64_t elem_off =
                    (std::int64_t(kv_h) * padded_capacity + std::int64_t(slot)) * head_dim;
                auto* dst_k =
                    reinterpret_cast<__nv_bfloat16*>(L.k_cache_base + k_off + L.k_field_offset) +
                    elem_off;
                dst_k[d]            = __float2bfloat16_rn(n0 * c_ang - n1 * s_ang);
                dst_k[d + half_dim] = __float2bfloat16_rn(n1 * c_ang + n0 * s_ang);
            }
            if (step + 1 < total_steps) __syncthreads();
        }
    }

    if constexpr (Cluster > 1) {
        cooperative_groups::this_cluster().sync();
    }
    if (tid == 0) pdl::trigger_dependents();
}

template <WeightKind Kind, int MaxColTiles, int Cluster>
void launch_context_cluster_kernel(
    const __nv_bfloat16* context, const std::int32_t* positions,
    const std::int32_t* counts_or_tok2seq, const ContextDescArray& desc,
    const ops::detail::RopeD128Frequencies& freqs, int hidden, int head_dim, int kv_heads,
    int width_or_total, int batch_or_one, int max_count, std::uint32_t capacity,
    std::uint32_t padded_capacity, float eps, bool ragged, int num_chunks, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(kContextLayers) * static_cast<unsigned>(kv_heads) * 2u *
                        static_cast<unsigned>(Cluster),
                    static_cast<unsigned>(num_chunks), 1u);
    const dim3 block(kWarps * 32);
    if constexpr (Cluster == 1) {
        CUDA_CHECK(pdl::launch_dependent(
            {grid, block, 0, stream}, &context_kv_materialize_cluster_kernel<Kind, MaxColTiles, 1>,
            context, positions, counts_or_tok2seq, desc, freqs, hidden, head_dim, kv_heads,
            width_or_total, batch_or_one, max_count, capacity, padded_capacity, eps, ragged));
    } else {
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
            &config, &context_kv_materialize_cluster_kernel<Kind, MaxColTiles, Cluster>, context,
            positions, counts_or_tok2seq, desc, freqs, hidden, head_dim, kv_heads, width_or_total,
            batch_or_one, max_count, capacity, padded_capacity, eps, ragged));
    }
}

template <WeightKind Kind>
void dispatch_context_materialize(
    const __nv_bfloat16* context, const std::int32_t* positions,
    const std::int32_t* counts_or_tok2seq, const ContextDescArray& desc,
    const ContextMaterializeProfile& profile, int width_or_total, int batch_or_one, int max_count,
    int max_total_live, std::uint32_t padded_cap, bool ragged, cudaStream_t stream) {
    const auto freqs = make_rope_frequencies(profile.theta, profile.head_dim);
    const auto run   = [&]<int MaxColTiles>() {
        constexpr int kChunkCols = MaxColTiles * 8;
        const int num_chunks     = (max_total_live + kChunkCols - 1) / kChunkCols;
        if (num_chunks == 1 && (profile.hidden_size % 512) == 0) {
            launch_context_cluster_kernel<Kind, MaxColTiles, 8>(
                context, positions, counts_or_tok2seq, desc, freqs, profile.hidden_size,
                profile.head_dim, profile.kv_heads, width_or_total, batch_or_one, max_count,
                profile.capacity, padded_cap, profile.epsilon, ragged, num_chunks, stream);
        } else if (num_chunks <= 2 && (profile.hidden_size % 256) == 0) {
            launch_context_cluster_kernel<Kind, MaxColTiles, 4>(
                context, positions, counts_or_tok2seq, desc, freqs, profile.hidden_size,
                profile.head_dim, profile.kv_heads, width_or_total, batch_or_one, max_count,
                profile.capacity, padded_cap, profile.epsilon, ragged, num_chunks, stream);
        } else {
            launch_context_cluster_kernel<Kind, MaxColTiles, 1>(
                context, positions, counts_or_tok2seq, desc, freqs, profile.hidden_size,
                profile.head_dim, profile.kv_heads, width_or_total, batch_or_one, max_count,
                profile.capacity, padded_cap, profile.epsilon, ragged, num_chunks, stream);
        }
    };

    if (max_total_live <= 8) {
        run.template operator()<1>();
    } else if (max_total_live <= 16) {
        run.template operator()<2>();
    } else if (max_total_live <= 32) {
        run.template operator()<4>();
    } else {
        run.template operator()<8>();
    }
}

// ============================================================================
// Plain RMSNorm helper for project_and_norm_features (PDL-dependent + trigger)
// ============================================================================
template <int Threads>
__global__ __launch_bounds__(Threads) void plain_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ input, const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ output, int hidden, float eps) {
    const int col = blockIdx.x;
    const int tid = threadIdx.x;
    pdl::wait_for_dependencies();

    const auto* x  = input + std::int64_t(col) * hidden;
    auto* y        = output + std::int64_t(col) * hidden;
    const int vecs = hidden >> 3;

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
    __shared__ float smem_sums[Threads / 32];
    __shared__ float smem_inv;
    const float total = block_reduce_sum<Threads>(sum_sq, smem_sums);
    if (tid == 0) smem_inv = rsqrtf(total / float(hidden) + eps);
    __syncthreads();
    const float inv_rms = smem_inv;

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
// Target feature slot capture & 4-stream HC mean (both PDL-chained)
// ============================================================================
template <int Threads>
__global__ __launch_bounds__(Threads) void capture_slot_kernel(
    const uint4* __restrict__ src, uint4* __restrict__ dst, int vecs, int dst_stride_vecs,
    int slot_offset_vecs) {
    const int d = blockIdx.x * Threads + threadIdx.x;
    const int m = blockIdx.y;
    pdl::wait_for_dependencies();
    if (d < vecs) {
        dst[std::int64_t(m) * dst_stride_vecs + slot_offset_vecs + d] =
            src[std::int64_t(m) * vecs + d];
    }
    if (threadIdx.x == 0) pdl::trigger_dependents();
}

template <int Threads>
__global__ __launch_bounds__(Threads) void hc_stream_mean_kernel(
    const uint4* __restrict__ residual, uint4* __restrict__ output, int vectors,
    std::size_t output_stride) {
    const int d = blockIdx.x * Threads + threadIdx.x;
    pdl::wait_for_dependencies();
    if (d < vectors) {
        const auto* col = residual + std::size_t(blockIdx.y) * 4 * vectors + d;
        const uint4 x0 = col[0], x1 = col[vectors], x2 = col[2 * vectors], x3 = col[3 * vectors];
        const auto s0 = load_vec<Bf16x8Pack>(&x0);
        const auto s1 = load_vec<Bf16x8Pack>(&x1);
        const auto s2 = load_vec<Bf16x8Pack>(&x2);
        const auto s3 = load_vec<Bf16x8Pack>(&x3);
        Bf16x8Pack result{};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 a = __bfloat1622float2(s0.pair[i]);
            const float2 b = __bfloat1622float2(s1.pair[i]);
            const float2 c = __bfloat1622float2(s2.pair[i]);
            const float2 e = __bfloat1622float2(s3.pair[i]);
            result.pair[i] = __floats2bfloat162_rn((a.x + b.x + c.x + e.x) * 0.25f,
                                                   (a.y + b.y + c.y + e.y) * 0.25f);
        }
        output[blockIdx.y * output_stride + d] = load_vec<uint4>(&result);
    }
    if (threadIdx.x == 0) pdl::trigger_dependents();
}

ContextDescArray validate_and_pack_layers(
    const std::array<ContextLayerView, kContextLayers>& layers,
    const ContextMaterializeProfile& profile, int num_records, Device dev, WeightKind& out_kind,
    std::uint32_t& out_padded_capacity, const char* op) {
    if (profile.hidden_size <= 0 || (profile.hidden_size % 32) != 0 || profile.head_dim <= 0 ||
        profile.head_dim > kMaxHeadDim || (profile.head_dim % 2) != 0 || profile.kv_heads <= 0 ||
        profile.capacity == 0 || !std::isfinite(profile.epsilon) || profile.epsilon <= 0.0f ||
        !std::isfinite(profile.theta) || profile.theta <= 0.0f) {
        throw std::invalid_argument(std::string(op) + ": invalid ContextMaterializeProfile");
    }
    ContextDescArray arr{};
    const int kv_rows = profile.kv_heads * profile.head_dim;
    for (std::size_t i = 0; i < kContextLayers; ++i) {
        const auto& L = layers[i];
        const auto kw = detail::validate_matrix_weight(L.key_weight, dev, op, "key_weight");
        const auto vw = detail::validate_matrix_weight(L.value_weight, dev, op, "value_weight");
        if (kw.rows != kv_rows || kw.cols != profile.hidden_size || vw.rows != kv_rows ||
            vw.cols != profile.hidden_size || kw.kind != vw.kind) {
            throw std::invalid_argument(std::string(op) + ": layer K/V weight shape/format mismatch");
        }
        if (i == 0) {
            out_kind            = kw.kind;
            out_padded_capacity = L.cache.padded_capacity;
        } else if (kw.kind != out_kind || L.cache.padded_capacity != out_padded_capacity) {
            throw std::invalid_argument(std::string(op) +
                                        ": inconsistent weight format or cache capacity across layers");
        }
        operand::tensor(L.key_norm_weight, DType::BF16, {profile.head_dim}, 4, op, "key_norm", dev);
        if (L.cache.device() != dev || L.cache.head_dim != profile.head_dim ||
            L.cache.num_kv_heads != profile.kv_heads || L.cache.capacity != profile.capacity ||
            L.cache.padded_capacity < profile.capacity ||
            L.cache.k.field.tensor.dtype != DType::BF16 ||
            (L.cache.v.field.tensor.dtype != DType::FP16 &&
             L.cache.v.field.tensor.dtype != DType::BF16)) {
            throw std::invalid_argument(std::string(op) + ": invalid cyclic cache layer view");
        }
        operand::tensor(L.cache.k.records.byte_offsets, DType::I64, {num_records}, 8, op,
                        "k_offsets", dev);
        operand::tensor(L.cache.v.records.byte_offsets, DType::I64, {num_records}, 8, op,
                        "v_offsets", dev);

        arr.layers[i] = {
            kw.qdata,
            kw.scales,
            vw.qdata,
            vw.scales,
            static_cast<const __nv_bfloat16*>(L.key_norm_weight.data),
            static_cast<std::byte*>(L.cache.k.records.storage.data),
            static_cast<const std::int64_t*>(L.cache.k.records.byte_offsets.data),
            L.cache.k.field.tensor.region.offset,
            static_cast<std::byte*>(L.cache.v.records.storage.data),
            static_cast<const std::int64_t*>(L.cache.v.records.byte_offsets.data),
            L.cache.v.field.tensor.region.offset,
            L.cache.v.field.tensor.dtype == DType::FP16,
        };
    }
    return arr;
}

} // namespace

std::size_t context_kv_materialize_workspace_capacity_bytes(
    const ContextMaterializeProfile& profile, std::int32_t batch_size, std::int32_t min_width,
    std::int32_t max_width) {
    if (profile.hidden_size <= 0 || profile.head_dim <= 0 || profile.kv_heads <= 0 ||
        batch_size <= 0 || min_width <= 0 || min_width > max_width) {
        throw std::invalid_argument("dflash2::context_kv_materialize: invalid workspace query");
    }
    // Fused MMA + RMSNorm + RoPE runs entirely in registers + 8 KB SMEM: zero global workspace!
    return 0;
}

std::size_t context_kv_materialize_workspace_capacity_bytes(
    const ContextMaterializeProfile& profile, std::int32_t min_tokens, std::int32_t max_tokens,
    std::int32_t min_segments, std::int32_t max_segments) {
    if (profile.hidden_size <= 0 || profile.head_dim <= 0 || profile.kv_heads <= 0 ||
        min_tokens <= 0 || min_tokens > max_tokens || min_segments <= 0 ||
        min_segments > max_segments) {
        throw std::invalid_argument("dflash2::context_kv_materialize: invalid ragged query");
    }
    return 0;
}

void context_kv_materialize(
    const Tensor& context, const Tensor& positions, const Tensor& counts,
    const std::array<ContextLayerView, kContextLayers>& layers,
    const ContextMaterializeProfile& profile, ops::ContextKVMaterializeExecutionEnvelope envelope,
    MemoryArena& /*workspace*/, CudaExecutionView execution) {
    constexpr char kOp[] = "dflash2::context_kv_materialize";
    const int width      = context.ne[1];
    const int batch      = context.ne[2];
    const auto dev       = execution.device();
    if (width <= 0 || batch <= 0 || envelope.min_count > envelope.max_count ||
        envelope.max_count > static_cast<std::uint32_t>(width)) {
        throw std::invalid_argument("dflash2::context_kv_materialize: invalid width/batch/envelope");
    }
    operand::tensor(context, DType::BF16, {profile.hidden_size, width, batch}, 16, kOp, "context",
                    dev);
    operand::tensor(positions, DType::I32, {width, batch}, 4, kOp, "positions", dev);
    operand::tensor(counts, DType::I32, {batch}, 4, kOp, "counts", dev);

    WeightKind kind{};
    std::uint32_t padded_cap = 0;
    const auto desc =
        validate_and_pack_layers(layers, profile, batch, dev, kind, padded_cap, kOp);

    if (envelope.max_count == 0) return;

    const int max_total_live = batch * static_cast<int>(envelope.max_count);
    detail::dispatch_weight_kind(kind, [&]<WeightKind K>() {
        dispatch_context_materialize<K>(
            static_cast<const __nv_bfloat16*>(context.data),
            static_cast<const std::int32_t*>(positions.data),
            static_cast<const std::int32_t*>(counts.data), desc, profile, width, batch,
            static_cast<int>(envelope.max_count), max_total_live, padded_cap, false,
            execution.stream());
    });
}

void context_kv_materialize(
    const Tensor& context, const ops::RaggedSequenceView& ragged, const Tensor& positions,
    const std::array<ContextLayerView, kContextLayers>& layers,
    const ContextMaterializeProfile& profile, MemoryArena& /*workspace*/,
    CudaExecutionView execution) {
    constexpr char kOp[] = "dflash2::context_kv_materialize(ragged)";
    const int total      = ragged.total_tokens();
    const int seqs       = ragged.num_seqs();
    const auto dev       = execution.device();
    if (total <= 0 || seqs <= 0) {
        throw std::invalid_argument("dflash2::context_kv_materialize(ragged): empty ragged input");
    }
    operand::tensor(context, DType::BF16, {profile.hidden_size, total}, 16, kOp, "context", dev);
    operand::tensor(positions, DType::I32, {total}, 4, kOp, "positions", dev);
    operand::tensor(ragged.token_to_seq, DType::I32, {total}, 4, kOp, "token_to_seq", dev);

    WeightKind kind{};
    std::uint32_t padded_cap = 0;
    const auto desc = validate_and_pack_layers(layers, profile, seqs, dev, kind, padded_cap, kOp);

    detail::dispatch_weight_kind(kind, [&]<WeightKind K>() {
        dispatch_context_materialize<K>(
            static_cast<const __nv_bfloat16*>(context.data),
            static_cast<const std::int32_t*>(positions.data),
            static_cast<const std::int32_t*>(ragged.token_to_seq.data), desc, profile, total, 1,
            total, total, padded_cap, true, execution.stream());
    });
}

void project_and_norm_features(const Tensor& features, const Weight& fc_weight,
                               const Tensor& context_norm, float eps, Tensor& output,
                               MemoryArena& workspace, CudaExecutionView execution) {
    constexpr char kOp[] = "dflash2::project_and_norm_features";
    const int feat_dim   = features.ne[0];
    const int columns    = features.ne[1];
    const int hidden     = output.ne[0];
    const auto dev       = execution.device();
    if (feat_dim <= 0 || (feat_dim % 32) != 0 || hidden <= 0 || (hidden % 16) != 0 ||
        columns <= 0 || !std::isfinite(eps) || eps <= 0.0f) {
        throw std::invalid_argument("dflash2::project_and_norm_features: invalid dimensions/eps");
    }
    operand::tensor(features, DType::BF16, {feat_dim, columns}, 16, kOp, "features", dev);
    operand::tensor(context_norm, DType::BF16, {hidden}, 16, kOp, "context_norm", dev);
    operand::tensor(output, DType::BF16, {hidden, columns}, 16, kOp, "output", dev);

    auto scope       = workspace.scope();
    Tensor projected = workspace.alloc(DType::BF16, {hidden, columns});
    linear_proj(features, fc_weight, projected, execution);

    CUDA_CHECK(pdl::launch_dependent(
        {dim3(columns), dim3(256), 0, execution.stream()}, &plain_rmsnorm_kernel<256>,
        static_cast<const __nv_bfloat16*>(projected.data),
        static_cast<const __nv_bfloat16*>(context_norm.data),
        static_cast<__nv_bfloat16*>(output.data), hidden, eps));
}

void capture_target_feature_slot(const Tensor& layer_hidden, std::int32_t slot_index,
                                 Tensor& feature_buffer, CudaExecutionView execution) {
    constexpr char kOp[] = "dflash2::capture_target_feature_slot";
    const int hidden     = layer_hidden.ne[0];
    const int columns    = layer_hidden.ne[1];
    const int total_dim  = feature_buffer.ne[0];
    const auto dev       = execution.device();
    if (hidden <= 0 || (hidden % 8) != 0 || columns <= 0 || slot_index < 0 ||
        (slot_index + 1) * hidden > total_dim || (total_dim % 8) != 0) {
        throw std::invalid_argument("dflash2::capture_target_feature_slot: invalid slot/shape");
    }
    operand::tensor(layer_hidden, DType::BF16, {hidden, columns}, 16, kOp, "layer_hidden", dev);
    operand::tensor(feature_buffer, DType::BF16, {total_dim, columns}, 16, kOp, "feature_buffer",
                    dev);

    const int vecs        = hidden / 8;
    const int stride_vecs = total_dim / 8;
    const int slot_vecs   = (slot_index * hidden) / 8;
    const auto* src       = static_cast<const uint4*>(layer_hidden.data);
    auto* dst             = static_cast<uint4*>(feature_buffer.data);
    const auto stream     = execution.stream();

    common::for_each_token_slice(columns, 1, [&](int offset, int count) {
        const dim3 grid((vecs + 127) / 128, count);
        CUDA_CHECK(pdl::launch_dependent(
            {grid, dim3(128), 0, stream}, &capture_slot_kernel<128>,
            src + std::int64_t(offset) * vecs, dst + std::int64_t(offset) * stride_vecs, vecs,
            stride_vecs, slot_vecs));
    });
}

void hc_stream_mean(const Tensor& residual, Tensor& output, CudaExecutionView execution) {
    constexpr char kOp[] = "dflash2::hc_stream_mean";
    const int width      = residual.ne[0];
    const int columns    = residual.ne[2];
    const auto dev       = execution.device();
    if (width <= 0 || (width % 8) != 0 || columns < 1) {
        throw std::invalid_argument("dflash2::hc_stream_mean: H must be positive multiple of 8");
    }
    operand::tensor(residual, DType::BF16, {width, 4, columns}, sizeof(uint4), kOp, "residual",
                    dev);
    operand::device(output.device, dev, kOp, "output");
    operand::shape(output, {width, columns, 1, 1}, kOp, "output");
    const auto row_bytes = std::int64_t(width) * sizeof(__nv_bfloat16);
    if (output.dtype != DType::BF16 || !operand::aligned(output.data, sizeof(uint4)) ||
        output.nb[0] != sizeof(__nv_bfloat16) || output.nb[1] < row_bytes ||
        (output.nb[1] % sizeof(uint4)) != 0) {
        throw std::invalid_argument("dflash2::hc_stream_mean: invalid output dtype/strides");
    }

    const int vectors        = width / 8;
    const auto output_stride = std::size_t(output.nb[1]) / sizeof(uint4);
    const auto* input        = static_cast<const uint4*>(residual.data);
    auto* destination        = static_cast<uint4*>(output.data);
    const auto stream        = execution.stream();

    const int threads = columns <= 8 ? 32 : (columns <= 64 ? 64 : 256);
    common::for_each_token_slice(columns, 1, [&](int offset, int count) {
        const dim3 grid((vectors + threads - 1) / threads, count);
        const auto first = std::size_t(offset);
        if (threads == 32) {
            CUDA_CHECK(pdl::launch_dependent(
                {grid, dim3(32), 0, stream}, &hc_stream_mean_kernel<32>,
                input + first * 4 * vectors, destination + first * output_stride, vectors,
                output_stride));
        } else if (threads == 64) {
            CUDA_CHECK(pdl::launch_dependent(
                {grid, dim3(64), 0, stream}, &hc_stream_mean_kernel<64>,
                input + first * 4 * vectors, destination + first * output_stride, vectors,
                output_stride));
        } else {
            CUDA_CHECK(pdl::launch_dependent(
                {grid, dim3(256), 0, stream}, &hc_stream_mean_kernel<256>,
                input + first * 4 * vectors, destination + first * output_stride, vectors,
                output_stride));
        }
    });
}

} // namespace ninfer::ops::dflash2
