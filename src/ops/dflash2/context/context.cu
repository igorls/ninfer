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
using detail::WarpMma32;
using detail::WeightKind;

constexpr int kWarps      = 4;
constexpr int kTileTokens = 8; // Matches m16n8k16 N=8!
constexpr int kMaxHeadDim = 128;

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
// Fused 5-layer Context KV Materializer (Blackwell m16n8k16 MMA + exact RMSNorm + 1D RoPE)
//
// Grid:
//   - Batched mode (Ragged=false): (kContextLayers * kv_heads, tiles_per_row, batch)
//   - Ragged  mode (Ragged=true) : (kContextLayers * kv_heads, num_token_tiles, 1)
// Block: 4 warps = 128 threads, processes up to 8 tokens together per CTA so W_k and W_v
// are loaded ONCE per 8 tokens!
// ============================================================================
template <WeightKind Kind, bool Ragged>
__global__ __launch_bounds__(kWarps * 32) void context_kv_materialize_kernel(
    const __nv_bfloat16* __restrict__ context, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ counts_or_tok2seq, ContextDescArray desc, int hidden,
    int head_dim, int kv_heads, int width_or_total, std::uint32_t capacity,
    std::uint32_t padded_capacity, float eps, float theta) {
    __shared__ __align__(16) __nv_bfloat16 smem_x[kTileTokens][32];
    __shared__ __align__(16) float smem_k_raw[kTileTokens][kMaxHeadDim];
    __shared__ __align__(16) float smem_v_raw[kTileTokens][kMaxHeadDim];
    __shared__ int smem_pos[kTileTokens];
    __shared__ int smem_seq[kTileTokens];
    __shared__ int smem_live_count;

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int gid      = lane >> 2; // 0..7
    const int t        = lane & 3;  // 0..3
    const int layer_kv = blockIdx.x;
    const int layer_id = layer_kv / kv_heads;
    const int kv_h     = layer_kv % kv_heads;
    const int tile_idx = blockIdx.y;
    const int b        = blockIdx.z;

    pdl::wait_for_dependencies();

    // Determine active tokens in this 8-token tile.
    int base_tok = 0;
    if constexpr (!Ragged) {
        const int count = counts_or_tok2seq[b];
        const int col0  = tile_idx * kTileTokens;
        if (tid == 0) {
            smem_live_count = max(0, min(kTileTokens, count - col0));
        }
        base_tok = b * width_or_total + col0;
    } else {
        const int tok0 = tile_idx * kTileTokens;
        if (tid == 0) {
            smem_live_count = max(0, min(kTileTokens, width_or_total - tok0));
        }
        base_tok = tok0;
    }
    __syncthreads();

    const int live = smem_live_count;
    if (live <= 0) {
        if (tid == 0) pdl::trigger_dependents();
        return;
    }

    if (tid < live) {
        smem_pos[tid] = positions[base_tok + tid];
        smem_seq[tid] = Ragged ? counts_or_tok2seq[base_tok + tid] : b;
    }
    __syncthreads();

    const LayerDeviceDesc& L = desc.layers[layer_id];
    const int total_kv_rows  = kv_heads * head_dim;
    const int head_row_base  = kv_h * head_dim;

    // 2 row-passes of 64 rows each cover head_dim = 128 (1 pass if head_dim == 64).
    const int row_passes = (head_dim + 63) / 64;
    for (int pass = 0; pass < row_passes; ++pass) {
        const int local_row_base = pass * 64 + warp * 16;
        const int abs_row_base   = head_row_base + local_row_base;
        const bool active_warp   = local_row_base < head_dim;

        WarpMma32<Kind, 1> k_mma;
        WarpMma32<Kind, 1> v_mma;
        k_mma.zero();
        v_mma.zero();

        for (int k_base = 0; k_base < hidden; k_base += 32) {
            constexpr int kVecsTotal = kTileTokens * 4;
            for (int idx = tid; idx < kVecsTotal; idx += kWarps * 32) {
                const int lc = idx >> 2;
                const int lk = (idx & 3) << 3;
                uint4 val    = make_uint4(0, 0, 0, 0);
                if (lc < live) {
                    val = *reinterpret_cast<const uint4*>(
                        context + std::int64_t(base_tok + lc) * hidden + k_base + lk);
                }
                *reinterpret_cast<uint4*>(&smem_x[lc][lk]) = val;
            }
            __syncthreads();

            if (active_warp) {
                k_mma.step(L.k_qdata, L.k_scales, abs_row_base, total_kv_rows, k_base, hidden,
                           smem_x);
                v_mma.step(L.v_qdata, L.v_scales, abs_row_base, total_kv_rows, k_base, hidden,
                           smem_x);
            }
            __syncthreads();
        }

        if (active_warp) {
            k_mma.apply_row_scales(L.k_scales, abs_row_base, total_kv_rows);
            v_mma.apply_row_scales(L.v_scales, abs_row_base, total_kv_rows);

            const int d0 = local_row_base + gid;
            const int d1 = d0 + 8;
            const int c0 = 2 * t;
            const int c1 = c0 + 1;
            if (d0 < head_dim) {
                if (c0 < live) {
                    smem_k_raw[c0][d0] = k_mma.acc[0][0];
                    smem_v_raw[c0][d0] = v_mma.acc[0][0];
                }
                if (c1 < live) {
                    smem_k_raw[c1][d0] = k_mma.acc[0][1];
                    smem_v_raw[c1][d0] = v_mma.acc[0][1];
                }
            }
            if (d1 < head_dim) {
                if (c0 < live) {
                    smem_k_raw[c0][d1] = k_mma.acc[0][2];
                    smem_v_raw[c0][d1] = v_mma.acc[0][2];
                }
                if (c1 < live) {
                    smem_k_raw[c1][d1] = k_mma.acc[0][3];
                    smem_v_raw[c1][d1] = v_mma.acc[0][3];
                }
            }
        }
        __syncthreads();
    }

    // Apply exact per-head plain RMSNorm + split-half 1D RoPE to K, and BF16->FP16 to V.
    const int half_dim = head_dim >> 1;
    __shared__ float smem_sums[kWarps];
    __shared__ float smem_inv_rms;

    for (int c = 0; c < live; ++c) {
        const float kv = tid < head_dim ? smem_k_raw[c][tid] : 0.0f;
        const float sq = block_reduce_sum<kWarps * 32>(kv * kv, smem_sums);
        if (tid == 0) smem_inv_rms = rsqrtf(sq / float(head_dim) + eps);
        __syncthreads();
        const float inv_rms = smem_inv_rms;

        const int pos             = smem_pos[c];
        const int seq             = smem_seq[c];
        const std::uint32_t slot  = static_cast<std::uint32_t>(pos) % capacity;
        const std::int64_t k_off  = L.k_offsets[seq];
        const std::int64_t v_off  = L.v_offsets[seq];
        const std::int64_t elem_off =
            (std::int64_t(kv_h) * padded_capacity + std::int64_t(slot)) * head_dim;

        auto* dst_k = reinterpret_cast<__nv_bfloat16*>(L.k_cache_base + k_off + L.k_field_offset) +
                      elem_off;
        auto* dst_v_base = L.v_cache_base + v_off + L.v_field_offset;

        if (tid < half_dim) {
            const float n0 = smem_k_raw[c][tid] * inv_rms * __bfloat162float(L.k_norm[tid]);
            const float n1 =
                smem_k_raw[c][tid + half_dim] * inv_rms * __bfloat162float(L.k_norm[tid + half_dim]);
            const double freq =
                pow(static_cast<double>(theta), -2.0 * static_cast<double>(tid) / double(head_dim));
            const double angle = static_cast<double>(pos) * freq;
            double s_d = 0.0, c_d = 0.0;
            sincos(angle, &s_d, &c_d);
            const float c_ang = static_cast<float>(c_d);
            const float s_ang = static_cast<float>(s_d);
            dst_k[tid]            = __float2bfloat16_rn(n0 * c_ang - n1 * s_ang);
            dst_k[tid + half_dim] = __float2bfloat16_rn(n1 * c_ang + n0 * s_ang);
        }

        if (tid < head_dim) {
            // Semantic BF16 rounding boundary for V before FP16 storage!
            const __nv_bfloat16 v_bf = __float2bfloat16_rn(smem_v_raw[c][tid]);
            if (L.v_is_fp16) {
                reinterpret_cast<__half*>(dst_v_base)[elem_off + tid] =
                    __float2half_rn(__bfloat162float(v_bf));
            } else {
                reinterpret_cast<__nv_bfloat16*>(dst_v_base)[elem_off + tid] = v_bf;
            }
        }
        __syncthreads();
    }

    if (tid == 0) pdl::trigger_dependents();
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

    const int tiles_per_row = (static_cast<int>(envelope.max_count) + kTileTokens - 1) / kTileTokens;
    const dim3 grid(static_cast<unsigned>(kContextLayers) * profile.kv_heads, tiles_per_row, batch);
    const dim3 block(kWarps * 32);

    detail::dispatch_weight_kind(kind, [&]<WeightKind K>() {
        CUDA_CHECK(pdl::launch_dependent(
            {grid, block, 0, execution.stream()}, &context_kv_materialize_kernel<K, false>,
            static_cast<const __nv_bfloat16*>(context.data),
            static_cast<const std::int32_t*>(positions.data),
            static_cast<const std::int32_t*>(counts.data), desc, profile.hidden_size,
            profile.head_dim, profile.kv_heads, width, profile.capacity, padded_cap,
            profile.epsilon, profile.theta));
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

    const int num_tiles = (total + kTileTokens - 1) / kTileTokens;
    const dim3 grid(static_cast<unsigned>(kContextLayers) * profile.kv_heads, num_tiles, 1);
    const dim3 block(kWarps * 32);

    detail::dispatch_weight_kind(kind, [&]<WeightKind K>() {
        CUDA_CHECK(pdl::launch_dependent(
            {grid, block, 0, execution.stream()}, &context_kv_materialize_kernel<K, true>,
            static_cast<const __nv_bfloat16*>(context.data),
            static_cast<const std::int32_t*>(positions.data),
            static_cast<const std::int32_t*>(ragged.token_to_seq.data), desc, profile.hidden_size,
            profile.head_dim, profile.kv_heads, total, profile.capacity, padded_cap,
            profile.epsilon, profile.theta));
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
