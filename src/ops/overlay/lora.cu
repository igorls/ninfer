#include "ninfer/ops/overlay.h"

#include "ops/common/host/operands.h"
#include "ops/common/quant/nvfp4.cuh"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

namespace operand       = common::operand;
constexpr int kThreads  = 256;
constexpr int kWarps    = kThreads / 32;
constexpr int kRowChunk = 8;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffU, v, offset);
    }
    return v;
}

__device__ __forceinline__ void bf16_8_to_f32(const uint4 packed, float (&out)[8]) {
    const auto* h2 = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(h2[j]);
        out[2 * j]     = f.x;
        out[2 * j + 1] = f.y;
    }
}

__device__ __forceinline__ uint4 f32_to_bf16_8(const float (&in)[8]) {
    uint4 packed;
    auto* h2 = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        h2[j] = __floats2bfloat162_rn(in[2 * j], in[2 * j + 1]);
    }
    return packed;
}

__device__ __forceinline__ float apply_activation(float z, std::uint8_t act) {
    if (act == static_cast<std::uint8_t>(LoraActivation::Relu)) {
        return fmaxf(z, 0.0F);
    }
    if (act == static_cast<std::uint8_t>(LoraActivation::Silu)) {
        return z / (1.0F + expf(-z));
    }
    return z;
}

__device__ __forceinline__ const LoraTargetDevice& select_target(const LoraLayerDevice& layer,
                                                                 LoraTarget target) {
    switch (target) {
        case LoraTarget::AttnInOut: return layer.attn_in_out;
        case LoraTarget::MlpInOut: return layer.mlp_in_out;
        case LoraTarget::AttnOut: return layer.attn_out;
        case LoraTarget::SharedMlpDown: return layer.shared_mlp_down;
    }
    return layer.attn_in_out;
}

__device__ __forceinline__ void apply_b_and_store_output(
    __nv_bfloat16* out_col, int out_dim, int rank, const float* b_cols,
    const float* row_norm_scale, const float* z_smem, bool any_nonzero, float req_scale, int tid) {
    for (int base = tid * 8; base < out_dim; base += kThreads * 8) {
        float dv[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
        if (any_nonzero) {
            for (int k = 0; k < rank; ++k) {
                const float zk = z_smem[k];
                if (zk == 0.0F) continue;
                const float* bk = b_cols + std::int64_t(k) * out_dim + base;
                const float4 b0 = *reinterpret_cast<const float4*>(bk);
                const float4 b1 = *reinterpret_cast<const float4*>(bk + 4);
                dv[0]           = fmaf(zk, b0.x, dv[0]);
                dv[1]           = fmaf(zk, b0.y, dv[1]);
                dv[2]           = fmaf(zk, b0.z, dv[2]);
                dv[3]           = fmaf(zk, b0.w, dv[3]);
                dv[4]           = fmaf(zk, b1.x, dv[4]);
                dv[5]           = fmaf(zk, b1.y, dv[5]);
                dv[6]           = fmaf(zk, b1.z, dv[6]);
                dv[7]           = fmaf(zk, b1.w, dv[7]);
            }
        }
        const uint4 out_raw = *reinterpret_cast<const uint4*>(out_col + base);
        float ov[8];
        bf16_8_to_f32(out_raw, ov);
#pragma unroll
        for (int j = 0; j < 8; ++j) ov[j] = fmaf(req_scale, dv[j], ov[j]);
        if (row_norm_scale) {
            const float4 d0 = *reinterpret_cast<const float4*>(row_norm_scale + base);
            const float4 d1 = *reinterpret_cast<const float4*>(row_norm_scale + base + 4);
            const float ds[8]{d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ov[j] *= fmaf(req_scale, ds[j] - 1.0F, 1.0F);
            }
        }
        *reinterpret_cast<uint4*>(out_col + base) = f32_to_bf16_8(ov);
    }
}

__global__ __launch_bounds__(kThreads) void lora_residual_add_kernel(
    const __nv_bfloat16* __restrict__ input_data, __nv_bfloat16* __restrict__ output_data,
    int in_dim, int out_dim, int columns, int tokens_per_row,
    const std::int32_t* __restrict__ token_to_row, LoraTarget target, std::uint32_t layer,
    const LoraOverlayDeviceSlot* __restrict__ device_slots,
    const RowOverlayBinding* __restrict__ row_bindings) {
    const int col = static_cast<int>(blockIdx.x);
    if (col >= columns) return;

    const int row                   = token_to_row ? token_to_row[col] : (col / tokens_per_row);
    const RowOverlayBinding binding = row_bindings[row];
    const std::int32_t slot_idx     = binding.lora_slot;
    const float req_scale           = binding.lora_scale;

    if (slot_idx < 0 || slot_idx >= static_cast<std::int32_t>(kMaxOverlaySlots) ||
        req_scale == 0.0F) {
        return;
    }

    const LoraOverlayDeviceSlot& slot = device_slots[slot_idx];
    if (!slot.active || layer >= slot.num_layers) {
        return;
    }

    const LoraTargetDevice& desc = select_target(slot.layers[layer], target);
    const int desc_in            = desc.in_dim ? desc.in_dim : static_cast<int>(slot.hidden_size);
    const int desc_out           = desc.out_dim ? desc.out_dim : static_cast<int>(slot.hidden_size);
    const int rank               = desc.rank;
    const float* row_norm_scale  = desc.row_norm_scale;
    const bool has_lora          = (rank > 0 && rank <= static_cast<int>(kMaxLoraRank) &&
                           desc.a_rows != nullptr && desc.b_cols != nullptr);
    if ((!has_lora && !row_norm_scale) || desc_in != in_dim || desc_out != out_dim) {
        return;
    }

    const int tid                 = static_cast<int>(threadIdx.x);
    const int warp                = tid >> 5;
    const int lane                = tid & 31;
    const __nv_bfloat16* in_col   = input_data + std::int64_t(col) * in_dim;
    __nv_bfloat16* out_col        = output_data + std::int64_t(col) * out_dim;
    const float* a_rows           = desc.a_rows;
    const float* b_cols           = desc.b_cols;
    const float* bias             = desc.bias;
    const std::uint8_t activation = desc.activation;
    const bool norm_input         = (desc.norm_input != 0);

    __shared__ float warp_dots[kRowChunk][kWarps];
    __shared__ float z_smem[kMaxLoraRank];
    __shared__ float inv_norm_s;
    __shared__ int any_nonzero;

    if (tid == 0) {
        any_nonzero = 0;
        inv_norm_s  = 1.0F;
    }

    if (!has_lora) {
        apply_b_and_store_output(out_col, out_dim, 0, nullptr, row_norm_scale, z_smem, false,
                                 req_scale, tid);
        return;
    }

    // Fast register-cached path for in_dim == 2048 (AttnInOut / MlpInOut).
    if (in_dim == kThreads * 8) {
        const int base    = tid * 8;
        const uint4 x_raw = *reinterpret_cast<const uint4*>(in_col + base);
        float xv[8];
        bf16_8_to_f32(x_raw, xv);

        if (norm_input) {
            float local_sq = 0.0F;
#pragma unroll
            for (int j = 0; j < 8; ++j) local_sq = fmaf(xv[j], xv[j], local_sq);
            const float wsum = warp_sum(local_sq);
            if (lane == 0) warp_dots[0][warp] = wsum;
            __syncthreads();
            if (tid == 0) {
                float total_sq = 0.0F;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) total_sq += warp_dots[0][w];
                inv_norm_s = 1.0F / sqrtf(total_sq + 1.0e-6F);
            }
            __syncthreads();
            const float inv = inv_norm_s;
#pragma unroll
            for (int j = 0; j < 8; ++j) xv[j] *= inv;
        }

        for (int k0 = 0; k0 < rank; k0 += kRowChunk) {
            const int count = (rank - k0 < kRowChunk) ? (rank - k0) : kRowChunk;
            for (int dk = 0; dk < count; ++dk) {
                const float* ak = a_rows + std::int64_t(k0 + dk) * in_dim + base;
                const float4 a0 = *reinterpret_cast<const float4*>(ak);
                const float4 a1 = *reinterpret_cast<const float4*>(ak + 4);
                float acc       = 0.0F;
                acc             = fmaf(a0.x, xv[0], acc);
                acc             = fmaf(a0.y, xv[1], acc);
                acc             = fmaf(a0.z, xv[2], acc);
                acc             = fmaf(a0.w, xv[3], acc);
                acc             = fmaf(a1.x, xv[4], acc);
                acc             = fmaf(a1.y, xv[5], acc);
                acc             = fmaf(a1.z, xv[6], acc);
                acc             = fmaf(a1.w, xv[7], acc);
                const float sum = warp_sum(acc);
                if (lane == 0) warp_dots[dk][warp] = sum;
            }
            __syncthreads();
            if (tid < count) {
                float total = 0.0F;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) total += warp_dots[tid][w];
                const int k = k0 + tid;
                if (bias) total += bias[k];
                const float z = apply_activation(total, activation);
                z_smem[k]     = z;
                if (z != 0.0F) atomicOr(&any_nonzero, 1);
            }
            __syncthreads();
        }

        if (!any_nonzero && !row_norm_scale) return;
        apply_b_and_store_output(out_col, out_dim, rank, b_cols, row_norm_scale, z_smem,
                                 any_nonzero != 0, req_scale, tid);
        return;
    }

    // Fast register-cached path for in_dim == 4096 (QSA AttnOut).
    if (in_dim == kThreads * 16) {
        const int base     = tid * 16;
        const uint4 x_raw0 = *reinterpret_cast<const uint4*>(in_col + base);
        const uint4 x_raw1 = *reinterpret_cast<const uint4*>(in_col + base + 8);
        float xv0[8], xv1[8];
        bf16_8_to_f32(x_raw0, xv0);
        bf16_8_to_f32(x_raw1, xv1);

        if (norm_input) {
            float local_sq = 0.0F;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                local_sq = fmaf(xv0[j], xv0[j], local_sq);
                local_sq = fmaf(xv1[j], xv1[j], local_sq);
            }
            const float wsum = warp_sum(local_sq);
            if (lane == 0) warp_dots[0][warp] = wsum;
            __syncthreads();
            if (tid == 0) {
                float total_sq = 0.0F;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) total_sq += warp_dots[0][w];
                inv_norm_s = 1.0F / sqrtf(total_sq + 1.0e-6F);
            }
            __syncthreads();
            const float inv = inv_norm_s;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                xv0[j] *= inv;
                xv1[j] *= inv;
            }
        }

        for (int k0 = 0; k0 < rank; k0 += kRowChunk) {
            const int count = (rank - k0 < kRowChunk) ? (rank - k0) : kRowChunk;
            for (int dk = 0; dk < count; ++dk) {
                const float* ak = a_rows + std::int64_t(k0 + dk) * in_dim + base;
                const float4 a0 = *reinterpret_cast<const float4*>(ak);
                const float4 a1 = *reinterpret_cast<const float4*>(ak + 4);
                const float4 a2 = *reinterpret_cast<const float4*>(ak + 8);
                const float4 a3 = *reinterpret_cast<const float4*>(ak + 12);
                float acc       = 0.0F;
                acc             = fmaf(a0.x, xv0[0], acc);
                acc             = fmaf(a0.y, xv0[1], acc);
                acc             = fmaf(a0.z, xv0[2], acc);
                acc             = fmaf(a0.w, xv0[3], acc);
                acc             = fmaf(a1.x, xv0[4], acc);
                acc             = fmaf(a1.y, xv0[5], acc);
                acc             = fmaf(a1.z, xv0[6], acc);
                acc             = fmaf(a1.w, xv0[7], acc);
                acc             = fmaf(a2.x, xv1[0], acc);
                acc             = fmaf(a2.y, xv1[1], acc);
                acc             = fmaf(a2.z, xv1[2], acc);
                acc             = fmaf(a2.w, xv1[3], acc);
                acc             = fmaf(a3.x, xv1[4], acc);
                acc             = fmaf(a3.y, xv1[5], acc);
                acc             = fmaf(a3.z, xv1[6], acc);
                acc             = fmaf(a3.w, xv1[7], acc);
                const float sum = warp_sum(acc);
                if (lane == 0) warp_dots[dk][warp] = sum;
            }
            __syncthreads();
            if (tid < count) {
                float total = 0.0F;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) total += warp_dots[tid][w];
                const int k = k0 + tid;
                if (bias) total += bias[k];
                const float z = apply_activation(total, activation);
                z_smem[k]     = z;
                if (z != 0.0F) atomicOr(&any_nonzero, 1);
            }
            __syncthreads();
        }

        if (!any_nonzero && !row_norm_scale) return;
        apply_b_and_store_output(out_col, out_dim, rank, b_cols, row_norm_scale, z_smem,
                                 any_nonzero != 0, req_scale, tid);
        return;
    }

    // General path for arbitrary in_dim % 8 == 0, out_dim % 8 == 0.
    if (norm_input) {
        float local_sq = 0.0F;
        for (int base = tid * 8; base < in_dim; base += kThreads * 8) {
            const uint4 x_raw = *reinterpret_cast<const uint4*>(in_col + base);
            float xv[8];
            bf16_8_to_f32(x_raw, xv);
#pragma unroll
            for (int j = 0; j < 8; ++j) local_sq = fmaf(xv[j], xv[j], local_sq);
        }
        const float wsum = warp_sum(local_sq);
        if (lane == 0) warp_dots[0][warp] = wsum;
        __syncthreads();
        if (tid == 0) {
            float total_sq = 0.0F;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) total_sq += warp_dots[0][w];
            inv_norm_s = 1.0F / sqrtf(total_sq + 1.0e-6F);
        }
        __syncthreads();
    }
    const float inv = inv_norm_s;

    for (int k0 = 0; k0 < rank; k0 += kRowChunk) {
        const int count = (rank - k0 < kRowChunk) ? (rank - k0) : kRowChunk;
        for (int dk = 0; dk < count; ++dk) {
            const float* ak_base = a_rows + std::int64_t(k0 + dk) * in_dim;
            float acc            = 0.0F;
            for (int base = tid * 8; base < in_dim; base += kThreads * 8) {
                const uint4 x_raw = *reinterpret_cast<const uint4*>(in_col + base);
                float xv[8];
                bf16_8_to_f32(x_raw, xv);
                if (norm_input) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) xv[j] *= inv;
                }
                const float4 a0 = *reinterpret_cast<const float4*>(ak_base + base);
                const float4 a1 = *reinterpret_cast<const float4*>(ak_base + base + 4);
                acc             = fmaf(a0.x, xv[0], acc);
                acc             = fmaf(a0.y, xv[1], acc);
                acc             = fmaf(a0.z, xv[2], acc);
                acc             = fmaf(a0.w, xv[3], acc);
                acc             = fmaf(a1.x, xv[4], acc);
                acc             = fmaf(a1.y, xv[5], acc);
                acc             = fmaf(a1.z, xv[6], acc);
                acc             = fmaf(a1.w, xv[7], acc);
            }
            const float sum = warp_sum(acc);
            if (lane == 0) warp_dots[dk][warp] = sum;
        }
        __syncthreads();
        if (tid < count) {
            float total = 0.0F;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) total += warp_dots[tid][w];
            const int k = k0 + tid;
            if (bias) total += bias[k];
            const float z = apply_activation(total, activation);
            z_smem[k]     = z;
            if (z != 0.0F) atomicOr(&any_nonzero, 1);
        }
        __syncthreads();
    }

    if (!any_nonzero && !row_norm_scale) return;
    apply_b_and_store_output(out_col, out_dim, rank, b_cols, row_norm_scale, z_smem,
                             any_nonzero != 0, req_scale, tid);
}

__global__ __launch_bounds__(kThreads) void lora_gdn_attn_out_add_kernel(
    const __nv_bfloat16* __restrict__ recurrent_data,
    const __nv_bfloat16* __restrict__ norm_weight_data, const __nv_bfloat16* __restrict__ z_data,
    float eps, __nv_bfloat16* __restrict__ output_data, int head_dim, int num_heads, int out_dim,
    int columns, int tokens_per_row, const std::int32_t* __restrict__ token_to_row,
    std::uint32_t layer, const LoraOverlayDeviceSlot* __restrict__ device_slots,
    const RowOverlayBinding* __restrict__ row_bindings) {
    const int col = static_cast<int>(blockIdx.x);
    if (col >= columns) return;

    const int row                   = token_to_row ? token_to_row[col] : (col / tokens_per_row);
    const RowOverlayBinding binding = row_bindings[row];
    const std::int32_t slot_idx     = binding.lora_slot;
    const float req_scale           = binding.lora_scale;

    if (slot_idx < 0 || slot_idx >= static_cast<std::int32_t>(kMaxOverlaySlots) ||
        req_scale == 0.0F) {
        return;
    }

    const LoraOverlayDeviceSlot& slot = device_slots[slot_idx];
    if (!slot.active || layer >= slot.num_layers) return;

    const LoraTargetDevice& desc = slot.layers[layer].attn_out;
    const int in_dim             = head_dim * num_heads;
    const int desc_in            = desc.in_dim ? desc.in_dim : in_dim;
    const int desc_out           = desc.out_dim ? desc.out_dim : static_cast<int>(slot.hidden_size);
    const int rank               = desc.rank;
    const float* row_norm_scale  = desc.row_norm_scale;
    const bool has_lora          = (rank > 0 && rank <= static_cast<int>(kMaxLoraRank) &&
                           desc.a_rows != nullptr && desc.b_cols != nullptr);
    if ((!has_lora && !row_norm_scale) || desc_in != in_dim || desc_out != out_dim) {
        return;
    }

    const int tid                 = static_cast<int>(threadIdx.x);
    const int warp                = tid >> 5;
    const int lane                = tid & 31;
    const __nv_bfloat16* rec_col  = recurrent_data + std::int64_t(col) * in_dim;
    const __nv_bfloat16* z_col    = z_data + std::int64_t(col) * in_dim;
    __nv_bfloat16* out_col        = output_data + std::int64_t(col) * out_dim;
    const float* a_rows           = desc.a_rows;
    const float* b_cols           = desc.b_cols;
    const float* bias             = desc.bias;
    const std::uint8_t activation = desc.activation;
    const bool norm_input         = (desc.norm_input != 0);

    __shared__ float warp_dots[kRowChunk][kWarps];
    __shared__ float z_smem[kMaxLoraRank];
    __shared__ float head_inv_rms[256];
    __shared__ float inv_norm_s;
    __shared__ int any_nonzero;

    if (tid == 0) {
        any_nonzero = 0;
        inv_norm_s  = 1.0F;
    }

    if (!has_lora) {
        apply_b_and_store_output(out_col, out_dim, 0, nullptr, row_norm_scale, z_smem, false,
                                 req_scale, tid);
        return;
    }

    // Fast quarter-warp register-cached path for Qwen4 GDN: D=128, H_v=32 -> in_dim=4096.
    // 256 threads = 32 heads x 8 threads/head, 16 elements/thread.
    if (head_dim == 128 && num_heads == 32) {
        const int head      = tid >> 3;
        const int sub       = tid & 7;
        const int d_base    = sub * 16;
        const int flat_base = head * 128 + d_base;

        float rec0[8], rec1[8], zv0[8], zv1[8], nw0[8], nw1[8];
        bf16_8_to_f32(*reinterpret_cast<const uint4*>(rec_col + flat_base), rec0);
        bf16_8_to_f32(*reinterpret_cast<const uint4*>(rec_col + flat_base + 8), rec1);
        bf16_8_to_f32(*reinterpret_cast<const uint4*>(z_col + flat_base), zv0);
        bf16_8_to_f32(*reinterpret_cast<const uint4*>(z_col + flat_base + 8), zv1);
        bf16_8_to_f32(*reinterpret_cast<const uint4*>(norm_weight_data + d_base), nw0);
        bf16_8_to_f32(*reinterpret_cast<const uint4*>(norm_weight_data + d_base + 8), nw1);

        float sq = 0.0F;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sq = fmaf(rec0[j], rec0[j], sq);
            sq = fmaf(rec1[j], rec1[j], sq);
        }
        // Quarter-warp reduction across 8 threads owning the same head (sub = 0..7).
        sq += __shfl_xor_sync(0xffffffffU, sq, 1);
        sq += __shfl_xor_sync(0xffffffffU, sq, 2);
        sq += __shfl_xor_sync(0xffffffffU, sq, 4);
        const float inv_rms = 1.0F / sqrtf(sq * (1.0F / 128.0F) + eps);

        float xv0[8], xv1[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float g0 = 1.0F / (1.0F + expf(-zv0[j]));
            const float g1 = 1.0F / (1.0F + expf(-zv1[j]));
            xv0[j]         = rec0[j] * inv_rms * nw0[j] * g0;
            xv1[j]         = rec1[j] * inv_rms * nw1[j] * g1;
        }

        if (norm_input) {
            float local_sq = 0.0F;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                local_sq = fmaf(xv0[j], xv0[j], local_sq);
                local_sq = fmaf(xv1[j], xv1[j], local_sq);
            }
            const float wsum = warp_sum(local_sq);
            if (lane == 0) warp_dots[0][warp] = wsum;
            __syncthreads();
            if (tid == 0) {
                float total_sq = 0.0F;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) total_sq += warp_dots[0][w];
                inv_norm_s = 1.0F / sqrtf(total_sq + 1.0e-6F);
            }
            __syncthreads();
            const float inv = inv_norm_s;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                xv0[j] *= inv;
                xv1[j] *= inv;
            }
        }

        for (int k0 = 0; k0 < rank; k0 += kRowChunk) {
            const int count = (rank - k0 < kRowChunk) ? (rank - k0) : kRowChunk;
            for (int dk = 0; dk < count; ++dk) {
                const float* ak = a_rows + std::int64_t(k0 + dk) * in_dim + flat_base;
                const float4 a0 = *reinterpret_cast<const float4*>(ak);
                const float4 a1 = *reinterpret_cast<const float4*>(ak + 4);
                const float4 a2 = *reinterpret_cast<const float4*>(ak + 8);
                const float4 a3 = *reinterpret_cast<const float4*>(ak + 12);
                float acc       = 0.0F;
                acc             = fmaf(a0.x, xv0[0], acc);
                acc             = fmaf(a0.y, xv0[1], acc);
                acc             = fmaf(a0.z, xv0[2], acc);
                acc             = fmaf(a0.w, xv0[3], acc);
                acc             = fmaf(a1.x, xv0[4], acc);
                acc             = fmaf(a1.y, xv0[5], acc);
                acc             = fmaf(a1.z, xv0[6], acc);
                acc             = fmaf(a1.w, xv0[7], acc);
                acc             = fmaf(a2.x, xv1[0], acc);
                acc             = fmaf(a2.y, xv1[1], acc);
                acc             = fmaf(a2.z, xv1[2], acc);
                acc             = fmaf(a2.w, xv1[3], acc);
                acc             = fmaf(a3.x, xv1[4], acc);
                acc             = fmaf(a3.y, xv1[5], acc);
                acc             = fmaf(a3.z, xv1[6], acc);
                acc             = fmaf(a3.w, xv1[7], acc);
                const float sum = warp_sum(acc);
                if (lane == 0) warp_dots[dk][warp] = sum;
            }
            __syncthreads();
            if (tid < count) {
                float total = 0.0F;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) total += warp_dots[tid][w];
                const int k = k0 + tid;
                if (bias) total += bias[k];
                const float z = apply_activation(total, activation);
                z_smem[k]     = z;
                if (z != 0.0F) atomicOr(&any_nonzero, 1);
            }
            __syncthreads();
        }

        if (!any_nonzero && !row_norm_scale) return;
        apply_b_and_store_output(out_col, out_dim, rank, b_cols, row_norm_scale, z_smem,
                                 any_nonzero != 0, req_scale, tid);
        return;
    }

    // General path for arbitrary head_dim % 8 == 0 and num_heads <= 256.
    // One warp per head computes inv_rms for that head.
    for (int h = warp; h < num_heads; h += kWarps) {
        float sq = 0.0F;
        for (int d = lane * 8; d < head_dim; d += 32 * 8) {
            float rec[8];
            bf16_8_to_f32(*reinterpret_cast<const uint4*>(rec_col + h * head_dim + d), rec);
#pragma unroll
            for (int j = 0; j < 8; ++j) sq = fmaf(rec[j], rec[j], sq);
        }
        const float sum = warp_sum(sq);
        if (lane == 0) {
            head_inv_rms[h] = 1.0F / sqrtf(sum / static_cast<float>(head_dim) + eps);
        }
    }
    __syncthreads();

    if (norm_input) {
        float local_sq = 0.0F;
        for (int base = tid * 8; base < in_dim; base += kThreads * 8) {
            const int h = base / head_dim;
            const int d = base % head_dim;
            float rec[8], zv[8], nw[8];
            bf16_8_to_f32(*reinterpret_cast<const uint4*>(rec_col + base), rec);
            bf16_8_to_f32(*reinterpret_cast<const uint4*>(z_col + base), zv);
            bf16_8_to_f32(*reinterpret_cast<const uint4*>(norm_weight_data + d), nw);
            const float ir = head_inv_rms[h];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = rec[j] * ir * nw[j] * (1.0F / (1.0F + expf(-zv[j])));
                local_sq      = fmaf(v, v, local_sq);
            }
        }
        const float wsum = warp_sum(local_sq);
        if (lane == 0) warp_dots[0][warp] = wsum;
        __syncthreads();
        if (tid == 0) {
            float total_sq = 0.0F;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) total_sq += warp_dots[0][w];
            inv_norm_s = 1.0F / sqrtf(total_sq + 1.0e-6F);
        }
        __syncthreads();
    }
    const float inv = inv_norm_s;

    for (int k0 = 0; k0 < rank; k0 += kRowChunk) {
        const int count = (rank - k0 < kRowChunk) ? (rank - k0) : kRowChunk;
        for (int dk = 0; dk < count; ++dk) {
            const float* ak_base = a_rows + std::int64_t(k0 + dk) * in_dim;
            float acc            = 0.0F;
            for (int base = tid * 8; base < in_dim; base += kThreads * 8) {
                const int h = base / head_dim;
                const int d = base % head_dim;
                float rec[8], zv[8], nw[8];
                bf16_8_to_f32(*reinterpret_cast<const uint4*>(rec_col + base), rec);
                bf16_8_to_f32(*reinterpret_cast<const uint4*>(z_col + base), zv);
                bf16_8_to_f32(*reinterpret_cast<const uint4*>(norm_weight_data + d), nw);
                const float ir  = head_inv_rms[h] * inv;
                const float4 a0 = *reinterpret_cast<const float4*>(ak_base + base);
                const float4 a1 = *reinterpret_cast<const float4*>(ak_base + base + 4);
                float xv[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    xv[j] = rec[j] * ir * nw[j] * (1.0F / (1.0F + expf(-zv[j])));
                }
                acc = fmaf(a0.x, xv[0], acc);
                acc = fmaf(a0.y, xv[1], acc);
                acc = fmaf(a0.z, xv[2], acc);
                acc = fmaf(a0.w, xv[3], acc);
                acc = fmaf(a1.x, xv[4], acc);
                acc = fmaf(a1.y, xv[5], acc);
                acc = fmaf(a1.z, xv[6], acc);
                acc = fmaf(a1.w, xv[7], acc);
            }
            const float sum = warp_sum(acc);
            if (lane == 0) warp_dots[dk][warp] = sum;
        }
        __syncthreads();
        if (tid < count) {
            float total = 0.0F;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) total += warp_dots[tid][w];
            const int k = k0 + tid;
            if (bias) total += bias[k];
            const float z = apply_activation(total, activation);
            z_smem[k]     = z;
            if (z != 0.0F) atomicOr(&any_nonzero, 1);
        }
        __syncthreads();
    }

    if (!any_nonzero && !row_norm_scale) return;
    apply_b_and_store_output(out_col, out_dim, rank, b_cols, row_norm_scale, z_smem,
                             any_nonzero != 0, req_scale, tid);
}

__device__ __forceinline__ float2 load_shared_act_pair(LoraMoeActivationFormat fmt,
                                                       const void* shared_act, int col,
                                                       int columns, int inter_dim, int i2) {
    if (fmt == LoraMoeActivationFormat::F32TokenMajor) {
        const auto* f = static_cast<const float*>(shared_act);
        return *reinterpret_cast<const float2*>(f + std::int64_t(col) * inter_dim + i2);
    }
    // Bf16Split2: plane 0 hi[col * I + i], plane 1 lo[(columns + col) * I + i]
    const auto* bf      = static_cast<const __nv_bfloat16*>(shared_act);
    const std::int64_t off0 = std::int64_t(col) * inter_dim + i2;
    const std::int64_t off1 = std::int64_t(columns + col) * inter_dim + i2;
    const float2 hi     = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bf + off0));
    const float2 lo     = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bf + off1));
    return make_float2(hi.x + lo.x, hi.y + lo.y);
}

__device__ __forceinline__ float2 load_routed_act_pair(LoraMoeActivationFormat fmt,
                                                       const void* routed_act,
                                                       const std::uint8_t* routed_scales,
                                                       int src_row, int inter_dim, int i2,
                                                       float inv_down_div) {
    if (fmt == LoraMoeActivationFormat::F32TokenMajor ||
        fmt == LoraMoeActivationFormat::F32Packed) {
        const auto* f = static_cast<const float*>(routed_act);
        return *reinterpret_cast<const float2*>(f + std::int64_t(src_row) * inter_dim + i2);
    }
    // Nvfp4TokenMajor / Nvfp4Packed: codes[src_row * (I/2) + pair], scales[src_row * (I/16) + group]
    const auto* codes        = static_cast<const std::uint8_t*>(routed_act);
    const std::uint8_t code  = codes[std::int64_t(src_row) * (inter_dim / 2) + (i2 >> 1)];
    const std::uint8_t sc    = routed_scales[std::int64_t(src_row) * (inter_dim / 16) + (i2 >> 4)];
    if (sc == 0) return make_float2(0.0F, 0.0F);
    const float scale        = common::decode_e4m3(sc) * inv_down_div;
    const float2 dec         = common::decode_nvfp4_e2m1x2(code);
    return make_float2(dec.x * scale, dec.y * scale);
}

__global__ __launch_bounds__(kThreads) void lora_moe_down_combine_kernel(
    __nv_bfloat16* shared_buf, __nv_bfloat16* routed_buf, __nv_bfloat16* output_buf,
    LoraMoeOutputMode mode, LoraMoeIntermediates inter, int hidden, int columns, int tokens_per_row,
    const std::int32_t* __restrict__ token_to_row, int token_offset, std::uint32_t layer,
    const LoraOverlayDeviceSlot* __restrict__ device_slots,
    const RowOverlayBinding* __restrict__ row_bindings) {
    const int col = static_cast<int>(blockIdx.x);
    if (col >= columns) return;

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int global_col = token_offset + col;
    const int row        = token_to_row ? token_to_row[global_col] : (global_col / tokens_per_row);
    const RowOverlayBinding binding = row_bindings[row];
    const std::int32_t slot_idx     = binding.lora_slot;
    const float req_scale           = binding.lora_scale;

    const auto passthrough_stock = [&]() {
        if (mode == LoraMoeOutputMode::Split2Combine) {
            const __nv_bfloat16* sh_col = shared_buf + std::int64_t(col) * hidden;
            const __nv_bfloat16* rt_col = routed_buf + std::int64_t(col) * hidden;
            __nv_bfloat16* out_col      = output_buf + std::int64_t(col) * hidden;
            for (int base = tid * 8; base < hidden; base += kThreads * 8) {
                float sv[8], rv[8];
                bf16_8_to_f32(*reinterpret_cast<const uint4*>(sh_col + base), sv);
                bf16_8_to_f32(*reinterpret_cast<const uint4*>(rt_col + base), rv);
#pragma unroll
                for (int j = 0; j < 8; ++j) sv[j] += rv[j];
                *reinterpret_cast<uint4*>(out_col + base) = f32_to_bf16_8(sv);
            }
        }
    };

    if (slot_idx < 0 || slot_idx >= static_cast<std::int32_t>(kMaxOverlaySlots) ||
        req_scale == 0.0F) {
        passthrough_stock();
        return;
    }

    const LoraOverlayDeviceSlot& slot = device_slots[slot_idx];
    if (!slot.active || layer >= slot.num_layers) {
        passthrough_stock();
        return;
    }

    const int inter_dim            = inter.intermediate_dim;
    const LoraTargetDevice& d_sh   = slot.layers[layer].shared_mlp_down;
    const LoraRoutedMoeDevice& d_rt = slot.layers[layer].routed_mlp_down;
    const int sh_in                = d_sh.in_dim ? d_sh.in_dim : inter_dim;
    const int sh_out               = d_sh.out_dim ? d_sh.out_dim : hidden;
    const bool has_sh = (d_sh.rank > 0 && d_sh.rank <= static_cast<int>(kMaxLoraRank) &&
                         d_sh.a_rows != nullptr && d_sh.b_cols != nullptr && sh_in == inter_dim &&
                         sh_out == hidden && inter.shared_act != nullptr &&
                         inter.shared_beta != nullptr);
    const bool has_sh_norm = (d_sh.row_norm_scale != nullptr && sh_out == hidden);
    const bool has_rt =
        (d_rt.rank > 0 && d_rt.rank <= static_cast<int>(kMaxLoraRank) &&
         d_rt.a_experts != nullptr && d_rt.b_shared_cols != nullptr &&
         d_rt.expert_to_slot != nullptr && d_rt.in_dim == inter_dim && d_rt.out_dim == hidden &&
         d_rt.num_selected > 0 && inter.routed_act != nullptr && inter.route_ids != nullptr &&
         inter.route_coeffs != nullptr && inter.top_k > 0);

    if (!has_sh && !has_sh_norm && !has_rt) {
        passthrough_stock();
        return;
    }

    __shared__ float warp_dots[kRowChunk][kWarps];
    __shared__ float z_sh_smem[kMaxLoraRank];
    __shared__ float z_rt_smem[kMaxLoraRank];
    __shared__ float inv_norm_s;
    __shared__ int any_sh_nonzero;
    __shared__ int any_rt_nonzero;

    if (tid == 0) {
        any_sh_nonzero = 0;
        any_rt_nonzero = 0;
        inv_norm_s     = 1.0F;
    }
    __syncthreads();

    // 1. Shared MLP down projection: z_sh[k] = beta[col] * act(A_sh[k] @ norm?(h_sh) + bias[k])
    if (has_sh) {
        const float bt = inter.shared_beta[col];
        if (bt != 0.0F) {
            const int rank_sh = d_sh.rank;
            if (inter_dim == kThreads * 2) {
                float2 hv = load_shared_act_pair(inter.shared_format, inter.shared_act, col,
                                                 columns, inter_dim, tid * 2);
                if (d_sh.norm_input) {
                    const float local_sq = fmaf(hv.x, hv.x, hv.y * hv.y);
                    const float wsum     = warp_sum(local_sq);
                    if (lane == 0) warp_dots[0][warp] = wsum;
                    __syncthreads();
                    if (tid == 0) {
                        float total_sq = 0.0F;
#pragma unroll
                        for (int w = 0; w < kWarps; ++w) total_sq += warp_dots[0][w];
                        inv_norm_s = 1.0F / sqrtf(total_sq + 1.0e-6F);
                    }
                    __syncthreads();
                    const float inv = inv_norm_s;
                    hv.x *= inv;
                    hv.y *= inv;
                }
                for (int k0 = 0; k0 < rank_sh; k0 += kRowChunk) {
                    const int count = (rank_sh - k0 < kRowChunk) ? (rank_sh - k0) : kRowChunk;
                    for (int dk = 0; dk < count; ++dk) {
                        const float2 av = *reinterpret_cast<const float2*>(
                            d_sh.a_rows + std::int64_t(k0 + dk) * inter_dim + tid * 2);
                        const float sum = warp_sum(fmaf(av.x, hv.x, av.y * hv.y));
                        if (lane == 0) warp_dots[dk][warp] = sum;
                    }
                    __syncthreads();
                    if (tid < count) {
                        float total = 0.0F;
#pragma unroll
                        for (int w = 0; w < kWarps; ++w) total += warp_dots[tid][w];
                        const int k = k0 + tid;
                        if (d_sh.bias) total += d_sh.bias[k];
                        const float z = bt * apply_activation(total, d_sh.activation);
                        z_sh_smem[k]  = z;
                        if (z != 0.0F) atomicOr(&any_sh_nonzero, 1);
                    }
                    __syncthreads();
                }
            } else {
                if (d_sh.norm_input) {
                    float local_sq = 0.0F;
                    for (int i2 = tid * 2; i2 < inter_dim; i2 += kThreads * 2) {
                        const float2 hv = load_shared_act_pair(inter.shared_format,
                                                               inter.shared_act, col, columns,
                                                               inter_dim, i2);
                        local_sq = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, local_sq));
                    }
                    const float wsum = warp_sum(local_sq);
                    if (lane == 0) warp_dots[0][warp] = wsum;
                    __syncthreads();
                    if (tid == 0) {
                        float total_sq = 0.0F;
#pragma unroll
                        for (int w = 0; w < kWarps; ++w) total_sq += warp_dots[0][w];
                        inv_norm_s = 1.0F / sqrtf(total_sq + 1.0e-6F);
                    }
                    __syncthreads();
                }
                const float inv = d_sh.norm_input ? inv_norm_s : 1.0F;
                for (int k0 = 0; k0 < rank_sh; k0 += kRowChunk) {
                    const int count = (rank_sh - k0 < kRowChunk) ? (rank_sh - k0) : kRowChunk;
                    for (int dk = 0; dk < count; ++dk) {
                        const float* a_row = d_sh.a_rows + std::int64_t(k0 + dk) * inter_dim;
                        float acc          = 0.0F;
                        for (int i2 = tid * 2; i2 < inter_dim; i2 += kThreads * 2) {
                            const float2 hv = load_shared_act_pair(
                                inter.shared_format, inter.shared_act, col, columns, inter_dim, i2);
                            const float2 av = *reinterpret_cast<const float2*>(a_row + i2);
                            acc             = fmaf(av.x, hv.x * inv, fmaf(av.y, hv.y * inv, acc));
                        }
                        const float sum = warp_sum(acc);
                        if (lane == 0) warp_dots[dk][warp] = sum;
                    }
                    __syncthreads();
                    if (tid < count) {
                        float total = 0.0F;
#pragma unroll
                        for (int w = 0; w < kWarps; ++w) total += warp_dots[tid][w];
                        const int k = k0 + tid;
                        if (d_sh.bias) total += d_sh.bias[k];
                        const float z = bt * apply_activation(total, d_sh.activation);
                        z_sh_smem[k]  = z;
                        if (z != 0.0F) atomicOr(&any_sh_nonzero, 1);
                    }
                    __syncthreads();
                }
            }
        }
    }

    // 2. Shared-B sparse-expert routed MLP down:
    //    z_rt[k] = sum_{j=0..K-1, slot=lut[e_j]>=0} coeff_j * (A_experts[slot, k] @ h_{col, j})
    if (has_rt) {
        const int rank_rt = d_rt.rank;
        if (tid < rank_rt) z_rt_smem[tid] = 0.0F;
        __syncthreads();

        const float inv_down_div = 1.0F / inter.routed_down_divisor;
        const bool is_packed = (inter.routed_format == LoraMoeActivationFormat::F32Packed ||
                                inter.routed_format == LoraMoeActivationFormat::Nvfp4Packed);

        for (int j = 0; j < inter.top_k; ++j) {
            const int a = col * inter.top_k + j;
            const int e = inter.route_ids[a];
            if (e < 0 || static_cast<std::uint32_t>(e) >= d_rt.num_experts) continue;
            const int eslot = static_cast<int>(d_rt.expert_to_slot[e]);
            if (eslot < 0 || eslot >= d_rt.num_selected) continue;
            const float coeff = inter.route_coeffs[a];
            if (coeff == 0.0F) continue;
            const int src_row = is_packed ? inter.packed_inverse[a] : a;
            if (src_row < 0) continue;

            const float* a_exp =
                d_rt.a_experts + std::int64_t(eslot) * rank_rt * inter_dim;

            if (inter_dim == kThreads * 2) {
                const float2 hv = load_routed_act_pair(inter.routed_format, inter.routed_act,
                                                       inter.routed_scales, src_row, inter_dim,
                                                       tid * 2, inv_down_div);
                for (int k0 = 0; k0 < rank_rt; k0 += kRowChunk) {
                    const int count = (rank_rt - k0 < kRowChunk) ? (rank_rt - k0) : kRowChunk;
                    for (int dk = 0; dk < count; ++dk) {
                        const float2 av = *reinterpret_cast<const float2*>(
                            a_exp + std::int64_t(k0 + dk) * inter_dim + tid * 2);
                        const float sum = warp_sum(fmaf(av.x, hv.x, av.y * hv.y));
                        if (lane == 0) warp_dots[dk][warp] = sum;
                    }
                    __syncthreads();
                    if (tid < count) {
                        float total = 0.0F;
#pragma unroll
                        for (int w = 0; w < kWarps; ++w) total += warp_dots[tid][w];
                        z_rt_smem[k0 + tid] = fmaf(coeff, total, z_rt_smem[k0 + tid]);
                    }
                    __syncthreads();
                }
            } else {
                for (int k0 = 0; k0 < rank_rt; k0 += kRowChunk) {
                    const int count = (rank_rt - k0 < kRowChunk) ? (rank_rt - k0) : kRowChunk;
                    for (int dk = 0; dk < count; ++dk) {
                        const float* a_row = a_exp + std::int64_t(k0 + dk) * inter_dim;
                        float acc          = 0.0F;
                        for (int i2 = tid * 2; i2 < inter_dim; i2 += kThreads * 2) {
                            const float2 hv = load_routed_act_pair(
                                inter.routed_format, inter.routed_act, inter.routed_scales, src_row,
                                inter_dim, i2, inv_down_div);
                            const float2 av = *reinterpret_cast<const float2*>(a_row + i2);
                            acc             = fmaf(av.x, hv.x, fmaf(av.y, hv.y, acc));
                        }
                        const float sum = warp_sum(acc);
                        if (lane == 0) warp_dots[dk][warp] = sum;
                    }
                    __syncthreads();
                    if (tid < count) {
                        float total = 0.0F;
#pragma unroll
                        for (int w = 0; w < kWarps; ++w) total += warp_dots[tid][w];
                        z_rt_smem[k0 + tid] = fmaf(coeff, total, z_rt_smem[k0 + tid]);
                    }
                    __syncthreads();
                }
            }
        }

        if (tid < rank_rt && z_rt_smem[tid] != 0.0F) {
            atomicOr(&any_rt_nonzero, 1);
        }
        __syncthreads();
    }

    const bool sh_active = (any_sh_nonzero != 0);
    const bool rt_active = (any_rt_nonzero != 0);
    if (!sh_active && !rt_active && !has_sh_norm) {
        passthrough_stock();
        return;
    }

    // 3. Single fused B projection + optional shared row_norm_scale + output write.
    for (int base = tid * 8; base < hidden; base += kThreads * 8) {
        float dsh[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
        if (sh_active) {
            for (int k = 0; k < d_sh.rank; ++k) {
                const float zk = z_sh_smem[k];
                if (zk == 0.0F) continue;
                const float* bk = d_sh.b_cols + std::int64_t(k) * hidden + base;
                const float4 b0 = *reinterpret_cast<const float4*>(bk);
                const float4 b1 = *reinterpret_cast<const float4*>(bk + 4);
                dsh[0]          = fmaf(zk, b0.x, dsh[0]);
                dsh[1]          = fmaf(zk, b0.y, dsh[1]);
                dsh[2]          = fmaf(zk, b0.z, dsh[2]);
                dsh[3]          = fmaf(zk, b0.w, dsh[3]);
                dsh[4]          = fmaf(zk, b1.x, dsh[4]);
                dsh[5]          = fmaf(zk, b1.y, dsh[5]);
                dsh[6]          = fmaf(zk, b1.z, dsh[6]);
                dsh[7]          = fmaf(zk, b1.w, dsh[7]);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) dsh[j] *= req_scale;
        }

        float drt[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
        if (rt_active) {
            for (int k = 0; k < d_rt.rank; ++k) {
                const float zk = z_rt_smem[k];
                if (zk == 0.0F) continue;
                const float* bk = d_rt.b_shared_cols + std::int64_t(k) * hidden + base;
                const float4 b0 = *reinterpret_cast<const float4*>(bk);
                const float4 b1 = *reinterpret_cast<const float4*>(bk + 4);
                drt[0]          = fmaf(zk, b0.x, drt[0]);
                drt[1]          = fmaf(zk, b0.y, drt[1]);
                drt[2]          = fmaf(zk, b0.z, drt[2]);
                drt[3]          = fmaf(zk, b0.w, drt[3]);
                drt[4]          = fmaf(zk, b1.x, drt[4]);
                drt[5]          = fmaf(zk, b1.y, drt[5]);
                drt[6]          = fmaf(zk, b1.z, drt[6]);
                drt[7]          = fmaf(zk, b1.w, drt[7]);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) drt[j] *= req_scale;
        }

        float deff[8] = {1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F};
        if (has_sh_norm) {
            const float4 d0 = *reinterpret_cast<const float4*>(d_sh.row_norm_scale + base);
            const float4 d1 = *reinterpret_cast<const float4*>(d_sh.row_norm_scale + base + 4);
            deff[0]         = fmaf(req_scale, d0.x - 1.0F, 1.0F);
            deff[1]         = fmaf(req_scale, d0.y - 1.0F, 1.0F);
            deff[2]         = fmaf(req_scale, d0.z - 1.0F, 1.0F);
            deff[3]         = fmaf(req_scale, d0.w - 1.0F, 1.0F);
            deff[4]         = fmaf(req_scale, d1.x - 1.0F, 1.0F);
            deff[5]         = fmaf(req_scale, d1.y - 1.0F, 1.0F);
            deff[6]         = fmaf(req_scale, d1.z - 1.0F, 1.0F);
            deff[7]         = fmaf(req_scale, d1.w - 1.0F, 1.0F);
        }

        if (mode == LoraMoeOutputMode::InPlaceAdd) {
            __nv_bfloat16* out_col = output_buf + std::int64_t(col) * hidden;
            float ov[8];
            bf16_8_to_f32(*reinterpret_cast<const uint4*>(out_col + base), ov);
#pragma unroll
            for (int j = 0; j < 8; ++j) ov[j] += dsh[j] + drt[j];
            *reinterpret_cast<uint4*>(out_col + base) = f32_to_bf16_8(ov);
        } else if (mode == LoraMoeOutputMode::Split2Combine) {
            const __nv_bfloat16* sh_col = shared_buf + std::int64_t(col) * hidden;
            const __nv_bfloat16* rt_col = routed_buf + std::int64_t(col) * hidden;
            __nv_bfloat16* out_col      = output_buf + std::int64_t(col) * hidden;
            float sv[8], rv[8];
            bf16_8_to_f32(*reinterpret_cast<const uint4*>(sh_col + base), sv);
            bf16_8_to_f32(*reinterpret_cast<const uint4*>(rt_col + base), rv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sv[j] = fmaf(deff[j], sv[j] + dsh[j], rv[j] + drt[j]);
            }
            *reinterpret_cast<uint4*>(out_col + base) = f32_to_bf16_8(sv);
        } else {
            // Split3Patch: patch shared_buf (with deff + dsh) and routed_buf (+ drt) in-place.
            if (sh_active || has_sh_norm) {
                __nv_bfloat16* sh_col = shared_buf + std::int64_t(col) * hidden;
                float sv[8];
                bf16_8_to_f32(*reinterpret_cast<const uint4*>(sh_col + base), sv);
#pragma unroll
                for (int j = 0; j < 8; ++j) sv[j] = deff[j] * (sv[j] + dsh[j]);
                *reinterpret_cast<uint4*>(sh_col + base) = f32_to_bf16_8(sv);
            }
            if (rt_active) {
                __nv_bfloat16* rt_col = routed_buf + std::int64_t(col) * hidden;
                float rv[8];
                bf16_8_to_f32(*reinterpret_cast<const uint4*>(rt_col + base), rv);
#pragma unroll
                for (int j = 0; j < 8; ++j) rv[j] += drt[j];
                *reinterpret_cast<uint4*>(rt_col + base) = f32_to_bf16_8(rv);
            }
        }
    }
}

} // namespace

void lora_residual_add(const Tensor& input, Tensor& output, LoraTarget target, std::uint32_t layer,
                       const LoraOverlayDeviceSlot* device_slots,
                       const RowOverlayBinding* row_bindings, std::int32_t tokens_per_row,
                       const std::int32_t* token_to_row, CudaExecutionView execution) {
    constexpr const char* kOp = "lora_residual_add";
    if (!device_slots || !row_bindings) return;
    const int in_dim  = input.ne[0];
    const int out_dim = output.ne[0];
    const int columns = input.ne[1];
    if (in_dim <= 0 || out_dim <= 0 || columns <= 0 || (in_dim % 8) != 0 || (out_dim % 8) != 0 ||
        output.ne[1] != columns) {
        throw std::invalid_argument(std::string(kOp) + ": invalid BF16 [in,M]->[out,M] geometry");
    }
    if (!token_to_row && tokens_per_row <= 0) {
        throw std::invalid_argument(std::string(kOp) +
                                    ": tokens_per_row must be positive when token_to_row is null");
    }
    operand::tensor(input, DType::BF16, {in_dim, columns}, 16, kOp, "input", execution.device());
    operand::tensor(output, DType::BF16, {out_dim, columns}, 16, kOp, "output", execution.device());

    lora_residual_add_kernel<<<dim3(static_cast<unsigned int>(columns)), dim3(kThreads), 0,
                               execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(input.data), static_cast<__nv_bfloat16*>(output.data),
        in_dim, out_dim, columns, tokens_per_row, token_to_row, target, layer, device_slots,
        row_bindings);
    CUDA_CHECK(cudaGetLastError());
}

void lora_gdn_attn_out_add(const Tensor& recurrent, const Tensor& norm_weight, const Tensor& z,
                           float eps, Tensor& output, std::uint32_t layer,
                           const LoraOverlayDeviceSlot* device_slots,
                           const RowOverlayBinding* row_bindings, std::int32_t tokens_per_row,
                           const std::int32_t* token_to_row, CudaExecutionView execution) {
    constexpr const char* kOp = "lora_gdn_attn_out_add";
    if (!device_slots || !row_bindings) return;
    const int head_dim  = recurrent.ne[0];
    const int num_heads = recurrent.ne[1];
    const int columns   = recurrent.ne[2];
    const int out_dim   = output.ne[0];
    if (head_dim <= 0 || (head_dim % 8) != 0 || num_heads <= 0 || num_heads > 256 ||
        columns <= 0 || out_dim <= 0 || (out_dim % 8) != 0 || output.ne[1] != columns ||
        !(eps > 0.0F) || !std::isfinite(eps)) {
        throw std::invalid_argument(std::string(kOp) + ": invalid GDN geometry or eps");
    }
    if (!token_to_row && tokens_per_row <= 0) {
        throw std::invalid_argument(std::string(kOp) +
                                    ": tokens_per_row must be positive when token_to_row is null");
    }
    operand::tensor(recurrent, DType::BF16, {head_dim, num_heads, columns}, 16, kOp, "recurrent",
                    execution.device());
    operand::tensor(norm_weight, DType::BF16, {head_dim}, 16, kOp, "norm_weight",
                    execution.device());
    operand::tensor(z, DType::BF16, {head_dim, num_heads, columns}, 16, kOp, "z",
                    execution.device());
    operand::tensor(output, DType::BF16, {out_dim, columns}, 16, kOp, "output", execution.device());

    lora_gdn_attn_out_add_kernel<<<dim3(static_cast<unsigned int>(columns)), dim3(kThreads), 0,
                                   execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(recurrent.data),
        static_cast<const __nv_bfloat16*>(norm_weight.data),
        static_cast<const __nv_bfloat16*>(z.data), eps, static_cast<__nv_bfloat16*>(output.data),
        head_dim, num_heads, out_dim, columns, tokens_per_row, token_to_row, layer, device_slots,
        row_bindings);
    CUDA_CHECK(cudaGetLastError());
}

void lora_moe_down_combine(Tensor* shared_buf, Tensor* routed_buf, Tensor* output,
                           LoraMoeOutputMode mode, const LoraMoeIntermediates& intermediates,
                           std::uint32_t layer, const LoraOverlayDeviceSlot* device_slots,
                           const RowOverlayBinding* row_bindings, std::int32_t tokens_per_row,
                           const std::int32_t* token_to_row, std::int32_t token_offset,
                           CudaExecutionView execution) {
    constexpr const char* kOp = "lora_moe_down_combine";
    if (!device_slots || !row_bindings) return;

    const Tensor* ref = (mode == LoraMoeOutputMode::Split3Patch) ? shared_buf : output;
    if (!ref || !ref->data) {
        throw std::invalid_argument(std::string(kOp) + ": missing reference output tensor");
    }
    const int hidden  = ref->ne[0];
    const int columns = ref->ne[1];
    if (hidden <= 0 || (hidden % 8) != 0 || columns <= 0 || intermediates.intermediate_dim <= 0 ||
        (intermediates.intermediate_dim % 2) != 0 || token_offset < 0) {
        throw std::invalid_argument(std::string(kOp) + ": invalid MoE geometry");
    }
    if ((intermediates.routed_format == LoraMoeActivationFormat::Nvfp4TokenMajor ||
         intermediates.routed_format == LoraMoeActivationFormat::Nvfp4Packed) &&
        ((intermediates.intermediate_dim % 16) != 0 || !(intermediates.routed_down_divisor > 0.0F) ||
         !std::isfinite(intermediates.routed_down_divisor))) {
        throw std::invalid_argument(std::string(kOp) + ": invalid NVFP4 intermediate profile");
    }
    if (!token_to_row && tokens_per_row <= 0) {
        throw std::invalid_argument(std::string(kOp) +
                                    ": tokens_per_row must be positive when token_to_row is null");
    }

    __nv_bfloat16* sh_ptr  = nullptr;
    __nv_bfloat16* rt_ptr  = nullptr;
    __nv_bfloat16* out_ptr = nullptr;
    if (mode == LoraMoeOutputMode::InPlaceAdd) {
        operand::tensor(*output, DType::BF16, {hidden, columns}, 16, kOp, "output",
                        execution.device());
        out_ptr = static_cast<__nv_bfloat16*>(output->data);
    } else if (mode == LoraMoeOutputMode::Split2Combine) {
        if (!shared_buf || !routed_buf || !output) {
            throw std::invalid_argument(std::string(kOp) + ": Split2Combine requires 3 tensors");
        }
        operand::tensor(*shared_buf, DType::BF16, {hidden, columns}, 16, kOp, "shared_buf",
                        execution.device());
        operand::tensor(*routed_buf, DType::BF16, {hidden, columns}, 16, kOp, "routed_buf",
                        execution.device());
        operand::tensor(*output, DType::BF16, {hidden, columns}, 16, kOp, "output",
                        execution.device());
        sh_ptr  = static_cast<__nv_bfloat16*>(shared_buf->data);
        rt_ptr  = static_cast<__nv_bfloat16*>(routed_buf->data);
        out_ptr = static_cast<__nv_bfloat16*>(output->data);
    } else {
        if (!shared_buf || !routed_buf) {
            throw std::invalid_argument(std::string(kOp) + ": Split3Patch requires 2 tensors");
        }
        operand::tensor(*shared_buf, DType::BF16, {hidden, columns}, 16, kOp, "shared_buf",
                        execution.device());
        operand::tensor(*routed_buf, DType::BF16, {hidden, columns}, 16, kOp, "routed_buf",
                        execution.device());
        sh_ptr = static_cast<__nv_bfloat16*>(shared_buf->data);
        rt_ptr = static_cast<__nv_bfloat16*>(routed_buf->data);
    }

    lora_moe_down_combine_kernel<<<dim3(static_cast<unsigned int>(columns)), dim3(kThreads), 0,
                                   execution.stream()>>>(
        sh_ptr, rt_ptr, out_ptr, mode, intermediates, hidden, columns, tokens_per_row, token_to_row,
        token_offset, layer, device_slots, row_bindings);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
