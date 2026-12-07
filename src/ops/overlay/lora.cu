#include "ninfer/ops/overlay.h"

#include "ops/common/host/operands.h"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

namespace operand         = common::operand;
constexpr const char* kOp = "lora_residual_add";
constexpr int kThreads    = 256;
constexpr int kWarps      = kThreads / 32;
constexpr int kRowChunk   = 8;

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

__global__ __launch_bounds__(kThreads) void lora_residual_add_kernel(
    const __nv_bfloat16* __restrict__ input_data, __nv_bfloat16* __restrict__ output_data,
    int hidden, int columns, int tokens_per_row, const std::int32_t* __restrict__ token_to_row,
    LoraTarget target, std::uint32_t layer,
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
    if (!slot.active || layer >= slot.num_layers || static_cast<int>(slot.hidden_size) != hidden) {
        return;
    }

    const LoraTargetDevice& desc = (target == LoraTarget::AttnInOut)
                                       ? slot.layers[layer].attn_in_out
                                       : slot.layers[layer].mlp_in_out;
    const int rank               = desc.rank;
    if (rank <= 0 || rank > static_cast<int>(kMaxLoraRank) || !desc.a_rows || !desc.b_cols) {
        return;
    }

    const int tid                 = static_cast<int>(threadIdx.x);
    const int warp                = tid >> 5;
    const int lane                = tid & 31;
    const __nv_bfloat16* in_col   = input_data + std::int64_t(col) * hidden;
    __nv_bfloat16* out_col        = output_data + std::int64_t(col) * hidden;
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

    // Fast register-cached path for H == 2048 (kThreads * 8):
    // loads input[:, col] once into registers, optionally normalizes in-place,
    // projects through A in 8-row chunks (cutting __syncthreads() by 8x),
    // and accumulates active rows of B_col into output[:, col].
    if (hidden == kThreads * 8) {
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
                const float* ak = a_rows + std::int64_t(k0 + dk) * hidden + base;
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

        if (!any_nonzero) return;

        float dv[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
        for (int k = 0; k < rank; ++k) {
            const float zk = z_smem[k];
            if (zk == 0.0F) continue;
            const float* bk = b_cols + std::int64_t(k) * hidden + base;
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

        const uint4 out_raw = *reinterpret_cast<const uint4*>(out_col + base);
        float ov[8];
        bf16_8_to_f32(out_raw, ov);
#pragma unroll
        for (int j = 0; j < 8; ++j) ov[j] = fmaf(req_scale, dv[j], ov[j]);
        *reinterpret_cast<uint4*>(out_col + base) = f32_to_bf16_8(ov);
        return;
    }

    // General path for arbitrary hidden % 8 == 0.
    if (norm_input) {
        float local_sq = 0.0F;
        for (int base = tid * 8; base < hidden; base += kThreads * 8) {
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
            const float* ak_base = a_rows + std::int64_t(k0 + dk) * hidden;
            float acc            = 0.0F;
            for (int base = tid * 8; base < hidden; base += kThreads * 8) {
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

    if (!any_nonzero) return;

    for (int base = tid * 8; base < hidden; base += kThreads * 8) {
        float dv[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
        for (int k = 0; k < rank; ++k) {
            const float zk = z_smem[k];
            if (zk == 0.0F) continue;
            const float* bk = b_cols + std::int64_t(k) * hidden + base;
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
        const uint4 out_raw = *reinterpret_cast<const uint4*>(out_col + base);
        float ov[8];
        bf16_8_to_f32(out_raw, ov);
#pragma unroll
        for (int j = 0; j < 8; ++j) ov[j] = fmaf(req_scale, dv[j], ov[j]);
        *reinterpret_cast<uint4*>(out_col + base) = f32_to_bf16_8(ov);
    }
}

} // namespace

void lora_residual_add(const Tensor& input, Tensor& output, LoraTarget target, std::uint32_t layer,
                       const LoraOverlayDeviceSlot* device_slots,
                       const RowOverlayBinding* row_bindings, std::int32_t tokens_per_row,
                       const std::int32_t* token_to_row, CudaExecutionView execution) {
    if (!device_slots || !row_bindings) return;
    const int hidden  = input.ne[0];
    const int columns = input.ne[1];
    if (hidden <= 0 || columns <= 0 || (hidden % 8) != 0) {
        throw std::invalid_argument(std::string(kOp) + ": invalid BF16 [H,M] geometry");
    }
    if (!token_to_row && tokens_per_row <= 0) {
        throw std::invalid_argument(std::string(kOp) +
                                    ": tokens_per_row must be positive when token_to_row is null");
    }
    operand::tensor(input, DType::BF16, {hidden, columns}, 16, kOp, "input", execution.device());
    operand::tensor(output, DType::BF16, {hidden, columns}, 16, kOp, "output", execution.device());

    lora_residual_add_kernel<<<dim3(static_cast<unsigned int>(columns)), dim3(kThreads), 0,
                               execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(input.data), static_cast<__nv_bfloat16*>(output.data),
        hidden, columns, tokens_per_row, token_to_row, target, layer, device_slots, row_bindings);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
