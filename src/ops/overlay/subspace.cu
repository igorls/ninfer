#include "ninfer/ops/overlay.h"

#include "ops/common/host/operands.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

namespace operand         = common::operand;
constexpr const char* kOp = "subspace_project";
constexpr int kThreads    = 256;
constexpr int kWarps      = kThreads / 32;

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
        const float2 f   = __bfloat1622float2(h2[j]);
        out[2 * j]       = f.x;
        out[2 * j + 1]   = f.y;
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

template <bool Accumulate>
__global__ __launch_bounds__(kThreads) void subspace_project_kernel(
    __nv_bfloat16* __restrict__ y_data, __nv_bfloat16* __restrict__ acc_data, int hidden,
    int columns, int tokens_per_row, const std::int32_t* __restrict__ token_to_row,
    SubspaceTarget target, std::uint32_t layer,
    const SubspaceOverlayDeviceSlot* __restrict__ device_slots,
    const RowOverlayBinding* __restrict__ row_bindings) {
    const int col = static_cast<int>(blockIdx.x);
    if (col >= columns) return;

    const int row = token_to_row ? token_to_row[col] : (col / tokens_per_row);
    const RowOverlayBinding binding = row_bindings[row];
    const std::int32_t slot_idx     = binding.subspace_slot;
    const float req_scale           = binding.subspace_scale;

    bool apply = (slot_idx >= 0 && slot_idx < static_cast<std::int32_t>(kMaxOverlaySlots) &&
                  req_scale != 0.0F);
    const SubspaceLayerDevice* layer_desc = nullptr;
    const float* w_ptr                    = nullptr;
    const float* d_ptr                    = nullptr;
    int rank                              = 0;

    if (apply) {
        const SubspaceOverlayDeviceSlot& slot = device_slots[slot_idx];
        if (!slot.active || layer >= slot.num_layers ||
            static_cast<int>(slot.hidden_size) != hidden) {
            apply = false;
        } else {
            layer_desc = &slot.layers[layer];
            rank       = layer_desc->rank;
            if (rank <= 0 || rank > static_cast<int>(kMaxSubspaceRank) || !layer_desc->q_cols) {
                apply = false;
            } else {
                switch (target) {
                case SubspaceTarget::AttnOut:
                    apply = (layer_desc->has_attn != 0) ||
                            (layer_desc->attn_row_norm_scale != nullptr);
                    w_ptr = layer_desc->has_attn ? layer_desc->w_attn : nullptr;
                    d_ptr = layer_desc->attn_row_norm_scale;
                    break;
                case SubspaceTarget::SharedMlp:
                    apply = (layer_desc->has_shared != 0) ||
                            (layer_desc->shared_mlp_row_norm_scale != nullptr);
                    w_ptr = layer_desc->has_shared ? layer_desc->w_shared_mlp : nullptr;
                    d_ptr = layer_desc->shared_mlp_row_norm_scale;
                    break;
                case SubspaceTarget::RoutedMlp:
                    apply = (layer_desc->has_routed != 0);
                    w_ptr = layer_desc->w_routed_mlp;
                    d_ptr = nullptr;
                    break;
                case SubspaceTarget::RoutedMlpUnmasked:
                    apply = (layer_desc->has_routed != 0) && (layer_desc->has_mask == 0);
                    w_ptr = layer_desc->w_routed_mlp;
                    d_ptr = nullptr;
                    break;
                }
            }
        }
    }

    const int tid          = static_cast<int>(threadIdx.x);
    __nv_bfloat16* y_col   = y_data + std::int64_t(col) * hidden;
    __nv_bfloat16* acc_col = Accumulate ? (acc_data + std::int64_t(col) * hidden) : nullptr;

    if (!apply) {
        if constexpr (Accumulate) {
            for (int base = tid * 8; base < hidden; base += kThreads * 8) {
                const uint4 y_raw   = *reinterpret_cast<const uint4*>(y_col + base);
                const uint4 acc_raw = *reinterpret_cast<const uint4*>(acc_col + base);
                float yv[8], av[8];
                bf16_8_to_f32(y_raw, yv);
                bf16_8_to_f32(acc_raw, av);
#pragma unroll
                for (int j = 0; j < 8; ++j) av[j] += yv[j];
                *reinterpret_cast<uint4*>(acc_col + base) = f32_to_bf16_8(av);
            }
        }
        return;
    }

    __shared__ float warp_dots[kWarps][kMaxSubspaceRank];
    __shared__ float coeff[kMaxSubspaceRank];

    const float* q_cols = layer_desc->q_cols;

    // Fast 1-pass register-cached path for H=2048 (kThreads*8) and rank<=4:
    // loads y and Q_cols once total into registers (zero second global/L2 pass).
    if (hidden == kThreads * 8 && rank <= 4) {
        const int base    = tid * 8;
        const uint4 y_raw = *reinterpret_cast<const uint4*>(y_col + base);
        float yv[8];
        bf16_8_to_f32(y_raw, yv);

        float4 q0_reg[4];
        float4 q1_reg[4];
        if (w_ptr != nullptr) {
            const int warp = tid >> 5;
            const int lane = tid & 31;
            for (int k = 0; k < rank; ++k) {
                const float* qk = q_cols + std::int64_t(k) * hidden + base;
                const float4 q0 = *reinterpret_cast<const float4*>(qk);
                const float4 q1 = *reinterpret_cast<const float4*>(qk + 4);
                q0_reg[k]       = q0;
                q1_reg[k]       = q1;
                float acc       = 0.0F;
                acc             = fmaf(q0.x, yv[0], acc);
                acc             = fmaf(q0.y, yv[1], acc);
                acc             = fmaf(q0.z, yv[2], acc);
                acc             = fmaf(q0.w, yv[3], acc);
                acc             = fmaf(q1.x, yv[4], acc);
                acc             = fmaf(q1.y, yv[5], acc);
                acc             = fmaf(q1.z, yv[6], acc);
                acc             = fmaf(q1.w, yv[7], acc);
                const float sum = warp_sum(acc);
                if (lane == 0) warp_dots[warp][k] = sum;
            }
            __syncthreads();
            if (tid < rank) {
                float total = 0.0F;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) total += warp_dots[w][tid];
                coeff[tid] = req_scale * w_ptr[tid] * total;
            }
            __syncthreads();

            for (int k = 0; k < rank; ++k) {
                const float ck = coeff[k];
                if (ck == 0.0F) continue;
                const float4 q0 = q0_reg[k];
                const float4 q1 = q1_reg[k];
                yv[0]           = fmaf(-ck, q0.x, yv[0]);
                yv[1]           = fmaf(-ck, q0.y, yv[1]);
                yv[2]           = fmaf(-ck, q0.z, yv[2]);
                yv[3]           = fmaf(-ck, q0.w, yv[3]);
                yv[4]           = fmaf(-ck, q1.x, yv[4]);
                yv[5]           = fmaf(-ck, q1.y, yv[5]);
                yv[6]           = fmaf(-ck, q1.z, yv[6]);
                yv[7]           = fmaf(-ck, q1.w, yv[7]);
            }
        }

        if (d_ptr != nullptr) {
            const float4 d0 = *reinterpret_cast<const float4*>(d_ptr + base);
            const float4 d1 = *reinterpret_cast<const float4*>(d_ptr + base + 4);
            yv[0] *= fmaf(req_scale, d0.x - 1.0F, 1.0F);
            yv[1] *= fmaf(req_scale, d0.y - 1.0F, 1.0F);
            yv[2] *= fmaf(req_scale, d0.z - 1.0F, 1.0F);
            yv[3] *= fmaf(req_scale, d0.w - 1.0F, 1.0F);
            yv[4] *= fmaf(req_scale, d1.x - 1.0F, 1.0F);
            yv[5] *= fmaf(req_scale, d1.y - 1.0F, 1.0F);
            yv[6] *= fmaf(req_scale, d1.z - 1.0F, 1.0F);
            yv[7] *= fmaf(req_scale, d1.w - 1.0F, 1.0F);
        }

        if constexpr (Accumulate) {
            const uint4 acc_raw = *reinterpret_cast<const uint4*>(acc_col + base);
            float av[8];
            bf16_8_to_f32(acc_raw, av);
#pragma unroll
            for (int j = 0; j < 8; ++j) av[j] += yv[j];
            *reinterpret_cast<uint4*>(acc_col + base) = f32_to_bf16_8(av);
        } else {
            *reinterpret_cast<uint4*>(y_col + base) = f32_to_bf16_8(yv);
        }
        return;
    }

    if (w_ptr != nullptr) {
        float local_dot[kMaxSubspaceRank];
#pragma unroll
        for (int k = 0; k < kMaxSubspaceRank; ++k) local_dot[k] = 0.0F;

        for (int base = tid * 8; base < hidden; base += kThreads * 8) {
            const uint4 y_raw = *reinterpret_cast<const uint4*>(y_col + base);
            float yv[8];
            bf16_8_to_f32(y_raw, yv);
            for (int k = 0; k < rank; ++k) {
                const float* qk = q_cols + std::int64_t(k) * hidden + base;
                const float4 q0 = *reinterpret_cast<const float4*>(qk);
                const float4 q1 = *reinterpret_cast<const float4*>(qk + 4);
                float acc       = local_dot[k];
                acc             = fmaf(q0.x, yv[0], acc);
                acc             = fmaf(q0.y, yv[1], acc);
                acc             = fmaf(q0.z, yv[2], acc);
                acc             = fmaf(q0.w, yv[3], acc);
                acc             = fmaf(q1.x, yv[4], acc);
                acc             = fmaf(q1.y, yv[5], acc);
                acc             = fmaf(q1.z, yv[6], acc);
                acc             = fmaf(q1.w, yv[7], acc);
                local_dot[k]    = acc;
            }
        }

        const int warp = tid >> 5;
        const int lane = tid & 31;
        for (int k = 0; k < rank; ++k) {
            const float sum = warp_sum(local_dot[k]);
            if (lane == 0) warp_dots[warp][k] = sum;
        }
        __syncthreads();

        if (tid < rank) {
            float total = 0.0F;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) total += warp_dots[w][tid];
            coeff[tid] = req_scale * w_ptr[tid] * total;
        }
        __syncthreads();
    } else {
        if (tid < rank) coeff[tid] = 0.0F;
        __syncthreads();
    }

    for (int base = tid * 8; base < hidden; base += kThreads * 8) {
        const uint4 y_raw = *reinterpret_cast<const uint4*>(y_col + base);
        float yv[8];
        bf16_8_to_f32(y_raw, yv);

        if (w_ptr != nullptr) {
            for (int k = 0; k < rank; ++k) {
                const float ck = coeff[k];
                if (ck == 0.0F) continue;
                const float* qk = q_cols + std::int64_t(k) * hidden + base;
                const float4 q0 = *reinterpret_cast<const float4*>(qk);
                const float4 q1 = *reinterpret_cast<const float4*>(qk + 4);
                yv[0]           = fmaf(-ck, q0.x, yv[0]);
                yv[1]           = fmaf(-ck, q0.y, yv[1]);
                yv[2]           = fmaf(-ck, q0.z, yv[2]);
                yv[3]           = fmaf(-ck, q0.w, yv[3]);
                yv[4]           = fmaf(-ck, q1.x, yv[4]);
                yv[5]           = fmaf(-ck, q1.y, yv[5]);
                yv[6]           = fmaf(-ck, q1.z, yv[6]);
                yv[7]           = fmaf(-ck, q1.w, yv[7]);
            }
        }

        if (d_ptr != nullptr) {
            const float4 d0 = *reinterpret_cast<const float4*>(d_ptr + base);
            const float4 d1 = *reinterpret_cast<const float4*>(d_ptr + base + 4);
            yv[0] *= fmaf(req_scale, d0.x - 1.0F, 1.0F);
            yv[1] *= fmaf(req_scale, d0.y - 1.0F, 1.0F);
            yv[2] *= fmaf(req_scale, d0.z - 1.0F, 1.0F);
            yv[3] *= fmaf(req_scale, d0.w - 1.0F, 1.0F);
            yv[4] *= fmaf(req_scale, d1.x - 1.0F, 1.0F);
            yv[5] *= fmaf(req_scale, d1.y - 1.0F, 1.0F);
            yv[6] *= fmaf(req_scale, d1.z - 1.0F, 1.0F);
            yv[7] *= fmaf(req_scale, d1.w - 1.0F, 1.0F);
        }

        if constexpr (Accumulate) {
            const uint4 acc_raw = *reinterpret_cast<const uint4*>(acc_col + base);
            float av[8];
            bf16_8_to_f32(acc_raw, av);
#pragma unroll
            for (int j = 0; j < 8; ++j) av[j] += yv[j];
            *reinterpret_cast<uint4*>(acc_col + base) = f32_to_bf16_8(av);
        } else {
            *reinterpret_cast<uint4*>(y_col + base) = f32_to_bf16_8(yv);
        }
    }
}

__global__ __launch_bounds__(kThreads) void subspace_project_moe_combine_kernel(
    const __nv_bfloat16* __restrict__ shared_data, const __nv_bfloat16* __restrict__ ones_data,
    const __nv_bfloat16* __restrict__ zeros_data, __nv_bfloat16* __restrict__ out_data, int hidden,
    int columns, int tokens_per_row, const std::int32_t* __restrict__ token_to_row,
    std::uint32_t layer, const SubspaceOverlayDeviceSlot* __restrict__ device_slots,
    const RowOverlayBinding* __restrict__ row_bindings) {
    const int col = static_cast<int>(blockIdx.x);
    if (col >= columns) return;

    const int row                   = token_to_row ? token_to_row[col] : (col / tokens_per_row);
    const RowOverlayBinding binding = row_bindings[row];
    const std::int32_t slot_idx     = binding.subspace_slot;
    const float req_scale           = binding.subspace_scale;

    const SubspaceLayerDevice* layer_desc = nullptr;
    int rank                              = 0;
    bool apply_shared_proj                = false;
    bool apply_ones_proj                  = false;
    bool apply_zeros_proj                 = false;
    const float* d_shared                 = nullptr;

    if (slot_idx >= 0 && slot_idx < static_cast<std::int32_t>(kMaxOverlaySlots) &&
        req_scale != 0.0F) {
        const SubspaceOverlayDeviceSlot& slot = device_slots[slot_idx];
        if (slot.active && layer < slot.num_layers && static_cast<int>(slot.hidden_size) == hidden) {
            const auto& ld = slot.layers[layer];
            if (ld.rank > 0 && ld.rank <= static_cast<int>(kMaxSubspaceRank) && ld.q_cols) {
                layer_desc        = &ld;
                rank              = ld.rank;
                apply_shared_proj = (ld.has_shared != 0);
                d_shared          = ld.shared_mlp_row_norm_scale;
                apply_ones_proj   = (ld.has_routed != 0);
                apply_zeros_proj  = (ld.has_routed != 0) && (ld.has_mask == 0);
            }
        }
    }

    const int tid                 = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* s_col    = shared_data + std::int64_t(col) * hidden;
    const __nv_bfloat16* r1_col   = ones_data + std::int64_t(col) * hidden;
    const __nv_bfloat16* r0_col   = zeros_data + std::int64_t(col) * hidden;
    __nv_bfloat16* out_col        = out_data + std::int64_t(col) * hidden;
    const bool any_proj           = apply_shared_proj || apply_ones_proj || apply_zeros_proj;

    if (!any_proj && d_shared == nullptr) {
        for (int base = tid * 8; base < hidden; base += kThreads * 8) {
            float sv[8], r1v[8], r0v[8];
            bf16_8_to_f32(*reinterpret_cast<const uint4*>(s_col + base), sv);
            bf16_8_to_f32(*reinterpret_cast<const uint4*>(r1_col + base), r1v);
            bf16_8_to_f32(*reinterpret_cast<const uint4*>(r0_col + base), r0v);
#pragma unroll
            for (int j = 0; j < 8; ++j) sv[j] = sv[j] + r1v[j] + r0v[j];
            *reinterpret_cast<uint4*>(out_col + base) = f32_to_bf16_8(sv);
        }
        return;
    }

    __shared__ float warp_dots[3][kWarps][kMaxSubspaceRank];
    __shared__ float coeff_s[kMaxSubspaceRank];
    __shared__ float coeff_r1[kMaxSubspaceRank];
    __shared__ float coeff_r0[kMaxSubspaceRank];

    const float* q_cols = layer_desc->q_cols;
    const int warp      = tid >> 5;
    const int lane      = tid & 31;

    // Fast 1-pass register-cached path for H=2048 and rank<=4:
    // loads shared, routed_ones, routed_zeros, and Q_cols ONCE total.
    if (hidden == kThreads * 8 && rank <= 4) {
        const int base = tid * 8;
        float sv[8], r1v[8], r0v[8];
        bf16_8_to_f32(*reinterpret_cast<const uint4*>(s_col + base), sv);
        bf16_8_to_f32(*reinterpret_cast<const uint4*>(r1_col + base), r1v);
        bf16_8_to_f32(*reinterpret_cast<const uint4*>(r0_col + base), r0v);

        float4 q0_reg[4];
        float4 q1_reg[4];
        if (any_proj) {
            for (int k = 0; k < rank; ++k) {
                const float* qk = q_cols + std::int64_t(k) * hidden + base;
                const float4 q0 = *reinterpret_cast<const float4*>(qk);
                const float4 q1 = *reinterpret_cast<const float4*>(qk + 4);
                q0_reg[k]       = q0;
                q1_reg[k]       = q1;
                if (apply_shared_proj) {
                    float acc = 0.0F;
                    acc       = fmaf(q0.x, sv[0], acc);
                    acc       = fmaf(q0.y, sv[1], acc);
                    acc       = fmaf(q0.z, sv[2], acc);
                    acc       = fmaf(q0.w, sv[3], acc);
                    acc       = fmaf(q1.x, sv[4], acc);
                    acc       = fmaf(q1.y, sv[5], acc);
                    acc       = fmaf(q1.z, sv[6], acc);
                    acc       = fmaf(q1.w, sv[7], acc);
                    const float sum = warp_sum(acc);
                    if (lane == 0) warp_dots[0][warp][k] = sum;
                }
                if (apply_ones_proj) {
                    float acc = 0.0F;
                    acc       = fmaf(q0.x, r1v[0], acc);
                    acc       = fmaf(q0.y, r1v[1], acc);
                    acc       = fmaf(q0.z, r1v[2], acc);
                    acc       = fmaf(q0.w, r1v[3], acc);
                    acc       = fmaf(q1.x, r1v[4], acc);
                    acc       = fmaf(q1.y, r1v[5], acc);
                    acc       = fmaf(q1.z, r1v[6], acc);
                    acc       = fmaf(q1.w, r1v[7], acc);
                    const float sum = warp_sum(acc);
                    if (lane == 0) warp_dots[1][warp][k] = sum;
                }
                if (apply_zeros_proj) {
                    float acc = 0.0F;
                    acc       = fmaf(q0.x, r0v[0], acc);
                    acc       = fmaf(q0.y, r0v[1], acc);
                    acc       = fmaf(q0.z, r0v[2], acc);
                    acc       = fmaf(q0.w, r0v[3], acc);
                    acc       = fmaf(q1.x, r0v[4], acc);
                    acc       = fmaf(q1.y, r0v[5], acc);
                    acc       = fmaf(q1.z, r0v[6], acc);
                    acc       = fmaf(q1.w, r0v[7], acc);
                    const float sum = warp_sum(acc);
                    if (lane == 0) warp_dots[2][warp][k] = sum;
                }
            }
            __syncthreads();
            if (tid < rank) {
                float ts = 0.0F, t1 = 0.0F, t0 = 0.0F;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) {
                    if (apply_shared_proj) ts += warp_dots[0][w][tid];
                    if (apply_ones_proj) t1 += warp_dots[1][w][tid];
                    if (apply_zeros_proj) t0 += warp_dots[2][w][tid];
                }
                coeff_s[tid]  = apply_shared_proj ? (req_scale * layer_desc->w_shared_mlp[tid] * ts) : 0.0F;
                coeff_r1[tid] = apply_ones_proj ? (req_scale * layer_desc->w_routed_mlp[tid] * t1) : 0.0F;
                coeff_r0[tid] = apply_zeros_proj ? (req_scale * layer_desc->w_routed_mlp[tid] * t0) : 0.0F;
            }
            __syncthreads();

            for (int k = 0; k < rank; ++k) {
                const float4 q0 = q0_reg[k];
                const float4 q1 = q1_reg[k];
                const float cs  = coeff_s[k];
                if (cs != 0.0F) {
                    sv[0] = fmaf(-cs, q0.x, sv[0]);
                    sv[1] = fmaf(-cs, q0.y, sv[1]);
                    sv[2] = fmaf(-cs, q0.z, sv[2]);
                    sv[3] = fmaf(-cs, q0.w, sv[3]);
                    sv[4] = fmaf(-cs, q1.x, sv[4]);
                    sv[5] = fmaf(-cs, q1.y, sv[5]);
                    sv[6] = fmaf(-cs, q1.z, sv[6]);
                    sv[7] = fmaf(-cs, q1.w, sv[7]);
                }
                const float c1 = coeff_r1[k];
                if (c1 != 0.0F) {
                    r1v[0] = fmaf(-c1, q0.x, r1v[0]);
                    r1v[1] = fmaf(-c1, q0.y, r1v[1]);
                    r1v[2] = fmaf(-c1, q0.z, r1v[2]);
                    r1v[3] = fmaf(-c1, q0.w, r1v[3]);
                    r1v[4] = fmaf(-c1, q1.x, r1v[4]);
                    r1v[5] = fmaf(-c1, q1.y, r1v[5]);
                    r1v[6] = fmaf(-c1, q1.z, r1v[6]);
                    r1v[7] = fmaf(-c1, q1.w, r1v[7]);
                }
                const float c0 = coeff_r0[k];
                if (c0 != 0.0F) {
                    r0v[0] = fmaf(-c0, q0.x, r0v[0]);
                    r0v[1] = fmaf(-c0, q0.y, r0v[1]);
                    r0v[2] = fmaf(-c0, q0.z, r0v[2]);
                    r0v[3] = fmaf(-c0, q0.w, r0v[3]);
                    r0v[4] = fmaf(-c0, q1.x, r0v[4]);
                    r0v[5] = fmaf(-c0, q1.y, r0v[5]);
                    r0v[6] = fmaf(-c0, q1.z, r0v[6]);
                    r0v[7] = fmaf(-c0, q1.w, r0v[7]);
                }
            }
        }

        if (d_shared != nullptr) {
            const float4 d0 = *reinterpret_cast<const float4*>(d_shared + base);
            const float4 d1 = *reinterpret_cast<const float4*>(d_shared + base + 4);
            sv[0] *= fmaf(req_scale, d0.x - 1.0F, 1.0F);
            sv[1] *= fmaf(req_scale, d0.y - 1.0F, 1.0F);
            sv[2] *= fmaf(req_scale, d0.z - 1.0F, 1.0F);
            sv[3] *= fmaf(req_scale, d0.w - 1.0F, 1.0F);
            sv[4] *= fmaf(req_scale, d1.x - 1.0F, 1.0F);
            sv[5] *= fmaf(req_scale, d1.y - 1.0F, 1.0F);
            sv[6] *= fmaf(req_scale, d1.z - 1.0F, 1.0F);
            sv[7] *= fmaf(req_scale, d1.w - 1.0F, 1.0F);
        }

#pragma unroll
        for (int j = 0; j < 8; ++j) sv[j] = sv[j] + r1v[j] + r0v[j];
        *reinterpret_cast<uint4*>(out_col + base) = f32_to_bf16_8(sv);
        return;
    }

    // General path for arbitrary hidden size or rank 5..16.
    if (any_proj) {
        float ds[kMaxSubspaceRank]{};
        float d1[kMaxSubspaceRank]{};
        float d0[kMaxSubspaceRank]{};
        for (int base = tid * 8; base < hidden; base += kThreads * 8) {
            float sv[8], r1v[8], r0v[8];
            if (apply_shared_proj) bf16_8_to_f32(*reinterpret_cast<const uint4*>(s_col + base), sv);
            if (apply_ones_proj) bf16_8_to_f32(*reinterpret_cast<const uint4*>(r1_col + base), r1v);
            if (apply_zeros_proj) bf16_8_to_f32(*reinterpret_cast<const uint4*>(r0_col + base), r0v);
            for (int k = 0; k < rank; ++k) {
                const float* qk = q_cols + std::int64_t(k) * hidden + base;
                const float4 q0 = *reinterpret_cast<const float4*>(qk);
                const float4 q1 = *reinterpret_cast<const float4*>(qk + 4);
                if (apply_shared_proj) {
                    float a = ds[k];
                    a       = fmaf(q0.x, sv[0], a);
                    a       = fmaf(q0.y, sv[1], a);
                    a       = fmaf(q0.z, sv[2], a);
                    a       = fmaf(q0.w, sv[3], a);
                    a       = fmaf(q1.x, sv[4], a);
                    a       = fmaf(q1.y, sv[5], a);
                    a       = fmaf(q1.z, sv[6], a);
                    a       = fmaf(q1.w, sv[7], a);
                    ds[k]   = a;
                }
                if (apply_ones_proj) {
                    float a = d1[k];
                    a       = fmaf(q0.x, r1v[0], a);
                    a       = fmaf(q0.y, r1v[1], a);
                    a       = fmaf(q0.z, r1v[2], a);
                    a       = fmaf(q0.w, r1v[3], a);
                    a       = fmaf(q1.x, r1v[4], a);
                    a       = fmaf(q1.y, r1v[5], a);
                    a       = fmaf(q1.z, r1v[6], a);
                    a       = fmaf(q1.w, r1v[7], a);
                    d1[k]   = a;
                }
                if (apply_zeros_proj) {
                    float a = d0[k];
                    a       = fmaf(q0.x, r0v[0], a);
                    a       = fmaf(q0.y, r0v[1], a);
                    a       = fmaf(q0.z, r0v[2], a);
                    a       = fmaf(q0.w, r0v[3], a);
                    a       = fmaf(q1.x, r0v[4], a);
                    a       = fmaf(q1.y, r0v[5], a);
                    a       = fmaf(q1.z, r0v[6], a);
                    a       = fmaf(q1.w, r0v[7], a);
                    d0[k]   = a;
                }
            }
        }
        for (int k = 0; k < rank; ++k) {
            if (apply_shared_proj) {
                const float sum = warp_sum(ds[k]);
                if (lane == 0) warp_dots[0][warp][k] = sum;
            }
            if (apply_ones_proj) {
                const float sum = warp_sum(d1[k]);
                if (lane == 0) warp_dots[1][warp][k] = sum;
            }
            if (apply_zeros_proj) {
                const float sum = warp_sum(d0[k]);
                if (lane == 0) warp_dots[2][warp][k] = sum;
            }
        }
        __syncthreads();
        if (tid < rank) {
            float ts = 0.0F, t1 = 0.0F, t0 = 0.0F;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                if (apply_shared_proj) ts += warp_dots[0][w][tid];
                if (apply_ones_proj) t1 += warp_dots[1][w][tid];
                if (apply_zeros_proj) t0 += warp_dots[2][w][tid];
            }
            coeff_s[tid]  = apply_shared_proj ? (req_scale * layer_desc->w_shared_mlp[tid] * ts) : 0.0F;
            coeff_r1[tid] = apply_ones_proj ? (req_scale * layer_desc->w_routed_mlp[tid] * t1) : 0.0F;
            coeff_r0[tid] = apply_zeros_proj ? (req_scale * layer_desc->w_routed_mlp[tid] * t0) : 0.0F;
        }
        __syncthreads();
    } else {
        if (tid < rank) coeff_s[tid] = coeff_r1[tid] = coeff_r0[tid] = 0.0F;
        __syncthreads();
    }

    for (int base = tid * 8; base < hidden; base += kThreads * 8) {
        float sv[8], r1v[8], r0v[8];
        bf16_8_to_f32(*reinterpret_cast<const uint4*>(s_col + base), sv);
        bf16_8_to_f32(*reinterpret_cast<const uint4*>(r1_col + base), r1v);
        bf16_8_to_f32(*reinterpret_cast<const uint4*>(r0_col + base), r0v);
        if (any_proj) {
            for (int k = 0; k < rank; ++k) {
                const float cs = coeff_s[k];
                const float c1 = coeff_r1[k];
                const float c0 = coeff_r0[k];
                if (cs == 0.0F && c1 == 0.0F && c0 == 0.0F) continue;
                const float* qk = q_cols + std::int64_t(k) * hidden + base;
                const float4 q0 = *reinterpret_cast<const float4*>(qk);
                const float4 q1 = *reinterpret_cast<const float4*>(qk + 4);
                if (cs != 0.0F) {
                    sv[0] = fmaf(-cs, q0.x, sv[0]);
                    sv[1] = fmaf(-cs, q0.y, sv[1]);
                    sv[2] = fmaf(-cs, q0.z, sv[2]);
                    sv[3] = fmaf(-cs, q0.w, sv[3]);
                    sv[4] = fmaf(-cs, q1.x, sv[4]);
                    sv[5] = fmaf(-cs, q1.y, sv[5]);
                    sv[6] = fmaf(-cs, q1.z, sv[6]);
                    sv[7] = fmaf(-cs, q1.w, sv[7]);
                }
                if (c1 != 0.0F) {
                    r1v[0] = fmaf(-c1, q0.x, r1v[0]);
                    r1v[1] = fmaf(-c1, q0.y, r1v[1]);
                    r1v[2] = fmaf(-c1, q0.z, r1v[2]);
                    r1v[3] = fmaf(-c1, q0.w, r1v[3]);
                    r1v[4] = fmaf(-c1, q1.x, r1v[4]);
                    r1v[5] = fmaf(-c1, q1.y, r1v[5]);
                    r1v[6] = fmaf(-c1, q1.z, r1v[6]);
                    r1v[7] = fmaf(-c1, q1.w, r1v[7]);
                }
                if (c0 != 0.0F) {
                    r0v[0] = fmaf(-c0, q0.x, r0v[0]);
                    r0v[1] = fmaf(-c0, q0.y, r0v[1]);
                    r0v[2] = fmaf(-c0, q0.z, r0v[2]);
                    r0v[3] = fmaf(-c0, q0.w, r0v[3]);
                    r0v[4] = fmaf(-c0, q1.x, r0v[4]);
                    r0v[5] = fmaf(-c0, q1.y, r0v[5]);
                    r0v[6] = fmaf(-c0, q1.z, r0v[6]);
                    r0v[7] = fmaf(-c0, q1.w, r0v[7]);
                }
            }
        }
        if (d_shared != nullptr) {
            const float4 d0 = *reinterpret_cast<const float4*>(d_shared + base);
            const float4 d1 = *reinterpret_cast<const float4*>(d_shared + base + 4);
            sv[0] *= fmaf(req_scale, d0.x - 1.0F, 1.0F);
            sv[1] *= fmaf(req_scale, d0.y - 1.0F, 1.0F);
            sv[2] *= fmaf(req_scale, d0.z - 1.0F, 1.0F);
            sv[3] *= fmaf(req_scale, d0.w - 1.0F, 1.0F);
            sv[4] *= fmaf(req_scale, d1.x - 1.0F, 1.0F);
            sv[5] *= fmaf(req_scale, d1.y - 1.0F, 1.0F);
            sv[6] *= fmaf(req_scale, d1.z - 1.0F, 1.0F);
            sv[7] *= fmaf(req_scale, d1.w - 1.0F, 1.0F);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) sv[j] = sv[j] + r1v[j] + r0v[j];
        *reinterpret_cast<uint4*>(out_col + base) = f32_to_bf16_8(sv);
    }
}

__global__ void prepare_active_expert_masks_kernel(
    const SubspaceOverlayDeviceSlot* __restrict__ device_slots,
    const RowOverlayBinding* __restrict__ row_bindings, int num_rows, std::uint32_t num_layers,
    std::uint32_t num_experts, std::int32_t* __restrict__ active_masks) {
    __shared__ int mask_slot;
    if (threadIdx.x == 0) {
        int found = -1;
        for (int b = 0; b < num_rows; ++b) {
            const auto& binding = row_bindings[b];
            if (binding.subspace_slot >= 0 &&
                binding.subspace_slot < static_cast<int>(kMaxOverlaySlots) &&
                binding.subspace_scale != 0.0F) {
                const auto& slot = device_slots[binding.subspace_slot];
                if (slot.active && slot.has_any_mask) {
                    found = binding.subspace_slot;
                    break;
                }
            }
        }
        mask_slot = found;
    }
    __syncthreads();

    if (!active_masks) return;

    const int slot_idx = mask_slot;
    for (std::uint32_t l = 0; l < num_layers; ++l) {
        const std::uint8_t* src =
            (slot_idx >= 0 && l < device_slots[slot_idx].num_layers)
                ? device_slots[slot_idx].layers[l].routed_expert_mask
                : nullptr;
        std::int32_t* dst = active_masks + std::size_t(l) * num_experts;
        for (std::uint32_t e = threadIdx.x; e < num_experts; e += blockDim.x) {
            dst[e] = src ? static_cast<std::int32_t>(src[e] != 0 ? 1 : 0) : 1;
        }
    }
}

} // namespace

void subspace_project(Tensor& y, Tensor* accumulate_into, SubspaceTarget target,
                      std::uint32_t layer, const SubspaceOverlayDeviceSlot* device_slots,
                      const RowOverlayBinding* row_bindings, std::int32_t tokens_per_row,
                      const std::int32_t* token_to_row, CudaExecutionView execution) {
    if (!device_slots || !row_bindings) return;
    const int hidden  = y.ne[0];
    const int columns = y.ne[1];
    if (hidden <= 0 || columns <= 0 || (hidden % 8) != 0) {
        throw std::invalid_argument(std::string(kOp) + ": invalid BF16 [H,M] geometry");
    }
    if (!token_to_row && tokens_per_row <= 0) {
        throw std::invalid_argument(std::string(kOp) + ": tokens_per_row must be positive");
    }
    operand::tensor(y, DType::BF16, {hidden, columns}, 16, kOp, "y", execution.device());
    if (accumulate_into) {
        operand::tensor(*accumulate_into, DType::BF16, {hidden, columns}, 16, kOp,
                        "accumulate_into", execution.device());
        operand::disjoint(operand::range(y, kOp), operand::range(*accumulate_into, kOp), kOp);
        subspace_project_kernel<true><<<columns, kThreads, 0, execution.stream()>>>(
            static_cast<__nv_bfloat16*>(y.data),
            static_cast<__nv_bfloat16*>(accumulate_into->data), hidden, columns, tokens_per_row,
            token_to_row, target, layer, device_slots, row_bindings);
    } else {
        subspace_project_kernel<false><<<columns, kThreads, 0, execution.stream()>>>(
            static_cast<__nv_bfloat16*>(y.data), nullptr, hidden, columns, tokens_per_row,
            token_to_row, target, layer, device_slots, row_bindings);
    }
    CUDA_CHECK(cudaGetLastError());
}

void subspace_project_moe_combine(const Tensor& shared, const Tensor& routed_ones,
                                  const Tensor& routed_zeros, Tensor& output, std::uint32_t layer,
                                  const SubspaceOverlayDeviceSlot* device_slots,
                                  const RowOverlayBinding* row_bindings,
                                  std::int32_t tokens_per_row, const std::int32_t* token_to_row,
                                  CudaExecutionView execution) {
    if (!device_slots || !row_bindings) return;
    const int hidden  = output.ne[0];
    const int columns = output.ne[1];
    if (hidden <= 0 || columns <= 0 || (hidden % 8) != 0) {
        throw std::invalid_argument(std::string(kOp) + "_moe_combine: invalid BF16 [H,M] geometry");
    }
    if (!token_to_row && tokens_per_row <= 0) {
        throw std::invalid_argument(std::string(kOp) +
                                    "_moe_combine: tokens_per_row must be positive");
    }
    const char* op = "subspace_project_moe_combine";
    operand::tensor(shared, DType::BF16, {hidden, columns}, 16, op, "shared", execution.device());
    operand::tensor(routed_ones, DType::BF16, {hidden, columns}, 16, op, "routed_ones",
                    execution.device());
    operand::tensor(routed_zeros, DType::BF16, {hidden, columns}, 16, op, "routed_zeros",
                    execution.device());
    operand::tensor(output, DType::BF16, {hidden, columns}, 16, op, "output", execution.device());
    subspace_project_moe_combine_kernel<<<columns, kThreads, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(shared.data),
        static_cast<const __nv_bfloat16*>(routed_ones.data),
        static_cast<const __nv_bfloat16*>(routed_zeros.data),
        static_cast<__nv_bfloat16*>(output.data), hidden, columns, tokens_per_row, token_to_row,
        layer, device_slots, row_bindings);
    CUDA_CHECK(cudaGetLastError());
}

void prepare_active_expert_masks(const SubspaceOverlayDeviceSlot* device_slots,
                                 const RowOverlayBinding* row_bindings, std::int32_t num_rows,
                                 std::uint32_t num_layers, std::uint32_t num_experts,
                                 std::int32_t* active_masks, CudaExecutionView execution) {
    if (!device_slots || !row_bindings || !active_masks || num_layers == 0 || num_experts == 0) {
        return;
    }
    prepare_active_expert_masks_kernel<<<1, 256, 0, execution.stream()>>>(
        device_slots, row_bindings, num_rows, num_layers, num_experts, active_masks);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
