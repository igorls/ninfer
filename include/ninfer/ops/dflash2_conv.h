#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::dflash2 {

inline constexpr std::int32_t kConvTaps       = 2;
inline constexpr std::int32_t kConvSides      = 2;
inline constexpr std::int32_t kConvGroupWidth = 16;
inline constexpr std::int32_t kMinBlockWidth  = 2;
inline constexpr std::int32_t kMaxBlockWidth  = 16;

// Transient workspace query for rmsnorm_conv_prepare across inclusive W/B envelopes.
[[nodiscard]] std::size_t rmsnorm_conv_prepare_workspace_capacity_bytes(
    std::int32_t hidden, std::int32_t min_width, std::int32_t max_width,
    std::int32_t min_batch_size, std::int32_t max_batch_size);

/**
 * Fused plain RMSNorm + dynamic grouped 2-tap causal convolution (input side) +
 * finish-side delta emission.
 *
 * For H divisible by 16 (2048 for Qwen4-35B-A3B-Dflash2), G = H / 16, W in [2,16], B >= 1,
 * h = 16*g + j:
 *
 *   inv[i,b]           = rsqrt(sum_h residual[h,i,b]^2 / H + eps)
 *   n[h,i,b]           = residual[h,i,b] * inv[i,b] * norm_weight[h]
 *   row(s,t,g)         = (s * 2 + t) * G + g
 *   d[s,t,g,i,b]       = sum_h kernel_projection[row(s,t,g), h] * n[h,i,b]
 *   prepared[h,i,b]    = (base_kernel[h,0,0] + d[0,0,g,i,b]) * n[h,i,b]
 *                      + I(i > 0) * (base_kernel[h,1,0] + d[0,1,g,i,b]) * n[h,i-1,b]
 *   finish_delta[g,t,i,b] = d[1,t,g,i,b]
 *
 * Layouts (all contiguous, 16-byte aligned, on execution.device()):
 *   residual, prepared : BF16 [H, W, B]
 *   norm_weight        : BF16 [H]
 *   base_kernel        : BF16 [H, 2, 2]  (axes: [channel, tap, side])
 *   kernel_projection  : Weight [4*G, H] (BF16 Contiguous, FP8_E4M3FN_ROW_*, or Q8_G32_FP16)
 *   finish_delta       : BF16 [G, 2, W, B]
 */
void rmsnorm_conv_prepare(const Tensor& residual, const Tensor& norm_weight, float eps,
                          const Tensor& base_kernel, const Weight& kernel_projection,
                          Tensor& prepared, Tensor& finish_delta, MemoryArena& workspace,
                          CudaExecutionView execution);

/**
 * Standalone output-side dynamic grouped 2-tap causal convolution + in-place residual add:
 *
 *   residual[h,i,b] += (base_kernel[h,0,1] + finish_delta[g,0,i,b]) * branch_out[h,i,b]
 *                    + I(i > 0) * (base_kernel[h,1,1] + finish_delta[g,1,i,b]) * branch_out[h,i-1,b]
 *
 * Layouts: branch_out/residual BF16 [H, W, B], base_kernel BF16 [H, 2, 2], finish_delta BF16 [G, 2, W, B].
 */
void conv_finish_residual_add(const Tensor& branch_out, const Tensor& base_kernel,
                              const Tensor& finish_delta, Tensor& residual,
                              CudaExecutionView execution);

// Transient workspace query for fused linear_conv_finish_residual_add.
[[nodiscard]] std::size_t linear_conv_finish_residual_add_workspace_capacity_bytes(
    std::int32_t hidden, std::int32_t input_rows, std::int32_t min_width, std::int32_t max_width,
    std::int32_t min_batch_size, std::int32_t max_batch_size);

/**
 * Fused projection + output-side dynamic grouped 2-tap causal convolution + in-place residual add.
 *
 * Computes z[h,i,b] = sum_c projection_weight[h,c] * x[c,i,b] and applies the output-side causal
 * convolution into residual[h,i,b] directly in registers/SMEM without materializing z to global memory.
 *
 * Supports Q8_G32_FP16 RowSplit, FP8_E4M3FN_ROW_BF16, FP8_E4M3FN_ROW_FP32, and BF16 Contiguous
 * weights with H divisible by 16 and C divisible by 32.
 */
void linear_conv_finish_residual_add(const Tensor& x, const Weight& projection_weight,
                                     const Tensor& base_kernel, const Tensor& finish_delta,
                                     Tensor& residual, MemoryArena& workspace,
                                     CudaExecutionView execution);

/**
 * Fused final plain RMSNorm + tail-column pack (columns i = 1..W-1, skipping anchor i = 0).
 *
 * residual : BF16 [H, W, B] (W >= 2)
 * norm     : BF16 [H]
 * output   : BF16 [H, (W - 1) * B] (contiguous: column (b * (W - 1) + (i - 1)) receives norm(residual[:,i,b]))
 */
void rmsnorm_pack_tail(const Tensor& residual, const Tensor& norm_weight, float eps,
                       Tensor& output, CudaExecutionView execution);

/**
 * PRO 6000-tuned Blackwell MMA QKV projection + 3-way split for DFlash2 attention layers.
 *
 * x         : BF16 [K, M]
 * weight    : Weight [Q_rows + K_rows + V_rows, K] (Q8_G32_FP16, FP8_E4M3FN_ROW_*, or BF16)
 * q_out     : BF16 [Q_rows, M]
 * k_out     : BF16 [K_rows, M]
 * v_out     : BF16 [V_rows, M]
 */
void linear_qkv_split(const Tensor& x, const Weight& weight, Tensor& q_out, Tensor& k_out,
                      Tensor& v_out, CudaExecutionView execution);

/**
 * PRO 6000-tuned Blackwell MMA fused gate/up projection + SiLU(gate) * up for DFlash2 MLP layers.
 *
 * x      : BF16 [K, M]
 * weight : Weight [2 * I, K] (rows [0..I) are gate, rows [I..2*I) are up; Q8_G32_FP16, FP8_E4M3FN_ROW_*, or BF16)
 * output : BF16 [I, M]
 */
void linear_swiglu(const Tensor& x, const Weight& weight, Tensor& output,
                   CudaExecutionView execution);

/**
 * PRO 6000-tuned Blackwell MMA projection for DFlash2 auxiliary matrices
 * (e.g., selector hidden_projection [256, 2048] and feature_projection [2048, 10240]).
 *
 * x      : BF16 [K, M]
 * weight : Weight [N, K] (Q8_G32_FP16, FP8_E4M3FN_ROW_*, or BF16)
 * output : BF16 [N, M]
 */
void linear_proj(const Tensor& x, const Weight& weight, Tensor& output,
                 CudaExecutionView execution);

/**
 * In-place per-head plain RMSNorm + full-head split-half 1D RoPE for Q and K heads
 * (supports Qwen4 DFlash2's (Hq=16, Hkv=2, D=128) and general even D <= 128, W in [1,16], B >= 1).
 *
 * positions : I32 [W, B]
 * q_norm    : BF16 [D]
 * k_norm    : BF16 [D]
 * q         : BF16 [D, Hq, W, B]  (in-place)
 * k         : BF16 [D, Hkv, W, B] (in-place)
 */
void rmsnorm_rope_qk(const Tensor& positions, const Tensor& q_norm, const Tensor& k_norm,
                     float eps, float theta, Tensor& q, Tensor& k, CudaExecutionView execution);

} // namespace ninfer::ops::dflash2
