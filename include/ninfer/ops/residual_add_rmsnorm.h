#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/overlay.h"

namespace ninfer::ops {

/**
 * r = RN_BF16(FP32(residual) + FP32(branch));
 * normalized = RN_BF16(FP32(r)*weight/sqrt(mean_d(FP32(r)^2)+epsilon)).
 * Writes both r and normalized; the norm consumes the actual published BF16 r.
 * Weight is a direct gain, with FP32 reduction and scaling.
 *
 * Inputs/outputs are contiguous BF16 [D,M], D>0, M>=0; weight is BF16 [D].
 * Epsilon is positive and finite. All operands are naturally aligned and on the
 * execution device. residual_out may exactly alias residual; every other output
 * overlap is forbidden, including branch overlapping an in-place residual_out.
 * Read-only inputs may share backing and are preserved except for that exact alias.
 *
 * No workspace, persistent state or hidden allocation. M=0 performs no device work.
 * Stream submission and Graph replay consume current contents at fixed addresses.
 */
void residual_add_rmsnorm(const Tensor& residual, const Tensor& branch, const Tensor& weight,
                          float epsilon, Tensor& residual_out, Tensor& normalized_out,
                          CudaExecutionView execution);

/**
 * Post-norm residual addition with optional output scalar:
 *
 *   n[d,m]            = FP32(branch[d,m]) * rsqrt(mean_d(FP32(branch[:,m])^2) + epsilon) * FP32(weight[d])
 *   residual_out[d,m] = RN_BF16((FP32(residual[d,m]) + n[d,m]) * output_scale).
 *
 * Weight is a direct gain (NOT 1 + weight). There is no intermediate BF16 rounding of n[d,m]
 * before adding to residual or multiplying by output_scale.
 *
 * Inputs/outputs are contiguous BF16 [D,M], D > 0, M >= 0; weight is contiguous BF16 [D].
 * epsilon is positive and finite; output_scale is finite (pass 1.0f for unscaled).
 * All operands are naturally aligned and on execution.device(). residual_out may exactly alias
 * residual; every other output overlap is forbidden. M = 0 performs no device work.
 * No workspace, persistent state, or hidden allocation; supports CUDA Graph capture/replay.
 */
void post_rmsnorm_residual_add(const Tensor& residual, const Tensor& branch, const Tensor& weight,
                               float epsilon, float output_scale, Tensor& residual_out,
                               CudaExecutionView execution);

/**
 * Fused post-norm residual addition (with optional output_scale) followed by pre-norm of the
 * published BF16 residual_out:
 *
 *   n[d,m]              = FP32(branch[d,m]) * rsqrt(mean_d(FP32(branch[:,m])^2) + epsilon) * FP32(post_weight[d])
 *   r[d,m]              = RN_BF16((FP32(residual[d,m]) + n[d,m]) * output_scale)
 *   normalized_out[d,m] = RN_BF16(FP32(r[d,m]) * rsqrt(mean_d(FP32(r[:,m])^2) + epsilon) * FP32(next_weight[d])).
 *
 * Both post_weight and next_weight are direct gains (NOT 1 + weight). The second norm consumes
 * the actual published BF16 words of residual_out.
 *
 * Layouts, alignment, scalar preconditions, M = 0, zero-workspace, and Graph rules match
 * post_rmsnorm_residual_add(). residual_out may exactly alias residual; normalized_out must be
 * disjoint from residual_out and all inputs.
 */
void post_rmsnorm_residual_add_rmsnorm(const Tensor& residual, const Tensor& branch,
                                       const Tensor& post_weight, const Tensor& next_weight,
                                       float epsilon, float output_scale, Tensor& residual_out,
                                       Tensor& normalized_out, CudaExecutionView execution);

/**
 * Fused post-norm (with BF16 intermediate rounding), residual add, and chained next norm:
 *
 *   norm1[d,m]          = RN_BF16(FP32(branch[d,m]) * rsqrt(mean_d(FP32(branch[:,m])^2) + post_epsilon) * post_gain[d])
 *   r[d,m]              = RN_BF16(FP32(residual[d,m]) + FP32(norm1[d,m]))
 *   normalized_out[d,m] = RN_BF16(FP32(r[d,m]) * rsqrt(mean_d(FP32(r[:,m])^2) + next_epsilon) * next_gain[d])
 *
 * where gain[d] = unit_offset ? 1 + FP32(weight[d]) : FP32(weight[d]).
 * Preserves both BF16 rounding boundaries (`norm1` and `r`) identically to calling
 * ops::rmsnorm(), ops::residual_add(), and ops::rmsnorm() sequentially.
 */
void post_rmsnorm_residual_add_rmsnorm(const Tensor& residual, const Tensor& branch,
                                       const Tensor& post_weight, float post_epsilon,
                                       bool post_unit_offset, const Tensor& next_weight,
                                       float next_epsilon, bool next_unit_offset,
                                       Tensor& residual_out, Tensor& normalized_out,
                                       CudaExecutionView execution);

/**
 * Fused subspace_v1 projection into post-norm (with BF16 intermediate rounding), residual add,
 * and chained next norm for D == 6656 (Muse Glimmer).
 *
 * Preserves all intermediate BF16 semantic boundaries identically to calling:
 *   1. ops::subspace_project(branch, nullptr, target, layer, device_slots, row_bindings,
 *                            tokens_per_row, token_to_row, execution)
 *   2. ops::post_rmsnorm_residual_add_rmsnorm(residual, branch, post_weight, post_epsilon,
 *                                             post_unit_offset, next_weight, next_epsilon,
 *                                             next_unit_offset, residual_out, normalized_out,
 *                                             execution)
 *
 * Executes as a single 832-thread uint4-vectorized kernel without writing the projected branch
 * back to global memory (`branch` is never modified). Untouched rows (slot < 0, scale == 0,
 * layer untouched, or target disabled) skip all Q loads. Strictly per-column deterministic across
 * arbitrary M / chunk sizes.
 *
 * Requires D == 6656 and 16-byte alignment on all BF16 tensors. residual_out may exactly alias
 * residual; normalized_out must be disjoint from residual_out and all inputs.
 */
void post_rmsnorm_residual_add_rmsnorm_subspace(
    const Tensor& residual, const Tensor& branch, const Tensor& post_weight, float post_epsilon,
    bool post_unit_offset, const Tensor& next_weight, float next_epsilon, bool next_unit_offset,
    Tensor& residual_out, Tensor& normalized_out, SubspaceTarget target, std::uint32_t layer,
    const SubspaceOverlayDeviceSlot* device_slots, const RowOverlayBinding* row_bindings,
    std::int32_t tokens_per_row, const std::int32_t* token_to_row, CudaExecutionView execution);

/**
 * Fused RMSNorm followed by linear projection:
 *   norm = RN_BF16(FP32(x) * rsqrt(mean_d(FP32(x)^2) + epsilon) * gain)
 *   out  = Linear(norm, weight, policy)
 *
 * `norm_scratch` (`BF16 [K, T]`) is caller-owned scratch storage used on unfused fallback routes.
 * On Arc Pro B70 Q4_G64_FP16 AllowA8 (D == 6656, T >= 5), fuses RMSNorm directly into Group-64
 * INT8 activation quantization and dispatches prequantized linear without touching `norm_scratch`
 * or allocating extra workspace beyond `linear_workspace_capacity_bytes()`.
 */
void rmsnorm_linear(const Tensor& x, const Tensor& norm_weight, float epsilon, bool unit_offset,
                    Tensor& norm_scratch, const Weight& weight, Tensor& out, LinearPolicy policy,
                    MemoryArena& workspace, CudaExecutionView execution);

/**
 * Fused post-norm (with BF16 intermediate rounding), residual add, chained next norm, and linear
 * projection:
 *   norm1        = RN_BF16(FP32(branch) * rsqrt(mean(branch^2) + post_epsilon) * post_gain)
 *   residual_out = RN_BF16(FP32(residual) + FP32(norm1))
 *   norm2        = RN_BF16(FP32(residual_out) * rsqrt(mean(residual_out^2) + next_epsilon) * next_gain)
 *   out          = Linear(norm2, weight, policy)
 *
 * `residual_out` may exactly alias `residual`. `norm_scratch` (`BF16 [K, T]`) is caller-owned
 * scratch storage used on unfused fallback routes. On Arc Pro B70 Q4_G64_FP16 AllowA8
 * (D == 6656, T >= 5), fuses the second norm directly into Group-64 INT8 activation quantization
 * and dispatches prequantized linear without touching `norm_scratch` or exceeding
 * `linear_workspace_capacity_bytes()`.
 */
void post_rmsnorm_residual_add_rmsnorm_linear(
    const Tensor& residual, const Tensor& branch, const Tensor& post_weight, float post_epsilon,
    bool post_unit_offset, const Tensor& next_weight, float next_epsilon, bool next_unit_offset,
    Tensor& residual_out, Tensor& norm_scratch, const Weight& weight, Tensor& out,
    LinearPolicy policy, MemoryArena& workspace, CudaExecutionView execution);

} // namespace ninfer::ops
