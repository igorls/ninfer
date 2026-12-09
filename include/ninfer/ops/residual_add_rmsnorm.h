#pragma once

#include "core/device.h"
#include "core/tensor.h"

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

} // namespace ninfer::ops
