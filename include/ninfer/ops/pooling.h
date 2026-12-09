#pragma once

#include "ninfer/ops/ragged.h"

#include "core/device.h"
#include "core/tensor.h"

namespace ninfer::ops {

/**
 * Ragged mean pooling over packed variable-length sequences (CUDA-Graph-invariant).
 *
 * For each live sequence s in [0, S_real), where S_real = *batch.num_seqs,
 * begin = batch.cu_seqlens[s], end = batch.cu_seqlens[s + 1], and len = end - begin > 0:
 *
 *   out[d, s] = RN_BF16((1.0 / len) * sum_{t = begin}^{end - 1} FP32(hidden[d, t])).
 *
 * Pools over ALL tokens in [begin, end), including <bos> and <eos>. Accumulates in FP32 with
 * no intermediate BF16 rounding. For inert sequence slots s in [S_real, S_cap), writes exact
 * BF16 +0 so downstream projections never consume uninitialized values.
 *
 * Operands:
 *   - hidden: contiguous, 16-byte-aligned Device BF16 [D, T_cap], D > 0, T_cap > 0.
 *   - batch:  DeviceRaggedBatch on execution.device() with S_cap = batch.max_segments() > 0.
 *   - out:    contiguous, 16-byte-aligned Device BF16 [D, S_cap].
 *
 * `out` must not overlap `hidden` or any tensor in `batch`. Inputs are preserved.
 * No workspace, persistent state, or host readback; supports CUDA Graph capture/replay.
 */
void ragged_mean_pool(const Tensor& hidden, const DeviceRaggedBatch& batch, Tensor& out,
                      CudaExecutionView execution);

/**
 * FP32 L2 normalization with optional Matryoshka leading-dimension truncation and optional
 * device sequence-count guard (CUDA-Graph-invariant).
 *
 * Let D_in = x.ne[0], D_out = out.ne[0] with 1 <= D_out <= D_in, and S_cap = x.ne[1] = out.ne[1].
 * Let S_real = num_seqs.data != nullptr ? *num_seqs : S_cap (with 0 <= S_real <= S_cap).
 *
 * For each live column s in [0, S_real):
 *
 *   norm_s    = sqrt(sum_{d = 0}^{D_out - 1} FP32(x[d, s])^2)
 *   denom_s   = max(norm_s, eps)
 *   out[d, s] = FP32(x[d, s]) / denom_s,   for 0 <= d < D_out.
 *
 * For inert columns s in [S_real, S_cap): writes exact FP32 +0.0f.
 *
 * Operands:
 *   - x:        contiguous, naturally aligned Device BF16 or FP32 [D_in, S_cap], D_in > 0, S_cap > 0.
 *   - num_seqs: either an empty Tensor (data == nullptr, normalizing all S_cap columns) or
 *               contiguous Device I32 [1] on execution.device().
 *   - eps:      positive, finite float (standard value: 1e-12f, matching F.normalize).
 *   - out:      contiguous, naturally aligned Device FP32 [D_out, S_cap], 1 <= D_out <= D_in.
 *
 * `out` must not overlap `x` or `num_seqs`. Inputs are preserved.
 * No workspace, persistent state, or host readback; supports CUDA Graph capture/replay.
 */
void l2_normalize_fp32(const Tensor& x, const Tensor& num_seqs, float eps, Tensor& out,
                       CudaExecutionView execution);

} // namespace ninfer::ops
