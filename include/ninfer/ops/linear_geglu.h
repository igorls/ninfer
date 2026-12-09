#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * Returns the caller-owned transient workspace capacity required by linear_geglu for every T in
 * the inclusive `[min_tokens, max_tokens]` interval. Invalid profiles, policies, or intervals
 * throw; a legal A16-only route that requires no transient storage returns zero.
 */
[[nodiscard]] std::size_t
linear_geglu_workspace_capacity_bytes(QType qtype, std::int32_t gate_up_rows,
                                      std::int32_t input_rows, LinearPolicy policy,
                                      std::int32_t min_tokens, std::int32_t max_tokens);

/**
 * Fused GeGLU projection with PyTorch tanh-approximation GELU:
 *
 *   g[i,t]   = (W_gate * x)[i,t]
 *   u[i,t]   = (W_up   * x)[i,t]
 *   out[i,t] = RN_BF16(GeLU_tanh(g[i,t]) * u[i,t]),
 *
 * where GeLU_tanh(z) = 0.5 * z * (1 + tanh(sqrt(2 / pi) * (z + 0.044715 * z^3))).
 * Gate and up accumulators feed the activation product in FP32 without an intermediate BF16
 * rounding boundary.
 *
 * Operands:
 *   - x:              contiguous, non-null, 16-byte-aligned Device BF16 [K, T], T > 0.
 *   - gate_up_weight: represented [2*M, K] weight storing all M gate rows followed by their
 *                     matching M up rows (e.g. contiguous BF16 [4096, 512]).
 *   - out:            contiguous, non-null, 16-byte-aligned Device BF16 [M, T].
 *
 * `out` must not overlap `x`, any weight plane, or live `workspace`. Inputs are preserved.
 * Writes all of `out` and has no persistent state. Supports CUDA Graph capture/replay.
 */
void linear_geglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out, LinearPolicy policy,
                  MemoryArena& workspace, CudaExecutionView execution);

/** A16-only GeGLU projection with the same operand requirements and zero transient workspace. */
void linear_geglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out,
                  CudaExecutionView execution);

} // namespace ninfer::ops
