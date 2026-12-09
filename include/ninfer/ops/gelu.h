#pragma once

#include "core/device.h"
#include "core/tensor.h"


namespace ninfer::ops {

enum class GeluMode {
    Exact,
    Tanh,
};

/**
 * Applies GELU elementwise in place. For z=x[i]:
 *
 *   Exact: ideal[i] = 0.5*z*(1 + erf(z/sqrt(2)))
 *   Tanh:  ideal[i] = 0.5*z*(1 + tanh(sqrt(2/pi)*(z + 0.044715*z^3))).
 *
 * x is a contiguous BF16 tensor. Updates only x; empty tensors perform no device work.
 */
void gelu(Tensor& x, GeluMode mode, CudaExecutionView execution);

/**
 * Elementwise gated GELU product:
 *
 *   ideal[i] = GeLU(gate[i], mode) * up[i],
 *
 * where GeLU follows gelu() above (Exact or Tanh).
 *
 * `gate`, `up`, and `out` are same-shaped BF16 tensors. `out` is contiguous; `gate` and `up`
 * have contiguous ne[0] (nb[0] == 2) and may have arbitrary positive element-aligned outer
 * strides (e.g. a layer slice of a [H_ple, L, T] per-layer embedding tensor).
 * `out` may exactly alias `gate` when `gate` is contiguous, or be disjoint from both inputs;
 * `out` must not overlap `up`. Preserves non-aliased inputs. Empty tensors perform no work.
 * No workspace or persistent state; supports CUDA Graph capture/replay.
 */
void gelu_mul(const Tensor& gate, const Tensor& up, GeluMode mode, Tensor& out,
              CudaExecutionView execution);

} // namespace ninfer::ops
