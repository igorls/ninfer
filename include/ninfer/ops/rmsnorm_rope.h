#pragma once

#include "core/device.h"
#include "core/tensor.h"

namespace ninfer::ops {

/**
 * Apply plain per-head RMSNorm followed by full-head split-half 1-D RoPE in place.
 *
 * q is BF16 [128,Hq,W,B], k is BF16 [128,Hkv,W,B], q_norm_weight and k_norm_weight
 * are BF16 [128], and positions is I32 [W,B]. Supported (Hq,Hkv) are (32,8), (24,8), and (16,4),
 * with W=2..16 and B>=1. Epsilon and theta are positive and finite. For each head and
 * physical token, the complete mathematical operation is
 *
 *   inv       = 1 / sqrt(sum_d x[d]^2 / 128 + epsilon)
 *   n[d]      = x[d] * inv * norm_weight[d]
 *   angle(i)  = position * theta^(-2*i/128), 0<=i<64
 *   out[i]    = n[i]    * cos(angle(i)) - n[i+64] * sin(angle(i))
 *   out[i+64] = n[i+64] * cos(angle(i)) + n[i]    * sin(angle(i)).
 *
 * Normalization and rotation form one semantic operation: there is no observable BF16
 * materialization of n. q and k are completely overwritten in place and must not overlap each
 * other, positions, or either norm weight. Read-only norm weights may overlap each other.
 * positions and weights remain unchanged. All tensors are contiguous and 4-byte aligned.
 * All operands belong to execution.device(). Graph replay consumes current tensor values.
 * The Op owns no workspace or persistent state.
 */
void rmsnorm_rope(const Tensor& positions, const Tensor& q_norm_weight, const Tensor& k_norm_weight,
                  float epsilon, float theta, Tensor& q, Tensor& k, CudaExecutionView execution);

/**
 * Single-K form of the same formula and effects. x is BF16 [128,Hkv,T], Hkv=4 or 8,
 * norm_weight is BF16 [128], and positions is I32 [T], with T>=1. x is completely
 * overwritten in place and must not overlap either read-only input.
 */
void rmsnorm_rope(const Tensor& positions, const Tensor& norm_weight, float epsilon, float theta,
                  Tensor& x, CudaExecutionView execution);

/**
 * Split a packed gated-query projection and apply one-centered per-head RMSNorm followed by
 * interleaved three-axis Text MRoPE to its query and key heads.
 *
 * Logical shapes: `projected` is BF16 [13312,T]. Its column t stores, for query head h in
 * [0,24), the query row block [512h, 512h+256) followed by the output-gate row block
 * [512h+256, 512h+512); key head g in [0,2) at [12288+256g, 12288+256g+256) and value head g at
 * [12800+256g, 12800+256g+256). `positions` is planar I32 [T,3] (axis-major: axis a of column t
 * at positions[a*T+t]). `q_norm_weight` and `k_norm_weight` are BF16 [256]. Outputs are q BF16
 * [256,24,T], gate BF16 [256,24,T], k BF16 [256,2,T] and v BF16 [256,2,T]. T is any positive
 * extent.
 *
 * Math, for every query head (weight w = q_norm_weight) and key head (w = k_norm_weight) of
 * column t with input vector x[0..256):
 *
 *   inv    = 1 / sqrt(sum_d x[d]^2 / 256 + 1e-6)
 *   n[d]   = x[d] * inv * (1 + w[d])
 *   phi(i) = positions[(i mod 3)*T + t] * (1e7)^(-2i/64),          0 <= i < 32
 *   out[i]    = n[i]    * cos(phi(i)) - n[i+32] * sin(phi(i))
 *   out[i+32] = n[i+32] * cos(phi(i)) + n[i]    * sin(phi(i))
 *   out[d]    = n[d],                                               64 <= d < 256
 *
 * gate and v are bit-exact copies of their projected rows. Normalization and rotation form one
 * operation: there is no observable BF16 materialization of n, and the only rounding boundary is
 * the final BF16 store of q and k. The oracle evaluates the formula naively in FP64 from the
 * represented BF16 inputs. Reduction order, phase range reduction and intermediate precision are
 * private implementation choices.
 *
 * Effects: q, gate, k and v are completely overwritten; nothing else is written. All tensors are
 * contiguous with 16-byte-aligned data, and the four outputs must not overlap each other or any
 * input. The Op owns no workspace or persistent state.
 */
void rmsnorm_rope(const Tensor& projected, const Tensor& positions, const Tensor& q_norm_weight,
                  const Tensor& k_norm_weight, Tensor& q, Tensor& gate, Tensor& k, Tensor& v,
                  CudaExecutionView execution);

/**
 * Direct-gain per-head RMSNorm followed by full-head split-half 2-D RoPE:
 *   n[d] = x[d]*weight[d]/sqrt(mean(x^2)+epsilon)
 *   phi(i,t) = positions[t + (i/16)*N] * theta^(-2*(i%16)/32), i=0..31
 *   out[i] = n[i]*cos(phi) - n[i+32]*sin(phi)
 *   out[i+32] = n[i+32]*cos(phi) + n[i]*sin(phi).
 *
 * q/k are contiguous BF16 [64,16,N], N>=0, and are completely overwritten in place.
 * Weights are contiguous BF16 [64] direct gains; positions is contiguous Device I32
 * [N,2], with all height coordinates followed by all width coordinates. Epsilon and
 * theta are positive and finite. Normalization and rotation use FP32 with no BF16
 * intermediate between them; the final result is BF16.
 *
 * q/k are 4-byte aligned, disjoint from each other and all read-only inputs. Weights
 * may share backing; weights/positions are naturally aligned and preserved. All
 * operands belong to execution.device(). N=0 performs no device work. No workspace,
 * persistent state or hidden allocation. Graph replay consumes current input values.
 */
void rmsnorm_rope_2d(const Tensor& positions, const Tensor& q_weight, const Tensor& k_weight,
                     float epsilon, float theta, Tensor& q, Tensor& k, CudaExecutionView execution);

/**
 * Split a packed QKV projection and apply direct-gain per-head RMSNorm + full-head split-half
 * NeoX 1-D RoPE to Q and K, plus optional unweighted per-head RMSNorm to V.
 *
 * Logical shapes (for head_dim D, query heads Hq, KV heads Hkv, tokens T > 0):
 *   - projected:     contiguous, 16-byte-aligned Device BF16 [(Hq + 2 * Hkv) * D, T].
 *                    Column t stores Q rows [0, Hq*D), K rows [Hq*D, (Hq+Hkv)*D), and
 *                    V rows [(Hq+Hkv)*D, (Hq+2*Hkv)*D) in head-major order.
 *   - positions:     contiguous, 4-byte-aligned Device I32 [T] (per-sequence local positions).
 *   - q_norm_weight: contiguous Device BF16 [D] direct gain (NOT 1 + w).
 *   - k_norm_weight: contiguous Device BF16 [D] direct gain (NOT 1 + w).
 *   - q:             contiguous, 16-byte-aligned Device BF16 [D, Hq, T].
 *   - k, v:          contiguous, 16-byte-aligned Device BF16 [D, Hkv, T].
 *
 * Registered profiles: (D=256, Hq=4, Hkv=2) and (D=512, Hq=4, Hkv=1), at any T > 0.
 * epsilon and theta must be positive and finite.
 *
 * Math, for each query head h in [0, Hq) (w = q_norm_weight) and key head g in [0, Hkv)
 * (w = k_norm_weight) of token t with input slice x[0..D):
 *
 *   inv       = 1 / sqrt(sum_{d=0}^{D-1} x[d]^2 / D + epsilon)
 *   n[d]      = x[d] * inv * w[d]
 *   phi(i)    = positions[t] * theta^(-2*i / D),                    0 <= i < D/2
 *   out[i]    = RN_BF16(n[i]       * cos(phi(i)) - n[i + D/2] * sin(phi(i)))
 *   out[i+D/2]= RN_BF16(n[i + D/2] * cos(phi(i)) + n[i]       * sin(phi(i))).
 *
 * Normalization and rotation form one semantic operation with no intermediate BF16 rounding of n.
 * For each value head g in [0, Hkv) of token t:
 *   - if v_norm is true:  v[d, g, t] = RN_BF16(x[d] / sqrt(sum_j x[j]^2 / D + epsilon))
 *   - if v_norm is false: v[d, g, t] = x[d] (bit-exact copy).
 *
 * Effects: q, k, v are completely overwritten and must be mutually disjoint and disjoint from all
 * inputs. Read-only inputs are preserved. No workspace or persistent state; CUDA Graph capturable.
 */
void qkv_rmsnorm_rope_split(const Tensor& projected, const Tensor& positions,
                            const Tensor& q_norm_weight, const Tensor& k_norm_weight, float epsilon,
                            float theta, bool v_norm, Tensor& q, Tensor& k, Tensor& v,
                            CudaExecutionView execution);

} // namespace ninfer::ops
