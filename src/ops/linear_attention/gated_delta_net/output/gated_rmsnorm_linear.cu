#include "ninfer/ops/gated_rmsnorm_linear.h"

#include "core/layout.h"
#include "core/pdl.cuh"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/rmsnorm.h"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/quant/fp8.cuh"
#include "ops/linear/kernels/fp8/fp8_a8_plan.h"
#include "ops/linear/kernels/fp8/fp8_instances.cuh"
#include "ops/linear/kernels/fp8/fp8_template_launch.cuh"
#include "ops/normalization/rmsnorm/kernel/epilogue.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

using detail::rmsnorm::Epilogue;
using detail::rmsnorm::apply_epilogue;

inline constexpr int kGdnHeadDim = 128;
inline constexpr int kGdnHeads   = 32;
inline constexpr int kGdnK       = kGdnHeadDim * kGdnHeads; // 4096
inline constexpr int kGdnN       = 2048;
inline constexpr int kDecodeMaxM = 8;

bool valid_gate(GatedRmsNormGate g) {
    return g == GatedRmsNormGate::SiLU || g == GatedRmsNormGate::Sigmoid;
}

bool is_fp8_row(QType qtype) {
    return qtype == QType::FP8_E4M3FN_ROW_BF16 || qtype == QType::FP8_E4M3FN_ROW_FP32;
}

bool is_fused_gdn_fp8(QType qtype, std::int32_t n, std::int32_t k, std::int32_t head_dim) {
    return is_fp8_row(qtype) && n == kGdnN && k == kGdnK && head_dim == kGdnHeadDim;
}

template <class Scale>
__device__ __forceinline__ float decode_row_scale(const Scale* scales, int row) {
    if constexpr (std::is_same_v<Scale, __nv_bfloat16>)
        return __bfloat162float(scales[row]);
    else
        return scales[row];
}

// Single-kernel fused gated RMSNorm + FP8 [2048, 4096] output projection for M=1..8.
// 256 CTAs x 256 threads (8 warps): saturates both 188-SM RTX PRO 6000 and 170-SM RTX 5090.
// Eliminates the separate gated_rmsnorm kernel launch (-30 launches/step) and all [4096, M]
// intermediate DRAM traffic while reading the 8.39 MB FP8 weight matrix exactly once.
template <Epilogue Gate, class Scale, int Columns>
__global__ __launch_bounds__(256, 2) void fused_gated_rmsnorm_fp8_decode_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ norm_weight,
    const __nv_bfloat16* __restrict__ gate, float eps,
    const std::uint8_t* __restrict__ weight_codes, const Scale* __restrict__ row_scales,
    __nv_bfloat16* __restrict__ out, int columns) {
    constexpr int kWarps      = 8;
    constexpr int kGroupHeads = 8;
    constexpr int kGroupK     = kGroupHeads * kGdnHeadDim; // 1024
    constexpr int kGroups     = kGdnHeads / kGroupHeads;   // 4

    __shared__ __align__(16) __nv_bfloat16 act_smem[Columns][kGroupK];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * kWarps + warp;

    const auto gain_vec = common::load_vec<uint2>(norm_weight + lane * 4);
    const auto* w_gain  = reinterpret_cast<const __nv_bfloat16*>(&gain_vec);
    float w_f32[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w_f32[i] = __bfloat162float(w_gain[i]);

    const auto* w_row   = weight_codes + std::int64_t(row) * kGdnK;
    const float r_scale = decode_row_scale(row_scales, row);

    float acc[Columns]{};

#pragma unroll
    for (int grp = 0; grp < kGroups; ++grp) {
        const int head = grp * kGroupHeads + warp;
        const int feat = head * kGdnHeadDim + lane * 4;

        // Cooperative per-head gated RMSNorm: 8 warps compute 8 heads -> 1024 elements in SMEM.
#pragma unroll
        for (int t = 0; t < Columns; ++t) {
            if (t < columns) {
                const std::int64_t base = std::int64_t(t) * kGdnK + feat;
                const uint2 xp          = common::load_ldg<uint2>(x + base);
                const uint2 zp          = common::load_ldg<uint2>(gate + base);
                const auto* xv          = reinterpret_cast<const __nv_bfloat16*>(&xp);
                const auto* zv          = reinterpret_cast<const __nv_bfloat16*>(&zp);

                float xf[4];
                float sq = 0.0F;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    xf[i] = __bfloat162float(xv[i]);
                    sq    = fmaf(xf[i], xf[i], sq);
                }
                const float inv = rsqrtf(common::warp_sum(sq) * (1.0F / 128.0F) + eps);
                __nv_bfloat16 out_vals[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float g = __bfloat162float(zv[i]);
                    out_vals[i]   = __float2bfloat16_rn(apply_epilogue<Gate>(xf[i], inv, w_f32[i], g));
                }
                common::store_vec(act_smem[t] + warp * kGdnHeadDim + lane * 4,
                                  *reinterpret_cast<const uint2*>(out_vals));
            }
        }
        __syncthreads();

        // Each warp dots its own FP8 output row against all Columns SMEM activation vectors.
        const int k_base = grp * kGroupK;
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int local_k = step * 256 + lane * 8;
            const uint2 codes = common::load_ldg<uint2>(w_row + k_base + local_k);
            const unsigned c_words[2]{codes.x, codes.y};
            float2 wf[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const unsigned packed = (c_words[p >> 1] >> ((p & 1) * 16)) & 0xffffu;
                const unsigned bf16x2 = common::fp8_e4m3x2_to_bf16x2_bits(packed);
                wf[p]                 = common::bf16x2_bits_to_float2(bf16x2);
            }
#pragma unroll
            for (int t = 0; t < Columns; ++t) {
                if (t < columns) {
                    const uint4 a_bits = *reinterpret_cast<const uint4*>(act_smem[t] + local_k);
                    const unsigned a_words[4]{a_bits.x, a_bits.y, a_bits.z, a_bits.w};
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 av = common::bf16x2_bits_to_float2(a_words[p]);
                        acc[t]          = fmaf(wf[p].x, av.x, acc[t]);
                        acc[t]          = fmaf(wf[p].y, av.y, acc[t]);
                    }
                }
            }
        }
        if (grp + 1 < kGroups) __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < Columns; ++t) {
        const float sum = common::warp_sum(acc[t]);
        if (lane == 0 && t < columns) {
            out[std::int64_t(t) * kGdnN + row] = __float2bfloat16_rn(sum * r_scale);
        }
    }
}

__device__ float token_max_8warps(float value, float* maxima) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    value          = common::warp_max(value);
    if (lane == 0) maxima[warp] = value;
    __syncthreads();
    return common::warp_max(lane < 8 ? maxima[lane] : 0.0F);
}

template <Epilogue Gate, bool Rescale>
__device__ float compute_gated_heads(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                     const __nv_bfloat16* gate, float eps,
                                     float (&values)[4][4]) {
    constexpr int kWarps = 8;
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const auto base      = std::int64_t(blockIdx.x) * kGdnK;
    const auto gain      = common::load_vec<uint2>(weight + lane * 4);
    const auto* w        = reinterpret_cast<const __nv_bfloat16*>(&gain);
    float maximum        = 0.0F;
#pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
        const int head    = slot * kWarps + warp;
        const int feature = head * kGdnHeadDim + lane * 4;
        const uint2 xp    = common::load_vec<uint2>(x + base + feature);
        const uint2 zp    = common::load_vec<uint2>(gate + base + feature);
        const auto* xv    = reinterpret_cast<const __nv_bfloat16*>(&xp);
        const auto* zv    = reinterpret_cast<const __nv_bfloat16*>(&zp);
        float sum         = 0.0F;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = __bfloat162float(xv[i]);
            sum           = fmaf(a, a, sum);
        }
        const float inv = rsqrtf(common::warp_sum(sum) * (1.0F / 128.0F) + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float input = __bfloat162float(xv[i]);
            const float z     = __bfloat162float(zv[i]);
            const float wv    = __bfloat162float(w[i]);
            float val;
            if constexpr (Rescale) {
                const float g = apply_epilogue<Gate>(input, inv, 1.0F, z);
                val           = static_cast<float>(static_cast<double>(g) * wv * 0x1p64);
            } else {
                val = apply_epilogue<Gate>(input, inv, wv, z);
            }
            values[slot][i] = val;
            maximum         = fmaxf(maximum, fabsf(val));
        }
    }
    return maximum;
}

// Direct per-head gated RMSNorm -> per-token FP8 E4M3 A8 quantization (zero BF16 intermediate).
template <Epilogue Gate>
__global__ __launch_bounds__(256) void gated_rmsnorm_fp8_a8_quantize_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ gate, float eps, std::uint8_t* __restrict__ codes,
    float* __restrict__ scales) {
    constexpr int kWarps = 8;
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const auto base      = std::int64_t(blockIdx.x) * kGdnK;
    __shared__ float maxima[kWarps];
    float values[4][4];
    const float maximum =
        token_max_8warps(compute_gated_heads<Gate, false>(x, weight, gate, eps, values), maxima);
    float scale = maximum / 448.0F;
    float inv   = scale > 0.0F ? 1.0F / scale : 0.0F;
    if (isinf(inv)) {
        __syncthreads();
        const float lifted =
            token_max_8warps(compute_gated_heads<Gate, true>(x, weight, gate, eps, values), maxima);
        scale = (lifted / 448.0F) * 0x1p-64F;
        inv   = scale > 0.0F ? 1.0F / (scale * 0x1p64F) : 0.0F;
    }
    if (threadIdx.x == 0) scales[blockIdx.x] = scale;
#pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
        const int head    = slot * kWarps + warp;
        const auto* v     = values[slot];
        const unsigned lo = __nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv, v[1] * inv),
                                                     __NV_SATFINITE, __NV_E4M3);
        const unsigned hi = __nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv, v[3] * inv),
                                                     __NV_SATFINITE, __NV_E4M3);
        common::store_vec(codes + base + head * kGdnHeadDim + lane * 4, lo | (hi << 16));
    }
    if (threadIdx.x == 0) pdl::trigger_dependents();
}

template <class Schedule, class Tag>
struct GdnOutSchedule : Schedule {};
struct GdnOutBf16Tag {};
struct GdnOutFp32Tag {};

template <class Scale, class Tag>
void launch_prequantized_a8(const Weight& weight, Tensor& out, detail::Fp8A8Workspace scratch,
                            int tokens, cudaStream_t stream) {
    using namespace detail;
    using T32      = GdnOutSchedule<Fp8A8T32R32K128, Tag>;
    using T64      = GdnOutSchedule<Fp8A8T64R64K128, Tag>;
    using Tma64    = GdnOutSchedule<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>, Tag>;
    using TmaMid   = GdnOutSchedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1>, Tag>;
    using TmaBulk  = GdnOutSchedule<Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1>, Tag>;
    const auto op  = fp8_a8_operands<Scale>(weight, scratch, tokens);
    const LinearBf16Output dst{static_cast<__nv_bfloat16*>(out.data), kGdnN};
    if (tokens <= 32) {
        launch_fp8_a8_mma<Fp8ScheduleInstance<T32, kGdnK>>(op, dst, LinearIdentityEpilogue{},
                                                           stream);
    } else if (tokens <= 128) {
        launch_fp8_a8_mma<Fp8ScheduleInstance<T64, kGdnK>>(op, dst, LinearIdentityEpilogue{},
                                                           stream);
    } else if (tokens <= 640) {
        launch_fp8_a8_tma_mma<Fp8ScheduleInstance<Tma64, kGdnK>>(op, dst, LinearIdentityEpilogue{},
                                                                 stream, nullptr);
    } else if (tokens <= 1536) {
        launch_fp8_a8_tma_mma<Fp8ScheduleInstance<TmaMid, kGdnK>>(op, dst, LinearIdentityEpilogue{},
                                                                  stream, nullptr);
    } else {
        launch_fp8_a8_tma_mma<Fp8ScheduleInstance<TmaBulk, kGdnK>>(
            op, dst, LinearIdentityEpilogue{}, stream, nullptr);
    }
}

template <Epilogue Gate, class Scale>
void launch_fused_decode(const Tensor& x, const Tensor& norm_weight, const Tensor& gate, float eps,
                         const Weight& weight, Tensor& out, cudaStream_t stream) {
    const int tokens = x.ne[2];
    const auto run   = [&]<int Columns>() {
        fused_gated_rmsnorm_fp8_decode_kernel<Gate, Scale, Columns>
            <<<kGdnN / 8, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data),
                static_cast<const __nv_bfloat16*>(norm_weight.data),
                static_cast<const __nv_bfloat16*>(gate.data), eps,
                static_cast<const std::uint8_t*>(weight.qdata),
                static_cast<const Scale*>(weight.scales),
                static_cast<__nv_bfloat16*>(out.data), tokens);
        CUDA_CHECK(cudaGetLastError());
    };
    if (tokens == 1) return run.template operator()<1>();
    if (tokens == 2) return run.template operator()<2>();
    if (tokens <= 4) return run.template operator()<4>();
    run.template operator()<8>();
}

} // namespace

std::size_t gated_rmsnorm_linear_workspace_capacity_bytes(
    QType qtype, std::int32_t output_rows, std::int32_t input_rows, std::int32_t head_dim,
    LinearPolicy policy, std::int32_t min_tokens, std::int32_t max_tokens) {
    if (!valid_linear_policy(policy))
        throw std::invalid_argument("gated_rmsnorm_linear: unsupported policy");
    if (min_tokens <= 0 || max_tokens < min_tokens)
        throw std::invalid_argument("gated_rmsnorm_linear: invalid token interval");
    if (head_dim <= 0 || input_rows <= 0 || output_rows <= 0 || (input_rows % head_dim) != 0)
        throw std::invalid_argument("gated_rmsnorm_linear: invalid geometry");

    if (is_fused_gdn_fp8(qtype, output_rows, input_rows, head_dim)) {
        if (max_tokens <= kDecodeMaxM) return 0;
        if (allows_a8(policy)) {
            return detail::fp8_a8_workspace_capacity_bytes(max_tokens, input_rows, 0);
        }
    }

    const std::size_t linear_bytes = linear_workspace_capacity_bytes(
        qtype, output_rows, input_rows, policy, min_tokens, max_tokens);
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {input_rows, max_tokens}, 256);
    if (linear_bytes) (void)layout.alloc_bytes(linear_bytes, 256);
    return layout.peak_bytes(1);
}

void gated_rmsnorm_linear(const Tensor& x, const Tensor& norm_weight, const Tensor& gate, float eps,
                          GatedRmsNormGate gate_type, const Weight& weight, Tensor& out,
                          LinearPolicy policy, MemoryArena& workspace, CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "gated_rmsnorm_linear";
    if (!valid_gate(gate_type))
        throw std::invalid_argument("gated_rmsnorm_linear: unsupported gate type");
    if (!valid_linear_policy(policy))
        throw std::invalid_argument("gated_rmsnorm_linear: unsupported policy");
    if (!(eps > 0.0F && std::isfinite(eps)))
        throw std::invalid_argument("gated_rmsnorm_linear: epsilon must be positive and finite");
    if (workspace.device() != execution.device())
        throw std::invalid_argument("gated_rmsnorm_linear: workspace device mismatch");
    if (x.ne[0] <= 0 || x.ne[1] <= 0 || x.ne[2] <= 0 || x.ne[3] != 1)
        throw std::invalid_argument("gated_rmsnorm_linear: expected 3D [D,H,M] input");

    const std::int32_t head_dim = x.ne[0], heads = x.ne[1], tokens = x.ne[2];
    const auto k64 = std::int64_t(head_dim) * heads;
    if (k64 > std::numeric_limits<std::int32_t>::max() || k64 != weight.k || weight.n <= 0)
        throw std::invalid_argument("gated_rmsnorm_linear: input/weight K mismatch");
    const auto k = static_cast<std::int32_t>(k64);

    operand::tensor(x, DType::BF16, {head_dim, heads, tokens}, 16, op, "x", execution.device());
    operand::tensor(norm_weight, DType::BF16, {head_dim}, 16, op, "norm_weight",
                    execution.device());
    operand::tensor(gate, DType::BF16, {head_dim, heads, tokens}, 16, op, "gate",
                    execution.device());
    operand::tensor(out, DType::BF16, {weight.n, tokens}, 16, op, "out", execution.device());

    const auto out_range = operand::range(out, op);
    for (const Tensor* in : {&x, &norm_weight, &gate})
        operand::disjoint(operand::range(*in, op), out_range, op);

    if (is_fused_gdn_fp8(weight.qtype, weight.n, weight.k, head_dim)) {
        const auto fp8_meta = common::validate_fp8_weight(weight, op);
        operand::device(weight.device, execution.device(), op, "weight");
        const auto q_range = operand::range(weight.qdata, fp8_meta.code_plane_bytes, op);
        const auto s_range = operand::range(weight.scales, fp8_meta.scale_plane_bytes, op);
        operand::disjoint(q_range, out_range, op);
        operand::disjoint(s_range, out_range, op);

        // Regime 1: M=1..8 single-kernel fusion (zero workspace, zero intermediate DRAM traffic).
        if (tokens <= kDecodeMaxM) {
            if (weight.qtype == QType::FP8_E4M3FN_ROW_FP32) {
                if (gate_type == GatedRmsNormGate::SiLU)
                    launch_fused_decode<Epilogue::SiluGated, float>(x, norm_weight, gate, eps,
                                                                    weight, out,
                                                                    execution.stream());
                else
                    launch_fused_decode<Epilogue::SigmoidGated, float>(x, norm_weight, gate, eps,
                                                                       weight, out,
                                                                       execution.stream());
            } else {
                if (gate_type == GatedRmsNormGate::SiLU)
                    launch_fused_decode<Epilogue::SiluGated, __nv_bfloat16>(
                        x, norm_weight, gate, eps, weight, out, execution.stream());
                else
                    launch_fused_decode<Epilogue::SigmoidGated, __nv_bfloat16>(
                        x, norm_weight, gate, eps, weight, out, execution.stream());
            }
            return;
        }

        // Regime 2: M>=9 with AllowA8 -> fused gated_rmsnorm -> FP8 A8 quantize -> prequantized MMA/TMA.
        if (allows_a8(policy)) {
            auto scope       = workspace.scope();
            const auto before = workspace.used();
            const auto scratch =
                detail::allocate_fp8_a8_workspace(workspace, tokens, weight.k, 0);
            const auto used_bytes = workspace.used() - before;
            if (used_bytes) {
                const auto ws_range = operand::range(scratch.codes, used_bytes, op);
                operand::disjoint(ws_range, out_range, op);
                for (const Tensor* in : {&x, &norm_weight, &gate})
                    operand::disjoint(ws_range, operand::range(*in, op), op);
                operand::disjoint(ws_range, q_range, op);
                operand::disjoint(ws_range, s_range, op);
            }
            if (gate_type == GatedRmsNormGate::SiLU) {
                gated_rmsnorm_fp8_a8_quantize_kernel<Epilogue::SiluGated>
                    <<<tokens, 256, 0, execution.stream()>>>(
                        static_cast<const __nv_bfloat16*>(x.data),
                        static_cast<const __nv_bfloat16*>(norm_weight.data),
                        static_cast<const __nv_bfloat16*>(gate.data), eps, scratch.codes,
                        scratch.scales);
            } else {
                gated_rmsnorm_fp8_a8_quantize_kernel<Epilogue::SigmoidGated>
                    <<<tokens, 256, 0, execution.stream()>>>(
                        static_cast<const __nv_bfloat16*>(x.data),
                        static_cast<const __nv_bfloat16*>(norm_weight.data),
                        static_cast<const __nv_bfloat16*>(gate.data), eps, scratch.codes,
                        scratch.scales);
            }
            CUDA_CHECK(cudaGetLastError());
            if (weight.qtype == QType::FP8_E4M3FN_ROW_FP32)
                launch_prequantized_a8<float, GdnOutFp32Tag>(weight, out, scratch, tokens,
                                                             execution.stream());
            else
                launch_prequantized_a8<__nv_bfloat16, GdnOutBf16Tag>(weight, out, scratch, tokens,
                                                                     execution.stream());
            return;
        }
    }

    // Fallback: general shape/policy/format route via public gated_rmsnorm + linear.
    auto scope      = workspace.scope();
    auto normalized = workspace.alloc(DType::BF16, {head_dim, heads, tokens}, 256);
    if (gate_type == GatedRmsNormGate::SiLU)
        silu_gated_rmsnorm(x, norm_weight, gate, eps, normalized, execution);
    else
        sigmoid_gated_rmsnorm(x, norm_weight, gate, eps, normalized, execution);
    linear(normalized.view({k, tokens}), weight, out, policy, workspace, execution);
}

} // namespace ninfer::ops
