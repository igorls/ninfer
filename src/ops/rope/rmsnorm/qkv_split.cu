#include "ninfer/ops/rmsnorm_rope.h"

#include "core/device.h"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/convert.cuh"

#include <cuda_bf16.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

template <int HalfD>
struct RopeInvFreqs {
    double value[HalfD];
};

template <int HalfD>
RopeInvFreqs<HalfD> make_inv_freqs(float theta) {
    RopeInvFreqs<HalfD> table{};
    const double base = static_cast<double>(theta);
    const double dim  = static_cast<double>(HalfD * 2);
    for (int i = 0; i < HalfD; ++i) {
        table.value[i] = std::pow(base, -2.0 * static_cast<double>(i) / dim);
    }
    return table;
}

template <bool WideAngles>
__device__ __forceinline__ void compute_sincos(double angle, float& s_out, float& c_out) {
    if constexpr (!WideAngles) {
        const double reduced =
            angle - nearbyint(angle * 0.1591549430918953362) * 6.2831853071795864769;
        sincosf(static_cast<float>(reduced), &s_out, &c_out);
    } else {
        double s, c;
        sincos(angle, &s, &c);
        s_out = static_cast<float>(s);
        c_out = static_cast<float>(c);
    }
}

// D = 256, Hq = 4, Hkv = 2: 8 heads per token -> 1 CTA = 8 warps = 256 threads per token.
// Each warp owns 1 head; each lane holds 8 contiguous elements [lane*8 .. lane*8+7].
// Lanes 0..15 hold first half [0..127]; lanes 16..31 hold second half [128..255].
template <bool VNorm, bool WideAngles>
__launch_bounds__(256) __global__ void qkv_rmsnorm_rope_split_d256_kernel(
    const __nv_bfloat16* __restrict__ projected, const std::int32_t* __restrict__ positions,
    const __nv_bfloat16* __restrict__ q_weight, const __nv_bfloat16* __restrict__ k_weight,
    float epsilon, const __grid_constant__ RopeInvFreqs<128> inv_freqs,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out) {
    constexpr int kD         = 256;
    constexpr int kHalfD     = 128;
    constexpr int kHq        = 4;
    constexpr int kHkv       = 2;
    constexpr int kTotalRows = (kHq + 2 * kHkv) * kD; // 2048

    const std::int64_t token = static_cast<std::int64_t>(blockIdx.x);
    const int tid            = static_cast<int>(threadIdx.x);
    const int warp           = tid >> 5; // 0..7
    const int lane           = tid & 31;

    __shared__ float sin_tab[kHalfD];
    __shared__ float cos_tab[kHalfD];

    if (tid < kHalfD) {
        const double angle = static_cast<double>(positions[token]) * inv_freqs.value[tid];
        compute_sincos<WideAngles>(angle, sin_tab[tid], cos_tab[tid]);
    }

    const __nv_bfloat16* src_head = projected + token * kTotalRows + warp * kD;
    common::Bf16x8Bits raw_in;
    raw_in.raw = common::load_vec<uint4>(src_head + lane * 8);

    // Value heads (warps 6, 7)
    if (warp >= kHq + kHkv) {
        const int v_head = warp - (kHq + kHkv);
        __nv_bfloat16* dst_v =
            v_out + (token * kHkv + v_head) * kD + lane * 8;
        if constexpr (!VNorm) {
            common::store_vec(dst_v, raw_in.raw);
        } else {
            float vals[8];
            float sum = 0.0f;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f  = __bfloat1622float2(raw_in.pair[p]);
                vals[2 * p]     = f.x;
                vals[2 * p + 1] = f.y;
                sum             = fmaf(f.x, f.x, sum);
                sum             = fmaf(f.y, f.y, sum);
            }
            sum             = common::warp_reduce_sum(sum);
            const float inv = __shfl_sync(common::kFullWarpMask,
                                          rsqrtf(sum * (1.0f / static_cast<float>(kD)) + epsilon), 0);
            common::Bf16x8Bits res;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                res.pair[p] =
                    __floats2bfloat162_rn(vals[2 * p] * inv, vals[2 * p + 1] * inv);
            }
            common::store_vec(dst_v, res.raw);
        }
        __syncthreads(); // match CTA barrier for Q/K warps
        return;
    }

    // Q (warps 0..3) and K (warps 4..5)
    const bool is_q              = warp < kHq;
    const __nv_bfloat16* w_head  = is_q ? q_weight : k_weight;
    const int d_base             = lane * 8;

    float vals[8];
    float sum = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f  = __bfloat1622float2(raw_in.pair[p]);
        vals[2 * p]     = f.x;
        vals[2 * p + 1] = f.y;
        sum             = fmaf(f.x, f.x, sum);
        sum             = fmaf(f.y, f.y, sum);
    }
    sum             = common::warp_reduce_sum(sum);
    const float inv = __shfl_sync(common::kFullWarpMask,
                                  rsqrtf(sum * (1.0f / static_cast<float>(kD)) + epsilon), 0);

    // Direct gain (NOT 1 + w)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        vals[j] = vals[j] * inv * __bfloat162float(w_head[d_base + j]);
    }

    __syncthreads();

    float partner[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        partner[j] = __shfl_xor_sync(common::kFullWarpMask, vals[j], 16);
    }

    const bool first_half = lane < 16;
    const int pair_base   = (lane & 15) * 8;
    float rot[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float s = sin_tab[pair_base + j];
        const float c = cos_tab[pair_base + j];
        rot[j]        = first_half ? (vals[j] * c - partner[j] * s) : (vals[j] * c + partner[j] * s);
    }

    common::Bf16x8Bits res;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        res.pair[p] = __floats2bfloat162_rn(rot[2 * p], rot[2 * p + 1]);
    }

    __nv_bfloat16* dst = is_q ? (q_out + (token * kHq + warp) * kD + d_base)
                              : (k_out + (token * kHkv + (warp - kHq)) * kD + d_base);
    common::store_vec(dst, res.raw);
}

// D = 512, Hq = 4, Hkv = 1: 6 heads per token -> 1 CTA = 6 warps = 192 threads per token.
// Each warp owns 1 head; each lane holds 8 elements from [0..255] AND their exact rotary
// partners from [256..511] -> ZERO shuffles for RoPE!
template <bool VNorm, bool WideAngles>
__launch_bounds__(192) __global__ void qkv_rmsnorm_rope_split_d512_kernel(
    const __nv_bfloat16* __restrict__ projected, const std::int32_t* __restrict__ positions,
    const __nv_bfloat16* __restrict__ q_weight, const __nv_bfloat16* __restrict__ k_weight,
    float epsilon, const __grid_constant__ RopeInvFreqs<256> inv_freqs,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out) {
    constexpr int kD         = 512;
    constexpr int kHalfD     = 256;
    constexpr int kHq        = 4;
    constexpr int kHkv       = 1;
    constexpr int kTotalRows = (kHq + 2 * kHkv) * kD; // 3072

    const std::int64_t token = static_cast<std::int64_t>(blockIdx.x);
    const int tid            = static_cast<int>(threadIdx.x);
    const int warp           = tid >> 5; // 0..5
    const int lane           = tid & 31;

    __shared__ float sin_tab[kHalfD];
    __shared__ float cos_tab[kHalfD];

    const double pos = static_cast<double>(positions[token]);
    for (int pair = tid; pair < kHalfD; pair += 192) {
        const double angle = pos * inv_freqs.value[pair];
        compute_sincos<WideAngles>(angle, sin_tab[pair], cos_tab[pair]);
    }

    const __nv_bfloat16* src_head = projected + token * kTotalRows + warp * kD;
    const int d_lo                = lane * 8;
    const int d_hi                = kHalfD + lane * 8;

    common::Bf16x8Bits raw_lo, raw_hi;
    raw_lo.raw = common::load_vec<uint4>(src_head + d_lo);
    raw_hi.raw = common::load_vec<uint4>(src_head + d_hi);

    // Value head (warp 5)
    if (warp >= kHq + kHkv) {
        __nv_bfloat16* dst_v = v_out + token * kD;
        if constexpr (!VNorm) {
            common::store_vec(dst_v + d_lo, raw_lo.raw);
            common::store_vec(dst_v + d_hi, raw_hi.raw);
        } else {
            float lo[8], hi[8];
            float sum = 0.0f;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 fl = __bfloat1622float2(raw_lo.pair[p]);
                const float2 fh = __bfloat1622float2(raw_hi.pair[p]);
                lo[2 * p]       = fl.x;
                lo[2 * p + 1]   = fl.y;
                hi[2 * p]       = fh.x;
                hi[2 * p + 1]   = fh.y;
                sum             = fmaf(fl.x, fl.x, sum);
                sum             = fmaf(fl.y, fl.y, sum);
                sum             = fmaf(fh.x, fh.x, sum);
                sum             = fmaf(fh.y, fh.y, sum);
            }
            sum             = common::warp_reduce_sum(sum);
            const float inv = __shfl_sync(common::kFullWarpMask,
                                          rsqrtf(sum * (1.0f / static_cast<float>(kD)) + epsilon), 0);
            common::Bf16x8Bits o_lo, o_hi;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                o_lo.pair[p] = __floats2bfloat162_rn(lo[2 * p] * inv, lo[2 * p + 1] * inv);
                o_hi.pair[p] = __floats2bfloat162_rn(hi[2 * p] * inv, hi[2 * p + 1] * inv);
            }
            common::store_vec(dst_v + d_lo, o_lo.raw);
            common::store_vec(dst_v + d_hi, o_hi.raw);
        }
        __syncthreads();
        return;
    }

    // Q (warps 0..3) and K (warp 4)
    const bool is_q             = warp < kHq;
    const __nv_bfloat16* w_head = is_q ? q_weight : k_weight;

    float lo[8], hi[8];
    float sum = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 fl = __bfloat1622float2(raw_lo.pair[p]);
        const float2 fh = __bfloat1622float2(raw_hi.pair[p]);
        lo[2 * p]       = fl.x;
        lo[2 * p + 1]   = fl.y;
        hi[2 * p]       = fh.x;
        hi[2 * p + 1]   = fh.y;
        sum             = fmaf(fl.x, fl.x, sum);
        sum             = fmaf(fl.y, fl.y, sum);
        sum             = fmaf(fh.x, fh.x, sum);
        sum             = fmaf(fh.y, fh.y, sum);
    }
    sum             = common::warp_reduce_sum(sum);
    const float inv = __shfl_sync(common::kFullWarpMask,
                                  rsqrtf(sum * (1.0f / static_cast<float>(kD)) + epsilon), 0);

    // Direct gain (NOT 1 + w)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        lo[j] = lo[j] * inv * __bfloat162float(w_head[d_lo + j]);
        hi[j] = hi[j] * inv * __bfloat162float(w_head[d_hi + j]);
    }

    __syncthreads();

    float rot_lo[8], rot_hi[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float s = sin_tab[d_lo + j];
        const float c = cos_tab[d_lo + j];
        rot_lo[j]     = lo[j] * c - hi[j] * s;
        rot_hi[j]     = hi[j] * c + lo[j] * s;
    }

    common::Bf16x8Bits o_lo, o_hi;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        o_lo.pair[p] = __floats2bfloat162_rn(rot_lo[2 * p], rot_lo[2 * p + 1]);
        o_hi.pair[p] = __floats2bfloat162_rn(rot_hi[2 * p], rot_hi[2 * p + 1]);
    }

    __nv_bfloat16* dst = is_q ? (q_out + (token * kHq + warp) * kD) : (k_out + token * kD);
    common::store_vec(dst + d_lo, o_lo.raw);
    common::store_vec(dst + d_hi, o_hi.raw);
}

} // namespace

void qkv_rmsnorm_rope_split(const Tensor& projected, const Tensor& positions,
                            const Tensor& q_norm_weight, const Tensor& k_norm_weight, float epsilon,
                            float theta, bool v_norm, Tensor& q, Tensor& k, Tensor& v,
                            CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "qkv_rmsnorm_rope_split";
    if (!(epsilon > 0.0f) || !std::isfinite(epsilon) || !(theta > 0.0f) || !std::isfinite(theta)) {
        throw std::invalid_argument(
            "qkv_rmsnorm_rope_split: epsilon and theta must be positive and finite");
    }

    const std::int32_t d   = q.ne[0];
    const std::int32_t hq  = q.ne[1];
    const std::int32_t t   = q.ne[2];
    const std::int32_t hkv = k.ne[1];
    const bool is_d256     = (d == 256 && hq == 4 && hkv == 2);
    const bool is_d512     = (d == 512 && hq == 4 && hkv == 1);
    if (!is_d256 && !is_d512) {
        throw std::invalid_argument(
            "qkv_rmsnorm_rope_split: unsupported profile (expected D=256,Hq=4,Hkv=2 or D=512,Hq=4,Hkv=1)");
    }
    if (t <= 0) {
        throw std::invalid_argument("qkv_rmsnorm_rope_split: T must be positive");
    }

    const Device device          = execution.device();
    const std::int32_t proj_rows = (hq + 2 * hkv) * d;
    operand::tensor(projected, DType::BF16, {proj_rows, t}, 16, op, "projected", device);
    operand::tensor(positions, DType::I32, {t}, 4, op, "positions", device);
    operand::tensor(q_norm_weight, DType::BF16, {d}, 2, op, "q_norm_weight", device);
    operand::tensor(k_norm_weight, DType::BF16, {d}, 2, op, "k_norm_weight", device);
    operand::tensor(q, DType::BF16, {d, hq, t}, 16, op, "q", device);
    operand::tensor(k, DType::BF16, {d, hkv, t}, 16, op, "k", device);
    operand::tensor(v, DType::BF16, {d, hkv, t}, 16, op, "v", device);

    const std::array<const Tensor*, 3> outputs{&q, &k, &v};
    const std::array<const Tensor*, 4> inputs{&projected, &positions, &q_norm_weight,
                                              &k_norm_weight};
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const auto oi = operand::range(*outputs[i], op);
        for (std::size_t j = i + 1; j < outputs.size(); ++j) {
            operand::disjoint(oi, operand::range(*outputs[j], op), op);
        }
        for (const Tensor* in : inputs) {
            operand::disjoint(oi, operand::range(*in, op), op);
        }
    }

    const auto stream     = execution.stream();
    const bool wide_angle = theta < 1.0f;

    if (is_d256) {
        static const auto kLocal10k = make_inv_freqs<128>(10000.0f);
        const auto freqs            = (theta == 10000.0f) ? kLocal10k : make_inv_freqs<128>(theta);
        auto launch = [&]<bool VN, bool WA>() {
            qkv_rmsnorm_rope_split_d256_kernel<VN, WA><<<static_cast<unsigned>(t), 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(projected.data),
                static_cast<const std::int32_t*>(positions.data),
                static_cast<const __nv_bfloat16*>(q_norm_weight.data),
                static_cast<const __nv_bfloat16*>(k_norm_weight.data), epsilon, freqs,
                static_cast<__nv_bfloat16*>(q.data), static_cast<__nv_bfloat16*>(k.data),
                static_cast<__nv_bfloat16*>(v.data));
        };
        if (v_norm) {
            if (wide_angle) launch.template operator()<true, true>();
            else launch.template operator()<true, false>();
        } else {
            if (wide_angle) launch.template operator()<false, true>();
            else launch.template operator()<false, false>();
        }
    } else {
        static const auto kGlobal1M = make_inv_freqs<256>(1000000.0f);
        const auto freqs            = (theta == 1000000.0f) ? kGlobal1M : make_inv_freqs<256>(theta);
        auto launch = [&]<bool VN, bool WA>() {
            qkv_rmsnorm_rope_split_d512_kernel<VN, WA><<<static_cast<unsigned>(t), 192, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(projected.data),
                static_cast<const std::int32_t*>(positions.data),
                static_cast<const __nv_bfloat16*>(q_norm_weight.data),
                static_cast<const __nv_bfloat16*>(k_norm_weight.data), epsilon, freqs,
                static_cast<__nv_bfloat16*>(q.data), static_cast<__nv_bfloat16*>(k.data),
                static_cast<__nv_bfloat16*>(v.data));
        };
        if (v_norm) {
            if (wide_angle) launch.template operator()<true, true>();
            else launch.template operator()<true, false>();
        } else {
            if (wide_angle) launch.template operator()<false, true>();
            else launch.template operator()<false, false>();
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
