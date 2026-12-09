#include "ninfer/ops/pooling.h"

#include "core/device.h"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

// Fast vectorized ragged mean pool for D == 512 (and general D % 8 == 0, 16-byte aligned).
// Each CTA processes one sequence slot s in [0, S_cap).
// For D == 512: 64 X-lanes (each owning 8 BF16s via uint4) x 4 Y-workers = 256 threads/CTA,
// splitting tokens across Y-workers and reducing in shared memory.
__launch_bounds__(256) __global__
    void ragged_mean_pool_d512_vec8_kernel(const uint4* __restrict__ hidden,
                                           const std::int32_t* __restrict__ cu_seqlens,
                                           const std::int32_t* __restrict__ num_seqs_ptr,
                                           uint4* __restrict__ out, std::int32_t s_cap,
                                           std::int32_t t_cap) {
    constexpr int kVecsPerRow = 64; // 512 / 8
    constexpr int kYWorkers   = 4;  // 64 * 4 = 256 threads
    const int s               = static_cast<int>(blockIdx.x);
    if (s >= s_cap) { return; }

    const int x_lane = static_cast<int>(threadIdx.x) & (kVecsPerRow - 1);
    const int y_id   = static_cast<int>(threadIdx.x) >> 6; // 0..3

    const int s_real = *num_seqs_ptr;
    if (s >= s_real) {
        if (y_id == 0) {
            out[static_cast<std::int64_t>(s) * kVecsPerRow + x_lane] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    const int begin = cu_seqlens[s];
    const int end   = cu_seqlens[s + 1];
    const int len   = end - begin;
    if (len <= 0 || begin < 0 || end > t_cap) {
        if (y_id == 0) {
            out[static_cast<std::int64_t>(s) * kVecsPerRow + x_lane] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int t = begin + y_id; t < end; t += kYWorkers) {
        common::Bf16x8Bits bits;
        bits.raw = hidden[static_cast<std::int64_t>(t) * kVecsPerRow + x_lane];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(bits.pair[p]);
            acc[2 * p] += f.x;
            acc[2 * p + 1] += f.y;
        }
    }

    __shared__ float smem[kYWorkers][512];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        smem[y_id][x_lane * 8 + i] = acc[i];
    }
    __syncthreads();

    if (y_id == 0) {
        const float inv_len = 1.0f / static_cast<float>(len);
        common::Bf16x8Bits res;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int d0 = x_lane * 8 + 2 * p;
            const int d1 = d0 + 1;
            const float s0 = (smem[0][d0] + smem[1][d0]) + (smem[2][d0] + smem[3][d0]);
            const float s1 = (smem[0][d1] + smem[1][d1]) + (smem[2][d1] + smem[3][d1]);
            res.pair[p]    = __floats2bfloat162_rn(s0 * inv_len, s1 * inv_len);
        }
        out[static_cast<std::int64_t>(s) * kVecsPerRow + x_lane] = res.raw;
    }
}

// Generic ragged mean pool for any D > 0.
__launch_bounds__(256) __global__
    void ragged_mean_pool_generic_kernel(const __nv_bfloat16* __restrict__ hidden,
                                         const std::int32_t* __restrict__ cu_seqlens,
                                         const std::int32_t* __restrict__ num_seqs_ptr,
                                         __nv_bfloat16* __restrict__ out, std::int32_t d,
                                         std::int32_t s_cap, std::int32_t t_cap) {
    const int s = static_cast<int>(blockIdx.x);
    if (s >= s_cap) { return; }

    const int s_real           = *num_seqs_ptr;
    __nv_bfloat16* out_col     = out + static_cast<std::int64_t>(s) * d;
    if (s >= s_real) {
        for (int i = static_cast<int>(threadIdx.x); i < d; i += static_cast<int>(blockDim.x)) {
            out_col[i] = __ushort_as_bfloat16(0u);
        }
        return;
    }

    const int begin = cu_seqlens[s];
    const int end   = cu_seqlens[s + 1];
    const int len   = end - begin;
    if (len <= 0 || begin < 0 || end > t_cap) {
        for (int i = static_cast<int>(threadIdx.x); i < d; i += static_cast<int>(blockDim.x)) {
            out_col[i] = __ushort_as_bfloat16(0u);
        }
        return;
    }

    const float inv_len = 1.0f / static_cast<float>(len);
    for (int i = static_cast<int>(threadIdx.x); i < d; i += static_cast<int>(blockDim.x)) {
        float sum = 0.0f;
        for (int t = begin; t < end; ++t) {
            sum += __bfloat162float(hidden[static_cast<std::int64_t>(t) * d + i]);
        }
        out_col[i] = __float2bfloat16_rn(sum * inv_len);
    }
}

template <typename InputT>
__device__ __forceinline__ float load_as_fp32(const InputT* ptr, std::int64_t idx);

template <>
__device__ __forceinline__ float load_as_fp32<__nv_bfloat16>(const __nv_bfloat16* ptr,
                                                             std::int64_t idx) {
    return __bfloat162float(ptr[idx]);
}

template <>
__device__ __forceinline__ float load_as_fp32<float>(const float* ptr, std::int64_t idx) {
    return ptr[idx];
}

template <typename InputT, int Block = 256>
__launch_bounds__(Block) __global__
    void l2_normalize_fp32_kernel(const InputT* __restrict__ x,
                                  const std::int32_t* __restrict__ num_seqs_ptr, float eps,
                                  float* __restrict__ out, std::int32_t d_in, std::int32_t d_out,
                                  std::int32_t s_cap) {
    const int s = static_cast<int>(blockIdx.x);
    if (s >= s_cap) { return; }

    const int s_real = num_seqs_ptr != nullptr ? *num_seqs_ptr : s_cap;
    float* out_col   = out + static_cast<std::int64_t>(s) * d_out;
    if (s >= s_real) {
        for (int d = static_cast<int>(threadIdx.x); d < d_out; d += Block) {
            out_col[d] = 0.0f;
        }
        return;
    }

    const InputT* x_col = x + static_cast<std::int64_t>(s) * d_in;
    float sum_sq        = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < d_out; d += Block) {
        const float v = load_as_fp32(x_col, d);
        sum_sq        = fmaf(v, v, sum_sq);
    }

    __shared__ float warp_sums[Block / 32];
    __shared__ float denom_shared;
    sum_sq = common::block_reduce_sum<Block>(sum_sq, warp_sums);
    if (threadIdx.x == 0) {
        const float norm  = sqrtf(sum_sq);
        denom_shared      = fmaxf(norm, eps);
    }
    __syncthreads();
    const float denom = denom_shared;

    for (int d = static_cast<int>(threadIdx.x); d < d_out; d += Block) {
        out_col[d] = load_as_fp32(x_col, d) / denom;
    }
}

void validate_device_ragged_batch(const DeviceRaggedBatch& batch, Device device, const char* op) {
    const std::int32_t s_cap = batch.max_segments();
    if (s_cap <= 0) {
        throw std::invalid_argument(std::string(op) + ": batch.max_segments() must be positive");
    }
    common::operand::tensor(batch.cu_seqlens, DType::I32, {s_cap + 1}, 4, op, "cu_seqlens", device);
    common::operand::tensor(batch.num_seqs, DType::I32, {1}, 4, op, "num_seqs", device);
    common::operand::tensor(batch.total_tokens, DType::I32, {1}, 4, op, "total_tokens", device);
}

} // namespace

void ragged_mean_pool(const Tensor& hidden, const DeviceRaggedBatch& batch, Tensor& out,
                      CudaExecutionView execution) {
    constexpr const char* op = "ragged_mean_pool";
    const Device device      = execution.device();
    if (hidden.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument("ragged_mean_pool: hidden and out must be BF16");
    }
    if (hidden.ne[0] <= 0 || hidden.ne[1] <= 0 || hidden.ne[2] != 1 || hidden.ne[3] != 1) {
        throw std::invalid_argument("ragged_mean_pool: hidden must have shape [D, T_cap]");
    }
    validate_device_ragged_batch(batch, device, op);
    const std::int32_t d     = hidden.ne[0];
    const std::int32_t t_cap = hidden.ne[1];
    const std::int32_t s_cap = batch.max_segments();

    common::operand::tensor(hidden, DType::BF16, {d, t_cap}, 16, op, "hidden", device);
    common::operand::tensor(out, DType::BF16, {d, s_cap}, 16, op, "out", device);

    const auto out_r = common::operand::range(out, op);
    common::operand::disjoint(out_r, common::operand::range(hidden, op), op);
    common::operand::disjoint(out_r, common::operand::range(batch.cu_seqlens, op), op);
    common::operand::disjoint(out_r, common::operand::range(batch.num_seqs, op), op);
    common::operand::disjoint(out_r, common::operand::range(batch.total_tokens, op), op);

    const auto stream = execution.stream();
    if (d == 512) {
        ragged_mean_pool_d512_vec8_kernel<<<static_cast<unsigned>(s_cap), 256, 0, stream>>>(
            static_cast<const uint4*>(hidden.data),
            static_cast<const std::int32_t*>(batch.cu_seqlens.data),
            static_cast<const std::int32_t*>(batch.num_seqs.data),
            static_cast<uint4*>(out.data), s_cap, t_cap);
    } else {
        ragged_mean_pool_generic_kernel<<<static_cast<unsigned>(s_cap), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(hidden.data),
            static_cast<const std::int32_t*>(batch.cu_seqlens.data),
            static_cast<const std::int32_t*>(batch.num_seqs.data),
            static_cast<__nv_bfloat16*>(out.data), d, s_cap, t_cap);
    }
    CUDA_CHECK(cudaGetLastError());
}

void l2_normalize_fp32(const Tensor& x, const Tensor& num_seqs, float eps, Tensor& out,
                       CudaExecutionView execution) {
    constexpr const char* op = "l2_normalize_fp32";
    const Device device      = execution.device();
    if (!(eps > 0.0f) || !std::isfinite(eps)) {
        throw std::invalid_argument("l2_normalize_fp32: eps must be positive and finite");
    }
    if (x.dtype != DType::BF16 && x.dtype != DType::FP32) {
        throw std::invalid_argument("l2_normalize_fp32: x must be BF16 or FP32");
    }
    if (out.dtype != DType::FP32) {
        throw std::invalid_argument("l2_normalize_fp32: out must be FP32");
    }
    if (x.ne[0] <= 0 || x.ne[1] <= 0 || x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument("l2_normalize_fp32: x must have shape [D_in, S_cap]");
    }
    if (out.ne[0] <= 0 || out.ne[0] > x.ne[0] || out.ne[1] != x.ne[1] || out.ne[2] != 1 ||
        out.ne[3] != 1) {
        throw std::invalid_argument(
            "l2_normalize_fp32: out must have shape [D_out, S_cap] with 1 <= D_out <= D_in");
    }

    const std::int32_t d_in  = x.ne[0];
    const std::int32_t d_out = out.ne[0];
    const std::int32_t s_cap = x.ne[1];
    const std::size_t x_align = x.dtype == DType::FP32 ? 4u : 2u;

    common::operand::tensor(x, x.dtype, {d_in, s_cap}, x_align, op, "x", device);
    common::operand::tensor(out, DType::FP32, {d_out, s_cap}, 4u, op, "out", device);

    const auto out_r = common::operand::range(out, op);
    common::operand::disjoint(out_r, common::operand::range(x, op), op);

    const std::int32_t* num_seqs_ptr = nullptr;
    if (num_seqs.data != nullptr) {
        common::operand::tensor(num_seqs, DType::I32, {1}, 4u, op, "num_seqs", device);
        common::operand::disjoint(out_r, common::operand::range(num_seqs, op), op);
        num_seqs_ptr = static_cast<const std::int32_t*>(num_seqs.data);
    }

    const auto stream = execution.stream();
    if (x.dtype == DType::BF16) {
        l2_normalize_fp32_kernel<__nv_bfloat16, 256>
            <<<static_cast<unsigned>(s_cap), 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data), num_seqs_ptr, eps,
                static_cast<float*>(out.data), d_in, d_out, s_cap);
    } else {
        l2_normalize_fp32_kernel<float, 256><<<static_cast<unsigned>(s_cap), 256, 0, stream>>>(
            static_cast<const float*>(x.data), num_seqs_ptr, eps, static_cast<float*>(out.data),
            d_in, d_out, s_cap);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
