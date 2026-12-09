#include "ninfer/ops/rmsnorm.h"

#include "core/device.h"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

// Fast warp-level kernel for D == 512, 16-byte aligned. One warp owns one row (16 BF16s/lane
// via two uint4 loads). Holds x in registers before storing out, so exact in-place (out == x)
// is inherently race-free with zero shared memory and zero __syncthreads().
template <bool UnitOffset, int Block = 128>
__launch_bounds__(Block) __global__
    void rmsnorm_prescaled_d512_warp_kernel(const uint4* __restrict__ x,
                                            const uint4* __restrict__ weight, float eps,
                                            float input_scale, uint4* __restrict__ out,
                                            std::int64_t rows) {
    constexpr int kWarpsPerBlock = Block / 32;
    const int warp               = static_cast<int>(threadIdx.x) >> 5;
    const int lane               = static_cast<int>(threadIdx.x) & 31;
    const std::int64_t row       = static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= rows) { return; }

    constexpr int kVecsPerRow = 64; // 512 / 8
    const std::int64_t base   = row * kVecsPerRow;

    common::Bf16x8Bits x0, x1;
    x0.raw = x[base + lane];
    x1.raw = x[base + lane + 32];

    float s0[8], s1[8];
    float sum = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f0 = __bfloat1622float2(x0.pair[p]);
        const float2 f1 = __bfloat1622float2(x1.pair[p]);
        s0[2 * p]       = f0.x * input_scale;
        s0[2 * p + 1]   = f0.y * input_scale;
        s1[2 * p]       = f1.x * input_scale;
        s1[2 * p + 1]   = f1.y * input_scale;
        sum             = fmaf(s0[2 * p], s0[2 * p], sum);
        sum             = fmaf(s0[2 * p + 1], s0[2 * p + 1], sum);
        sum             = fmaf(s1[2 * p], s1[2 * p], sum);
        sum             = fmaf(s1[2 * p + 1], s1[2 * p + 1], sum);
    }

    sum             = common::warp_reduce_sum(sum);
    const float inv = __shfl_sync(common::kFullWarpMask, rsqrtf(sum * (1.0f / 512.0f) + eps), 0);

    common::Bf16x8Bits w0, w1, o0, o1;
    w0.raw = weight[lane];
    w1.raw = weight[lane + 32];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 g0 = __bfloat1622float2(w0.pair[p]);
        const float2 g1 = __bfloat1622float2(w1.pair[p]);
        const float k0x = UnitOffset ? (1.0f + g0.x) : g0.x;
        const float k0y = UnitOffset ? (1.0f + g0.y) : g0.y;
        const float k1x = UnitOffset ? (1.0f + g1.x) : g1.x;
        const float k1y = UnitOffset ? (1.0f + g1.y) : g1.y;
        o0.pair[p]      = __floats2bfloat162_rn(s0[2 * p] * inv * k0x, s0[2 * p + 1] * inv * k0y);
        o1.pair[p]      = __floats2bfloat162_rn(s1[2 * p] * inv * k1x, s1[2 * p + 1] * inv * k1y);
    }

    out[base + lane]      = o0.raw;
    out[base + lane + 32] = o1.raw;
}

template <bool UnitOffset>
__launch_bounds__(256) __global__
    void rmsnorm_prescaled_generic_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                          float eps, float input_scale, __nv_bfloat16* out,
                                          std::int32_t d, std::int64_t rows) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows) { return; }

    const std::int64_t base = row * static_cast<std::int64_t>(d);
    float sum               = 0.0f;
    for (std::int64_t i = threadIdx.x; i < static_cast<std::int64_t>(d); i += blockDim.x) {
        const float s = __bfloat162float(x[base + i]) * input_scale;
        sum           = fmaf(s, s, sum);
    }

    __shared__ float warp_sums[8];
    __shared__ float inv_shared;
    sum = common::block_reduce_sum<256>(sum, warp_sums);
    if (threadIdx.x == 0) { inv_shared = rsqrtf(sum / static_cast<float>(d) + eps); }
    __syncthreads();
    const float inv = inv_shared;

    // Safe for exact in-place (out == x) because each thread reads/writes disjoint indices
    // after the CTA-wide barrier completes all first-pass reads.
    for (std::int64_t i = threadIdx.x; i < static_cast<std::int64_t>(d); i += blockDim.x) {
        const std::int64_t idx = base + i;
        const float s          = __bfloat162float(x[idx]) * input_scale;
        const float w          = __bfloat162float(weight[i]);
        const float gain       = UnitOffset ? (1.0f + w) : w;
        out[idx]               = __float2bfloat16_rn(s * inv * gain);
    }
}

void require_rmsnorm(bool cond, const char* msg) {
    if (!cond) { throw std::invalid_argument(std::string("rmsnorm: ") + msg); }
}

} // namespace

void rmsnorm(const Tensor& x, const Tensor& weight, float eps, bool unit_offset, float input_scale,
             Tensor& out, CudaExecutionView execution) {
    constexpr const char* op = "rmsnorm";
    require_rmsnorm(x.dtype == DType::BF16 && weight.dtype == DType::BF16 &&
                        out.dtype == DType::BF16,
                    "operands must be BF16");
    require_rmsnorm(eps > 0.0f && std::isfinite(eps), "epsilon must be positive and finite");
    require_rmsnorm(std::isfinite(input_scale), "input_scale must be finite");

    const std::int64_t count = common::operand::numel(x, op);
    for (int axis = 0; axis < 4; ++axis) {
        require_rmsnorm(x.ne[axis] == out.ne[axis], "tensor shapes must match");
    }
    require_rmsnorm(weight.ne[0] == x.ne[0] && weight.ne[1] == 1 && weight.ne[2] == 1 &&
                        weight.ne[3] == 1,
                    "weight must be a vector of the reduced dimension");
    if (count == 0) { return; }

    const Device device = execution.device();
    for (const Tensor* t : std::array<const Tensor*, 3>{&x, &weight, &out}) {
        require_rmsnorm(t->device == device, "operand belongs to another device");
        require_rmsnorm(t->is_contiguous() && common::operand::aligned(t->data, 2),
                        "operands require contiguous BF16-aligned backing");
    }

    const auto bytes      = common::operand::bytes(static_cast<std::uint64_t>(count), 2, op);
    const auto x_range    = common::operand::range(x.data, bytes, op);
    const auto out_range  = common::operand::range(out.data, bytes, op);
    const auto w_range    = common::operand::range(
        weight.data, common::operand::bytes(static_cast<std::uint64_t>(x.ne[0]), 2, op), op);
    common::operand::disjoint(out_range, w_range, op);
    common::operand::disjoint(x_range, w_range, op);
    if (out.data != x.data) { common::operand::disjoint(out_range, x_range, op); }

    const std::int32_t d    = x.ne[0];
    const std::int64_t rows = count / d;
    const bool aligned16    = common::operand::aligned(x.data, 16) &&
                           common::operand::aligned(weight.data, 16) &&
                           common::operand::aligned(out.data, 16);
    const auto stream = execution.stream();

    constexpr std::int64_t kMaxChunkRows = std::numeric_limits<int>::max() / 4;
    for (std::int64_t first = 0; first < rows;) {
        const std::int64_t chunk_rows = std::min(rows - first, kMaxChunkRows);
        const std::size_t byte_off =
            static_cast<std::size_t>(first) * static_cast<std::size_t>(d) * sizeof(__nv_bfloat16);
        const auto* x_ptr =
            reinterpret_cast<const __nv_bfloat16*>(static_cast<const std::byte*>(x.data) + byte_off);
        auto* out_ptr =
            reinterpret_cast<__nv_bfloat16*>(static_cast<std::byte*>(out.data) + byte_off);

        if (d == 512 && aligned16) {
            constexpr int kBlock         = 128;
            constexpr int kWarpsPerBlock = kBlock / 32;
            const auto grid = static_cast<unsigned>(
                common::div_up(chunk_rows, static_cast<std::int64_t>(kWarpsPerBlock)));
            if (unit_offset) {
                rmsnorm_prescaled_d512_warp_kernel<true, kBlock><<<grid, kBlock, 0, stream>>>(
                    reinterpret_cast<const uint4*>(x_ptr),
                    static_cast<const uint4*>(weight.data), eps, input_scale,
                    reinterpret_cast<uint4*>(out_ptr), chunk_rows);
            } else {
                rmsnorm_prescaled_d512_warp_kernel<false, kBlock><<<grid, kBlock, 0, stream>>>(
                    reinterpret_cast<const uint4*>(x_ptr),
                    static_cast<const uint4*>(weight.data), eps, input_scale,
                    reinterpret_cast<uint4*>(out_ptr), chunk_rows);
            }
        } else {
            const auto grid = static_cast<unsigned>(chunk_rows);
            if (unit_offset) {
                rmsnorm_prescaled_generic_kernel<true><<<grid, 256, 0, stream>>>(
                    x_ptr, static_cast<const __nv_bfloat16*>(weight.data), eps, input_scale,
                    out_ptr, d, chunk_rows);
            } else {
                rmsnorm_prescaled_generic_kernel<false><<<grid, 256, 0, stream>>>(
                    x_ptr, static_cast<const __nv_bfloat16*>(weight.data), eps, input_scale,
                    out_ptr, d, chunk_rows);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        first += chunk_rows;
    }
}

} // namespace ninfer::ops
