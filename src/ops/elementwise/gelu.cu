#include "ninfer/ops/gelu.h"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/host/launch.h"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/numeric/math.h"

#include "core/device.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

inline constexpr int kGeluPairsPerThread = 4;
inline constexpr std::int64_t kVectorMaxElements = 32LL * 1024LL * 1024LL;

template <bool TanhApprox>
__device__ __forceinline__ __nv_bfloat162 gelu_pair(__nv_bfloat162 input) {
    return __floats2bfloat162_rn(common::gelu<TanhApprox>(__low2float(input)),
                                 common::gelu<TanhApprox>(__high2float(input)));
}

template <bool TanhApprox, int Block>
__launch_bounds__(Block) __global__
    void gelu_bf16x8_kernel(common::Bf16x8Pack* x, std::int64_t packs) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < packs; i += stride) {
        common::Bf16x8Pack value = common::load_vec<common::Bf16x8Pack>(x + i);
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            value.pair[pair] = gelu_pair<TanhApprox>(value.pair[pair]);
        }
        common::store_vec(x + i, value);
    }
}

template <bool TanhApprox, int Block>
__launch_bounds__(Block) __global__
    void gelu_bf16x2_kernel(__nv_bfloat162* x, std::int64_t pairs, __nv_bfloat16* scalar,
                            bool has_scalar) {
    const std::int64_t first =
        (static_cast<std::int64_t>(blockIdx.x) * Block + threadIdx.x) * kGeluPairsPerThread;
#pragma unroll
    for (int item = 0; item < kGeluPairsPerThread; ++item) {
        const std::int64_t pair = first + item;
        if (pair < pairs) { x[pair] = gelu_pair<TanhApprox>(x[pair]); }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0 && has_scalar) {
        *scalar = __float2bfloat16_rn(common::gelu<TanhApprox>(__bfloat162float(*scalar)));
    }
}

template <bool TanhApprox>
__global__ void gelu_kernel(__nv_bfloat16* x, std::int64_t n) {
    const std::int64_t start  = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < n; i += stride) {
        x[i] = __float2bfloat16_rn(common::gelu<TanhApprox>(__bfloat162float(x[i])));
    }
}

void launch_gelu(Tensor& x, GeluMode mode, cudaStream_t stream) {
    constexpr int block   = 256;
    constexpr int maxGrid = 16384;
    const std::int64_t n  = x.numel();
    const auto address    = reinterpret_cast<std::uintptr_t>(x.data);
    if ((address & (alignof(common::Bf16x8Pack) - 1)) == 0 && (n % 8) == 0 &&
        n <= kVectorMaxElements) {
        const std::int64_t packs = n / 8;
        const int grid           = static_cast<int>(std::min<std::int64_t>(
            maxGrid,
            std::max<std::int64_t>(1, common::div_up(packs, static_cast<std::int64_t>(block)))));
        if (mode == GeluMode::Tanh) {
            gelu_bf16x8_kernel<true, block>
                <<<grid, block, 0, stream>>>(static_cast<common::Bf16x8Pack*>(x.data), packs);
        } else {
            gelu_bf16x8_kernel<false, block>
                <<<grid, block, 0, stream>>>(static_cast<common::Bf16x8Pack*>(x.data), packs);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const bool paired = (address & 0x3u) == 0;
    if (paired && n >= 2) {
        const std::int64_t pairs = n / 2;
        const int grid           = static_cast<int>(std::min<std::int64_t>(
            common::div_up(pairs, static_cast<std::int64_t>(block * kGeluPairsPerThread)),
            std::numeric_limits<int>::max()));
        auto* x2                 = static_cast<__nv_bfloat162*>(x.data);
        auto* tail               = static_cast<__nv_bfloat16*>(x.data) + pairs * 2;
        if (mode == GeluMode::Tanh) {
            gelu_bf16x2_kernel<true, block>
                <<<grid, block, 0, stream>>>(x2, pairs, tail, (n & 1) != 0);
        } else {
            gelu_bf16x2_kernel<false, block>
                <<<grid, block, 0, stream>>>(x2, pairs, tail, (n & 1) != 0);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int grid = static_cast<int>(std::min<std::int64_t>(
        common::div_up(n, static_cast<std::int64_t>(block)), std::numeric_limits<int>::max()));
    if (mode == GeluMode::Tanh) {
        gelu_kernel<true><<<grid, block, 0, stream>>>(static_cast<__nv_bfloat16*>(x.data), n);
    } else {
        gelu_kernel<false><<<grid, block, 0, stream>>>(static_cast<__nv_bfloat16*>(x.data), n);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void gelu(Tensor& x, GeluMode mode, CudaExecutionView execution) {
    const auto stream = execution.stream();
    if (x.dtype != DType::BF16) { throw std::invalid_argument("gelu: x must be BF16"); }
    std::int64_t n = 1;
    for (int i = 0; i < 4; ++i) {
        if (x.ne[i] < 0) { throw std::invalid_argument("gelu: negative dimension"); }
        if (x.ne[i] == 0) { return; }
        if (n > std::numeric_limits<std::int64_t>::max() / x.ne[i]) {
            throw std::overflow_error("gelu: tensor size overflows int64");
        }
        n *= x.ne[i];
    }
    if (x.device != execution.device()) {
        throw std::invalid_argument("gelu: operand belongs to another device");
    }
    if (!x.is_contiguous()) { throw std::invalid_argument("gelu: x must be contiguous"); }
    if (x.data == nullptr) { throw std::invalid_argument("gelu: x data must be non-null"); }
    launch_gelu(x, mode, stream);
}

namespace {

template <bool TanhApprox>
__device__ __forceinline__ __nv_bfloat162 gelu_mul_pair(__nv_bfloat162 g, __nv_bfloat162 u) {
    const float r0 = common::gelu<TanhApprox>(__low2float(g)) * __low2float(u);
    const float r1 = common::gelu<TanhApprox>(__high2float(g)) * __high2float(u);
    return __floats2bfloat162_rn(r0, r1);
}

template <bool TanhApprox, int Block>
__launch_bounds__(Block) __global__
    void gelu_mul_bf16x8_kernel(const common::Bf16x8Pack* gate, const common::Bf16x8Pack* up,
                                common::Bf16x8Pack* out, std::int64_t packs) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < packs; i += stride) {
        const common::Bf16x8Pack g = common::load_vec<common::Bf16x8Pack>(gate + i);
        const common::Bf16x8Pack u = common::load_vec<common::Bf16x8Pack>(up + i);
        common::Bf16x8Pack res;
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            res.pair[pair] = gelu_mul_pair<TanhApprox>(g.pair[pair], u.pair[pair]);
        }
        common::store_vec(out + i, res);
    }
}

// Fast 2D column-strided Bf16x8 kernel (hot path for PLE gate: gate [512, T] contiguous,
// up [512, T] strided slice of [512, 24, T], out == gate or disjoint).
template <bool TanhApprox, int Block>
__launch_bounds__(Block) __global__
    void gelu_mul_2d_strided_bf16x8_kernel(const __nv_bfloat16* gate, const __nv_bfloat16* up,
                                           __nv_bfloat16* out, std::int32_t row_packs,
                                           std::int32_t cols, std::int64_t gate_col_stride_bytes,
                                           std::int64_t up_col_stride_bytes,
                                           std::int64_t out_col_stride_bytes) {
    const std::int64_t total_packs = static_cast<std::int64_t>(row_packs) * cols;
    const std::int64_t start = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const auto* gate_bytes    = reinterpret_cast<const unsigned char*>(gate);
    const auto* up_bytes      = reinterpret_cast<const unsigned char*>(up);
    auto* out_bytes           = reinterpret_cast<unsigned char*>(out);

    for (std::int64_t idx = start; idx < total_packs; idx += stride) {
        const std::int64_t col  = idx / row_packs;
        const std::int32_t pack = static_cast<std::int32_t>(idx - col * row_packs);
        const auto* gp =
            reinterpret_cast<const common::Bf16x8Pack*>(gate_bytes + col * gate_col_stride_bytes) +
            pack;
        const auto* up_p =
            reinterpret_cast<const common::Bf16x8Pack*>(up_bytes + col * up_col_stride_bytes) +
            pack;
        auto* op =
            reinterpret_cast<common::Bf16x8Pack*>(out_bytes + col * out_col_stride_bytes) + pack;
        const common::Bf16x8Pack g = common::load_vec<common::Bf16x8Pack>(gp);
        const common::Bf16x8Pack u = common::load_vec<common::Bf16x8Pack>(up_p);
        common::Bf16x8Pack res;
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            res.pair[pair] = gelu_mul_pair<TanhApprox>(g.pair[pair], u.pair[pair]);
        }
        common::store_vec(op, res);
    }
}

template <bool TanhApprox>
__global__ void gelu_mul_strided_scalar_kernel(const __nv_bfloat16* gate, const __nv_bfloat16* up,
                                               __nv_bfloat16* out, std::int64_t n, std::int32_t ne0,
                                               std::int32_t ne1, std::int32_t ne2,
                                               std::int64_t gnb0, std::int64_t gnb1,
                                               std::int64_t gnb2, std::int64_t gnb3,
                                               std::int64_t unb0, std::int64_t unb1,
                                               std::int64_t unb2, std::int64_t unb3) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const auto* gate_bytes    = reinterpret_cast<const unsigned char*>(gate);
    const auto* up_bytes      = reinterpret_cast<const unsigned char*>(up);
    for (std::int64_t i = start; i < n; i += stride) {
        std::int64_t rem = i;
        const auto d0    = static_cast<std::int32_t>(rem % ne0);
        rem /= ne0;
        const auto d1 = static_cast<std::int32_t>(rem % ne1);
        rem /= ne1;
        const auto d2 = static_cast<std::int32_t>(rem % ne2);
        const auto d3 = static_cast<std::int32_t>(rem / ne2);

        const std::int64_t goff =
            static_cast<std::int64_t>(d0) * gnb0 + static_cast<std::int64_t>(d1) * gnb1 +
            static_cast<std::int64_t>(d2) * gnb2 + static_cast<std::int64_t>(d3) * gnb3;
        const std::int64_t uoff =
            static_cast<std::int64_t>(d0) * unb0 + static_cast<std::int64_t>(d1) * unb1 +
            static_cast<std::int64_t>(d2) * unb2 + static_cast<std::int64_t>(d3) * unb3;
        const auto gv = *reinterpret_cast<const __nv_bfloat16*>(gate_bytes + goff);
        const auto uv = *reinterpret_cast<const __nv_bfloat16*>(up_bytes + uoff);
        out[i] =
            __float2bfloat16_rn(common::gelu<TanhApprox>(__bfloat162float(gv)) * __bfloat162float(uv));
    }
}

void require_gelu_mul_strides(const Tensor& t, const char* name) {
    if (t.nb[0] != static_cast<std::int64_t>(sizeof(__nv_bfloat16))) {
        throw std::invalid_argument(std::string("gelu_mul: ") + name +
                                    " must have contiguous ne[0] (nb[0] == 2)");
    }
    for (int d = 1; d < 4; ++d) {
        if (t.nb[d] <= 0 || (t.nb[d] % static_cast<std::int64_t>(sizeof(__nv_bfloat16))) != 0) {
            throw std::invalid_argument(std::string("gelu_mul: ") + name +
                                        " outer strides must be positive and BF16-aligned");
        }
    }
}

template <bool TanhApprox>
void dispatch_gelu_mul_mode(const Tensor& gate, const Tensor& up, Tensor& out,
                            cudaStream_t stream) {
    constexpr int block   = 256;
    constexpr int maxGrid = 16384;
    const std::int64_t n  = out.numel();
    const bool aligned16  = common::operand::aligned(gate.data, 16) &&
                           common::operand::aligned(up.data, 16) &&
                           common::operand::aligned(out.data, 16);

    if (gate.is_contiguous() && up.is_contiguous() && aligned16 && (n % 8) == 0) {
        const std::int64_t packs = n / 8;
        const int grid           = static_cast<int>(std::min<std::int64_t>(
            maxGrid,
            std::max<std::int64_t>(1, common::div_up(packs, static_cast<std::int64_t>(block)))));
        gelu_mul_bf16x8_kernel<TanhApprox, block><<<grid, block, 0, stream>>>(
            static_cast<const common::Bf16x8Pack*>(gate.data),
            static_cast<const common::Bf16x8Pack*>(up.data),
            static_cast<common::Bf16x8Pack*>(out.data), packs);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (gate.ne[2] == 1 && gate.ne[3] == 1 && aligned16 && (gate.ne[0] % 8) == 0 &&
        (gate.nb[1] % 16) == 0 && (up.nb[1] % 16) == 0 && (out.nb[1] % 16) == 0) {
        const std::int32_t row_packs   = gate.ne[0] / 8;
        const std::int64_t total_packs = static_cast<std::int64_t>(row_packs) * gate.ne[1];
        const int grid                 = static_cast<int>(std::min<std::int64_t>(
            maxGrid, std::max<std::int64_t>(
                         1, common::div_up(total_packs, static_cast<std::int64_t>(block)))));
        gelu_mul_2d_strided_bf16x8_kernel<TanhApprox, block><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(gate.data),
            static_cast<const __nv_bfloat16*>(up.data), static_cast<__nv_bfloat16*>(out.data),
            row_packs, gate.ne[1], gate.nb[1], up.nb[1], out.nb[1]);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int grid = static_cast<int>(std::min<std::int64_t>(
        maxGrid, std::max<std::int64_t>(1, common::div_up(n, static_cast<std::int64_t>(block)))));
    gelu_mul_strided_scalar_kernel<TanhApprox><<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gate.data), static_cast<const __nv_bfloat16*>(up.data),
        static_cast<__nv_bfloat16*>(out.data), n, gate.ne[0], gate.ne[1], gate.ne[2], gate.nb[0],
        gate.nb[1], gate.nb[2], gate.nb[3], up.nb[0], up.nb[1], up.nb[2], up.nb[3]);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void gelu_mul(const Tensor& gate, const Tensor& up, GeluMode mode, Tensor& out,
              CudaExecutionView execution) {
    if (gate.dtype != DType::BF16 || up.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument("gelu_mul: gate/up/out must be BF16");
    }
    if (mode != GeluMode::Exact && mode != GeluMode::Tanh) {
        throw std::invalid_argument("gelu_mul: invalid GeluMode");
    }
    for (int d = 0; d < 4; ++d) {
        if (gate.ne[d] < 0 || up.ne[d] < 0 || out.ne[d] < 0) {
            throw std::invalid_argument("gelu_mul: negative dimension");
        }
        if (gate.ne[d] != up.ne[d] || gate.ne[d] != out.ne[d]) {
            throw std::invalid_argument("gelu_mul: gate/up/out shapes must match");
        }
    }
    const std::int64_t n = common::operand::numel(out, "gelu_mul");
    if (!out.is_contiguous()) { throw std::invalid_argument("gelu_mul: out must be contiguous"); }
    if (n == 0) { return; }

    common::operand::device(gate.device, execution.device(), "gelu_mul", "gate");
    common::operand::device(up.device, execution.device(), "gelu_mul", "up");
    common::operand::device(out.device, execution.device(), "gelu_mul", "out");
    if (gate.data == nullptr || up.data == nullptr || out.data == nullptr) {
        throw std::invalid_argument("gelu_mul: gate/up/out data must be non-null");
    }
    if (!common::operand::aligned(gate.data, 2) || !common::operand::aligned(up.data, 2) ||
        !common::operand::aligned(out.data, 2)) {
        throw std::invalid_argument("gelu_mul: operands must be BF16-aligned");
    }
    require_gelu_mul_strides(gate, "gate");
    require_gelu_mul_strides(up, "up");

    const auto out_r = common::operand::range(out, "gelu_mul");
    const auto up_r  = common::operand::strided_range(up, "gelu_mul");
    common::operand::disjoint(out_r, up_r, "gelu_mul");

    const bool exact_gate_alias = gate.is_contiguous() && gate.data == out.data;
    if (!exact_gate_alias) {
        const auto gate_r = common::operand::strided_range(gate, "gelu_mul");
        common::operand::disjoint(out_r, gate_r, "gelu_mul");
    }

    if (mode == GeluMode::Tanh) {
        dispatch_gelu_mul_mode<true>(gate, up, out, execution.stream());
    } else {
        dispatch_gelu_mul_mode<false>(gate, up, out, execution.stream());
    }
}

} // namespace ninfer::ops
