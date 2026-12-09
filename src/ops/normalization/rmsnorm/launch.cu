#include "ops/normalization/rmsnorm/launch.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/normalization/rmsnorm/kernel/warp.cuh"
#include "ops/normalization/rmsnorm/kernel/cta.cuh"
#include "ops/normalization/rmsnorm/kernel/vector_cta.cuh"
#include "ops/normalization/rmsnorm/kernel/generic.cuh"
#include "ops/normalization/rmsnorm/kernel/vector.cuh"
#include "core/device.h"
#include "core/platform.h"

#include <stdexcept>

namespace ninfer::ops::detail::rmsnorm {
namespace {

template <Epilogue Kind, int Block, bool SaveInverse>
__launch_bounds__(Block) __global__
    void rmsnorm_d512_warp_vec8_kernel(const uint4* __restrict__ x,
                                       const uint4* __restrict__ weight, uint4* __restrict__ out,
                                       std::int64_t rows, float eps, float* inverse_output) {
    static_assert(!is_gated<Kind>);
    constexpr int kWarpsPerBlock = Block / 32;
    const int warp               = static_cast<int>(threadIdx.x) >> 5;
    const int lane               = static_cast<int>(threadIdx.x) & 31;
    const std::int64_t row       = static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= rows) { return; }

    constexpr int kVecsPerRow = 64;
    const std::int64_t base   = row * kVecsPerRow;
    common::Bf16x8Bits x0, x1;
    x0.raw = x[base + lane];
    x1.raw = x[base + lane + 32];

    float f0[8], f1[8];
    float sum = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 a = __bfloat1622float2(x0.pair[p]);
        const float2 b = __bfloat1622float2(x1.pair[p]);
        f0[2 * p]      = a.x;
        f0[2 * p + 1]  = a.y;
        f1[2 * p]      = b.x;
        f1[2 * p + 1]  = b.y;
        sum            = fmaf(a.x, a.x, sum);
        sum            = fmaf(a.y, a.y, sum);
        sum            = fmaf(b.x, b.x, sum);
        sum            = fmaf(b.y, b.y, sum);
    }
    sum             = common::warp_reduce_sum(sum);
    const float inv = __shfl_sync(common::kFullWarpMask, rsqrtf(sum * (1.0f / 512.0f) + eps), 0);
    if constexpr (SaveInverse) {
        if (lane == 0) { inverse_output[row] = inv; }
    }

    common::Bf16x8Bits w0, w1, o0, o1;
    w0.raw = weight[lane];
    w1.raw = weight[lane + 32];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 g0 = __bfloat1622float2(w0.pair[p]);
        const float2 g1 = __bfloat1622float2(w1.pair[p]);
        o0.pair[p]      = __floats2bfloat162_rn(apply_epilogue<Kind>(f0[2 * p], inv, g0.x, 0.0f),
                                                apply_epilogue<Kind>(f0[2 * p + 1], inv, g0.y, 0.0f));
        o1.pair[p]      = __floats2bfloat162_rn(apply_epilogue<Kind>(f1[2 * p], inv, g1.x, 0.0f),
                                                apply_epilogue<Kind>(f1[2 * p + 1], inv, g1.y, 0.0f));
    }
    out[base + lane]      = o0.raw;
    out[base + lane + 32] = o1.raw;
}

template <Epilogue Kind, int Block, bool SaveInverse>
void launch_d128(const __nv_bfloat162* x, const __nv_bfloat162* weight, const __nv_bfloat162* gate,
                 __nv_bfloat162* out, std::int64_t rows, float eps, float* inverse,
                 cudaStream_t stream) {
    const auto blocks =
        static_cast<unsigned>((rows + Block / common::kWarpSize - 1) / (Block / common::kWarpSize));
    rmsnorm_d128_bf16x2_kernel<Kind, Block, SaveInverse>
        <<<blocks, Block, 0, stream>>>(x, weight, gate, out, rows, eps, inverse);
}

template <Epilogue Kind, bool SaveInverse = false>
void launch_instance(const Tensor& x, const Tensor& weight, const Tensor* gate, Tensor& out,
                     Tensor* inverse, Operands operands, float eps, Instance instance,
                     cudaStream_t stream) {
    const auto d    = operands.dimension;
    const auto rows = operands.rows;
    const auto* x2  = static_cast<const __nv_bfloat162*>(x.data);
    const auto* w2  = static_cast<const __nv_bfloat162*>(weight.data);
    const auto* g2  = gate ? static_cast<const __nv_bfloat162*>(gate->data) : nullptr;
    auto* out2      = static_cast<__nv_bfloat162*>(out.data);
    auto* saved     = SaveInverse ? static_cast<float*>(inverse->data) : nullptr;
    switch (instance) {
    case Instance::D1024Vector:
    case Instance::D4096Vector:
        if constexpr (Kind == Epilogue::Plain) {
            const auto* input = static_cast<const __nv_bfloat16*>(x.data);
            const auto* gain  = static_cast<const __nv_bfloat16*>(weight.data);
            auto* output      = static_cast<__nv_bfloat16*>(out.data);
            if (instance == Instance::D1024Vector)
                rmsnorm_vector_kernel<1024, 128, SaveInverse>
                    <<<static_cast<unsigned>(rows), 128, 0, stream>>>(input, gain, output, eps,
                                                                      saved);
            else
                rmsnorm_vector_kernel<4096, 256, SaveInverse>
                    <<<static_cast<unsigned>(rows), 256, 0, stream>>>(input, gain, output, eps,
                                                                      saved);
            return;
        }
        break;
    case Instance::D4096:
        if constexpr (Kind == Epilogue::Plain) {
            rmsnorm_cta_bf16x2_kernel<Kind, 512, 4, true, 4096, SaveInverse>
                <<<static_cast<unsigned>(rows), 512, 0, stream>>>(x2, w2, nullptr, out2, d, rows,
                                                                  eps, saved);
            return;
        }
        break;
    case Instance::D128Block128:
        if constexpr (is_gated<Kind> || Kind == Epilogue::Plain) {
            launch_d128<Kind, 128, SaveInverse>(x2, w2, g2, out2, rows, eps, saved, stream);
            return;
        }
        break;
    case Instance::D128Block256:
        if constexpr (is_gated<Kind>) {
            launch_d128<Kind, 256, SaveInverse>(x2, w2, g2, out2, rows, eps, saved, stream);
            return;
        }
        break;
    case Instance::D128Block512:
        if constexpr (is_gated<Kind>) {
            launch_d128<Kind, 512, SaveInverse>(x2, w2, g2, out2, rows, eps, saved, stream);
            return;
        }
        break;
    case Instance::D256:
        if constexpr (Kind == Epilogue::Offset) {
            rmsnorm_warp_bf16x2_kernel<Kind, 128, true, 256, SaveInverse>
                <<<static_cast<unsigned>((rows + 3) / 4), 128, 0, stream>>>(x2, w2, nullptr, out2,
                                                                            d, rows, eps, saved);
            return;
        }
        break;
    case Instance::D512Warp:
        if constexpr (!is_gated<Kind>) {
            rmsnorm_d512_warp_vec8_kernel<Kind, 128, SaveInverse>
                <<<static_cast<unsigned>((rows + 3) / 4), 128, 0, stream>>>(
                    static_cast<const uint4*>(x.data), static_cast<const uint4*>(weight.data),
                    static_cast<uint4*>(out.data), rows, eps, saved);
            return;
        }
        break;
    case Instance::D2048:
        if constexpr (Kind == Epilogue::Plain) {
            rmsnorm_d2048_bf16x2_kernel<Kind, SaveInverse>
                <<<static_cast<unsigned>(rows), 512, 0, stream>>>(x2, w2, g2, out2, rows, eps,
                                                                  saved);
            return;
        }
        break;
    case Instance::D5120:
        if constexpr (!is_gated<Kind>) {
            rmsnorm_cta_bf16x2_kernel<Kind, 256, 10, true, 5120, SaveInverse>
                <<<static_cast<unsigned>(rows), 256, 0, stream>>>(x2, w2, nullptr, out2, d, rows,
                                                                  eps, saved);
            return;
        }
        break;
    case Instance::D10240:
        if constexpr (Kind == Epilogue::Offset) {
            rmsnorm_cta_bf16x2_kernel<Kind, 512, 10, true, 10240, SaveInverse>
                <<<static_cast<unsigned>(rows), 512, 0, stream>>>(x2, w2, nullptr, out2, d, rows,
                                                                  eps, saved);
            return;
        }
        break;
    case Instance::D20480Block512:
#if NINFER_TARGET_RTX5090
        if constexpr (!is_gated<Kind>) {
            rmsnorm_vector_cta_kernel<Kind, 20480, 512, 4, SaveInverse>
                <<<static_cast<unsigned>(rows), 512, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(x.data),
                    static_cast<const __nv_bfloat16*>(weight.data),
                    static_cast<__nv_bfloat16*>(out.data), eps, saved);
            return;
        }
#endif
        break;
    case Instance::D20480Block1024:
#if NINFER_TARGET_RTX5090
        if constexpr (!is_gated<Kind>) {
            rmsnorm_vector_cta_kernel<Kind, 20480, 1024, 2, SaveInverse>
                <<<static_cast<unsigned>(rows), 1024, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(x.data),
                    static_cast<const __nv_bfloat16*>(weight.data),
                    static_cast<__nv_bfloat16*>(out.data), eps, saved);
            return;
        }
#endif
        break;
    case Instance::Warp:
        if constexpr (is_gated<Kind>) {
            rmsnorm_warp_bf16x2_kernel<Kind, 512, false, 0, SaveInverse>
                <<<static_cast<unsigned>((rows + 15) / 16), 512, 0, stream>>>(x2, w2, g2, out2, d,
                                                                              rows, eps, saved);
            return;
        }
        break;
    case Instance::WarpPrefetch:
        rmsnorm_warp_bf16x2_kernel<Kind, 512, true, 0, SaveInverse>
            <<<static_cast<unsigned>((rows + 15) / 16), 512, 0, stream>>>(x2, w2, g2, out2, d, rows,
                                                                          eps, saved);
        return;
    case Instance::CtaMedium:
        rmsnorm_cta_bf16x2_kernel<Kind, 256, 6, true, 0, SaveInverse>
            <<<static_cast<unsigned>(rows), 256, 0, stream>>>(x2, w2, g2, out2, d, rows, eps,
                                                              saved);
        return;
    case Instance::CtaWide:
        if constexpr (is_gated<Kind>) {
            rmsnorm_cta_bf16x2_kernel<Kind, 512, 8, false, 0, SaveInverse>
                <<<static_cast<unsigned>(rows), 512, 0, stream>>>(x2, w2, g2, out2, d, rows, eps,
                                                                  saved);
            return;
        }
        break;
    case Instance::CtaWidePrefetch:
        rmsnorm_cta_bf16x2_kernel<Kind, 512, 8, true, 0, SaveInverse>
            <<<static_cast<unsigned>(rows), 512, 0, stream>>>(x2, w2, g2, out2, d, rows, eps,
                                                              saved);
        return;
    case Instance::Generic:
        rmsnorm_generic_kernel<Kind, SaveInverse><<<static_cast<unsigned>(rows), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            gate ? static_cast<const __nv_bfloat16*>(gate->data) : nullptr,
            static_cast<__nv_bfloat16*>(out.data), d, rows, eps, saved);
        return;
    }
    throw std::logic_error("rmsnorm: instance does not support selected epilogue");
}

} // namespace

void launch(const Tensor& x, const Tensor& weight, const Tensor* gate, float eps, Epilogue kind,
            Tensor& out, Tensor* inverse, Operands operands, Instance instance,
            cudaStream_t stream) {
    switch (kind) {
    case Epilogue::Plain:
        if (inverse)
            launch_instance<Epilogue::Plain, true>(x, weight, gate, out, inverse, operands, eps,
                                                   instance, stream);
        else
            launch_instance<Epilogue::Plain>(x, weight, gate, out, nullptr, operands, eps, instance,
                                             stream);
        break;
    case Epilogue::Offset:
        if (inverse)
            launch_instance<Epilogue::Offset, true>(x, weight, gate, out, inverse, operands, eps,
                                                    instance, stream);
        else
            launch_instance<Epilogue::Offset>(x, weight, gate, out, nullptr, operands, eps,
                                              instance, stream);
        break;
    case Epilogue::SiluGated:
        launch_instance<Epilogue::SiluGated>(x, weight, gate, out, nullptr, operands, eps, instance,
                                             stream);
        break;
    case Epilogue::SigmoidGated:
        launch_instance<Epilogue::SigmoidGated>(x, weight, gate, out, nullptr, operands, eps,
                                                instance, stream);
        break;
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail::rmsnorm
