#include "ops/common/numeric/math.cuh"
#include "ops/linear/geglu/dispatch.h"
#include "ops/linear/swiglu/bf16/paired.cuh"

namespace ninfer::ops::detail {
namespace {

struct GeGluProduct {
    __device__ __forceinline__ float operator()(float gate, float up) const {
        return common::gelu<true>(gate) * up;
    }
};

constexpr int kInputRows    = 512;
constexpr int kIntermediate = 2048;

template <class Schedule>
using StaticK = Bf16ScheduleInstance<Schedule, kInputRows>;

using Sliced32 = SwiGluBf16SlicedSchedule<
    StaticK<Bf16A16SlicedKMmaSchedule<16, 32, 4, 64, 2, Cache::cg, Cache::cg, 1, 1,
                                      Bf16MmaRaster::TokenFast>>,
    kIntermediate>;
using Tma16 =
    StaticK<Bf16A16TmaMmaSchedule<64, 16, 128, 16, 8, 2, 2, Bf16MmaRaster::TokenFast, 1, 4>>;
using Tma32 = StaticK<Bf16A16TmaMmaSchedule<128, 32, 64, 16, 16, 3, 1>>;
using Tma64 =
    StaticK<Bf16A16TmaMmaSchedule<128, 64, 64, 128, 16, 2, 1, Bf16MmaRaster::RowFast, 1, 2>>;
using Tma128 =
    StaticK<Bf16A16TmaMmaSchedule<64, 128, 64, 64, 32, 2, 1, Bf16MmaRaster::Grouped, 4, 2>>;

using TmaLaunch = void (*)(const Bf16A16Operands&, LinearBf16Output, GeGluProduct, cudaStream_t);

TmaLaunch select_tma(int tokens) {
    if (tokens <= 32) return launch_swiglu_bf16_tma<Tma16, kIntermediate>;
    if (tokens <= 64) return launch_swiglu_bf16_tma<Tma32, kIntermediate>;
    if (tokens <= 256) return launch_swiglu_bf16_tma<Tma64, kIntermediate>;
    return launch_swiglu_bf16_tma<Tma128, kIntermediate>;
}

} // namespace

void launch_bf16_geglu_n4096_k512(const Tensor& x, const Weight& w, Tensor& y,
                                  cudaStream_t stream) {
    const auto p = bf16_a16_operands(x, w);
    const LinearBf16Output out{static_cast<__nv_bfloat16*>(y.data), kIntermediate};
    if (p.tokens == 1) {
        swiglu_bf16_paired_gemv<kInputRows, kIntermediate>
            <<<kIntermediate / 4, 128, 0, stream>>>(p.x, p.weight, out, GeGluProduct{});
        CUDA_CHECK(cudaGetLastError());
    } else if (p.tokens <= 16) {
        launch_bf16_a16_sliced_k_mma<Sliced32>(p, out, SwiGluBf16FragmentEpilogue<GeGluProduct>{},
                                               stream);
    } else {
        select_tma(p.tokens)(p, out, GeGluProduct{}, stream);
    }
}

} // namespace ninfer::ops::detail
