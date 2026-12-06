#include "ops/linear/split/dispatch.h"
#include "ops/common/cuda/memory.cuh"
#include "ops/linear/split/bf16/launch.cuh"

namespace ninfer::ops::detail::linear_split {
namespace {

using S0 = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<4, 2, 1, 8, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>,
    2048>;
using S1 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 32, 4, 64, 3>, 2048>;
using S2 = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 16, 256, 16, 8, 3, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    2048>;
using S3 = Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<32, 32, 4, 64, 2>, 2048>;
using S4 = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 32, 256, 16, 8, 3, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    2048>;
using S5 = Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 32, 64, 16, 16, 3, 2>, 2048>;
using S6 = Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 48, 64, 32, 16, 2, 1>, 2048>;
using S7 = Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 80, 64, 32, 16, 3, 1>, 2048>;

template <class Routes>
auto select_route(int tokens, const Routes& routes) {
    if (tokens <= 1) return routes.template gemv<S0>();
    if (tokens <= 48) return routes.template mma<S2>();
    if (tokens <= 64) return routes.template sliced<S3>();
    if (tokens <= 96) return routes.template mma<S4>();
    if (tokens <= 128) return routes.template tma<S5>();
    if (tokens <= 512) return routes.template tma<S6>();
    return routes.template tma<S7>();
}

void launch_split(const Tensor& x, Weights weights, std::span<const Tensor> out, MemoryArena*,
                  cudaStream_t stream) {
    const auto& weight = weights.first;
    using Output       = LinearBf16SegmentedOutput<512, 128>;
    const Output output{{static_cast<__nv_bfloat16*>(out[0].data), static_cast<__nv_bfloat16*>(out[1].data)}};
    // Decode and verify launches of independent requests must produce the same words per column
    // at every width (split column-invariance test), so 2 to 16 columns run the one-column
    // route once per column.
    if (const int tokens = x.ne[1]; tokens >= 2 && tokens <= 16) {
        for (int t = 0; t < tokens; ++t) {
            const Tensor column(static_cast<__nv_bfloat16*>(x.data) + std::size_t(t) * x.ne[0],
                                x.device, DType::BF16, {x.ne[0], 1});
            const Output single{{output.data[0] + std::size_t(t) * 512,
                                 output.data[1] + std::size_t(t) * 128}};
            Bf16SplitRoutes<Output>{bf16_a16_operands(column, weight), single, stream}
                .template gemv<S0>();
        }
        return;
    }
    select_route(x.ne[1], Bf16SplitRoutes<Output>{bf16_a16_operands(x, weight), output, stream});
}
} // namespace

const SplitShape kBf16SplitN640K2048{640, 2048, kSplitRows<512, 128>, launch_split};

} // namespace ninfer::ops::detail::linear_split
