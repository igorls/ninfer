#include "ops/linear/projection/bf16/bf16_shapes.h"
#include "ops/linear/projection/bf16/bf16_launch.cuh"

namespace ninfer::ops::detail {
namespace {
template <class Schedule>
using StaticK = Bf16ScheduleInstance<Schedule, 2048>;

using Gemv =
    StaticK<Bf16A16GemvSchedule<4, 2, 2, 8, 4, Bf16ActivationAccess::Direct,
                                Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 1, 4, 2>>;
using Mma32x16 =
    StaticK<Bf16A16MmaSchedule<32, 16, 128, 16, 8, 2, 2, Cache::cg, Cache::cg,
                               Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>>;
using Tma64 = StaticK<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 16, 4, 2, Bf16MmaRaster::RowFast, 1, 3>>;
using Tma64x128 =
    StaticK<Bf16A16TmaMmaSchedule<64, 128, 64, 32, 32, 3, 1, Bf16MmaRaster::Grouped, 4, 2>>;
} // namespace

// GemmaEmbedding2 Full attention/output & ffn/down [512, 2048].
// Distinct stage counts from n2048_k2048.cu so RDC kernel entry names never collide in ninfer_ops.
Bf16Launch select_bf16_n512_k2048(std::int32_t tokens) {
    if (tokens <= 1) return launch_bf16_gemv<Gemv>;
    if (tokens <= 32) return launch_bf16_mma<Mma32x16>;
    if (tokens <= 256) return launch_bf16_tma_mma<Tma64>;
    return launch_bf16_tma_mma<Tma64x128>;
}
} // namespace ninfer::ops::detail
