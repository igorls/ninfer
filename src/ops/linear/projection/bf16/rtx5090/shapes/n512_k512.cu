#include "ops/linear/projection/bf16/bf16_shapes.h"
#include "ops/linear/projection/bf16/bf16_launch.cuh"

namespace ninfer::ops::detail {
namespace {
template <class Schedule>
using StaticK = Bf16ScheduleInstance<Schedule, 512>;

using Gemv =
    StaticK<Bf16A16GemvSchedule<4, 2, 2, 8, 4, Bf16ActivationAccess::Direct,
                                Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 1, 4, 2>>;
using Tma64x128 =
    StaticK<Bf16A16TmaMmaSchedule<64, 128, 64, 32, 32, 3, 1, Bf16MmaRaster::Grouped, 4, 2>>;
} // namespace

// GemmaEmbedding2 PLE input_gate & proj [512, 512].
// Reuses K=512 Mma32x16 / Tma64 from select_bf16_n12288_k512 to avoid duplicate RDC kernel entries.
Bf16Launch select_bf16_n512_k512(std::int32_t tokens) {
    if (tokens <= 1) return launch_bf16_gemv<Gemv>;
    if (tokens <= 32) return select_bf16_n12288_k512(tokens);
    if (tokens <= 256) return select_bf16_n12288_k512(64);
    return launch_bf16_tma_mma<Tma64x128>;
}
} // namespace ninfer::ops::detail
