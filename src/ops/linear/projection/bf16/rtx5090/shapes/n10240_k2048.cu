#include "ops/linear/kernels/bf16/bf16_instances.cuh"
#include "ops/linear/projection/bf16/bf16_shapes.h"
#include "ops/linear/projection/bf16/bf16_launch.cuh"

// Qwen4 PLE projection. Same decode reduction as the K=2560 PLE shape, with K=2048.
namespace ninfer::ops::detail {
namespace {
using Gemv = Bf16A16GemvSchedule<4, 1, 8, 8, 4, Bf16ActivationAccess::Direct,
                                 Bf16WeightCache::Default, Bf16PhaseOrder::RowSwizzled, 1, 1, 1, 2>;
using DecodeBatch =
    Bf16A16SimtSchedule<4, 1, 8, 8, 4, 4, Bf16SimtActivationAccess::WarpPacked,
                        Bf16WeightCache::Default, Bf16PhaseOrder::RowSwizzled, 1, 1, 1, 2>;
// 10240 / 32 = 320 CTAs -> 1 wave at 2 CTAs/SM on both PRO 6000 (188 SMs) and RTX 5090 (170 SMs).
using Tma32x16 = Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<32, 16, 128, 16, 8, 2, 2>, 2048>;
using Tma32x32 = Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<32, 32, 128, 16, 8, 2, 2>, 2048>;
using Tma32x48 = Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<32, 48, 128, 16, 16, 2, 2>, 2048>;
} // namespace

Bf16Launch select_bf16_n10240_k2048(std::int32_t tokens) {
    switch (tokens) {
    case 1:
        return launch_bf16_gemv<Bf16ScheduleInstance<Gemv, 2048>>;
    case 2:
        return launch_bf16_simt<Bf16ScheduleInstance<DecodeBatch, 2048, 2, true>>;
    case 3:
        return launch_bf16_simt<Bf16ScheduleInstance<DecodeBatch, 2048, 3, true>>;
    default:
        break;
    }
    if (tokens <= 16) return launch_bf16_tma_mma<Tma32x16>;
    if (tokens <= 32) return launch_bf16_tma_mma<Tma32x32>;
    if (tokens <= 48) return launch_bf16_tma_mma<Tma32x48>;
    if (tokens <= 64) return launch_bf16_tma_mma<Bf16ScheduleInstance<Bf16A16TmaR64T64K64S3, 2048>>;
    if (tokens <= 96) return launch_bf16_mma<Bf16ScheduleInstance<Bf16A16MmaR64T32K64S3, 2048>>;
    if (tokens <= 128)
        return launch_bf16_tma_mma<Bf16ScheduleInstance<Bf16A16TmaR64T128K64S2, 2048>>;
    if (tokens <= 192)
        return launch_bf16_tma_mma<Bf16ScheduleInstance<Bf16A16TmaR64T64K64S3, 2048>>;
    return launch_bf16_tma_mma<Bf16ScheduleInstance<Bf16A16TmaR64T128K64S2, 2048>>;
}
} // namespace ninfer::ops::detail
