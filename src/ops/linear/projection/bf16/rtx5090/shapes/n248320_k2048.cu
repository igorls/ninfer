#include "ops/linear/projection/bf16/bf16_shapes.h"
#include "ops/linear/projection/bf16/bf16_launch.cuh"

namespace ninfer::ops::detail {
namespace {
// Fixed K-order (KPhaseStride=0, BlockK=128) TMA MMA schedules eliminate the M=4..48 SIMT
// multi-pass L2-miss wall on the 1.02 GB BF16 vocabulary head while keeping M>96 prefill
// chunk-invariant on S6.
using S3   = Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 16, 128, 16, 8, 2, 2>, 2048>;
using S4   = Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 32, 128, 32, 16, 2, 1>, 2048>;
using S5   = Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 48, 128, 32, 16, 2, 1>, 2048>;
using S464 = Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<64, 64, 128, 32, 16, 2, 1>, 2048>;
using S6   = Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1>, 2048>;
} // namespace

// Qwen4 vocabulary head. M=1..3 reuse the exact 1-pass K=2048 GEMV/SIMT kernels;
// M=4..64 run single-pass fixed-K TMA MMA tuned for 188-SM PRO 6000 & 170-SM RTX 5090.
Bf16Launch select_bf16_n248320_k2048(std::int32_t tokens) {
    if (tokens <= 3) return select_bf16_n10240_k2048(tokens);
    if (tokens <= 16) return launch_bf16_tma_mma<S3>;
    if (tokens <= 32) return launch_bf16_tma_mma<S4>;
    if (tokens <= 48) return launch_bf16_tma_mma<S5>;
    if (tokens <= 64) return launch_bf16_tma_mma<S464>;
    if (tokens <= 96) return launch_bf16_tma_mma<S5>;
    return launch_bf16_tma_mma<S6>;
}
} // namespace ninfer::ops::detail
