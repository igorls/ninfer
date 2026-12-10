#include "ops/linear/add/fp8/fp8_linear_add_plan.h"
#include "ops/linear/kernels/fp8/fp8_template_launch.cuh"
#include "ops/linear/kernels/fp8/fp8_instances.cuh"

#include <atomic>

namespace ninfer::ops::detail {
namespace {
inline constexpr int kRtxPro4500Sm = 82;
inline constexpr int kRtx5090Sm    = 170;
inline constexpr int kRtxPro6000Sm = 188;
inline constexpr int kSmallSmMax   = 96;
inline constexpr int kMidSmMax     = 176;

inline constexpr int select_wave_sm(int sm_count) noexcept {
    if (sm_count <= kSmallSmMax) return kRtxPro4500Sm;
    if (sm_count <= kMidSmMax) return kRtx5090Sm;
    return kRtxPro6000Sm;
}

static_assert(select_wave_sm(82) == 82 && select_wave_sm(96) == 82);
static_assert(select_wave_sm(97) == 170 && select_wave_sm(170) == 170 && select_wave_sm(176) == 170);
static_assert(select_wave_sm(177) == 188 && select_wave_sm(188) == 188);

inline int cached_device_sm_count(Device device) {
    static std::atomic<int> sm_cache[64]{};
    const int dev = device.type() == DeviceType::CUDA && device.index() >= 0 ? device.index() : 0;
    if (dev < 64) {
        if (const int sm = sm_cache[dev].load(std::memory_order_relaxed); sm > 0) return sm;
    }
    int sm = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev));
    if (dev < 64) sm_cache[dev].store(sm, std::memory_order_relaxed);
    return sm;
}

// This Op admits dense, even-width BF16 residuals. Adjacent MMA rows share one load.
struct Fp8ResidualAddEpilogue : LinearResidualAddEpilogue {
    __device__ __forceinline__ float2 apply_row_pair(int row, int token, float2 value) const {
        const auto* pointer =
            residual.data + static_cast<std::int64_t>(token) * residual.leading_dim + row;
        const float2 add = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(pointer));
        return make_float2(value.x + add.x, value.y + add.y);
    }
};

using K6144Tma32x64  = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>;
using K6144Tma64x128 = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
template <int WaveCtas>
using K6144MidBulk =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1>, WaveCtas, 4, 8>;
template <int WaveCtas>
using K6144Bulk =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1>, WaveCtas, 4, 8>;

using K17408Tma32x64 = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>;
template <int WaveCtas>
using K17408Small =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>, WaveCtas, 4, 8>;
template <int WaveCtas>
using K17408Mid =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1>, WaveCtas, 4, 8>;
template <int WaveCtas>
using K17408Wide =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<192, 128, 128, 3, 4, 2, 1>, WaveCtas, 4, 8>;
template <int WaveCtas>
using K17408Bulk =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1>, WaveCtas, 4, 8>;

template <int K>
void launch_problem(const Tensor& x, const Weight& weight, Tensor& residual,
                    Fp8A8Workspace workspace, cudaStream_t stream) {
    auto* data = static_cast<__nv_bfloat16*>(residual.data);
    const LinearBf16Output output{data, weight.n};
    const Fp8ResidualAddEpilogue epilogue{{{data, weight.n}}};
    const auto operands = fp8_a8_operands(weight, workspace, x.ne[1]);
    const int wave_sm  = select_wave_sm(cached_device_sm_count(x.device));
    const auto launch  = [&]<class Schedule>() {
        using S = Fp8ScheduleInstance<Schedule, K>;
        if constexpr (S::kTmaSwizzle)
            launch_fp8_a8_tma_mma<S>(operands, output, epilogue, stream, workspace.partials);
        else
            launch_fp8_a8_mma<S>(operands, output, LinearResidualAddEpilogue{{data, weight.n}},
                                   stream);
    };
    const auto launch_wave = [&]<template <int> class SplitSchedule>() {
        if (wave_sm == kRtxPro4500Sm) return launch.template operator()<SplitSchedule<kRtxPro4500Sm>>();
        if (wave_sm == kRtx5090Sm) return launch.template operator()<SplitSchedule<kRtx5090Sm>>();
        launch.template operator()<SplitSchedule<kRtxPro6000Sm>>();
    };
    if constexpr (K == 6144) {
        if (x.ne[1] <= 64) return launch.template operator()<K6144Tma32x64>();
        if (x.ne[1] <= 128) return launch.template operator()<Fp8A8T64R64K128>();
        if (x.ne[1] <= 192) return launch.template operator()<K6144Tma64x128>();
        // The narrower row tile fills the GPU before the large-tile path reaches a full wave.
        if (x.ne[1] <= 768) return launch_wave.template operator()<K6144MidBulk>();
        launch_wave.template operator()<K6144Bulk>();
    } else {
        const int tokens = x.ne[1];
        if (tokens <= 64) return launch.template operator()<K17408Tma32x64>();
        if (tokens <= 128) return launch_wave.template operator()<K17408Small>();
        if (tokens <= 256) return launch_wave.template operator()<K17408Mid>();
        // Wider token tiles avoid an extra wave in the gaps between the bulk anchors.
        if (tokens <= 384 || (tokens > 512 && tokens <= 768))
            return launch_wave.template operator()<K17408Wide>();
        launch_wave.template operator()<K17408Bulk>();
    }
}
} // namespace

std::size_t fp8_linear_add_partial_capacity_bytes(std::int32_t k, std::int32_t max_tokens) {
    // Host capacity queries are device-independent; reserve the 188-SM PRO 6000 wave ceiling
    // so 82-SM, 170-SM, and 188-SM split-K launches all fit cleanly.
    if (k == 6144) {
        if (max_tokens > 768) return K6144Bulk<kRtxPro6000Sm>::kPartialBytes;
        return max_tokens > 192 ? K6144MidBulk<kRtxPro6000Sm>::kPartialBytes : 0;
    }
    if (max_tokens > 384) return K17408Bulk<kRtxPro6000Sm>::kPartialBytes;
    if (max_tokens > 256) return K17408Wide<kRtxPro6000Sm>::kPartialBytes;
    if (max_tokens > 128) return K17408Mid<kRtxPro6000Sm>::kPartialBytes;
    return max_tokens > 64 ? K17408Small<kRtxPro6000Sm>::kPartialBytes : 0;
}

void fp8_linear_add_a8_launch(const Tensor& x, const Weight& weight, Tensor& residual,
                              MemoryArena& workspace, cudaStream_t stream) {
    auto scope         = workspace.scope();
    const auto scratch = allocate_fp8_a8_workspace(
        workspace, x.ne[1], weight.k, fp8_linear_add_partial_capacity_bytes(weight.k, x.ne[1]));
    launch_fp8_a8_quantize(x, weight, scratch, stream);
    if (weight.k == 6144)
        launch_problem<6144>(x, weight, residual, scratch, stream);
    else
        launch_problem<17408>(x, weight, residual, scratch, stream);
}
} // namespace ninfer::ops::detail
