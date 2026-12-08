#pragma once

// Fused GDN convolution routes over one row-scaled FP8 [16384,K] q/k/value/z parent: the
// contraction's complete token row feeds the width-four convolution, the snapshot or record
// publication and the z store. Each profile's translation unit instantiates these once for its
// K and row-scale word.

#include "core/pdl.cuh"
#include "ops/linear/kernels/fp8/fp8_template_launch.cuh"
#include "core/weight.h"
#include "core/target.h"

#include "core/device.h"
#include "ops/linear_attention/gated_delta_net/input_conv/kernels/output.cuh"
#include "ops/linear/kernels/fp8/fp8_schedule.cuh"
#include "ops/linear/kernels/fp8/fp8_a16_gemv.cuh"
#include "ops/linear/kernels/fp8/fp8_a16_simt.cuh"

#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail {

template <int Tokens, class Publish>
struct Fp8GdnConvEpilogue {
    [[maybe_unused]] static constexpr int kRowTokens = Tokens;

    template <class Output>
    __device__ __forceinline__ void apply_row(const Output& output, int row, int,
                                              const float (&values)[Tokens], int) const {
        if (threadIdx.x == 0) pdl::trigger_dependents();
        output.store_row(row, values);
    }
};

template <int InputRows, class Scale, int ActiveTokens, int ValueRows, class Publish>
void fp8_gdn_conv_small_t(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                          const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                          Tensor& query, Tensor& key, Tensor& value,
                          Tensor& z, Publish publish, cudaStream_t stream) {
    using Geometry = GdnConvGeometry<ValueRows>;
    if constexpr (InputRows == 5120 && ActiveTokens >= 3) {
        using Schedule = Fp8A16SlicedKMmaSchedule<4, 8, 7, Cache::ca, Cache::cg,
                                                  Fp8ActivationStage::PaddedZero, 1>;
        launch_fp8_a16_sliced_k_mma<Fp8ScheduleInstance<Schedule, InputRows, ActiveTokens, true>>(
            fp8_a16_operands<Scale>(x, weight),
            make_gdn_conv_output<Geometry, ActiveTokens>(conv_weight, conv_states, valid_columns,
                                                         query, key, value, z, publish),
            Fp8GdnConvEpilogue<ActiveTokens, Publish>{}, stream);
        return;
    }
    if constexpr (InputRows == 2048 && ActiveTokens >= 7) {
        // 2-stage double-buffered kBlockTokens=8 sliced-K Tensor Core MMA (768 CTAs) with
        // RoundHistory=true so BF16 conv state stays exact to one-token decode.
        using Schedule = Fp8A16SlicedKMmaSchedule<4, 8, 2, Cache::ca, Cache::cg,
                                                  Fp8ActivationStage::PaddedZero, 2>;
        launch_fp8_a16_sliced_k_mma<Fp8ScheduleInstance<Schedule, InputRows, ActiveTokens, true>>(
            fp8_a16_operands<Scale>(x, weight),
            make_gdn_conv_output<Geometry, ActiveTokens, true>(
                conv_weight, conv_states, valid_columns, query, key, value, z, publish),
            Fp8GdnConvEpilogue<ActiveTokens, Publish>{}, stream);
        return;
    }
    using Schedule =
        Fp8A16SimtSchedule<8, 2, 16, ActiveTokens, 1, Fp8SimtActivationAccess::SharedPhase,
                           Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 1>;
    static_assert(Schedule::kBlockTokens == ActiveTokens);
    launch_fp8_a16_simt<Fp8ScheduleInstance<Schedule, InputRows, ActiveTokens, true>>(
        fp8_a16_operands<Scale>(x, weight),
        make_gdn_conv_output<Geometry, ActiveTokens>(conv_weight, conv_states, valid_columns,
                                                     query, key, value, z, publish),
        Fp8GdnConvEpilogue<ActiveTokens, Publish>{}, stream);
}

// Independent W=1 batch rows share the projection tile while preserving its FP32 result
// through convolution. Match the B=1 lane partition and four accumulation chains; changing
// that reduction can amplify into a different real-model trajectory. Only final outputs and
// persistent history are rounded to BF16.
template <int ValueRows>
struct Fp8GdnBatchSnapshotOutput
    : GdnConvOutput<GdnConvGeometry<ValueRows>, 1, SnapshotHistoryPublish> {
    using Geometry = GdnConvGeometry<ValueRows>;

    __device__ __forceinline__ void store(int parent_row, int batch, float projected) const {
        auto row           = static_cast<const GdnConvOutput<Geometry, 1, SnapshotHistoryPublish>&>(*this);
        row.conv.batch_row = batch;
        row.z += static_cast<std::int64_t>(batch) * Geometry::value_rows;
        row.store(parent_row, 0, projected);
    }
};

template <int InputRows, class Scale, int ValueRows>
void fp8_gdn_snapshot_batch_one(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                                const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                                const gdn_input::HistoryDestination& destination,
                                Tensor& query, Tensor& key, Tensor& value, Tensor& z,
                                cudaStream_t stream) {
    using Geometry = GdnConvGeometry<ValueRows>;
    // Single-pass Tensor Core sliced-K MMA for W=1, B=2..8 eliminates the register-heavy
    // SharedPhase SIMT slowdown (1,511 us -> ~650 us at B=8) while keeping FP32 intermediates
    // through convolution before final BF16 rounding.
    using Schedule = Fp8A16SlicedKMmaSchedule<4, 8, 2, Cache::ca, Cache::cg,
                                              Fp8ActivationStage::PaddedZero, 2>;
    const auto publish = make_snapshot_history_publish(destination, Geometry::channels);
    Fp8GdnBatchSnapshotOutput<ValueRows> output{make_gdn_conv_output<Geometry, 1>(
        conv_weight, conv_states, valid_columns, query, key, value, z, publish)};
    Tensor flat(x.data, x.device, DType::BF16, {InputRows, x.ne[2]});
    launch_fp8_a16_sliced_k_mma<Fp8ScheduleInstance<Schedule, InputRows>>(
        fp8_a16_operands<Scale>(flat, weight), output, LinearIdentityEpilogue{}, stream);
}

// A CTA owns one sequence's full speculative window. Independent sequences reuse the same
// reduction order; convolution never crosses from one batch row to the next.
template <int ValueRows, int Width, class Publish>
struct Fp8GdnWindowOutput : GdnConvOutput<GdnConvGeometry<ValueRows>, Width, Publish, true> {
    using Geometry = GdnConvGeometry<ValueRows>;

    __device__ __forceinline__ void store_window(int parent_row, int token_begin,
                                                 const float (&projected)[Width]) const {
        auto row = static_cast<const GdnConvOutput<Geometry, Width, Publish, true>&>(*this);
        row.conv.batch_row = token_begin / Width;
        row.z += static_cast<std::int64_t>(token_begin) * Geometry::value_rows;
        row.store_row(parent_row, projected);
    }
};

template <int Width>
struct Fp8GdnWindowEpilogue {
    static constexpr int kRowTokens = Width;

    template <class Output>
    __device__ __forceinline__ void apply_row(const Output& output, int row, int token_begin,
                                              const float (&values)[Width], int) const {
        output.store_window(row, token_begin, values);
    }
};

// Collective epilogue for fp8_a16_mma_kernel: stages the row-scaled FP32 MMA tile [BM, BN] into
// shared memory so each thread can run the Width-token causal conv and state/record publish for
// one (row, batch) sequence in a single weight pass across all B sequences (B*Width <= BN <= 48).
template <int Width>
struct Fp8GdnWindowMmaEpilogue {
    template <class Schedule, bool FullTokens, class Output>
    __device__ __forceinline__ void
    finish_tile(const Output& output, unsigned char* shared_raw,
                const float (&accumulators)[Schedule::kMmaRows][Schedule::kMmaTokens][4],
                int row_begin, int token_begin, int, int tokens) const {
        constexpr int BM = Schedule::kBlockRows;
        constexpr int BN = Schedule::kBlockTokens;
        constexpr int WM = Schedule::kWarpRows;
        constexpr int WN = Schedule::kWarpTokens;
        constexpr int MT = Schedule::kMmaRows;
        constexpr int NT = Schedule::kMmaTokens;
        static_assert(BM * BN * static_cast<int>(sizeof(float)) <= Schedule::kSharedBytes);

        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int wm   = warp / Schedule::kWarpsTokens;
        const int wn   = warp - wm * Schedule::kWarpsTokens;
        const int gid  = lane >> 2;
        const int lid  = lane & 3;

        __syncthreads();
        auto* staged = reinterpret_cast<float*>(shared_raw);
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int r0 = wm * WM + mi * 16 + gid;
            const int r1 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int t0  = wn * WN + ni * 8 + 2 * lid;
                const auto& v = accumulators[mi][ni];
                staged[r0 * BN + t0]     = v[0];
                staged[r0 * BN + t0 + 1] = v[1];
                staged[r1 * BN + t0]     = v[2];
                staged[r1 * BN + t0 + 1] = v[3];
            }
        }
        __syncthreads();

        const int tile_tokens = FullTokens ? BN : min(BN, tokens - token_begin);
        const int batch_count = tile_tokens / Width;
        const int total_items = BM * batch_count;
        for (int item = tid; item < total_items; item += Schedule::kThreads) {
            const int local_row   = item / batch_count;
            const int local_batch = item - local_row * batch_count;
            const int local_t0    = local_batch * Width;
            float projected[Width];
#pragma unroll
            for (int w = 0; w < Width; ++w) {
                projected[w] = staged[local_row * BN + local_t0 + w];
            }
            output.store_window(row_begin + local_row, token_begin + local_t0, projected);
        }
    }
};

// Collective epilogue for fp8_a8_mma_kernel (B=5..8, W=8, M=40..64, AllowA8): stages the
// already-scaled FP32 MMA tile [BR, BT] into shared memory, rounds projected conv inputs to BF16
// (matching materialized projected_conv + M=1 decode history), triggers PDL for record_window's
// hoisted streaming state load, and runs the Width-token causal conv and state/record publish.
template <int Width>
struct Fp8GdnWindowA8Epilogue {
    template <class Schedule>
    static constexpr int kSharedBytes =
        Schedule::kBlockRows * Schedule::kBlockTokens * static_cast<int>(sizeof(float));

    template <class Schedule, bool FullTokens, class Output>
    __device__ __forceinline__ void
    finish_tile(const Output& output, unsigned char* shared_raw,
                const float (&accumulators)[Schedule::kMmaTokens][Schedule::kMmaRows][4],
                int row_begin, int token_begin, int, int tokens) const {
        constexpr int BT = Schedule::kBlockTokens;
        constexpr int BR = Schedule::kBlockRows;
        static_assert(BR * BT * static_cast<int>(sizeof(float)) <= Schedule::kSharedBytes);

        const int tid   = static_cast<int>(threadIdx.x);
        const int warp  = tid >> 5;
        const int lane  = tid & 31;
        const int wt    = warp / Schedule::kWarpsRows;
        const int wr    = warp % Schedule::kWarpsRows;
        const int acc_t = lane >> 2;
        const int acc_r = 2 * (lane & 3);

        auto* staged = reinterpret_cast<float*>(shared_raw);
#pragma unroll
        for (int mt = 0; mt < Schedule::kMmaTokens; ++mt) {
            const int t0 = wt * Schedule::kWarpTokens + mt * 16 + acc_t;
            const int t1 = t0 + 8;
#pragma unroll
            for (int mr = 0; mr < Schedule::kMmaRows; ++mr) {
                const int r0  = wr * Schedule::kWarpRows + mr * 8 + acc_r;
                const auto& v = accumulators[mt][mr];
                staged[r0 * BT + t0]       = v[0];
                staged[(r0 + 1) * BT + t0] = v[1];
                staged[r0 * BT + t1]       = v[2];
                staged[(r0 + 1) * BT + t1] = v[3];
            }
        }
        __syncthreads();
        if (tid == 0) pdl::trigger_dependents();

        const int tile_tokens = FullTokens ? BT : min(BT, tokens - token_begin);
        const int batch_count = tile_tokens / Width;
        const int total_items = BR * batch_count;
        for (int item = tid; item < total_items; item += Schedule::kThreads) {
            const int local_row   = item / batch_count;
            const int local_batch = item - local_row * batch_count;
            const int local_t0    = local_batch * Width;
            float projected[Width];
#pragma unroll
            for (int w = 0; w < Width; ++w) {
                projected[w] = __bfloat162float(
                    __float2bfloat16_rn(staged[local_row * BT + local_t0 + w]));
            }
            output.store_window(row_begin + local_row, token_begin + local_t0, projected);
        }
    }
};

template <int InputRows, class Scale, int Width, int ValueRows, class Publish>
void fp8_gdn_conv_window(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                         const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                         Tensor& query, Tensor& key, Tensor& value,
                         Tensor& z, Publish publish, cudaStream_t stream) {
    using Geometry = GdnConvGeometry<ValueRows>;
    Fp8GdnWindowOutput<ValueRows, Width, Publish> output{make_gdn_conv_output<Geometry, Width, true>(
        conv_weight, conv_states, valid_columns, query, key, value, z, publish)};
    const int total_tokens = x.ne[1] * x.ne[2];
    Tensor flat(x.data, x.device, DType::BF16, {InputRows, total_tokens});
    // Multi-sequence windows (B >= 2, M = B*W in 4..48) run a single Tensor Core MMA pass over
    // the weight matrix instead of B separate SIMT passes (e.g. 8x -> 1x at B=8, W=3).
    if (x.ne[2] >= 2) {
        const auto launch_mma = [&]<class Schedule>() {
            launch_fp8_a16_mma<Fp8ScheduleInstance<Schedule, InputRows>>(
                fp8_a16_operands<Scale>(flat, weight), output, Fp8GdnWindowMmaEpilogue<Width>{},
                stream);
        };
        if (total_tokens <= 16)
            return launch_mma.template operator()<Fp8A16MmaSchedule<32, 16, 128, 16, 8, 2, 2>>();
        if (total_tokens <= 24)
            return launch_mma.template operator()<Fp8A16MmaSchedule<32, 24, 128, 16, 8, 2, 2>>();
        if (total_tokens <= 32)
            return launch_mma.template operator()<Fp8A16MmaSchedule<32, 32, 128, 16, 8, 2, 2>>();
        return launch_mma.template operator()<Fp8A16MmaSchedule<32, 48, 128, 16, 16, 2, 2>>();
    }
    using Schedule =
        Fp8A16SimtSchedule<4, 2, 8, Width, 4, Fp8SimtActivationAccess::SharedPhase,
                           Fp8CodeCache::Default, 2, Fp8SimtBlockOrder::RowsContiguous, 2>;
    if constexpr (NINFER_TARGET_RTX5090 && InputRows == 2048 && (Width == 3 || Width == 4)) {
        using Direct =
            Fp8A16SimtSchedule<8, 1, 8, Width, 4, Fp8SimtActivationAccess::TokenPacked,
                               Fp8CodeCache::Default, 2, Fp8SimtBlockOrder::RowsContiguous, 2>;
        using Tile = std::conditional_t<Width == 3, Direct, Schedule>;
        launch_fp8_a16_simt<Fp8ScheduleInstance<Tile, InputRows, Width, true>>(
            fp8_a16_operands<Scale>(flat, weight), output, Fp8GdnWindowEpilogue<Width>{}, stream);
        return;
    }
    launch_fp8_a16_simt<Fp8ScheduleInstance<Schedule, InputRows>>(
        fp8_a16_operands<Scale>(flat, weight), output, Fp8GdnWindowEpilogue<Width>{}, stream);
}

template <int InputRows, class Scale, int ValueRows, class Publish>
void fp8_gdn_conv_window_dispatch(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                                  const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                                  Tensor& query, Tensor& key,
                                  Tensor& value, Tensor& z, Publish publish, cudaStream_t stream) {
    const auto launch = [&]<int Width>() {
        fp8_gdn_conv_window<InputRows, Scale, Width, ValueRows>(
            x, weight, conv_weight, conv_states, valid_columns, query, key, value, z, publish,
            stream);
    };
    switch (x.ne[1]) {
    case 2: launch.template operator()<2>(); return;
    case 3: launch.template operator()<3>(); return;
    case 4: launch.template operator()<4>(); return;
    case 5: launch.template operator()<5>(); return;
    case 6: launch.template operator()<6>(); return;
    default: throw std::invalid_argument("fp8 GDN fused window: unsupported width");
    }
}

// Snapshot form: the 5120 profile fuses B=1, W=1..8; the FP32-scale 2048/2560 profiles fuse
// B=1..8, W=1..6.
template <int InputRows, class Scale, int ValueRows = 6144>
void fp8_gdn_snapshot_fused(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                            const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                            const gdn_input::HistoryDestination& destination,
                            Tensor& query, Tensor& key, Tensor& value, Tensor& z,
                            cudaStream_t stream) {
    using Geometry = GdnConvGeometry<ValueRows>;
    if constexpr (InputRows == 2560 || InputRows == 2048) {
        if (x.ne[1] >= 2 && x.ne[1] <= 6 && x.ne[2] >= 1 && x.ne[2] <= 8) {
            fp8_gdn_conv_window_dispatch<InputRows, Scale, ValueRows>(
                x, weight, conv_weight, conv_states, valid_columns, query, key, value,
                z, make_snapshot_history_publish(destination, Geometry::channels), stream);
            return;
        }
        if (x.ne[1] == 1 && x.ne[2] > 1 && x.ne[2] <= 8) {
            fp8_gdn_snapshot_batch_one<InputRows, Scale, ValueRows>(
                x, weight, conv_weight, conv_states, valid_columns, destination, query, key, value,
                z, stream);
            return;
        }
    }
    if (x.ne[2] != 1 || x.ne[1] <= 0 || x.ne[1] > 8) {
        throw std::invalid_argument("fp8 GDN snapshot fused: unsupported B/W");
    }
    const auto publish = make_snapshot_history_publish(destination, Geometry::channels);
    if (x.ne[1] == 1) {
        using Schedule = Fp8A16GemvSchedule<8, 2, 8, 4, Fp8CodeCache::Default, 2, 2>;
        launch_fp8_a16_gemv<Fp8ScheduleInstance<Schedule, InputRows>>(
            fp8_a16_operands<Scale>(x, weight),
            make_gdn_conv_output<Geometry, 1>(conv_weight, conv_states, valid_columns, query, key,
                                              value, z, publish),
            Fp8GdnConvEpilogue<1, SnapshotHistoryPublish>{}, stream);
        return;
    }
    const auto launch_small = [&]<int Tokens>() {
        fp8_gdn_conv_small_t<InputRows, Scale, Tokens, ValueRows>(
            x, weight, conv_weight, conv_states, valid_columns, query, key, value, z, publish,
            stream);
    };
    switch (x.ne[1]) {
    case 2: launch_small.template operator()<2>(); return;
    case 3: launch_small.template operator()<3>(); return;
    case 4: launch_small.template operator()<4>(); return;
    case 5: launch_small.template operator()<5>(); return;
    case 6: launch_small.template operator()<6>(); return;
    case 7: launch_small.template operator()<7>(); return;
    case 8: launch_small.template operator()<8>(); return;
    default: throw std::invalid_argument("fp8 GDN snapshot fused: unsupported B/W");
    }
}

// Record form uses the same projection and convolution arithmetic as snapshot form.
template <int InputRows, class Scale, int ValueRows = 6144>
void fp8_gdn_record_fused(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                          const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                          Tensor& conv_record, Tensor& query,
                          Tensor& key, Tensor& value, Tensor& z, cudaStream_t stream) {
    using Geometry = GdnConvGeometry<ValueRows>;
    if constexpr (InputRows == 2560 || InputRows == 2048) {
        if (x.ne[1] >= 2 && x.ne[1] <= 6 && x.ne[2] >= 1 && x.ne[2] <= 8) {
            fp8_gdn_conv_window_dispatch<InputRows, Scale, ValueRows>(
                x, weight, conv_weight, conv_states, valid_columns, query, key, value, z,
                RecordColumnPublish{static_cast<__nv_bfloat16*>(conv_record.data),
                                    Geometry::channels, static_cast<std::int32_t>(x.ne[1])},
                stream);
            return;
        }
    }
    if (x.ne[2] != 1 || x.ne[1] < 2 || x.ne[1] > 8) {
        throw std::invalid_argument("fp8 GDN record fused: unsupported B/W");
    }
    auto* record            = static_cast<__nv_bfloat16*>(conv_record.data);
    const auto launch_small = [&]<int Tokens>() {
        fp8_gdn_conv_small_t<InputRows, Scale, Tokens, ValueRows>(
            x, weight, conv_weight, conv_states, valid_columns, query, key, value, z,
            RecordColumnPublish{record, Geometry::channels, Tokens}, stream);
    };
    switch (x.ne[1]) {
    case 2: launch_small.template operator()<2>(); return;
    case 3: launch_small.template operator()<3>(); return;
    case 4: launch_small.template operator()<4>(); return;
    case 5: launch_small.template operator()<5>(); return;
    case 6: launch_small.template operator()<6>(); return;
    case 7: launch_small.template operator()<7>(); return;
    case 8: launch_small.template operator()<8>(); return;
    default: throw std::invalid_argument("fp8 GDN record fused: unsupported B/W");
    }
}

} // namespace ninfer::ops::detail
