#include "ops/gated_residual/mix/fp8/kernel/output.cuh"
#include "ops/gated_residual/mix/fp8/kernel/input.cuh"
#include "vector.cuh"
#include "ops/linear/kernels/fp8/fp8_template_launch.cuh"
#include "ops/common/host/operands.h"
#include "small.cuh"

#include <stdexcept>

namespace ninfer::ops::detail::hc::mix::fp8 {
inline constexpr int kRtx5090SmCount    = 170;
inline constexpr int kRtxPro6000SmCount = 188;
inline constexpr int kMaxSingleWave     = kRtxPro6000SmCount;
inline constexpr int kMaxDoubleWave     = 2 * kRtxPro6000SmCount;

template <int WaveCtas>
using DownThin = Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<32, 32, 128, 1, 2, 3, 2>, WaveCtas, 16, 1>;
template <int WaveCtas>
using DownMedium =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<64, 64, 128, 2, 2, 3, 1>, WaveCtas, 8, 2>;
template <int WaveCtas>
using DownWide =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>, WaveCtas, 8, 2>;

using UpThin = Fp8A8MmaSchedule<64, 32, 128, 2, 2, 2, 4, Cache::cg, Cache::cg,
                                Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>;
template <int Rank>
using UpMedium =
    Fp8ScheduleInstance<Fp8A8MmaSchedule<64, 64, 64, 2, 2, 2, 4, Cache::cg, Cache::cg,
                                         Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>,
                        Rank>;
template <int Rank>
using UpWide =
    Fp8ScheduleInstance<Fp8A8MmaSchedule<128, 64, 64, 2, 2, 2, 3, Cache::cg, Cache::cg,
                                         Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>,
                        Rank>;
template <int Rank>
using UpWideRows =
    Fp8ScheduleInstance<Fp8A8MmaSchedule<64, 128, 64, 2, 4, 2, 2, Cache::cg, Cache::cg,
                                         Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>,
                        Rank>;

int up_token_tile(UpSchedule up) {
    return up == UpSchedule::WideTokens ? 128 : 64;
}

Plan plan(LinearPolicy down, LinearPolicy up, int m) {
    const auto down_schedule = m <= kDownVectorColumns ? DownSchedule::SplitVector
                               : !allows_a8(down)      ? DownSchedule::Vector
                               : m <= kSmallColumns    ? DownSchedule::A8Segmented
                               : m <= 64               ? DownSchedule::A8Thin
                               : m <= 320              ? DownSchedule::A8Medium
                                                       : DownSchedule::A8Wide;
    const bool grouped =
        allows_a8(up) && m >= 3 && m <= kSmallColumns && down_schedule != DownSchedule::Vector;
    const auto encoding = grouped                    ? UpEncoding::Group
                          : allows_a8(up) && m >= 33 ? UpEncoding::Row
                                                     : UpEncoding::None;
    return {down_schedule, encoding,
            m <= 64     ? UpSchedule::Thin
            : m <= 128  ? UpSchedule::Medium
            : m <= 1024 ? UpSchedule::WideRows
                        : UpSchedule::WideTokens,
            down_schedule == DownSchedule::A8Segmented ? (m <= 16 ? 16 : 32) : 0};
}

int encoded_columns(int m, int tile) {
    const auto rounded = common::round_up(std::int64_t(m), std::int64_t(tile));
    // The generic MMA tail remains available when a rounded int32 extent is
    // unrepresentable. Ordinary allocations use complete private tiles.
    return rounded <= std::numeric_limits<int>::max() ? int(rounded) : m;
}

Layout layout(Geometry g, int m, Plan p, bool injection) {
    const int total = g.total();
    LayoutBuilder b;
    LayoutRegion u;
    if (!p.grouped_up())
        u = b.add(common::operand::bytes(std::uint64_t(g.rank) * m, 2, "hc_mix"), 256, "HC u");
    LayoutRegion codes, scales, partials;
    if (p.down_a8() || p.up_a8()) {
        const int up_columns =
            p.up_a8() && !p.grouped_up() ? encoded_columns(m, up_token_tile(p.up)) : m;
        const auto code_bytes =
            std::max(p.down_a8() ? fp8_a8_checked_bytes(m, total) : std::size_t(0),
                     p.up_a8() ? fp8_a8_checked_bytes(up_columns, g.rank) : std::size_t(0));
        codes                  = b.add(code_bytes, 256, "HC A8 codes");
        const auto scale_bytes = p.down == DownSchedule::A8Segmented
                                     ? std::size_t(down_control_elements(m, injection) +
                                                   (p.grouped_up() ? m * g.rank / kUpGroup : 0)) *
                                           sizeof(float)
                                 : p.grouped_up()
                                     ? std::size_t(m * g.rank / kUpGroup) * sizeof(float)
                                     : fp8_a8_checked_bytes(std::max(m, up_columns), 4);
        scales                 = b.add(scale_bytes, 256, "HC A8 scales");
    }
    if (p.down == DownSchedule::SplitVector) {
        partials =
            b.add(common::operand::bytes(std::uint64_t(kDownPartitions) * m * (g.rank + kStreams),
                                         sizeof(float), "hc_mix"),
                  256, "HC down partials");
    } else if (p.down_a8()) {
        // Host capacity queries are device-independent; reserve the 188-SM PRO 6000 wave ceiling so
        // both 170-SM RTX 5090 and 188-SM RTX PRO 6000 split-K launches fit with identical layout.
        const auto bytes =
            p.down == DownSchedule::A8Segmented
                ? (std::size_t(g.rank) * kDownPartitions * p.down_columns * sizeof(float))
            : p.down == DownSchedule::A8Thin   ? DownThin<kMaxDoubleWave>::kPartialBytes
            : p.down == DownSchedule::A8Medium ? DownMedium<kMaxDoubleWave>::kPartialBytes
                                               : DownWide<kMaxSingleWave>::kPartialBytes;
        partials = b.add(bytes, 256, "HC down partials");
    }
    return {u, codes, scales, partials, b.finish(1)};
}

namespace {
template <int Width, int Rank>
void launch_geometry(Weights w, const Tensor& z, Tensor& out, Tensor* j, Scratch s, Plan p,
                     CudaExecutionView e) {
    constexpr int Total = Width * kStreams;
    const auto stream   = e.stream();
    const int m         = z.ne[2];
    const Tensor input(z.data, z.device, DType::BF16, {Total, m});
    const LinearBf16Output down{s.u, Rank};
    bool up_encoded = false;
    if (j && p.down == DownSchedule::Vector) {
        injection<Total><<<dim3(m, 4), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(z.data),
            static_cast<const __nv_bfloat16*>(w.injection->qdata), static_cast<float*>(j->data), m);
        CUDA_CHECK(cudaGetLastError());
    }
    if (p.down == DownSchedule::SplitVector) {
        const auto submit = [&]<int Columns>() {
            constexpr int Rows = VectorDownSchedule<Columns>::kRows;
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(Rank / (4 * Rows) + (j ? 1 : 0), 1, kDownPartitions), dim3(128), 0, stream},
                down_vector<Width, Rank, Columns>, static_cast<const __nv_bfloat16*>(z.data),
                static_cast<const std::uint8_t*>(w.down.weight.qdata),
                j ? static_cast<const __nv_bfloat16*>(w.injection->qdata) : nullptr,
                s.encoded.partials, m));
        };
        if (m == 1)
            submit.template operator()<1>();
        else if (m == 2)
            submit.template operator()<2>();
        else
            submit.template operator()<4>();
        CUDA_CHECK(cudaGetLastError());
        const auto finish = [&]<bool Encoded, bool Injection>() {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(Rank / kUpGroup, m), dim3(kUpGroup), 0, stream},
                finish_small_down<Rank, false, Encoded, Injection>, s.encoded.partials,
                static_cast<const __nv_bfloat16*>(w.down.weight.scales),
                static_cast<const float*>(nullptr), s.u, s.encoded.codes, s.encoded.scales,
                j ? static_cast<float*>(j->data) : nullptr, m));
        };
        if (p.grouped_up()) {
            if (j)
                finish.template operator()<true, true>();
            else
                finish.template operator()<true, false>();
        } else {
            if (j)
                finish.template operator()<false, true>();
            else
                finish.template operator()<false, false>();
        }
        CUDA_CHECK(cudaGetLastError());
    } else if (p.down == DownSchedule::A8Segmented) {
        const auto encode = [&]<bool Injection>() {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(m, kDownPartitions), dim3(kSegmentThreads), 0, stream},
                encode_segments<Total, Injection>, static_cast<const __nv_bfloat16*>(z.data),
                j ? static_cast<const __nv_bfloat16*>(w.injection->qdata) : nullptr,
                s.encoded.codes, s.encoded.scales, m));
        };
        if (j)
            encode.template operator()<true>();
        else
            encode.template operator()<false>();
        const auto submit = [&]<int Columns>() {
            using D = SmallDownSchedule<Rank, Columns>;
            const Fp8TmaDescriptors maps{
                fp8_tma_map(s.encoded.codes, m, Total, D::kBlockTokens, D::kBlockK),
                fp8_tma_map(static_cast<const std::uint8_t*>(w.down.weight.qdata), Rank, Total,
                            D::kBlockRows, D::kBlockK)};
            constexpr auto kernel = down_small<Width, Rank, Columns>;
            const int bytes       = common::prepare_shared<D::kSharedBytes, kernel, true>();
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(Rank / D::kBlockRows * kDownPartitions), dim3(D::kThreads),
                 std::size_t(bytes), stream},
                kernel, maps, s.encoded.partials));
            const auto finish = [&]<bool Encoded, bool Injection>() {
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(Rank / kUpGroup, m), dim3(kUpGroup), 0, stream},
                    finish_small_down<Rank, true, Encoded, Injection, Columns>, s.encoded.partials,
                    static_cast<const __nv_bfloat16*>(w.down.weight.scales), s.encoded.scales, s.u,
                    s.encoded.codes, s.encoded.scales + down_control_elements(m, Injection),
                    j ? static_cast<float*>(j->data) : nullptr, m));
            };
            if (p.grouped_up()) {
                if (j)
                    finish.template operator()<true, true>();
                else
                    finish.template operator()<true, false>();
            } else {
                if (j)
                    finish.template operator()<false, true>();
                else
                    finish.template operator()<false, false>();
            }
            CUDA_CHECK(cudaGetLastError());
        };
        if (p.down_columns == 16)
            submit.template operator()<16>();
        else
            submit.template operator()<32>();
    } else if (p.down_a8()) {
        if (j) {
            const auto encode = [&]<int Threads>() {
                encode_injection<Total, Threads><<<m, Threads, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(z.data),
                    static_cast<const __nv_bfloat16*>(w.injection->qdata), s.encoded.codes,
                    s.encoded.scales, static_cast<float*>(j->data));
            };
            if (m <= 128)
                encode.template operator()<1024>();
            else
                encode.template operator()<256>();
            CUDA_CHECK(cudaGetLastError());
        } else {
            launch_fp8_a8_quantize(input, w.down.weight, s.encoded, stream);
        }
        const auto a       = fp8_a8_operands(w.down.weight, s.encoded, m);
        const bool pro6000 = e.multiprocessor_count() >= kRtxPro6000SmCount;
        const bool fuse_up = p.up_a8() && !p.grouped_up();
        const int up_cols  = fuse_up ? encoded_columns(m, up_token_tile(p.up)) : 0;
        const auto submit  = [&]<class Schedule>() {
            if (fuse_up && try_launch_split_k_down_and_encode_up<Schedule, Rank>(
                               a, down, s.encoded, up_cols, stream)) {
                up_encoded = true;
                return;
            }
            launch_fp8_a8_tma_mma<Schedule>(a, down, DownEpilogue{}, stream, s.encoded.partials);
        };
        if (p.down == DownSchedule::A8Thin) {
            if (pro6000)
                submit.template operator()<DownThin<2 * kRtxPro6000SmCount>>();
            else
                submit.template operator()<DownThin<2 * kRtx5090SmCount>>();
        } else if (p.down == DownSchedule::A8Medium) {
            if (pro6000)
                submit.template operator()<DownMedium<2 * kRtxPro6000SmCount>>();
            else
                submit.template operator()<DownMedium<2 * kRtx5090SmCount>>();
        } else {
            if (pro6000)
                submit.template operator()<DownWide<kRtxPro6000SmCount>>();
            else
                submit.template operator()<DownWide<kRtx5090SmCount>>();
        }
    } else {
        const auto a = fp8_a16_operands(input, w.down.weight);
        launch_fp8_a16_simt<
            Fp8A16SimtSchedule<4, 1, 8, 4, 4, Fp8SimtActivationAccess::TokenPacked,
                               Fp8CodeCache::Default, 2, Fp8SimtBlockOrder::RowsContiguous, 2>>(
            a, down, DownEpilogue{}, stream);
    }
    if (p.grouped_up()) {
        const int control =
            p.down == DownSchedule::A8Segmented ? down_control_elements(m, j != nullptr) : 0;
        const UpOutput output{static_cast<const __nv_bfloat16*>(z.data),
                              static_cast<__nv_bfloat16*>(out.data), m};
        const auto submit = [&]<int Tokens>() {
            using S               = GroupedUpSchedule<Rank, Tokens>;
            constexpr auto kernel = grouped_up_kernel<Width, Rank, Tokens>;
            const int bytes       = common::prepare_shared<S::kSharedBytes, kernel>();
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(Total / S::kBlockRows), dim3(S::kThreads), std::size_t(bytes), stream},
                kernel, s.encoded.codes, s.encoded.scales + control,
                static_cast<const std::uint8_t*>(w.up.weight.qdata),
                static_cast<const __nv_bfloat16*>(w.up.weight.scales), output));
        };
        if (m <= 16)
            submit.template operator()<16>();
        else
            submit.template operator()<32>();
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const Tensor u(s.u, z.device, DType::BF16, {Rank, m});
    const UpOutput output{static_cast<const __nv_bfloat16*>(z.data),
                          static_cast<__nv_bfloat16*>(out.data), m};
    if (p.up_a8()) {
        const int columns = encoded_columns(m, up_token_tile(p.up));
        if (!up_encoded) {
            encode_up<Rank><<<columns, 256, 0, stream>>>(s.u, s.encoded.codes, s.encoded.scales, m);
            CUDA_CHECK(cudaGetLastError());
        }
        const auto a      = fp8_a8_operands(w.up.weight, s.encoded, columns);
        const auto submit = [&]<class Schedule>() {
            launch_fp8_a8_mma<Schedule>(a, output, A8UpEpilogue<Width>{}, stream,
                                        StreamRows<Width, Schedule::kBlockRows / 4>{});
        };
        if (p.up == UpSchedule::Thin)
            submit.template operator()<UpThin>();
        else if (p.up == UpSchedule::Medium)
            submit.template operator()<UpMedium<Rank>>();
        else if (p.up == UpSchedule::WideRows)
            submit.template operator()<UpWideRows<Rank>>();
        else
            submit.template operator()<UpWide<Rank>>();
    } else {
        const auto a = fp8_a16_operands(u, w.up.weight);
        if (m <= kDownVectorColumns) {
            const auto submit = [&]<int Columns>() {
                CUDA_CHECK(pdl::launch_dependent({dim3(Width / 4), dim3(128), 0, stream},
                                                 up_vector<Width, Rank, Columns>, a, output));
            };
            if (m == 1)
                submit.template operator()<1>();
            else if (m == 2)
                submit.template operator()<2>();
            else
                submit.template operator()<4>();
            CUDA_CHECK(cudaGetLastError());
        } else if (m >= 17 && m <= 32) {
            using Up = Fp8ScheduleInstance<Fp8A16MmaSchedule<64, 32, 64, 16, 16, 2, 2>, Rank>;
            launch_fp8_a16_mma<Up>(a, output, A16UpEpilogue<Width>{}, stream,
                                   StreamRows<Width, 16>{});
        } else {
            using Up = Fp8A16MmaSchedule<64, 16, 64, 16, 8, 2, 2>;
            launch_fp8_a16_mma<Up>(a, output, A16UpEpilogue<Width>{}, stream,
                                   StreamRows<Width, 16>{});
        }
    }
}
} // namespace

void launch(Geometry g, Weights w, const Tensor& z, Tensor& out, Tensor* j, Scratch s, Plan p,
            CudaExecutionView e) {
    if (g == kH5120)
        launch_geometry<kH5120.width, kH5120.rank>(w, z, out, j, s, p, e);
    else if (g == kH2048)
        launch_geometry<kH2048.width, kH2048.rank>(w, z, out, j, s, p, e);
    else
        throw std::invalid_argument("hc_mix FP8: unsupported geometry");
}
} // namespace ninfer::ops::detail::hc::mix::fp8
