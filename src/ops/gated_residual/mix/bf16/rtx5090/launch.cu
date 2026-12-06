#include "ops/gated_residual/mix/bf16/launch.h"
#include "ops/common/host/launch.h"
#include "ops/gated_residual/mix/bf16/kernel/output.cuh"
#include "ops/gated_residual/mix/bf16/kernel/up_mma_mix.cuh"
#include "ops/gated_residual/mix/bf16/kernel/up_tma_mix.cuh"
#include "ops/linear/kernels/bf16/bf16_template_launch.cuh"
#include "ops/linear/kernels/bf16/bf16_split_k_launch.cuh"

#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail::hc::mix::bf16 {
namespace {
template <Kind Form, class Schedule>
using DownRows = std::conditional_t<Form == Kind::Block, Bf16RowTailSchedule<Schedule>, Schedule>;

template <int ResidualWidth, Kind Form, class Schedule>
using DownSchedule = DownRows<Form, Bf16ScheduleInstance<Schedule, ResidualWidth>>;

template <int Rows, int Tokens, int K, int MinBlocks>
using SplitSchedule =
    Bf16A16MmaSchedule<Rows, Tokens, K, 16, 8, 3, MinBlocks, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>;

// 1 row/CTA (260 CTAs for H=2048, 324 CTAs for H=2560) fills 100% of 188-SM PRO 6000 and
// 170-SM RTX 5090 in a single wave instead of 65 CTAs (35% SM utilization).
template <int ResidualWidth, int TokenBatch, int Capacity, bool Exact>
using DownSimtExact = Bf16ScheduleInstance<
    Bf16A16SimtSchedule<2, 2, 1, 8, 4, TokenBatch, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>,
    ResidualWidth, Capacity, Exact>;

template <int Width, int Rank, Kind Form, bool TriggerPdl>
void down(Operands o, Down schedule, Scratch scratch, cudaStream_t stream) {
    constexpr int ResidualWidth = Width * kStreams;
    const Bf16A16Operands p{static_cast<const __nv_bfloat16*>(o.normalized),
                            static_cast<const __nv_bfloat16*>(o.down),
                            Geometry{Width, Rank}.down_rows(Form), ResidualWidth, o.columns};
    const DownOutput<Rank, Form, TriggerPdl> output{static_cast<__nv_bfloat16*>(scratch.activation),
                                                    o.injection};
    const LinearIdentityEpilogue identity;
    const Bf16SplitKWorkspace partials{static_cast<float*>(scratch.partials.data),
                                       scratch.partials.bytes};
    switch (schedule) {
    case Down::Simt:
        if (o.columns == 1) {
            launch_bf16_a16_simt<DownSimtExact<ResidualWidth, 1, 1, true>>(p, output, identity,
                                                                           stream);
        } else if (o.columns == 2) {
            launch_bf16_a16_simt<DownSimtExact<ResidualWidth, 2, 2, true>>(p, output, identity,
                                                                           stream);
        } else if (o.columns == 3) {
            launch_bf16_a16_simt<DownSimtExact<ResidualWidth, 2, 3, true>>(p, output, identity,
                                                                           stream);
        } else {
            launch_bf16_a16_simt<DownSimtExact<ResidualWidth, 2, 0, false>>(p, output, identity,
                                                                            stream);
        }
        break;
    case Down::Split8x32:
        if (o.columns <= 16) {
            launch_bf16_a16_split_k_mma<
                DownSchedule<ResidualWidth, Form, SplitSchedule<16, 16, 64, 2>>, 8>(
                p, output, identity, partials, stream);
        } else if (o.columns <= 32) {
            launch_bf16_a16_split_k_mma<
                DownSchedule<ResidualWidth, Form, SplitSchedule<16, 32, 64, 2>>, 8>(
                p, output, identity, partials, stream);
        } else if (o.columns <= 48) {
            launch_bf16_a16_split_k_mma<
                DownSchedule<ResidualWidth, Form, SplitSchedule<16, 48, 64, 1>>, 8>(
                p, output, identity, partials, stream);
        } else if (o.columns <= 64) {
            launch_bf16_a16_split_k_mma<
                DownSchedule<ResidualWidth, Form, SplitSchedule<16, 64, 64, 1>>, 8>(
                p, output, identity, partials, stream);
        } else {
            launch_bf16_a16_split_k_mma<
                DownSchedule<ResidualWidth, Form, SplitSchedule<32, 32, 64, 1>>, 8>(
                p, output, identity, partials, stream);
        }
        break;
    case Down::TmaSplit2:
        launch_bf16_a16_tma_split_k_mma<
            DownSchedule<ResidualWidth, Form, Bf16A16TmaMmaSchedule<32, 64, 64, 16, 8, 4, 1>>, 2>(
            p, output, identity, partials, stream);
        break;
    case Down::TmaSplit4:
        launch_bf16_a16_tma_split_k_mma<
            DownSchedule<ResidualWidth, Form, Bf16A16TmaMmaSchedule<32, 64, 64, 16, 8, 4, 1>>, 4>(
            p, output, identity, partials, stream);
        break;
    case Down::Tma96Split4:
        launch_bf16_a16_tma_split_k_mma<
            DownSchedule<ResidualWidth, Form, Bf16A16TmaMmaSchedule<32, 96, 64, 16, 16, 3, 1>>, 4>(
            p, output, identity, partials, stream);
        break;
    case Down::Tma96Split8:
        launch_bf16_a16_tma_split_k_mma<
            DownSchedule<ResidualWidth, Form, Bf16A16TmaMmaSchedule<32, 96, 64, 16, 16, 3, 1>>, 8>(
            p, output, identity, partials, stream);
        break;
    default:
        throw std::logic_error("hc_mix: unsupported BF16 down schedule");
    }
}

template <int Width, int Rank, int Features, int Tokens, bool Dependent>
void folded_up(Operands o, Scratch scratch, cudaStream_t stream) {
    using S = FoldedUpSchedule<Features, Tokens>;
    if constexpr (Dependent) {
        if (o.columns <= std::int64_t(Tokens) * common::kCudaGridYLimit) {
            constexpr auto kernel = up_mma_mix_kernel<Width, Rank, Features, Tokens, true>;
            const int bytes       = common::prepare_shared<S::kSharedBytes, kernel, true>();
            const unsigned blocks = (Width / Features) * common::div_up(o.columns, Tokens);
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(blocks), dim3(S::kThreads), std::size_t(bytes), stream}, kernel, o,
                static_cast<const __nv_bfloat16*>(scratch.activation), 0));
            return;
        }
    }
    constexpr auto kernel = up_mma_mix_kernel<Width, Rank, Features, Tokens, false>;
    const int bytes       = common::prepare_shared<S::kSharedBytes, kernel, true>();
    common::for_each_token_slice(o.columns, Tokens, [&](int offset, int count) {
        const unsigned blocks = (Width / Features) * common::div_up(count, Tokens);
        // Named again here: MSVC cannot reach a constexpr local from inside this lambda (C2326).
        up_mma_mix_kernel<Width, Rank, Features, Tokens, false>
            <<<blocks, S::kThreads, bytes, stream>>>(
                o, static_cast<const __nv_bfloat16*>(scratch.activation), offset);
        CUDA_CHECK(cudaGetLastError());
    });
}

template <int Width, int Rank, int Features>
void tma_folded_up(Operands o, Scratch scratch, cudaStream_t stream) {
    constexpr int ResidualWidth = Width * kStreams;
    using S =
        Bf16ScheduleInstance<Bf16A16TmaMmaSchedule<kStreams * Features, 64, 64, 32, 16, 2, 1>,
                             Rank>;
    const Bf16A16Operands p{static_cast<const __nv_bfloat16*>(scratch.activation),
                            static_cast<const __nv_bfloat16*>(o.up), ResidualWidth, Rank,
                            o.columns};
    launch_bf16_a16_tma_mma<S, 1, LinearBf16Output, TmaMixEpilogue<Width>,
                            StripedTmaWeightAccess<Width, Rank>>(
        p, {static_cast<__nv_bfloat16*>(o.output), Width},
        {static_cast<const __nv_bfloat16*>(o.normalized)}, stream);
}

template <int ResidualWidth>
__global__ void injection_kernel(Operands o) {
    const auto token = std::int64_t(blockIdx.x / kStreams);
    const int stream = blockIdx.x % kStreams, lane = threadIdx.x & 31;
    const auto* x = static_cast<const __nv_bfloat16*>(o.normalized) + token * ResidualWidth;
    const auto* w = static_cast<const __nv_bfloat16*>(o.separate_injection) + stream * ResidualWidth;
    float sum     = 0.F;
    for (int k = threadIdx.x; k < ResidualWidth; k += 256)
        sum = fmaf(__bfloat162float(x[k]), __bfloat162float(w[k]), sum);
    for (int delta = 16; delta; delta >>= 1) sum += __shfl_down_sync(0xffffffffU, sum, delta);
    __shared__ float partial[8];
    if (lane == 0) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.F;
#pragma unroll
        for (int warp = 0; warp < 8; ++warp) total += partial[warp];
        o.injection[token * kStreams + stream] = 2.F * common::sigmoid(total * 0.25F);
    }
}

template <int Width, int Rank>
void launch_geometry(Kind kind, Operands o, Plan p, Scratch scratch, cudaStream_t stream) {
    const bool pdl_pair = (p.up == Up::Folded16x16 || p.up == Up::Folded32x32) &&
                          (p.down == Down::Simt || p.down == Down::Split8x32) && o.columns <= 64;
    if (pdl_pair) {
        if (kind == Kind::Block)
            down<Width, Rank, Kind::Block, true>(o, p.down, scratch, stream);
        else
            down<Width, Rank, Kind::Final, true>(o, p.down, scratch, stream);
    } else {
        if (kind == Kind::Block)
            down<Width, Rank, Kind::Block, false>(o, p.down, scratch, stream);
        else
            down<Width, Rank, Kind::Final, false>(o, p.down, scratch, stream);
    }
    switch (p.up) {
    case Up::Folded16x16:
        // Features=8 yields 256 CTAs (H=2048) / 320 CTAs (H=2560), saturating 188-SM PRO 6000
        // and 170-SM RTX 5090 in 1 wave instead of 128 CTAs (68% utilization).
        if (pdl_pair)
            folded_up<Width, Rank, 8, 16, true>(o, scratch, stream);
        else
            folded_up<Width, Rank, 8, 16, false>(o, scratch, stream);
        break;
    case Up::Folded32x32:
        if (o.columns <= 32) {
            if (pdl_pair)
                folded_up<Width, Rank, 8, 32, true>(o, scratch, stream);
            else
                folded_up<Width, Rank, 8, 32, false>(o, scratch, stream);
        } else if (o.columns <= 48) {
            if (pdl_pair)
                folded_up<Width, Rank, 8, 48, true>(o, scratch, stream);
            else
                folded_up<Width, Rank, 8, 48, false>(o, scratch, stream);
        } else {
            if (pdl_pair)
                folded_up<Width, Rank, 32, 32, true>(o, scratch, stream);
            else
                folded_up<Width, Rank, 32, 32, false>(o, scratch, stream);
        }
        break;
    case Up::TmaFolded16x64:
        tma_folded_up<Width, Rank, 16>(o, scratch, stream);
        break;
    case Up::TmaFolded32x64:
        tma_folded_up<Width, Rank, 32>(o, scratch, stream);
        break;
    default:
        throw std::logic_error("hc_mix: unsupported BF16 up schedule");
    }
    // Independent of up's output; launching after up keeps the down->up PDL pair contiguous.
    if (o.separate_injection) {
        injection_kernel<Width * kStreams>
            <<<unsigned(o.columns * kStreams), 256, 0, stream>>>(o);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace

void launch(Kind kind, Operands o, Plan p, Scratch scratch, CudaExecutionView execution) {
    if (o.geometry == kH2560)
        launch_geometry<kH2560.width, kH2560.rank>(kind, o, p, scratch, execution.stream());
    else if (o.geometry == kH2048)
        launch_geometry<kH2048.width, kH2048.rank>(kind, o, p, scratch, execution.stream());
    else
        throw std::invalid_argument("hc_mix: unsupported geometry");
}
} // namespace ninfer::ops::detail::hc::mix::bf16
