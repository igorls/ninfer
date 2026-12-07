#include "core/pdl.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/quant/fp8.cuh"
#include "ops/gated_residual/kernel/combine.cuh"
#include "ops/gated_residual/mix/fp8/kernel/input.cuh"
#include "ops/gated_residual/mix/fp8/kernel/output.cuh"
#include "ops/gated_residual/mix/fp8/operands.h"
#include "ops/gated_residual/mix/fp8/rtx5090/small.cuh"
#include "ops/linear/kernels/fp8/fp8_template_launch.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace ninfer::ops::detail::hc::mix::fp8 {
namespace {

inline constexpr int kWidth            = kH2048.width;
inline constexpr int kRank             = kH2048.rank;
inline constexpr int kTotal            = kWidth * kStreams;
inline constexpr int kRtx5090Sm        = 170;
inline constexpr int kRtxPro6000Sm     = 188;

template <int WaveCtas>
using FusedDownThin =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<32, 32, 128, 1, 2, 3, 2>, WaveCtas, 16, 1>;
template <int WaveCtas>
using FusedDownMedium =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<64, 64, 128, 2, 2, 3, 1>, WaveCtas, 8, 2>;
template <int WaveCtas>
using FusedDownWide =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>, WaveCtas, 8, 2>;

using FusedUpThin = Fp8A8MmaSchedule<32, 64, 128, 1, 4, 2, 4, Cache::cg, Cache::cg,
                                     Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>;
using FusedUpMedium =
    Fp8ScheduleInstance<Fp8A8MmaSchedule<64, 64, 64, 2, 2, 2, 4, Cache::cg, Cache::cg,
                                         Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>,
                        kRank>;
using FusedUpWide =
    Fp8ScheduleInstance<Fp8A8MmaSchedule<128, 64, 64, 2, 2, 2, 3, Cache::cg, Cache::cg,
                                         Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>,
                        kRank>;
using FusedUpWideRows =
    Fp8ScheduleInstance<Fp8A8MmaSchedule<64, 128, 64, 2, 4, 2, 2, Cache::cg, Cache::cg,
                                         Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>,
                        kRank>;

struct FusedUpOutput {
    const __nv_bfloat16* updated;
    const __nv_bfloat16* norm_weight;
    const float* inv_rms;
    __nv_bfloat16* x;
    int columns;
};

// Reconstructs normalized stream elements on the fly from BF16 updated_residual,
// stream inv_rms, and offset norm_weight, avoiding global normalized traffic.
struct FusedA8UpEpilogue {
    struct GateInput {
        float2 normalized;
        float2 weight_scale;
    };

    template <class S>
    static constexpr int kSharedBytes = S::kBlockRows * S::kBlockTokens * 4;

    template <int Tokens>
    __device__ static int at(int r, int t) {
        return ((r / 8) * (Tokens / 8) + t / 8) * 64 + (t % 8) * 8 + r % 8;
    }

    template <class S, bool GuardGates, class A, class LoadGateInput>
    __device__ __forceinline__ static void finish(FusedUpOutput o, unsigned char* storage,
                                                  A& values, int first, int token0,
                                                  LoadGateInput load) {
        constexpr int Rows = S::kBlockRows, Tokens = S::kBlockTokens, F = Rows / 4;
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        const int wr = warp % S::kWarpsRows, wt = warp / S::kWarpsRows;
        auto* c          = reinterpret_cast<float*>(storage);
        const auto store = [&](int r, int t, int token, float x, float y) {
            if (!GuardGates || token < o.columns) {
                const auto gate = load(r, t, token);
                *reinterpret_cast<float2*>(c + at<Tokens>(r, t)) =
                    make_float2(common::sigmoid(x * gate.weight_scale.x) * gate.normalized.x,
                                common::sigmoid(y * gate.weight_scale.y) * gate.normalized.y);
            }
        };
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int t     = wt * S::kWarpTokens + mt * 16 + (lane >> 2);
            const int token = GuardGates ? token0 + t : min(token0 + t, o.columns - 1);
            const int next  = GuardGates ? token0 + t + 8 : min(token0 + t + 8, o.columns - 1);
#pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr) {
                const int r   = wr * S::kWarpRows + mr * 8 + 2 * (lane & 3);
                const auto& v = values[mt][mr];
                store(r, t, token, v[0], v[1]);
                store(r, t + 8, next, v[2], v[3]);
            }
        }
        __syncthreads();
        for (int tile = warp; tile < Tokens / 8 * (F / 8); tile += S::kThreads / 32) {
            const int t = tile / (F / 8) * 8 + (lane >> 2),
                      d = tile % (F / 8) * 8 + 2 * (lane & 3);
            if (token0 + t < o.columns) {
                float2 sum{0, 0};
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const auto x = *reinterpret_cast<const float2*>(c + at<Tokens>(s * F + d, t));
                    sum.x += x.x;
                    sum.y += x.y;
                }
                *reinterpret_cast<__nv_bfloat162*>(o.x + std::int64_t(token0 + t) * kWidth +
                                                   first / 4 + d) =
                    __floats2bfloat162_rn(sum.x * .25F, sum.y * .25F);
            }
        }
    }

    template <class S, bool Full, class A>
    __device__ void finish_tile(FusedUpOutput o, unsigned char* storage, A& values, int first,
                                int token0, int, int) const {
        const auto load = [&](int row, int, int token) {
            constexpr int Features = S::kBlockRows / 4;
            const int stream = row / Features, d = first / 4 + row % Features;
            const float2 u = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                o.updated + std::int64_t(token) * kTotal + stream * kWidth + d));
            const float2 w = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(o.norm_weight + stream * kWidth + d));
            const float inv = o.inv_rms[token * kStreams + stream];
            return GateInput{make_float2(u.x * inv * (1.F + w.x), u.y * inv * (1.F + w.y)),
                             make_float2(1.F, 1.F)};
        };
        finish<S, false>(o, storage, values, first, token0, load);
    }
};

// Regime A (M <= 4) Kernel 1: exact BF16 combine + stream inv_rms without materializing z.
// 4*M CTAs x 256 threads = 1 uint4 (8 BF16) per thread.
template <bool Unit>
__global__ __launch_bounds__(256) void combine_norm_inv_kernel(Operands o, float* inv_rms) {
    constexpr int kVectors = kWidth / 8; // 256
    const int row          = static_cast<int>(blockIdx.x);
    const int m            = row / kStreams;
    const int d            = static_cast<int>(threadIdx.x);

    const uint4 h_bits = static_cast<const uint4*>(o.input)[row * kVectors + d];
    const uint4 y_bits = static_cast<const uint4*>(o.block)[m * kVectors + d];
    auto val           = common::load_vec<common::Bf16x8Pack>(&h_bits);
    const auto blk     = common::load_vec<common::Bf16x8Pack>(&y_bits);
    const float j      = Unit ? 1.0F : o.injection[row];

    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        val.pair[i] = hc::update<Unit ? Form::AddNorm : Form::CombineNorm>(val.pair[i], blk.pair[i], j);
        const float2 x = __bfloat1622float2(val.pair[i]);
        sum            = fmaf(x.x, x.x, sum);
        sum            = fmaf(x.y, x.y, sum);
    }
    static_cast<uint4*>(o.residual)[row * kVectors + d] = common::load_vec<uint4>(&val);

    __shared__ float warp_sums[8];
    const float total = common::block_reduce_sum<256>(sum, warp_sums);
    if (d == 0) {
        inv_rms[row] = rsqrtf(total * (1.0F / float(kWidth)) + o.epsilon);
        pdl::trigger_dependents();
    }
}

// Regime A (M <= 4) Kernel 2: single-pass fused down projection + SiLU + optional BF16 injection.
// 256 CTAs (1 CTA per rank row) + 4 CTAs (when Inject) = 260 CTAs -> full wave saturation on
// both 188-SM RTX PRO 6000 and 170-SM RTX 5090 with zero K-split partials or finish launch.
template <int Columns, bool Inject>
__global__ __launch_bounds__(128, 4) void fused_down_silu_inject_kernel(
    const __nv_bfloat16* __restrict__ updated, const __nv_bfloat16* __restrict__ norm_weight,
    const float* __restrict__ inv_rms, const std::uint8_t* __restrict__ down_codes,
    const __nv_bfloat16* __restrict__ down_scales, const __nv_bfloat16* __restrict__ inj_weight,
    __nv_bfloat16* __restrict__ u_out, float* __restrict__ next_inj, int columns) {
    constexpr int kThreads = 128;
    constexpr int kWarps   = 4;
    constexpr int kStepK   = kThreads * 8; // 1024 elements per step -> 8 steps for K=8192
    constexpr int kSteps   = kTotal / kStepK;
    static_assert(kSteps == 8 && (kWidth % kStepK) == 0);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bid  = static_cast<int>(blockIdx.x);

    if constexpr (Inject) {
        if (bid >= kRank) {
            const int inj_s = bid - kRank;
            const auto* w_row = inj_weight + std::int64_t(inj_s) * kTotal;
            uint4 w_next      = common::load_ldg<uint4>(w_row + tid * 8);
            uint4 nw_next     = common::load_ldg<uint4>(norm_weight + tid * 8);
            pdl::wait_for_dependencies();

            float s_inv[Columns][kStreams];
#pragma unroll
            for (int t = 0; t < Columns; ++t) {
                const int src = t < columns ? t : 0;
#pragma unroll
                for (int s = 0; s < kStreams; ++s) s_inv[t][s] = inv_rms[src * kStreams + s];
            }

            float acc[Columns]{};
#pragma unroll
            for (int step = 0; step < kSteps; ++step) {
                const uint4 w_bits  = w_next;
                const uint4 nw_bits = nw_next;
                if (step + 1 < kSteps) {
                    const int nk = (step + 1) * kStepK + tid * 8;
                    w_next       = common::load_ldg<uint4>(w_row + nk);
                    nw_next      = common::load_ldg<uint4>(norm_weight + nk);
                }
                const int k_off  = step * kStepK + tid * 8;
                const int stream = step >> 1;
                const auto w_pk  = common::load_vec<common::Bf16x8Pack>(&w_bits);
                const auto nw_pk = common::load_vec<common::Bf16x8Pack>(&nw_bits);
                float2 wf[4], nwf[4];
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    wf[p]    = __bfloat1622float2(w_pk.pair[p]);
                    const float2 g = __bfloat1622float2(nw_pk.pair[p]);
                    nwf[p]   = make_float2(1.0F + g.x, 1.0F + g.y);
                }
#pragma unroll
                for (int t = 0; t < Columns; ++t) {
                    if (t < columns) {
                        const uint4 u_bits = common::load_vec<uint4>(
                            updated + std::int64_t(t) * kTotal + k_off);
                        const auto u_pk = common::load_vec<common::Bf16x8Pack>(&u_bits);
                        const float inv = s_inv[t][stream];
                        float local     = 0.0F;
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const float2 uv = __bfloat1622float2(u_pk.pair[p]);
                            local = fmaf(uv.x * nwf[p].x, wf[p].x, local);
                            local = fmaf(uv.y * nwf[p].y, wf[p].y, local);
                        }
                        acc[t] = fmaf(local, inv, acc[t]);
                    }
                }
            }
            __shared__ float warp_red[Columns][kWarps];
#pragma unroll
            for (int t = 0; t < Columns; ++t) {
                const float v = common::warp_sum(acc[t]);
                if (lane == 0) warp_red[t][warp] = v;
            }
            __syncthreads();
            if (warp == 0 && lane < Columns) {
                float total = warp_red[lane][0] + warp_red[lane][1] + warp_red[lane][2] +
                              warp_red[lane][3];
                if (lane < columns) next_inj[lane * kStreams + inj_s] = 2.0F * common::sigmoid(total * 0.25F);
            }
            if (tid == 0) pdl::trigger_dependents();
            return;
        }
    }

    const int row       = bid;
    const auto* w_row   = down_codes + std::int64_t(row) * kTotal;
    const float r_scale = __bfloat162float(down_scales[row]);
    // Pre-fetch step 0 weights and norm gains before waiting for combine_norm_inv_kernel.
    uint2 c_next  = common::load_ldg<uint2>(w_row + tid * 8);
    uint4 nw_next = common::load_ldg<uint4>(norm_weight + tid * 8);
    pdl::wait_for_dependencies();

    float s_inv[Columns][kStreams];
#pragma unroll
    for (int t = 0; t < Columns; ++t) {
        const int src = t < columns ? t : 0;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) s_inv[t][s] = inv_rms[src * kStreams + s];
    }

    float acc[Columns]{};
#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
        const uint2 c_bits  = c_next;
        const uint4 nw_bits = nw_next;
        if (step + 1 < kSteps) {
            const int nk = (step + 1) * kStepK + tid * 8;
            c_next       = common::load_ldg<uint2>(w_row + nk);
            nw_next      = common::load_ldg<uint4>(norm_weight + nk);
        }
        const int k_off  = step * kStepK + tid * 8;
        const int stream = step >> 1;
        const auto nw_pk = common::load_vec<common::Bf16x8Pack>(&nw_bits);

        const unsigned c_words[2]{c_bits.x, c_bits.y};
        float2 wf[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const unsigned packed = (c_words[p >> 1] >> ((p & 1) * 16)) & 0xffffu;
            const unsigned bf16x2 = common::fp8_e4m3x2_to_bf16x2_bits(packed);
            const float2 w        = common::bf16x2_bits_to_float2(bf16x2);
            const float2 g        = __bfloat1622float2(nw_pk.pair[p]);
            // Fold (1 + norm_weight) into the weight once and reuse across all Columns tokens.
            wf[p] = make_float2(w.x * (1.0F + g.x), w.y * (1.0F + g.y));
        }

#pragma unroll
        for (int t = 0; t < Columns; ++t) {
            if (t < columns) {
                const uint4 u_bits =
                    common::load_vec<uint4>(updated + std::int64_t(t) * kTotal + k_off);
                const auto u_pk = common::load_vec<common::Bf16x8Pack>(&u_bits);
                const float inv = s_inv[t][stream];
                float local     = 0.0F;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 uv = __bfloat1622float2(u_pk.pair[p]);
                    local           = fmaf(uv.x, wf[p].x, local);
                    local           = fmaf(uv.y, wf[p].y, local);
                }
                acc[t] = fmaf(local, inv, acc[t]);
            }
        }
    }

    __shared__ float warp_red[Columns][kWarps];
#pragma unroll
    for (int t = 0; t < Columns; ++t) {
        const float v = common::warp_sum(acc[t]);
        if (lane == 0) warp_red[t][warp] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < Columns) {
        const float total =
            warp_red[lane][0] + warp_red[lane][1] + warp_red[lane][2] + warp_red[lane][3];
        if (lane < columns) {
            u_out[lane * kRank + row] = __float2bfloat16_rn(common::silu(total * r_scale * 0.25F));
        }
    }
    if (tid == 0) pdl::trigger_dependents();
}

// Regime A (M <= 4) Kernel 3: fused up projection reconstructing z on the fly.
// 512 CTAs (Width/4) x 128 threads: 1 warp owns 1 feature across all 4 streams.
template <int Columns>
__global__ __launch_bounds__(128, 2) void fused_up_vector_kernel(
    const __nv_bfloat16* __restrict__ u_in, const std::uint8_t* __restrict__ up_codes,
    const __nv_bfloat16* __restrict__ up_scales, FusedUpOutput output) {
    constexpr int Group = 8, Values = 8, Chunks = kRank / (Group * Values); // 4 chunks
    static_assert(Chunks == 4);
    const int tid     = static_cast<int>(threadIdx.x);
    const int lane    = tid % Group;
    const int stream  = (tid / Group) % kStreams;
    const int feature = static_cast<int>(blockIdx.x) * 4 + tid / 32;
    const int parent  = stream * kWidth + feature;

    __shared__ __align__(16) __nv_bfloat16 u_shared[Columns * kRank];

    // Pre-issue static weight/norm reads before PDL wait.
    const float row_scale = __bfloat162float(up_scales[parent]);
    const float gain      = 1.0F + __bfloat162float(output.norm_weight[parent]);
    const auto load_w     = [&](int chunk) {
        return chunk < Chunks
                   ? common::load_ldg<uint2>(up_codes + std::int64_t(parent) * kRank +
                                             chunk * Group * Values + lane * Values)
                   : make_uint2(0, 0);
    };
    uint2 w_curr = load_w(0);

    pdl::wait_for_dependencies();

    float z_val[Columns]{};
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < Columns; ++t) {
            if (t < output.columns) {
                const float u =
                    __bfloat162float(output.updated[std::int64_t(t) * kTotal + parent]);
                z_val[t] = u * output.inv_rms[t * kStreams + stream] * gain;
            }
        }
    }

    for (int idx = tid * 8; idx < Columns * kRank; idx += 128 * 8) {
        const bool valid = (idx / kRank) < output.columns;
        common::cp_async_zfill<16, Cache::ca>(u_shared + idx, u_in + (valid ? idx : 0),
                                              valid ? 16 : 0);
    }
    common::cp_commit();
    common::cp_wait<0>();
    __syncthreads();

    float sum[Columns]{};
#pragma unroll
    for (int chunk = 0; chunk < Chunks; ++chunk) {
        const uint2 codes = w_curr;
        if (chunk + 1 < Chunks) w_curr = load_w(chunk + 1);
        const unsigned words[2]{codes.x, codes.y};
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const unsigned packed = (words[pair >> 1] >> ((pair & 1) * 16)) & 0xffffu;
            const unsigned bf16x2 = common::fp8_e4m3x2_to_bf16x2_bits(packed);
            const float2 w        = common::bf16x2_bits_to_float2(bf16x2);
#pragma unroll
            for (int t = 0; t < Columns; ++t) {
                const float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                    u_shared + t * kRank + chunk * Group * Values + lane * Values + pair * 2));
                sum[t]         = fmaf(w.x, x.x, sum[t]);
                sum[t]         = fmaf(w.y, x.y, sum[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < Columns; ++t) {
        const float dot  = common::warp_reduce_sum<Group>(sum[t]);
        const float gate = lane == 0 ? common::sigmoid(dot * row_scale) * z_val[t] : 0.0F;
        float res        = gate;
        res += __shfl_sync(0xffffffffu, gate, 8);
        res += __shfl_sync(0xffffffffu, gate, 16);
        res += __shfl_sync(0xffffffffu, gate, 24);
        if (stream == 0 && lane == 0 && t < output.columns) {
            output.x[std::int64_t(t) * kWidth + feature] = __float2bfloat16_rn(res * 0.25F);
        }
    }
}

// Regime B (M = 5..32, AllowA8) Kernel 1: fuses combine + norm + 16-partition FP8 segment encode
// + BF16 injection segment dots into 4*M CTAs (eliminating separate hc_combine_norm launch and z).
template <bool Unit, bool Inject>
__global__ __launch_bounds__(256) void combine_stream_encode_kernel(
    Operands o, const __nv_bfloat16* __restrict__ inj_weight, std::uint8_t* __restrict__ codes,
    float* __restrict__ control, float* __restrict__ inv_rms) {
    constexpr int kVectors = kWidth / 8; // 256
    constexpr int kSegsPerStream = kDownPartitions / kStreams; // 4 segments of 512 elements
    static_assert(kSegsPerStream == 4);

    const int row    = static_cast<int>(blockIdx.x);
    const int token  = row / kStreams;
    const int stream = row % kStreams;
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;

    const uint4 h_bits = static_cast<const uint4*>(o.input)[row * kVectors + tid];
    const uint4 y_bits = static_cast<const uint4*>(o.block)[token * kVectors + tid];
    auto val           = common::load_vec<common::Bf16x8Pack>(&h_bits);
    const auto blk     = common::load_vec<common::Bf16x8Pack>(&y_bits);
    const float j      = Unit ? 1.0F : o.injection[row];

    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        val.pair[i] = hc::update<Unit ? Form::AddNorm : Form::CombineNorm>(val.pair[i], blk.pair[i], j);
        const float2 x = __bfloat1622float2(val.pair[i]);
        sum            = fmaf(x.x, x.x, sum);
        sum            = fmaf(x.y, x.y, sum);
    }
    static_cast<uint4*>(o.residual)[row * kVectors + tid] = common::load_vec<uint4>(&val);

    __shared__ float warp_sums[8];
    __shared__ float s_inv;
    const float total = common::block_reduce_sum<256>(sum, warp_sums);
    if (tid == 0) {
        s_inv        = rsqrtf(total * (1.0F / float(kWidth)) + o.epsilon);
        inv_rms[row] = s_inv;
        pdl::trigger_dependents();
    }
    __syncthreads();
    const float inv = s_inv;

    const uint4 nw_bits = static_cast<const uint4*>(o.weight)[stream * kVectors + tid];
    const auto nw_pk    = common::load_vec<common::Bf16x8Pack>(&nw_bits);
    float2 zf[4];
    float local_max = 0.0F;
    float dots[kStreams]{};
    const int k_global = stream * kWidth + tid * 8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 uv = __bfloat1622float2(val.pair[i]);
        const float2 g  = __bfloat1622float2(nw_pk.pair[i]);
        zf[i]           = make_float2(uv.x * inv * (1.0F + g.x), uv.y * inv * (1.0F + g.y));
        local_max       = fmaxf(local_max, fmaxf(fabsf(zf[i].x), fabsf(zf[i].y)));
        if constexpr (Inject) {
#pragma unroll
            for (int is = 0; is < kStreams; ++is) {
                const float2 w = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                    inj_weight + is * kTotal + k_global + i * 2));
                dots[is]       = fmaf(zf[i].x, w.x, dots[is]);
                dots[is]       = fmaf(zf[i].y, w.y, dots[is]);
            }
        }
    }

    // Two warps (64 threads) form one 512-element K segment.
    const int seg        = tid >> 6; // 0..3
    const int part       = stream * kSegsPerStream + seg;
    const int sub_warp   = warp & 1; // 0 or 1 within segment
    const int sub_tid    = tid & 63;
    __shared__ float seg_max[kSegsPerStream][2];
    __shared__ float seg_dot[kSegsPerStream][kStreams][2];

    local_max = common::warp_max(local_max);
    if (lane == 0) seg_max[seg][sub_warp] = local_max;
    if constexpr (Inject) {
#pragma unroll
        for (int is = 0; is < kStreams; ++is) {
            const float v = common::warp_sum(dots[is]);
            if (lane == 0) seg_dot[seg][is][sub_warp] = v;
        }
    }
    __syncthreads();

    const float maximum = fmaxf(seg_max[seg][0], seg_max[seg][1]);
    const float scale   = maximum > 0.0F ? maximum / 448.0F : 0.0F;
    const float iscale  = scale > 0.0F ? 1.0F / scale : 0.0F;

    std::uint16_t packed[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        packed[i] = __nv_cvt_float2_to_fp8x2(make_float2(zf[i].x * iscale, zf[i].y * iscale),
                                             __NV_SATFINITE, __NV_E4M3);
    }
    common::store_vec(codes + std::int64_t(token) * kTotal + k_global,
                      make_uint2(unsigned(packed[0]) | (unsigned(packed[1]) << 16),
                                 unsigned(packed[2]) | (unsigned(packed[3]) << 16)));
    if (sub_tid == 0) control[token * kDownPartitions + part] = scale;
    if constexpr (Inject) {
        if (sub_tid < kStreams) {
            const float sum_dot = seg_dot[seg][sub_tid][0] + seg_dot[seg][sub_tid][1];
            control[o.columns * kDownPartitions + (token * kDownPartitions + part) * kStreams +
                    sub_tid] = sum_dot;
        }
    }
}

// Regime B (M = 5..32) Kernel 4: grouped FP8 A8 up MMA reconstructing z on the fly.
template <int Tokens>
__global__ __launch_bounds__(128, 2) void fused_grouped_up_kernel(
    const std::uint8_t* input, const float* input_scales, const std::uint8_t* weights,
    const __nv_bfloat16* weight_scales, FusedUpOutput output) {
    using S = GroupedUpSchedule<kRank, Tokens>;
    constexpr int Rows = S::kBlockRows, Group = kUpGroup, Groups = kRank / Group;
    constexpr int Threads = S::kThreads;
    static_assert(kRank % Group == 0 && Groups == 2 && (Tokens * Groups) % 4 == 0);

    auto* shared     = common::shared_storage<S::kSharedBytes>();
    auto* x          = shared;
    auto* w          = x + S::kStages * Tokens * Group;
    auto* scales     = reinterpret_cast<float*>(shared + S::kScaleOffset);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int row_begin = blockIdx.x * Rows;

    const auto stage_weight = [&](int slot, int group) {
#pragma unroll
        for (int i = 0; i < Rows * (Group / 16) / Threads; ++i) {
            const int row    = tid / (Group / 16) + i * Threads / (Group / 16);
            const int k      = tid % (Group / 16) * 16;
            const int parent = row / (Rows / 4) * kWidth + row_begin / 4 + row % (Rows / 4);
            common::cp_async<16, Cache::cg>(w + (slot * Rows + row) * Group +
                                                fp8_mma_shared_byte<S>(row, k),
                                            weights + parent * kRank + group * Group + k);
        }
    };
    const auto stage_input = [&](int slot, int group) {
#pragma unroll
        for (int i = 0; i < Tokens * (Group / 16) / Threads; ++i) {
            const int row    = tid / (Group / 16) + i * Threads / (Group / 16);
            const int k      = tid % (Group / 16) * 16;
            const bool valid = row < output.columns;
            common::cp_async_zfill<16, Cache::ca>(
                x + (slot * Tokens + row) * Group + fp8_mma_shared_byte<S>(row, k),
                input + (valid ? row : 0) * kRank + group * Group + k, valid ? 16 : 0);
        }
        if (group == 0 && tid < Tokens * Groups / 4) {
            const int bytes = min(16, max(0, (output.columns * Groups - tid * 4) * 4));
            common::cp_async_zfill<16, Cache::ca>(scales + tid * 4,
                                                  input_scales + (bytes ? tid * 4 : 0), bytes);
        }
    };

    stage_weight(0, 0);
    stage_weight(1, 1);
    pdl::wait_for_dependencies();
    stage_input(0, 0);
    common::cp_commit();
    stage_input(1, 1);
    common::cp_commit();

    float sum[S::kMmaTokens][S::kMmaRows][4]{};
#pragma unroll
    for (int group = 0; group < Groups; ++group) {
        const int slot = group % 2;
        if (group + 2 <= Groups)
            common::cp_wait<1>();
        else
            common::cp_wait<0>();
        __syncthreads();
        float value[S::kMmaTokens][S::kMmaRows][4]{};
        fp8_mma_compute_stage<S>(x + slot * Tokens * Group, w + slot * Rows * Group, value, warp,
                                 lane);
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int token = warp / S::kWarpsRows * S::kWarpTokens + mt * 16 + lane / 4;
            const float s0  = scales[token * Groups + group];
            const float s1  = scales[(token + 8) * Groups + group];
#pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr) {
                sum[mt][mr][0] = fmaf(value[mt][mr][0], s0, sum[mt][mr][0]);
                sum[mt][mr][1] = fmaf(value[mt][mr][1], s0, sum[mt][mr][1]);
                sum[mt][mr][2] = fmaf(value[mt][mr][2], s1, sum[mt][mr][2]);
                sum[mt][mr][3] = fmaf(value[mt][mr][3], s1, sum[mt][mr][3]);
            }
        }
        __syncthreads();
    }

    // Preserve row_scales and norm_w in registers before FusedA8UpEpilogue reuses shared memory.
    constexpr int Features = Rows / kStreams;
    const auto load        = [&](int row, int, int token) {
        const int stream = row / Features;
        const int d      = row_begin / kStreams + row % Features;
        const float2 u   = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
            output.updated + std::int64_t(token) * kTotal + stream * kWidth + d));
        const float2 g   = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(output.norm_weight + stream * kWidth + d));
        const float2 rs  = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(weight_scales + stream * kWidth + d));
        const float inv  = output.inv_rms[token * kStreams + stream];
        return FusedA8UpEpilogue::GateInput{
            make_float2(u.x * inv * (1.0F + g.x), u.y * inv * (1.0F + g.y)), rs};
    };
    FusedA8UpEpilogue::template finish<S, true>(output, shared, sum, row_begin, 0, load);
}

struct CombineNormClusterPub {
    float stream_max;
    float inj[kStreams];
};

// Blackwell 4-CTA cluster version of combine_norm_encode for M <= 256 (e.g. M=64 -> 256 CTAs
// saturating all 188 PRO 6000 SMs): each CTA owns one stream (256 threads x 8 BF16 = 2048 via
// 128-bit uint4 loads/stores + 64-bit uint2 FP8 stores), exchanging 5 reduction scalars across
// the 4 streams via Blackwell DSMEM cluster.map_shared_rank.
template <bool Unit, bool Inject>
__global__ __launch_bounds__(256) void combine_norm_encode_cluster_kernel(
    Operands o, const __nv_bfloat16* __restrict__ inj_weight, std::uint8_t* __restrict__ codes,
    float* __restrict__ scales, float* __restrict__ inv_rms, float* __restrict__ next_inj) {
    constexpr int kThreads = 256;
    constexpr int kWarps   = kThreads / 32;
    static_assert(kWidth == kThreads * 8);

    const auto cluster = cooperative_groups::this_cluster();
    const int s        = static_cast<int>(cluster.block_rank());
    const int token    = static_cast<int>(blockIdx.x) >> 2;
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int row      = token * kStreams + s;
    const int col      = tid * 8;

    __shared__ float warp_red[kWarps];
    __shared__ float warp_inj[kStreams][kWarps];
    __shared__ float s_inv;
    __shared__ float s_scale;
    __shared__ CombineNormClusterPub s_pub;

    const float j = Unit ? 1.0F : o.injection[row];
    const uint4 hv = common::load_vec<uint4>(
        static_cast<const __nv_bfloat16*>(o.input) + std::int64_t(row) * kWidth + col);
    const uint4 bv = common::load_vec<uint4>(
        static_cast<const __nv_bfloat16*>(o.block) + std::int64_t(token) * kWidth + col);
    const auto* hp = reinterpret_cast<const __nv_bfloat162*>(&hv);
    const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
    uint4 uv;
    auto* up     = reinterpret_cast<__nv_bfloat162*>(&uv);
    float sum_sq = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto u    = hc::update<Unit ? Form::AddNorm : Form::CombineNorm>(hp[i], bp[i], j);
        up[i]           = u;
        const float2 uf = __bfloat1622float2(u);
        sum_sq          = fmaf(uf.x, uf.x, sum_sq);
        sum_sq          = fmaf(uf.y, uf.y, sum_sq);
    }
    common::store_vec(static_cast<__nv_bfloat16*>(o.residual) + std::int64_t(row) * kWidth + col,
                      uv);

    const float total = common::block_reduce_sum<kThreads>(sum_sq, warp_red);
    if (tid == 0) {
        const float inv = rsqrtf(total * (1.0F / float(kWidth)) + o.epsilon);
        s_inv           = inv;
        inv_rms[row]    = inv;
    }
    __syncthreads();
    const float inv = s_inv;

    const uint4 gv = common::load_vec<uint4>(
        static_cast<const __nv_bfloat16*>(o.weight) + std::int64_t(s) * kWidth + col);
    const auto* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
    float2 z[4];
    float local_max = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 uf = __bfloat1622float2(up[i]);
        const float2 g  = __bfloat1622float2(gp[i]);
        const float2 zv = make_float2(uf.x * inv * (1.0F + g.x), uf.y * inv * (1.0F + g.y));
        z[i]            = zv;
        local_max       = fmaxf(local_max, fmaxf(fabsf(zv.x), fabsf(zv.y)));
    }

    float inj_dots[kStreams]{};
    if constexpr (Inject) {
        const int gcol = s * kWidth + col;
#pragma unroll
        for (int is = 0; is < kStreams; ++is) {
            const uint4 wv =
                common::load_vec<uint4>(inj_weight + std::int64_t(is) * kTotal + gcol);
            const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 w = __bfloat1622float2(wp[i]);
                inj_dots[is]   = fmaf(z[i].x, w.x, inj_dots[is]);
                inj_dots[is]   = fmaf(z[i].y, w.y, inj_dots[is]);
            }
        }
    }

    const float wmax = common::warp_max(local_max);
    if (lane == 0) warp_red[warp] = wmax;
    if constexpr (Inject) {
#pragma unroll
        for (int is = 0; is < kStreams; ++is) {
            const float wsum = common::warp_sum(inj_dots[is]);
            if (lane == 0) warp_inj[is][warp] = wsum;
        }
    }
    __syncthreads();
    if (warp == 0) {
        const float smax = common::warp_max(lane < kWarps ? warp_red[lane] : 0.0F);
        if (lane == 0) s_pub.stream_max = smax;
        if constexpr (Inject) {
#pragma unroll
            for (int is = 0; is < kStreams; ++is) {
                const float isum = common::warp_sum(lane < kWarps ? warp_inj[is][lane] : 0.0F);
                if (lane == 0) s_pub.inj[is] = isum;
            }
        }
    }

    cluster.sync();
    if (tid == 0) {
        float bound = 0.0F;
#pragma unroll
        for (int r = 0; r < kStreams; ++r) {
            bound = fmaxf(bound, cluster.map_shared_rank(&s_pub, r)->stream_max);
        }
        const float sc = bound > 0.0F ? bound / 448.0F : 0.0F;
        s_scale        = sc;
        if (s == 0) scales[token] = sc;
    }
    if constexpr (Inject) {
        if (s == 0 && tid < kStreams) {
            float dot = 0.0F;
#pragma unroll
            for (int r = 0; r < kStreams; ++r) {
                dot += cluster.map_shared_rank(&s_pub, r)->inj[tid];
            }
            next_inj[token * kStreams + tid] = 2.0F * common::sigmoid(dot * 0.25F);
        }
    }
    cluster.sync();
    const float iscale = s_scale > 0.0F ? 1.0F / s_scale : 0.0F;

    const std::uint16_t p0 = __nv_cvt_float2_to_fp8x2(
        make_float2(z[0].x * iscale, z[0].y * iscale), __NV_SATFINITE, __NV_E4M3);
    const std::uint16_t p1 = __nv_cvt_float2_to_fp8x2(
        make_float2(z[1].x * iscale, z[1].y * iscale), __NV_SATFINITE, __NV_E4M3);
    const std::uint16_t p2 = __nv_cvt_float2_to_fp8x2(
        make_float2(z[2].x * iscale, z[2].y * iscale), __NV_SATFINITE, __NV_E4M3);
    const std::uint16_t p3 = __nv_cvt_float2_to_fp8x2(
        make_float2(z[3].x * iscale, z[3].y * iscale), __NV_SATFINITE, __NV_E4M3);
    const uint2 packed = make_uint2(
        static_cast<std::uint32_t>(p0) | (static_cast<std::uint32_t>(p1) << 16),
        static_cast<std::uint32_t>(p2) | (static_cast<std::uint32_t>(p3) << 16));
    common::store_vec(codes + std::int64_t(token) * kTotal + s * kWidth + col, packed);
}

template <bool Unit, bool Inject>
void launch_combine_norm_encode_cluster(const Operands& o, const __nv_bfloat16* iw,
                                        std::uint8_t* codes, float* scales, float* inv_rms,
                                        float* next_j, int m, cudaStream_t stream) {
    cudaLaunchAttribute attrs[1]{};
    attrs[0].id               = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = kStreams;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    cudaLaunchConfig_t config{};
    config.gridDim          = dim3(m * kStreams);
    config.blockDim         = dim3(256);
    config.dynamicSmemBytes = 0;
    config.stream           = stream;
    config.attrs            = attrs;
    config.numAttrs         = 1;
    CUDA_CHECK(cudaLaunchKernelEx(&config, combine_norm_encode_cluster_kernel<Unit, Inject>, o, iw,
                                  codes, scales, inv_rms, next_j));
}

// Regime C (M > 256, AllowA8) Kernel 1: fuses combine + norm (4 streams) + token FP8 encode
// + BF16 injection dot product into M CTAs (zero normalized tensor in DRAM!).
template <bool Unit, bool Inject, int Threads>
__global__ __launch_bounds__(Threads) void combine_norm_encode_kernel(
    Operands o, const __nv_bfloat16* __restrict__ inj_weight, std::uint8_t* __restrict__ codes,
    float* __restrict__ scales, float* __restrict__ inv_rms, float* __restrict__ next_inj) {
    constexpr int kPairsPerStream = kWidth / 2;
    constexpr int kSlots          = kPairsPerStream / Threads;
    constexpr int kWarps          = Threads / 32;
    static_assert(kPairsPerStream % Threads == 0);

    const int token = static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);

    __shared__ float warp_red[kWarps];
    __shared__ float warp_inj[kStreams][kWarps];
    __shared__ float s_inv[kStreams];
    __shared__ float s_scale;

    float2 z_cache[kStreams][kSlots];
    float token_max = 0.0F;
    float inj_dots[kStreams]{};

#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const int row = token * kStreams + s;
        const float j = Unit ? 1.0F : o.injection[row];
        __nv_bfloat162 updated_vals[kSlots];
        float sum_sq = 0.0F;
#pragma unroll
        for (int v = 0; v < kSlots; ++v) {
            const int p = tid + v * Threads;
            const auto h =
                static_cast<const __nv_bfloat162*>(o.input)[row * kPairsPerStream + p];
            const auto b =
                static_cast<const __nv_bfloat162*>(o.block)[token * kPairsPerStream + p];
            const auto u = hc::update<Unit ? Form::AddNorm : Form::CombineNorm>(h, b, j);
            updated_vals[v] = u;
            static_cast<__nv_bfloat162*>(o.residual)[row * kPairsPerStream + p] = u;
            const float2 uf = __bfloat1622float2(u);
            sum_sq          = fmaf(uf.x, uf.x, sum_sq);
            sum_sq          = fmaf(uf.y, uf.y, sum_sq);
        }
        const float total = common::block_reduce_sum<Threads>(sum_sq, warp_red);
        if (tid == 0) {
            const float inv = rsqrtf(total * (1.0F / float(kWidth)) + o.epsilon);
            s_inv[s]        = inv;
            inv_rms[row]    = inv;
        }
        __syncthreads();
        const float inv = s_inv[s];

#pragma unroll
        for (int v = 0; v < kSlots; ++v) {
            const int p     = tid + v * Threads;
            const float2 uf = __bfloat1622float2(updated_vals[v]);
            const float2 g  = __bfloat1622float2(
                static_cast<const __nv_bfloat162*>(o.weight)[s * kPairsPerStream + p]);
            const float2 z  = make_float2(uf.x * inv * (1.0F + g.x), uf.y * inv * (1.0F + g.y));
            z_cache[s][v]   = z;
            token_max       = fmaxf(token_max, fmaxf(fabsf(z.x), fabsf(z.y)));
            if constexpr (Inject) {
                const int gp = s * kPairsPerStream + p;
#pragma unroll
                for (int is = 0; is < kStreams; ++is) {
                    const float2 w = __bfloat1622float2(
                        reinterpret_cast<const __nv_bfloat162*>(inj_weight)[is * (kTotal / 2) + gp]);
                    inj_dots[is] = fmaf(z.x, w.x, inj_dots[is]);
                    inj_dots[is] = fmaf(z.y, w.y, inj_dots[is]);
                }
            }
        }
    }

    const float bound = common::block_max_broadcast<Threads>(token_max);
    if (tid == 0) {
        s_scale       = bound > 0.0F ? bound / 448.0F : 0.0F;
        scales[token] = s_scale;
    }
    if constexpr (Inject) {
#pragma unroll
        for (int is = 0; is < kStreams; ++is) {
            const float dot = common::block_reduce_sum<Threads>(inj_dots[is], warp_inj[is]);
            if (tid == 0) next_inj[token * kStreams + is] = 2.0F * common::sigmoid(dot * 0.25F);
        }
    }
    __syncthreads();
    const float iscale = s_scale > 0.0F ? 1.0F / s_scale : 0.0F;

    auto* out_pairs = reinterpret_cast<std::uint16_t*>(codes + std::int64_t(token) * kTotal);
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
#pragma unroll
        for (int v = 0; v < kSlots; ++v) {
            const int p  = tid + v * Threads;
            const auto z = z_cache[s][v];
            out_pairs[s * kPairsPerStream + p] =
                __nv_cvt_float2_to_fp8x2(make_float2(z.x * iscale, z.y * iscale), __NV_SATFINITE,
                                         __NV_E4M3);
        }
    }
}

bool uses_fused_route(LinearPolicy down, LinearPolicy up, int m) {
    if (m <= kDownVectorColumns) return true;
    return allows_a8(down) && allows_a8(up);
}

int encoded_cols(int m, int tile) {
    const auto rounded = common::round_up(std::int64_t(m), std::int64_t(tile));
    return rounded <= std::numeric_limits<int>::max() ? int(rounded) : m;
}

std::size_t fused_bytes_for(LinearPolicy down, LinearPolicy up, bool has_injection, int m) {
    if (!uses_fused_route(down, up, m)) {
        LayoutBuilder b;
        (void)b.add(common::operand::bytes(std::uint64_t(kTotal) * m, 2, "hc_combine_norm_mix"),
                    256, "HC z");
        const auto mix_l = layout(kH2048, m, plan(down, up, m), has_injection);
        (void)b.add(mix_l.bytes, 256, "HC mix");
        return b.finish(1);
    }
    LayoutBuilder b;
    (void)b.add(common::operand::bytes(std::uint64_t(kStreams) * m, sizeof(float),
                                       "hc_combine_norm_mix"),
                256, "HC inv_rms");
    if (m <= kDownVectorColumns) {
        (void)b.add(
            common::operand::bytes(std::uint64_t(kRank) * m, 2, "hc_combine_norm_mix"), 256,
            "HC u");
        return b.finish(1);
    }
    const auto p     = plan(down, up, m);
    const auto mix_l = layout(kH2048, m, p, has_injection);
    (void)b.add(mix_l.bytes, 256, "HC mix");
    return b.finish(1);
}

} // namespace

std::size_t fused_h2048_capacity(LinearPolicy down, LinearPolicy up, bool has_injection, int first,
                                 int last) {
    std::size_t peak = std::max(fused_bytes_for(down, up, has_injection, first),
                                fused_bytes_for(down, up, has_injection, last));
    for (int boundary : {kDownVectorColumns, kDownVectorColumns + 1, 16, 17, kSmallColumns,
                         kSmallColumns + 1, 64, 65, 320, 321, 1024, 1025}) {
        if (boundary > first && boundary < last) {
            peak = std::max(peak, fused_bytes_for(down, up, has_injection, boundary));
        }
    }
    return peak;
}

void launch_fused_h2048(Weights w, hc::Operands o, Tensor& out, Tensor* j, MemoryArena& arena,
                        CudaExecutionView e) {
    const int m       = o.columns;
    const auto stream = e.stream();
    const bool unit   = o.injection == nullptr;
    const bool inject = j != nullptr;

    if (!uses_fused_route(w.down.policy, w.up.policy, m)) {
        auto z       = arena.alloc(DType::BF16, {kWidth, kStreams, m}, 256);
        o.normalized = z.data;
        hc::launch_norm_combine(unit ? Form::AddNorm : Form::CombineNorm, o, e);
        const auto p = plan(w.down.policy, w.up.policy, m);
        const auto l = layout(kH2048, m, p, inject);
        auto mem     = arena.alloc_bytes(l.bytes, 256);
        Scratch s{static_cast<__nv_bfloat16*>(l.u.bind(mem).data), {}};
        if (l.codes.bytes) {
            s.encoded.codes  = static_cast<std::uint8_t*>(l.codes.bind(mem).data);
            s.encoded.scales = static_cast<float*>(l.scales.bind(mem).data);
        }
        if (l.partials.bytes) s.encoded.partials = static_cast<float*>(l.partials.bind(mem).data);
        launch(kH2048, w, z, out, j, s, p, e);
        return;
    }

    auto* inv_rms = static_cast<float*>(
        arena.alloc_bytes(std::size_t(kStreams) * m * sizeof(float), 256).data);
    const FusedUpOutput up_out{static_cast<const __nv_bfloat16*>(o.residual),
                               static_cast<const __nv_bfloat16*>(o.weight), inv_rms,
                               static_cast<__nv_bfloat16*>(out.data), m};

    // Regime A: M <= 4 -> 3 PDL-chained kernels, zero normalized tensor, zero K-split partials!
    if (m <= kDownVectorColumns) {
        auto* u_buf =
            static_cast<__nv_bfloat16*>(arena.alloc_bytes(std::size_t(kRank) * m * 2, 256).data);
        if (unit)
            combine_norm_inv_kernel<true><<<m * kStreams, 256, 0, stream>>>(o, inv_rms);
        else
            combine_norm_inv_kernel<false><<<m * kStreams, 256, 0, stream>>>(o, inv_rms);
        CUDA_CHECK(cudaGetLastError());

        const auto run_down_up = [&]<int Columns>() {
            if (inject) {
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(kRank + kStreams), dim3(128), 0, stream},
                    fused_down_silu_inject_kernel<Columns, true>,
                    static_cast<const __nv_bfloat16*>(o.residual),
                    static_cast<const __nv_bfloat16*>(o.weight), inv_rms,
                    static_cast<const std::uint8_t*>(w.down.weight.qdata),
                    static_cast<const __nv_bfloat16*>(w.down.weight.scales),
                    static_cast<const __nv_bfloat16*>(w.injection->qdata), u_buf,
                    static_cast<float*>(j->data), m));
            } else {
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(kRank), dim3(128), 0, stream},
                    fused_down_silu_inject_kernel<Columns, false>,
                    static_cast<const __nv_bfloat16*>(o.residual),
                    static_cast<const __nv_bfloat16*>(o.weight), inv_rms,
                    static_cast<const std::uint8_t*>(w.down.weight.qdata),
                    static_cast<const __nv_bfloat16*>(w.down.weight.scales),
                    static_cast<const __nv_bfloat16*>(nullptr), u_buf, static_cast<float*>(nullptr),
                    m));
            }
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(kWidth / 4), dim3(128), 0, stream}, fused_up_vector_kernel<Columns>, u_buf,
                static_cast<const std::uint8_t*>(w.up.weight.qdata),
                static_cast<const __nv_bfloat16*>(w.up.weight.scales), up_out));
        };
        if (m == 1)
            run_down_up.template operator()<1>();
        else if (m == 2)
            run_down_up.template operator()<2>();
        else
            run_down_up.template operator()<4>();
        return;
    }

    const auto p = plan(w.down.policy, w.up.policy, m);
    const auto l = layout(kH2048, m, p, inject);
    auto mem     = arena.alloc_bytes(l.bytes, 256);
    Scratch s{static_cast<__nv_bfloat16*>(l.u.bind(mem).data), {}};
    if (l.codes.bytes) {
        s.encoded.codes  = static_cast<std::uint8_t*>(l.codes.bind(mem).data);
        s.encoded.scales = static_cast<float*>(l.scales.bind(mem).data);
    }
    if (l.partials.bytes) s.encoded.partials = static_cast<float*>(l.partials.bind(mem).data);

    // Regime B: M = 5..32 -> 4 PDL-chained kernels (combine_stream_encode -> down_small ->
    // finish_small_down -> fused_grouped_up), zero normalized buffer!
    if (p.down == DownSchedule::A8Segmented) {
        const auto* iw = inject ? static_cast<const __nv_bfloat16*>(w.injection->qdata) : nullptr;
        if (unit && inject)
            combine_stream_encode_kernel<true, true>
                <<<m * kStreams, 256, 0, stream>>>(o, iw, s.encoded.codes, s.encoded.scales, inv_rms);
        else if (unit && !inject)
            combine_stream_encode_kernel<true, false>
                <<<m * kStreams, 256, 0, stream>>>(o, iw, s.encoded.codes, s.encoded.scales, inv_rms);
        else if (!unit && inject)
            combine_stream_encode_kernel<false, true>
                <<<m * kStreams, 256, 0, stream>>>(o, iw, s.encoded.codes, s.encoded.scales, inv_rms);
        else
            combine_stream_encode_kernel<false, false>
                <<<m * kStreams, 256, 0, stream>>>(o, iw, s.encoded.codes, s.encoded.scales, inv_rms);
        CUDA_CHECK(cudaGetLastError());

        const auto run_seg = [&]<int Columns>() {
            using D = SmallDownSchedule<kRank, Columns>;
            const Fp8TmaDescriptors maps{
                fp8_tma_map(s.encoded.codes, m, kTotal, D::kBlockTokens, D::kBlockK),
                fp8_tma_map(static_cast<const std::uint8_t*>(w.down.weight.qdata), kRank, kTotal,
                            D::kBlockRows, D::kBlockK)};
            constexpr auto kDown = down_small<kWidth, kRank, Columns>;
            const int d_bytes    = common::prepare_shared<D::kSharedBytes, kDown, true>();
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(kRank / D::kBlockRows * kDownPartitions), dim3(D::kThreads),
                 std::size_t(d_bytes), stream},
                kDown, maps, s.encoded.partials));
            const int ctrl = down_control_elements(m, inject);
            if (inject) {
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(kRank / kUpGroup, m), dim3(kUpGroup), 0, stream},
                    finish_small_down<kRank, true, true, true, Columns>, s.encoded.partials,
                    static_cast<const __nv_bfloat16*>(w.down.weight.scales), s.encoded.scales, s.u,
                    s.encoded.codes, s.encoded.scales + ctrl, static_cast<float*>(j->data), m));
            } else {
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(kRank / kUpGroup, m), dim3(kUpGroup), 0, stream},
                    finish_small_down<kRank, true, true, false, Columns>, s.encoded.partials,
                    static_cast<const __nv_bfloat16*>(w.down.weight.scales), s.encoded.scales, s.u,
                    s.encoded.codes, s.encoded.scales + ctrl, static_cast<float*>(nullptr), m));
            }
            using UpS          = GroupedUpSchedule<kRank, Columns>;
            constexpr auto kUp = fused_grouped_up_kernel<Columns>;
            const int u_bytes  = common::prepare_shared<UpS::kSharedBytes, kUp>();
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(kTotal / UpS::kBlockRows), dim3(UpS::kThreads), std::size_t(u_bytes), stream},
                kUp, s.encoded.codes, s.encoded.scales + ctrl,
                static_cast<const std::uint8_t*>(w.up.weight.qdata),
                static_cast<const __nv_bfloat16*>(w.up.weight.scales), up_out));
        };
        if (p.down_columns == 16)
            run_seg.template operator()<16>();
        else
            run_seg.template operator()<32>();
        return;
    }

    // Regime C: M >= 33 -> combine_norm_encode -> 188/170-SM TMA A8 down -> encode_up -> A8 up.
    const auto* iw = inject ? static_cast<const __nv_bfloat16*>(w.injection->qdata) : nullptr;
    auto* next_j   = inject ? static_cast<float*>(j->data) : nullptr;
    if (m <= 256) {
        if (unit && inject)
            launch_combine_norm_encode_cluster<true, true>(o, iw, s.encoded.codes, s.encoded.scales,
                                                           inv_rms, next_j, m, stream);
        else if (unit && !inject)
            launch_combine_norm_encode_cluster<true, false>(
                o, iw, s.encoded.codes, s.encoded.scales, inv_rms, next_j, m, stream);
        else if (!unit && inject)
            launch_combine_norm_encode_cluster<false, true>(
                o, iw, s.encoded.codes, s.encoded.scales, inv_rms, next_j, m, stream);
        else
            launch_combine_norm_encode_cluster<false, false>(
                o, iw, s.encoded.codes, s.encoded.scales, inv_rms, next_j, m, stream);
    } else {
        if (unit && inject)
            combine_norm_encode_kernel<true, true, 256><<<m, 256, 0, stream>>>(
                o, iw, s.encoded.codes, s.encoded.scales, inv_rms, next_j);
        else if (unit && !inject)
            combine_norm_encode_kernel<true, false, 256><<<m, 256, 0, stream>>>(
                o, iw, s.encoded.codes, s.encoded.scales, inv_rms, next_j);
        else if (!unit && inject)
            combine_norm_encode_kernel<false, true, 256><<<m, 256, 0, stream>>>(
                o, iw, s.encoded.codes, s.encoded.scales, inv_rms, next_j);
        else
            combine_norm_encode_kernel<false, false, 256><<<m, 256, 0, stream>>>(
                o, iw, s.encoded.codes, s.encoded.scales, inv_rms, next_j);
        CUDA_CHECK(cudaGetLastError());
    }

    const LinearBf16Output down_out{s.u, kRank};
    const auto down_op = fp8_a8_operands(w.down.weight, s.encoded, m);
    const bool pro6000 = e.multiprocessor_count() >= kRtxPro6000Sm;
    const auto run_tma = [&]<class Schedule>() {
        launch_fp8_a8_tma_mma<Schedule>(down_op, down_out, DownEpilogue{}, stream,
                                        s.encoded.partials);
    };
    if (p.down == DownSchedule::A8Thin) {
        if (pro6000)
            run_tma.template operator()<FusedDownThin<2 * kRtxPro6000Sm>>();
        else
            run_tma.template operator()<FusedDownThin<2 * kRtx5090Sm>>();
    } else if (p.down == DownSchedule::A8Medium) {
        if (pro6000)
            run_tma.template operator()<FusedDownMedium<2 * kRtxPro6000Sm>>();
        else
            run_tma.template operator()<FusedDownMedium<2 * kRtx5090Sm>>();
    } else {
        if (pro6000)
            run_tma.template operator()<FusedDownWide<kRtxPro6000Sm>>();
        else
            run_tma.template operator()<FusedDownWide<kRtx5090Sm>>();
    }

    const int columns = encoded_cols(m, up_token_tile(p.up));
    encode_up<kRank><<<columns, 256, 0, stream>>>(s.u, s.encoded.codes, s.encoded.scales, m);
    CUDA_CHECK(cudaGetLastError());
    const auto up_op   = fp8_a8_operands(w.up.weight, s.encoded, columns);
    const auto run_up  = [&]<class Schedule>() {
        launch_fp8_a8_mma<Schedule>(up_op, up_out, FusedA8UpEpilogue{}, stream,
                                    StreamRows<kWidth, Schedule::kBlockRows / 4>{});
    };
    if (p.up == UpSchedule::Thin)
        run_up.template operator()<FusedUpThin>();
    else if (p.up == UpSchedule::Medium)
        run_up.template operator()<FusedUpMedium>();
    else if (p.up == UpSchedule::WideRows)
        run_up.template operator()<FusedUpWideRows>();
    else
        run_up.template operator()<FusedUpWide>();
}

} // namespace ninfer::ops::detail::hc::mix::fp8
