#include "core/layout.h"
#include "core/pdl.cuh"
#include "ops/ple/gate_kernel.cuh"
#include "ops/ple/operands.h"

#include <cooperative_groups.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail::ple {
namespace {

inline constexpr int kGateConvBlock = 256;

bool uses_cluster_fusion(int tokens, int batch) {
    return tokens <= 8 && std::int64_t(tokens) * batch <= 64;
}

struct GateConvWorkspace {
    Tensor gated;
    PleConvRecordWindowView records;
};

template <class Arena>
GateConvWorkspace allocate_gate_conv_workspace(Arena& arena, int h, int t, int b, bool update) {
    GateConvWorkspace work{};
    if (!uses_cluster_fusion(t, b)) {
        work.gated = arena.alloc(DType::BF16, {h, kStreams, t, b}, 256);
        if (update) {
            work.records = {arena.alloc(DType::BF16, {h * kStreams, t, b}, 256),
                            arena.alloc(DType::I32, {b}, 256)};
        }
    }
    return work;
}

struct FusedArguments {
    GateArguments gate;
    const __nv_bfloat16 *kernel, *history, *norm_weight;
    __nv_bfloat16 *updated, *normalized, *after;
    const std::int64_t *source, *destination;
    const std::int32_t* live;
    float norm_epsilon;
};

// Blackwell DSMEM cluster-fused PLE Gate + Dilated Causal Conv + Residual Add +
// optional Next-Layer Offset RMSNorm + optional Direct History State Update.
//
// Each cluster owns one (stream s, batch row b). Cluster rank t = 0..Cluster-1 owns token t.
// Each CTA publishes its normalized N column in shared memory; peer CTAs in the cluster read
// earlier intra-window convolution taps directly via cluster.map_shared_rank (Blackwell DSMEM)
// without touching global memory.
template <int H, int Width, int Cluster>
__global__ __launch_bounds__(kGateConvBlock) void gate_conv_kernel(
    const __grid_constant__ FusedArguments a) {
    constexpr int items    = (H + kGateConvBlock * Width - 1) / (kGateConvBlock * Width);
    constexpr int channels = H * kStreams;
    using Vec              = common::Bf16Vector<Width>;

    __shared__ __align__(16) __nv_bfloat16 recent[H];
    __shared__ float sums[kGateConvBlock / common::kWarpSize];
    __shared__ float inverse;

    const auto cluster = cooperative_groups::this_cluster();
    const int t        = Cluster == 1 ? 0 : static_cast<int>(cluster.block_rank());
    const int s        = static_cast<int>(blockIdx.x) / Cluster;
    const int b        = static_cast<int>(blockIdx.y);
    const auto& g      = a.gate;
    const int count    = g.valid[b];
    const auto base    = (std::int64_t(b) * g.tokens + t) * channels + s * H;

    Vec gated[items];
    if (t < count) {
        gate_column<H, kGateConvBlock, Width>(g, b, t, s, base, [&](int i, int d, Vec u, Vec n) {
            gated[i] = u;
            n.store(recent + d);
            if (g.records) {
                n.store(g.records + b * g.record_batch +
                        (std::int64_t(g.offsets[b]) + t) * g.record_token + s * H + d);
            }
        });
    }
    if constexpr (Cluster > 1) cluster.sync();

    const bool do_update = a.after != nullptr && (!a.live || a.live[b] != 0);
    const auto* history  = (count > 0 || do_update) ? a.history + a.source[b] / 2 + s * H : nullptr;

    if (t < g.tokens) {
        if (t >= count) {
#pragma unroll
            for (int i = 0; i < items; ++i) {
                const int d = (static_cast<int>(threadIdx.x) + i * kGateConvBlock) * Width;
                if (d < H) {
                    Vec{}.store(a.updated + base + d);
                    if (a.normalized) Vec{}.store(a.normalized + base + d);
                }
            }
        } else {
            Vec y_vals[items];
            float y_sq = 0.0F;
#pragma unroll
            for (int i = 0; i < items; ++i) {
                const int d = (static_cast<int>(threadIdx.x) + i * kGateConvBlock) * Width;
                if (d < H) {
                    const int c = s * H + d;
                    float conv[Width]{};
#pragma unroll
                    for (int tap = 0; tap < 4; ++tap) {
                        const int pos = t - kHistory + tap * 3;
                        const __nv_bfloat16* tap_ptr;
                        if (pos < 0) {
                            tap_ptr = history + std::int64_t(pos + kHistory) * channels + d;
                        } else if (pos == t || Cluster == 1) {
                            tap_ptr = recent + d;
                        } else {
                            tap_ptr = cluster.map_shared_rank(recent, pos) + d;
                        }
                        const auto n_vec = Vec::load(tap_ptr);
                        const auto w_vec = Vec::load(a.kernel + tap * channels + c);
#pragma unroll
                        for (int v = 0; v < Width; ++v) {
                            conv[v] = fmaf(__bfloat162float(w_vec.word[v]),
                                           __bfloat162float(n_vec.word[v]), conv[v]);
                        }
                    }
                    const auto res_vec = Vec::load(g.residual + base + d);
                    Vec y_vec;
#pragma unroll
                    for (int v = 0; v < Width; ++v) {
                        const float y = __bfloat162float(res_vec.word[v]) +
                                        __bfloat162float(gated[i].word[v]) +
                                        common::silu(conv[v]);
                        y_vec.word[v] = __float2bfloat16_rn(y);
                        if (a.normalized) {
                            const float yr = __bfloat162float(y_vec.word[v]);
                            y_sq           = fmaf(yr, yr, y_sq);
                        }
                    }
                    y_vec.store(a.updated + base + d);
                    y_vals[i] = y_vec;
                }
            }

            if (a.normalized) {
                const float total = common::block_reduce_sum<kGateConvBlock>(y_sq, sums);
                if (threadIdx.x == 0) inverse = rsqrtf(total / float(H) + a.norm_epsilon);
                __syncthreads();
                const float inv = inverse;
#pragma unroll
                for (int i = 0; i < items; ++i) {
                    const int d = (static_cast<int>(threadIdx.x) + i * kGateConvBlock) * Width;
                    if (d < H) {
                        const auto w_norm = Vec::load(a.norm_weight + s * H + d);
                        Vec norm_out;
#pragma unroll
                        for (int v = 0; v < Width; ++v) {
                            norm_out.word[v] =
                                __float2bfloat16_rn(__bfloat162float(y_vals[i].word[v]) * inv *
                                                    (1.0F + __bfloat162float(w_norm.word[v])));
                        }
                        norm_out.store(a.normalized + base + d);
                    }
                }
            }
        }
    }

    // Ensure all peer ranks finish reading `history` before rank 0 writes `dst_hist`
    // (required for exact in-place after == before updates on Cluster > 1).
    if constexpr (Cluster > 1) {
        if (do_update) cluster.sync();
    }

    // Direct history state update on rank 0 using cluster DSMEM (safe for exact in-place after==before).
    if (do_update && t == 0) {
        auto* dst_hist = a.after + a.destination[b] / 2 + s * H;
#pragma unroll
        for (int i = 0; i < items; ++i) {
            const int d = (static_cast<int>(threadIdx.x) + i * kGateConvBlock) * Width;
            if (d < H) {
                Vec hist_out[kHistory];
#pragma unroll
                for (int j = 0; j < kHistory; ++j) {
                    const int k = count - kHistory + j;
                    const __nv_bfloat16* src_ptr;
                    if (k < 0) {
                        src_ptr = history + std::int64_t(k + kHistory) * channels + d;
                    } else if (k == 0 || Cluster == 1) {
                        src_ptr = recent + d;
                    } else {
                        src_ptr = cluster.map_shared_rank(recent, k) + d;
                    }
                    hist_out[j] = Vec::load(src_ptr);
                }
#pragma unroll
                for (int j = 0; j < kHistory; ++j) {
                    hist_out[j].store(dst_hist + std::int64_t(j) * channels + d);
                }
            }
        }
    }

    if constexpr (Cluster > 1) cluster.sync();
    if (threadIdx.x == 0) pdl::trigger_dependents();
}

template <int H, int Width, int Cluster>
void launch_window(const FusedArguments& a, cudaStream_t stream) {
    if constexpr (Cluster == 1) {
        gate_conv_kernel<H, Width, 1>
            <<<dim3(kStreams, a.gate.batch), kGateConvBlock, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
    } else {
        cudaLaunchAttribute attrs[1]{};
        attrs[0].id               = cudaLaunchAttributeClusterDimension;
        attrs[0].val.clusterDim.x = Cluster;
        attrs[0].val.clusterDim.y = 1;
        attrs[0].val.clusterDim.z = 1;
        cudaLaunchConfig_t config{};
        config.gridDim          = dim3(kStreams * Cluster, a.gate.batch);
        config.blockDim         = dim3(kGateConvBlock);
        config.dynamicSmemBytes = 0;
        config.stream           = stream;
        config.attrs            = attrs;
        config.numAttrs         = 1;
        CUDA_CHECK(cudaLaunchKernelEx(&config, gate_conv_kernel<H, Width, Cluster>, a));
    }
}

template <int H>
void launch_fused(const FusedArguments& a, bool wide, cudaStream_t stream) {
    const auto launch = [&]<int Cluster>() {
        if (wide)
            launch_window<H, 8, Cluster>(a, stream);
        else
            launch_window<H, 1, Cluster>(a, stream);
    };
    if (a.gate.tokens == 1) return launch.template operator()<1>();
    if (a.gate.tokens == 2) return launch.template operator()<2>();
    if (a.gate.tokens <= 4) return launch.template operator()<4>();
    launch.template operator()<8>();
}

} // namespace
} // namespace ninfer::ops::detail::ple

namespace ninfer::ops {

std::size_t ple_gate_conv_add_workspace_capacity_bytes(int features, int max_tokens, int max_batch,
                                                       bool update_history) {
    using namespace detail::ple;
    if (!supported_features(features) || max_tokens <= 0 || max_batch <= 0)
        throw std::invalid_argument("PLE: invalid gate-convolution workspace geometry");
    WorkspaceLayoutBuilder layout;
    (void)allocate_gate_conv_workspace(layout, features, max_tokens, max_batch, update_history);
    return layout.peak_bytes(1);
}

void ple_gate_conv_add(const PleProjectionView& projected, const Tensor& residual,
                       const PleGateParameters& parameters, const Tensor& kernel,
                       const PleBatchView& batch, const ConstPleConvStateView& before,
                       const std::variant<PleConvRecordWindowView, PleConvStateUpdate>& destination,
                       Tensor& updated_residual, const PleConvNormOutput* norm,
                       MemoryArena& workspace, CudaExecutionView execution) {
    using namespace detail::ple;
    const auto* records = std::get_if<PleConvRecordWindowView>(&destination);
    const auto* state   = std::get_if<PleConvStateUpdate>(&destination);
    const int features  = validate_gate_conv(projected, residual, parameters, kernel, batch, before,
                                             records, state, updated_residual, norm, execution);

    if (!uses_cluster_fusion(residual.ne[2], residual.ne[3])) {
        common::operand::device(workspace.device(), execution.device(), "ple_gate_conv_add",
                                "workspace");
        auto scope = workspace.scope();
        auto work  = allocate_gate_conv_workspace(workspace, features, residual.ne[2],
                                                  residual.ne[3], state != nullptr);
        if (state) {
            CUDA_CHECK(cudaMemsetAsync(work.records.offsets.data, 0, work.records.offsets.bytes(),
                                       execution.stream()));
        } else {
            work.records = *records;
        }
        ple_gate(projected, residual, parameters, batch, work.records, work.gated, execution);
        if (norm) {
            auto z = norm->normalized;
            ple_conv_add_norm(residual, work.gated, kernel, batch, before, work.records,
                              norm->weight, norm->epsilon, updated_residual, z, execution);
        } else {
            ple_conv_add(residual, work.gated, kernel, batch, before, work.records,
                         updated_residual, execution);
        }
        if (state) {
            ple_state_extract(before, {work.records.values, batch.valid_columns},
                              batch.valid_columns, state->after, state->live_rows, execution);
        }
        return;
    }

    const FusedArguments args{
        make_gate_arguments(projected, residual, parameters, batch, records, nullptr),
        static_cast<const __nv_bfloat16*>(kernel.data),
        common::operand::state_field_base<const __nv_bfloat16>(before.history),
        norm ? static_cast<const __nv_bfloat16*>(norm->weight.data) : nullptr,
        static_cast<__nv_bfloat16*>(updated_residual.data),
        norm ? static_cast<__nv_bfloat16*>(norm->normalized.data) : nullptr,
        state ? common::operand::state_field_base<__nv_bfloat16>(state->after.history) : nullptr,
        static_cast<const std::int64_t*>(before.history.records.byte_offsets.data),
        state ? static_cast<const std::int64_t*>(state->after.history.records.byte_offsets.data)
              : nullptr,
        (state && state->live_rows.data) ? static_cast<const std::int32_t*>(state->live_rows.data)
                                         : nullptr,
        norm ? norm->epsilon : 0.0F};

    bool wide = (features % 8 == 0) && field_aligned(before.history, 16) &&
                (!state || field_aligned(state->after.history, 16));
    for (const Tensor* tensor :
         {&projected.key, &projected.value, &parameters.norm_key, &parameters.norm_query,
          &parameters.norm_conv, &kernel, norm ? &norm->weight : nullptr,
          records ? &records->values : nullptr}) {
        if (!tensor) continue;
        wide &= vector_aligned(*tensor, 16);
    }

    if (features == 2048)
        launch_fused<2048>(args, wide, execution.stream());
    else
        launch_fused<2560>(args, wide, execution.stream());
}

} // namespace ninfer::ops
