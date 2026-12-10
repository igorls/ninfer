#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_engine.h"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_decode.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_small.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_tma.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_wide.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <stdexcept>

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048 {
namespace {

constexpr int H = Shape::hidden;
constexpr int I = Shape::intermediate;
constexpr int E = Shape::experts;
constexpr int K = Shape::top_k;

template <class Function>
void with_shared_matrix(const Weight& w, Function&& fn) {
    if (w.qtype == QType::BF16) {
        fn(decode::Bf16SharedMatrix{static_cast<const __nv_bfloat16*>(w.qdata)});
    } else if (w.qtype == QType::FP8_E4M3FN_ROW_BF16) {
        fn(decode::Fp8RowSharedMatrix<__nv_bfloat16>{
            static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const __nv_bfloat16*>(w.scales)});
    } else if (w.qtype == QType::FP8_E4M3FN_ROW_FP32) {
        fn(decode::Fp8RowSharedMatrix<float>{static_cast<const std::uint8_t*>(w.qdata),
                                             static_cast<const float*>(w.scales)});
    } else {
        throw std::logic_error("nvfp4_h2048: unsupported shared weight format");
    }
}

template <class SharedMatrix>
void dispatch_small_shared_gate(const __nv_bfloat16* x, SharedMatrix matrix, float* dst, int tokens,
                                cudaStream_t stream) {
    constexpr int kWarps = 4;
    decode::small_shared_gate_only<kWarps, SharedMatrix>
        <<<dim3(I / kWarps, tokens), kWarps * 32, 0, stream>>>(x, matrix, dst);
    CUDA_CHECK(cudaGetLastError());
}

void launch_small_shared_gate(const Tensor& x, const ScaledSwiGLUTerm& shared, const Storage& s,
                              CudaExecutionView execution) {
    const int tokens = x.ne[1];
    const auto stream = execution.stream();
    with_shared_matrix(shared.weights.gate_up.weight, [&](auto matrix) {
        dispatch_small_shared_gate(static_cast<const __nv_bfloat16*>(x.data), matrix,
                                   s.shared_activation_f32, tokens, stream);
    });
}

void launch_group_tiles(const int* ids, ExpertSubsetKind subset, const int* mask, const Storage& s,
                        int assignments, int columns, CudaExecutionView execution) {
    const int tiles   = histogram_tiles(assignments);
    const auto stream = execution.stream();
    const int device  = execution.device().index();
    static std::array<std::atomic<int>, 32> cached_blocks{};
    int blocks_per_sm = 0;
    if (device >= 0 && device < int(cached_blocks.size())) {
        blocks_per_sm = cached_blocks[device].load(std::memory_order_relaxed);
    }
    if (blocks_per_sm <= 0) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, wide::group_tiles_coop_h2048, E, 0));
        if (device >= 0 && device < int(cached_blocks.size()) && blocks_per_sm > 0) {
            cached_blocks[device].store(blocks_per_sm, std::memory_order_relaxed);
        }
    }
    if (blocks_per_sm > 0 && tiles <= blocks_per_sm * execution.multiprocessor_count()) {
        cudaLaunchAttribute cooperative{};
        cooperative.id              = cudaLaunchAttributeCooperative;
        cooperative.val.cooperative = 1;
        cudaLaunchConfig_t config{};
        config.gridDim          = dim3(tiles);
        config.blockDim         = dim3(E);
        config.dynamicSmemBytes = 0;
        config.stream           = stream;
        config.attrs            = &cooperative;
        config.numAttrs         = 1;
        CUDA_CHECK(cudaLaunchKernelEx(&config, wide::group_tiles_coop_h2048, ids, subset, mask,
                                      s.groups, s.gate_work_cursor, s.down_work_cursor,
                                      s.histograms, assignments, tiles, columns));
        return;
    }
    wide::count_tiles<<<tiles, E, 0, stream>>>(ids, subset, mask, s.histograms, assignments);
    CUDA_CHECK(cudaGetLastError());
    wide::scan_tiles<<<1, E, 0, stream>>>(s.groups, s.gate_work_cursor, s.down_work_cursor,
                                          s.histograms, tiles, columns);
    CUDA_CHECK(cudaGetLastError());
    wide::index_routes<<<(assignments + 255) / 256, 256, 0, stream>>>(ids, subset, mask, s.groups,
                                                                      assignments);
    CUDA_CHECK(cudaGetLastError());
}

template <class SharedMatrix, class Output>
void dispatch_small_shared_down_only(const float* act, SharedMatrix matrix, const float* beta,
                                     Output output, int tokens, cudaStream_t stream) {
    constexpr int kWarps = 4;
    decode::small_shared_down_only<kWarps, Output, SharedMatrix>
        <<<dim3(H / kWarps, tokens), kWarps * 32, 0, stream>>>(act, matrix, beta, output);
    CUDA_CHECK(cudaGetLastError());
}

void launch_small_shared_down_only(const Tensor& x, const ScaledSwiGLUTerm& shared,
                                   MoeEpilogue mode, Tensor& destination, const Storage& s,
                                   TokenValidity validity, CudaExecutionView execution) {
    const auto stream = execution.stream();
    const auto* beta  = static_cast<const float*>(shared.coefficients.data);
    with_shared_matrix(shared.weights.down.weight, [&](auto matrix) {
        with_output(
            destination, mode,
            [&](auto output) {
                dispatch_small_shared_down_only(s.shared_activation_f32, matrix, beta, output,
                                                x.ne[1], stream);
            },
            validity);
    });
}

template <int Columns, int Rows, int BK, int Stages, int RowWarps = 0, int ColWarps = 0,
          int MinBlocks = 0, class SharedMatrix>
void dispatch_wide_shared_gate(const __nv_bfloat16* input, SharedMatrix matrix, const Storage& s,
                               int tokens, const __nv_bfloat16* ctrl_data, float* scores,
                               float* shared_gate, bool routed, TokenValidity validity,
                               cudaStream_t stream) {
    constexpr bool IsBf16   = std::is_same_v<SharedMatrix, decode::Bf16SharedMatrix>;
    constexpr int RouteRows = IsBf16 ? (2 * Rows) : Rows;
    constexpr int kThreads  = (RowWarps > 0 ? RowWarps * ColWarps : 4) * 32;
    const int route_blocks  = ctrl_data ? (routed ? (E + RouteRows) / RouteRows : 1) : 0;
    wide::wide_shared_mma<true, Columns, Rows, BK, Stages, SharedMatrix, FloatContribution, false,
                          RowWarps, ColWarps, MinBlocks>
        <<<dim3(I / Rows + route_blocks, (tokens + Columns - 1) / Columns), kThreads, 0, stream>>>(
            input, matrix, s, nullptr, nullptr, FloatContribution{}, tokens, ctrl_data, scores,
            shared_gate, validity);
    CUDA_CHECK(cudaGetLastError());
}

void launch_wide_shared_gate(const Tensor& x, const ScaledSwiGLUTerm& shared, const Storage& s,
                             const Weight* control, float* scores, float* shared_gate,
                             bool routed, TokenValidity validity, CudaExecutionView execution) {
    const auto stream     = execution.stream();
    const int tokens      = x.ne[1];
    const auto* input     = static_cast<const __nv_bfloat16*>(x.data);
    const auto* ctrl_data = control ? static_cast<const __nv_bfloat16*>(control->qdata) : nullptr;

    with_shared_matrix(shared.weights.gate_up.weight, [&](auto matrix) {
        constexpr bool IsBf16 = std::is_same_v<decltype(matrix), decode::Bf16SharedMatrix>;
        if (tokens <= kSingleBlock) {
            // Small-M high-occupancy tile (M=17..64): Rows=16, BK=128 -> 41 CTAs (BF16, 3-stage)
            // or 49 CTAs (FP8, 4-stage async cp.async) at M=24, saturating GDDR7 Little's Law.
            constexpr int Stages = IsBf16 ? 3 : 4;
            dispatch_wide_shared_gate<32, 16, 128, Stages>(input, matrix, s, tokens, ctrl_data,
                                                           scores, shared_gate, routed, validity,
                                                           stream);
        } else if (tokens >= 1024) {
            if constexpr (IsBf16) {
                // Wide prefill BF16 (M>=1024): 128x32 (8 warps, 48 KiB -> 2 CTAs/SM);
                // 336 CTAs @ M=2048 fits in 1 wave on PRO 6000 (376) and RTX 5090 (340).
                dispatch_wide_shared_gate<128, 32, 64, 2, 2, 4, 2>(
                    input, matrix, s, tokens, ctrl_data, scores, shared_gate, routed, validity,
                    stream);
            } else {
                // Wide prefill FP8 (M>=1024): 64x64 (8 warps, 32 KiB -> 3 CTAs/SM, 50% higher AI);
                // 416 CTAs @ M=2048 fits in 1 wave on PRO 6000 (564) and RTX 5090 (510).
                dispatch_wide_shared_gate<64, 64, 64, 2, 4, 2, 3>(
                    input, matrix, s, tokens, ctrl_data, scores, shared_gate, routed, validity,
                    stream);
            }
        } else {
            dispatch_wide_shared_gate<64, 32, 64, 3>(input, matrix, s, tokens, ctrl_data, scores,
                                                     shared_gate, routed, validity, stream);
        }
    });
}

template <int Columns, int Rows, int BK, int Stages, bool Bf16Contributions, int RowWarps = 0,
          int ColWarps = 0, class SharedMatrix, class Output>
void dispatch_wide_shared_down(const __nv_bfloat16* input, SharedMatrix matrix, const Storage& s,
                               const float* alpha, const float* beta, Output output, int tokens,
                               bool pdl_dependent, cudaStream_t stream) {
    constexpr int kThreads = (RowWarps > 0 ? RowWarps * ColWarps : 4) * 32;
    const dim3 grid(H / Rows, (tokens + Columns - 1) / Columns);
    if (pdl_dependent) {
        CUDA_CHECK(pdl::launch_dependent(
            {grid, dim3(kThreads), 0, stream},
            wide::wide_shared_mma<false, Columns, Rows, BK, Stages, SharedMatrix, Output,
                                  Bf16Contributions, RowWarps, ColWarps>,
            input, matrix, s, alpha, beta, output, tokens,
            static_cast<const __nv_bfloat16*>(nullptr), static_cast<float*>(nullptr),
            static_cast<float*>(nullptr), TokenValidity{}));
    } else {
        wide::wide_shared_mma<false, Columns, Rows, BK, Stages, SharedMatrix, Output,
                              Bf16Contributions, RowWarps, ColWarps>
            <<<grid, kThreads, 0, stream>>>(input, matrix, s, alpha, beta, output, tokens);
        CUDA_CHECK(cudaGetLastError());
    }
}

void launch_wide_shared_down(const Tensor& x, const ScaledSwiGLUTerm& shared,
                             const ExpertRoutes& routes, MoeEpilogue mode, Tensor& destination,
                             const Storage& s, TokenValidity validity, bool pdl_dependent,
                             bool bf16_contributions, CudaExecutionView execution) {
    const auto stream = execution.stream();
    const int tokens  = x.ne[1];
    const auto* input = static_cast<const __nv_bfloat16*>(x.data);
    const auto* alpha = static_cast<const float*>(routes.coefficients.data);
    const auto* beta  = static_cast<const float*>(shared.coefficients.data);

    with_shared_matrix(shared.weights.down.weight, [&](auto matrix) {
        with_output(
            destination, mode,
            [&](auto output) {
                const auto dispatch = [&]<bool Bf16>() {
                    if (tokens <= kSingleBlock) {
                        // Small-M high-occupancy tile (M=17..64): Rows=16 -> 128 CTAs at M=24 (4x more
                        // SMs and 4x higher routed-reduction parallelism than Rows=64), 3-stage async.
                        dispatch_wide_shared_down<32, 16, 64, 3, Bf16>(
                            input, matrix, s, alpha, beta, output, tokens, pdl_dependent, stream);
                    } else {
                        dispatch_wide_shared_down<64, 64, 64, 2, Bf16>(
                            input, matrix, s, alpha, beta, output, tokens, pdl_dependent, stream);
                    }
                };
                if (bf16_contributions) {
                    dispatch.template operator()<true>();
                } else {
                    dispatch.template operator()<false>();
                }
            },
            validity);
    });
}

template <bool Gate, int Cols>
void dispatch_indexed_grouped_mma(const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
                                  const Storage& s, float gu_div, float dn_div, int max_jobs,
                                  int sms, cudaStream_t stream) {
    using S            = block_scaled::nvfp4::Schedule<Shape, Cols, Gate>;
    constexpr int rows = Gate ? I : H;
    const int blocks   = std::min(max_jobs * (rows / S::rows), sms * 6);
    block_scaled::nvfp4::grouped_mma<Shape, Cols, Gate, false><<<blocks, S::threads, 0, stream>>>(
        Gate ? s.input_codes : s.product_codes, Gate ? s.input_scales : s.product_scales,
        Gate ? experts.bank.gate_up : experts.bank.down, Gate ? gu_div : dn_div, dn_div, s.groups,
        s.product_codes, s.product_scales, s.contributions,
        static_cast<const float*>(routes.coefficients.data), nullptr, 1);
    CUDA_CHECK(cudaGetLastError());
}

// Regime 3 indexed-bank W4A4 fallback using deterministic grouped_mma (Atomic = false).
void launch_indexed_grouped_mma(const Tensor& x, const CudaSwiGLUExperts& experts,
                                const ExpertRoutes& routes, const Storage& s, int columns,
                                CudaExecutionView execution) {
    const int tokens      = x.ne[1];
    const int assignments = tokens * K;
    const auto stream     = execution.stream();
    const float gu_div    = experts.activation_calibration.gate_up.scalar_divisor();
    const float dn_div    = experts.activation_calibration.down.scalar_divisor();

    wide::quantize_token_a4_input<<<(tokens * (H / 16) + 255) / 256, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), s.input_codes, s.input_scales, gu_div, tokens);
    CUDA_CHECK(cudaGetLastError());

    const int sms      = execution.multiprocessor_count();
    const int max_jobs = assignments / columns + E;

    if (columns == 32) {
        dispatch_indexed_grouped_mma<true, 32>(experts, routes, s, gu_div, dn_div, max_jobs, sms,
                                               stream);
        dispatch_indexed_grouped_mma<false, 32>(experts, routes, s, gu_div, dn_div, max_jobs, sms,
                                                stream);
    } else {
        dispatch_indexed_grouped_mma<true, 64>(experts, routes, s, gu_div, dn_div, max_jobs, sms,
                                               stream);
        dispatch_indexed_grouped_mma<false, 64>(experts, routes, s, gu_div, dn_div, max_jobs, sms,
                                                stream);
    }
}

template <bool Small, bool Packed>
void dispatch_router_a4_kernel(const Tensor& x, const Weight& control, float* scores,
                               const Storage& s, TokenValidity validity, float gu_div,
                               cudaStream_t stream) {
    constexpr int kWarps   = 4;
    constexpr int blocks_x = (E + 1 + kWarps - 1) / kWarps; // 65 CTAs
    decode::decode_router_a4<kWarps, Small, Packed><<<blocks_x, kWarps * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const __nv_bfloat16*>(control.qdata), scores, validity, x.ne[1], s.small_input,
        gu_div);
    CUDA_CHECK(cudaGetLastError());
}

template <class SharedMatrix>
void dispatch_decode_gate_kernel(const Tensor& x, const ExpertMatrixDeviceView& bank,
                                 const int* ids, ExpertSubsetKind subset, const int* mask,
                                 const Storage& s, SharedMatrix shared_gu, bool programmatic_input,
                                 cudaStream_t stream) {
    constexpr bool has_shared = !std::is_same_v<SharedMatrix, decode::NoShared>;
    const dim3 grid(I / 4, K + (has_shared ? 1 : 0));
    if (programmatic_input) {
        CUDA_CHECK(pdl::launch_dependent(
            {grid, dim3(128), 0, stream}, decode::decode_vector_gate<SharedMatrix>,
            static_cast<const __nv_bfloat16*>(x.data), bank, ids, subset, mask, s.vector_product,
            shared_gu, s.shared_activation_f32));
    } else {
        decode::decode_vector_gate<SharedMatrix><<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), bank, ids, subset, mask, s.vector_product,
            shared_gu, s.shared_activation_f32);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <bool Packed, class SharedMatrix>
void dispatch_small_gate_kernel(const Tensor& x, const ExpertMatrixDeviceView& bank,
                                const Storage& s, ExpertSubsetKind subset, const int* mask,
                                float gu_div, float dn_div, int gate_grid,
                                SharedMatrix shared_gu, bool programmatic_input,
                                cudaStream_t stream) {
    constexpr bool has_shared = !std::is_same_v<SharedMatrix, decode::NoShared>;
    const int total_grid      = gate_grid + (has_shared ? (I / 8) : 0);
    if (programmatic_input) {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(total_grid), dim3(256), 0, stream},
            small_batch::small_vector_gate<Packed, SharedMatrix>,
            static_cast<const __nv_bfloat16*>(x.data), bank, s.small_groups, subset, mask,
            s.vector_product, s.small_input, s.small_product, gu_div, dn_div, x.ne[1], shared_gu,
            s.shared_activation_f32));
    } else {
        small_batch::small_vector_gate<Packed, SharedMatrix><<<total_grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), bank, s.small_groups, subset, mask,
            s.vector_product, s.small_input, s.small_product, gu_div, dn_div, x.ne[1], shared_gu,
            s.shared_activation_f32);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <bool Packed, class SharedMatrix, class Output>
void dispatch_small_down_shared(const Storage& s, const ExpertMatrixDeviceView& down_bank,
                                const float* alpha, ExpertSubsetKind subset, const int* mask,
                                int tokens, float dn_div, Output output,
                                decode::SharedDownReader<SharedMatrix> reader,
                                cudaStream_t stream) {
    constexpr int kDownRows = 4;
    constexpr int kDownGrid = H / kDownRows; // 512 CTAs -> 1 wave @ 4 CTAs/SM on PRO 6000 & 5090
    CUDA_CHECK(pdl::launch_dependent(
        {dim3(kDownGrid), dim3(256), 0, stream},
        small_batch::small_vector_down<Packed, kDownRows, Output,
                                       decode::SharedDownReader<SharedMatrix>>,
        s.vector_product, s.small_product, down_bank, s.small_groups, alpha, subset, mask, tokens,
        dn_div, output, reader));
}

template <bool Packed, class Output>
void dispatch_small_down_routed(const Storage& s, const ExpertMatrixDeviceView& down_bank,
                                const float* alpha, ExpertSubsetKind subset, const int* mask,
                                int tokens, float dn_div, Output output, cudaStream_t stream) {
    constexpr int kDownRows = 4;
    constexpr int kDownGrid = H / kDownRows;
    CUDA_CHECK(pdl::launch_dependent(
        {dim3(kDownGrid), dim3(256), 0, stream},
        small_batch::small_vector_down<Packed, kDownRows, Output, decode::NoShared>,
        s.vector_product, s.small_product, down_bank, s.small_groups, alpha, subset, mask, tokens,
        dn_div, output, decode::NoShared{}));
}

template <bool Packed>
void launch_small_regime_impl(const Tensor& x, const CudaSwiGLUExperts& experts, const float* alpha,
                              ExpertSubsetKind subset, const int* mask,
                              const ScaledSwiGLUTerm* shared, MoeEpilogue mode, Tensor& destination,
                              const Storage& s, TokenValidity validity, CudaExecutionView execution,
                              bool programmatic_input, float gu_div, float dn_div) {
    const int tokens    = x.ne[1];
    const auto stream   = execution.stream();
    const int sms       = execution.multiprocessor_count();
    constexpr int kRows = Packed ? 16 : 8;
    const int max_tiles = std::min(tokens * K, E) * (I / kRows);
    const int gate_grid = std::min(max_tiles, 4 * sms);

    if (shared) {
        with_shared_matrix(shared->weights.gate_up.weight, [&](auto matrix) {
            dispatch_small_gate_kernel<Packed>(x, experts.bank.gate_up, s, subset, mask, gu_div,
                                               dn_div, gate_grid, matrix, programmatic_input,
                                               stream);
        });
    } else {
        dispatch_small_gate_kernel<Packed>(x, experts.bank.gate_up, s, subset, mask, gu_div, dn_div,
                                           gate_grid, decode::NoShared{}, programmatic_input,
                                           stream);
    }

    if (shared) {
        with_shared_matrix(shared->weights.down.weight, [&](auto matrix) {
            const decode::SharedDownReader<decltype(matrix)> reader{
                matrix, s.shared_activation_f32,
                static_cast<const float*>(shared->coefficients.data)};
            with_output(
                destination, mode,
                [&](auto output) {
                    dispatch_small_down_shared<Packed>(s, experts.bank.down, alpha, subset, mask,
                                                       tokens, dn_div, output, reader, stream);
                },
                validity);
        });
    } else {
        with_output(
            destination, mode,
            [&](auto output) {
                dispatch_small_down_routed<Packed>(s, experts.bank.down, alpha, subset, mask,
                                                   tokens, dn_div, output, stream);
            },
            validity);
    }
}

bool supports_route_group_cluster(int device, int cluster_dim) {
    static std::array<std::atomic<int>, 32> cached_max{};
    if (device < 0 || device >= static_cast<int>(cached_max.size())) return false;
    int max_size = cached_max[device].load(std::memory_order_relaxed);
    if (max_size == 0) {
        cudaLaunchConfig_t query{};
        query.gridDim          = dim3(8);
        query.blockDim         = dim3(E);
        query.dynamicSmemBytes = 0;
        int potential          = 0;
        if (cudaOccupancyMaxPotentialClusterSize(&potential, wide::wide_route_select_and_group,
                                                 &query) == cudaSuccess &&
            potential > 0) {
            max_size = potential;
        } else {
            max_size = -1;
        }
        cached_max[device].store(max_size, std::memory_order_relaxed);
    }
    return max_size >= cluster_dim;
}

void launch_wide_route_select_and_group(const float* scores, const ExpertRoutes& routes,
                                        const Tensor& shared_gate, ExpertSubset subset,
                                        const Storage& s, int tokens, int columns,
                                        TokenValidity validity, CudaExecutionView execution) {
    const auto stream  = execution.stream();
    const int num_ctas = (tokens + 7) / 8;
    auto* ids          = static_cast<int*>(routes.ids.data);
    auto* alpha        = static_cast<float*>(routes.coefficients.data);
    auto* beta         = static_cast<float*>(shared_gate.data);
    const auto* mask   = static_cast<const int*>(subset.mask.data);

    if (num_ctas >= 2 && num_ctas <= 8 &&
        supports_route_group_cluster(execution.device().index(), num_ctas)) {
        cudaLaunchAttribute attrs[2]{};
        attrs[0].id               = cudaLaunchAttributeClusterDimension;
        attrs[0].val.clusterDim.x = static_cast<unsigned>(num_ctas);
        attrs[0].val.clusterDim.y = 1;
        attrs[0].val.clusterDim.z = 1;
        attrs[1].id               = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[1].val.programmaticStreamSerializationAllowed = 1;

        cudaLaunchConfig_t config{};
        config.gridDim          = dim3(static_cast<unsigned>(num_ctas));
        config.blockDim         = dim3(E);
        config.dynamicSmemBytes = 0;
        config.stream           = stream;
        config.attrs            = attrs;
        config.numAttrs         = 2;

        CUDA_CHECK(cudaLaunchKernelEx(&config, wide::wide_route_select_and_group, scores, ids,
                                      alpha, beta, subset.kind, mask, s.groups, s.gate_work_cursor,
                                      s.down_work_cursor, tokens, columns, validity));
        return;
    }

    CUDA_CHECK(pdl::launch_dependent({dim3(num_ctas), dim3(E), 0, stream},
                                     wide::wide_route_selection, scores, ids, alpha, beta, tokens,
                                     validity));
    CUDA_CHECK(pdl::launch_dependent({dim3(1), dim3(E), 0, stream}, wide::group_small_h2048, ids,
                                     subset.kind, mask, s.groups, s.gate_work_cursor,
                                     s.down_work_cursor, tokens * K, columns));
}

} // namespace

void launch_control_shared(const Tensor& x, const SwiGLUProfile& routed_profile,
                           const MoeWeights& weights, const ExpertRoutes& routes,
                           ExpertSubset subset, const Tensor& shared_gate, float* scores,
                           const Storage& s, TokenValidity validity, CudaExecutionView execution) {
    const int tokens  = x.ne[1];
    const auto stream = execution.stream();
    const bool routed = subset.kind != ExpertSubsetKind::None;

    if (tokens <= kSmallBatch) {
        if (!routed) {
            routing::launch_shared_gate(x, weights.control, shared_gate, validity, execution);
            const ScaledSwiGLUTerm term{weights.shared, shared_gate};
            launch_small_shared_gate(x, term, s, execution);
            return;
        }
        const bool is_small = tokens > kDecode;
        const bool is_a4    =
            is_small && use_a4(routed_profile, weights.routed.activation_calibration, tokens);
        const float gu_div =
            is_a4 ? weights.routed.activation_calibration.gate_up.scalar_divisor() : 1.0F;

        if (!is_small) {
            dispatch_router_a4_kernel<false, false>(x, weights.control, scores, s, validity, gu_div,
                                                    stream);
        } else if (is_a4) {
            dispatch_router_a4_kernel<true, true>(x, weights.control, scores, s, validity, gu_div,
                                                  stream);
        } else {
            dispatch_router_a4_kernel<true, false>(x, weights.control, scores, s, validity, gu_div,
                                                   stream);
        }

        if (is_small) {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(1), dim3(E), 0, stream}, small_batch::decode_select<true>, scores,
                static_cast<int*>(routes.ids.data), static_cast<float*>(routes.coefficients.data),
                static_cast<float*>(shared_gate.data), validity, tokens, s.small_groups));
        } else {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(1), dim3(32), 0, stream}, small_batch::decode_select<false>, scores,
                static_cast<int*>(routes.ids.data), static_cast<float*>(routes.coefficients.data),
                static_cast<float*>(shared_gate.data), validity, 1, s.small_groups));
        }
        return;
    }

    // Regime 3 (T >= 17): fused BF16 router + shared gate/up MMA, then top-8 selection
    // (+ fused Blackwell DSMEM cluster grouping for T = 17..64).
    const ScaledSwiGLUTerm term{weights.shared, shared_gate};
    launch_wide_shared_gate(x, term, s, &weights.control, routed ? scores : nullptr,
                            static_cast<float*>(shared_gate.data), routed, validity, execution);
    if (!routed) return;
    if (tokens <= kSingleBlock) {
        const bool use_tma =
            use_a4(routed_profile, weights.routed.activation_calibration, tokens) &&
            tma::supports_bank(weights.routed.bank);
        const int columns  = use_tma ? tma_columns(tokens) : job_columns(tokens);
        launch_wide_route_select_and_group(scores, routes, shared_gate, subset, s, tokens, columns,
                                           validity, execution);
    } else {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3((tokens + 7) / 8), dim3(256), 0, stream}, wide::wide_route_selection, scores,
            static_cast<int*>(routes.ids.data), static_cast<float*>(routes.coefficients.data),
            static_cast<float*>(shared_gate.data), tokens, validity));
    }
}

void launch(const Tensor& x, const SwiGLUProfile& profile, const CudaSwiGLUExperts& experts,
            const ExpertRoutes& routes, ExpertSubset subset, const ScaledSwiGLUTerm* shared,
            MoeEpilogue mode, Tensor& destination, const Storage& s, TokenValidity validity,
            CudaExecutionView execution, bool programmatic_input, bool shared_prepared,
            bool small_groups_prepared, bool small_input_prepared) {
    const int tokens  = x.ne[1];
    const auto stream = execution.stream();
    const int sms     = execution.multiprocessor_count();

    if (subset.kind == ExpertSubsetKind::None) {
        if (!shared) {
            if (mode == MoeEpilogue::Write) launch_zero(destination, execution);
            return;
        }
        if (tokens <= kSmallBatch) {
            if (!shared_prepared) launch_small_shared_gate(x, *shared, s, execution);
            launch_small_shared_down_only(x, *shared, mode, destination, s, validity, execution);
        } else {
            if (!shared_prepared) {
                launch_wide_shared_gate(x, *shared, s, nullptr, nullptr, nullptr, false, validity,
                                        execution);
            }
            launch_wide_shared_down(x, *shared, routes, mode, destination, s, validity, false,
                                    false, execution);
        }
        return;
    }

    const auto* ids   = static_cast<const int*>(routes.ids.data);
    const auto* alpha = static_cast<const float*>(routes.coefficients.data);
    const auto* mask  = static_cast<const int*>(subset.mask.data);

    // =========================================================================
    // Regime 1: T = 1 (B=1 raw decode)
    // =========================================================================
    if (tokens <= kDecode) {
        if (shared) {
            with_shared_matrix(shared->weights.gate_up.weight, [&](auto matrix) {
                dispatch_decode_gate_kernel(x, experts.bank.gate_up, ids, subset.kind, mask, s,
                                            matrix, programmatic_input, stream);
            });
        } else {
            dispatch_decode_gate_kernel(x, experts.bank.gate_up, ids, subset.kind, mask, s,
                                        decode::NoShared{}, programmatic_input, stream);
        }
        if (shared) {
            with_shared_matrix(shared->weights.down.weight, [&](auto matrix) {
                const decode::SharedDownReader<decltype(matrix)> reader{
                    matrix, s.shared_activation_f32,
                    static_cast<const float*>(shared->coefficients.data)};
                with_output(
                    destination, mode,
                    [&](auto output) {
                        decode::launch_decode_down(s.vector_product, experts.bank.down, ids, alpha,
                                                   subset.kind, mask, output, execution, reader);
                    },
                    validity);
            });
        } else {
            with_output(
                destination, mode,
                [&](auto output) {
                    decode::launch_decode_down(s.vector_product, experts.bank.down, ids, alpha,
                                               subset.kind, mask, output, execution);
                },
                validity);
        }
        return;
    }

    // =========================================================================
    // Regime 2: T = 2..16 (B=1 MTP verify M=3..8, B=8 raw M=8)
    // =========================================================================
    if (tokens <= kSmallBatch) {
        const bool is_a4 = use_a4(profile, experts.activation_calibration, tokens);
        const float gu_div =
            is_a4 ? experts.activation_calibration.gate_up.scalar_divisor() : 1.0F;
        const float dn_div =
            is_a4 ? experts.activation_calibration.down.scalar_divisor() : 1.0F;

        if (is_a4 && !small_input_prepared) {
            small_batch::quantize_small_input<<<tokens, H / 16, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data), s.small_input, gu_div);
            CUDA_CHECK(cudaGetLastError());
            programmatic_input = true;
        }
        if (!small_groups_prepared) {
            small_batch::group_routes<<<1, E, 0, stream>>>(ids, tokens, s.small_groups);
            CUDA_CHECK(cudaGetLastError());
            programmatic_input = true;
        }

        if (is_a4) {
            launch_small_regime_impl<true>(x, experts, alpha, subset.kind, mask, shared, mode,
                                           destination, s, validity, execution, programmatic_input,
                                           gu_div, dn_div);
        } else {
            launch_small_regime_impl<false>(x, experts, alpha, subset.kind, mask, shared, mode,
                                            destination, s, validity, execution, programmatic_input,
                                            gu_div, dn_div);
        }
        return;
    }

    // =========================================================================
    // Regime 3: T >= 17 (B=8 MTP-2 M=24, B=8 DFlash2 M=64, prefill)
    // =========================================================================
    const int assignments = tokens * K;
    const bool is_a4      = use_a4(profile, experts.activation_calibration, tokens);
    const bool use_tma    = is_a4 && tma::supports_bank(experts.bank);
    const int columns     = use_tma ? tma_columns(tokens) : job_columns(tokens);

    bool prep_pdl_dependent = programmatic_input;
    if (tokens <= kSingleBlock) {
        if (!shared_prepared) {
            wide::group_small_h2048<<<1, E, 0, stream>>>(ids, subset.kind, mask, s.groups,
                                                         s.gate_work_cursor, s.down_work_cursor,
                                                         assignments, columns);
            CUDA_CHECK(cudaGetLastError());
            prep_pdl_dependent = true;
        }
    } else {
        launch_group_tiles(ids, subset.kind, mask, s, assignments, columns, execution);
        prep_pdl_dependent = true;
    }

    if (is_a4) {
        if (use_tma) {
            const float gu_div = experts.activation_calibration.gate_up.scalar_divisor();
            const float dn_div = experts.activation_calibration.down.scalar_divisor();
            const int max_jobs = std::min(assignments, E) + assignments / columns;
            if (prep_pdl_dependent) {
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(tokens), dim3(H / 16), 0, stream}, wide::prepare_tma_a4_input,
                    static_cast<const __nv_bfloat16*>(x.data), s.input_codes, s.input_scales,
                    s.groups, gu_div, tokens));
            } else {
                wide::prepare_tma_a4_input<<<tokens, H / 16, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(x.data), s.input_codes, s.input_scales,
                    s.groups, gu_div, tokens);
                CUDA_CHECK(cudaGetLastError());
            }
            tma::launch_contract(true, columns, experts.bank.gate_up, gu_div, dn_div, s, max_jobs,
                                 tokens, true, execution);
            tma::launch_contract(false, columns, experts.bank.down, gu_div, dn_div, s, max_jobs,
                                 tokens, true, execution);
        } else {
            launch_indexed_grouped_mma(x, experts, routes, s, columns, execution);
        }
    } else {
        const int max_jobs    = std::min(assignments, E) + assignments / columns;
        const int gate_blocks = std::min(max_jobs * (I / 8), 4 * sms);
        const int down_blocks = std::min(max_jobs * (H / 16), 4 * sms);
        wide::grouped_a16_gate<<<gate_blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), experts.bank.gate_up, s.groups,
            s.vector_product, columns);
        CUDA_CHECK(cudaGetLastError());
        wide::grouped_a16_down<<<down_blocks, 256, 0, stream>>>(
            s.vector_product, experts.bank.down, s.groups, s.contributions, columns);
        CUDA_CHECK(cudaGetLastError());
    }

    if (shared) {
        if (!shared_prepared) {
            launch_wide_shared_gate(x, *shared, s, nullptr, nullptr, nullptr, false, validity,
                                    execution);
        }
        launch_wide_shared_down(x, *shared, routes, mode, destination, s, validity,
                                shared_prepared && use_tma, use_tma, execution);
    } else {
        with_output(
            destination, mode,
            [&](auto output) {
                const int elements = tokens * H;
                const dim3 grid((elements + 255) / 256);
                if (use_tma) {
                    CUDA_CHECK(pdl::launch_dependent(
                        {grid, dim3(256), 0, stream},
                        wide::reduce_contributions<decltype(output), true>, s, alpha, output,
                        elements));
                } else {
                    wide::reduce_contributions<decltype(output), false>
                        <<<grid, 256, 0, stream>>>(s, alpha, output, elements);
                    CUDA_CHECK(cudaGetLastError());
                }
            },
            validity);
    }
}

void launch_split3(const Tensor& x, const SwiGLUProfile& profile, const CudaSwiGLUExperts& experts,
                   const ExpertRoutes& routes, const Tensor& expert_mask,
                   const ScaledSwiGLUTerm& shared, MoeSplit3Outputs outputs, const Storage& s,
                   TokenValidity validity, CudaExecutionView execution, bool programmatic_input,
                   bool shared_prepared, bool small_groups_prepared, bool small_input_prepared) {
    const int tokens  = x.ne[1];
    const auto stream = execution.stream();
    const int sms     = execution.multiprocessor_count();
    const auto* ids   = static_cast<const int*>(routes.ids.data);
    const auto* alpha = static_cast<const float*>(routes.coefficients.data);
    const auto* mask  = static_cast<const int*>(expert_mask.data);
    const Split3BfloatResult split_out{
        static_cast<__nv_bfloat16*>(outputs.shared.data),
        static_cast<__nv_bfloat16*>(outputs.routed_ones.data),
        static_cast<__nv_bfloat16*>(outputs.routed_zeros.data),
        ids,
        mask,
        validity,
    };

    // Regime 1: T = 1 (single-token decode)
    if (tokens <= kDecode) {
        with_shared_matrix(shared.weights.gate_up.weight, [&](auto matrix) {
            dispatch_decode_gate_kernel(x, experts.bank.gate_up, ids, ExpertSubsetKind::All,
                                        nullptr, s, matrix, programmatic_input, stream);
        });
        with_shared_matrix(shared.weights.down.weight, [&](auto matrix) {
            const decode::SharedDownReader<decltype(matrix)> reader{
                matrix, s.shared_activation_f32,
                static_cast<const float*>(shared.coefficients.data)};
            decode::launch_decode_down(s.vector_product, experts.bank.down, ids, alpha,
                                       ExpertSubsetKind::All, nullptr, split_out, execution,
                                       reader);
        });
        return;
    }

    // Regime 2: T = 2..16 (B=1/B=2 DFlash2 verify M=8..16)
    if (tokens <= kSmallBatch) {
        const bool is_a4 = use_a4(profile, experts.activation_calibration, tokens);
        const float gu_div =
            is_a4 ? experts.activation_calibration.gate_up.scalar_divisor() : 1.0F;
        const float dn_div =
            is_a4 ? experts.activation_calibration.down.scalar_divisor() : 1.0F;
        if (is_a4 && !small_input_prepared) {
            small_batch::quantize_small_input<<<tokens, H / 16, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data), s.small_input, gu_div);
            CUDA_CHECK(cudaGetLastError());
            programmatic_input = true;
        }
        if (!small_groups_prepared) {
            small_batch::group_routes<<<1, E, 0, stream>>>(ids, tokens, s.small_groups);
            CUDA_CHECK(cudaGetLastError());
            programmatic_input = true;
        }
        const auto run_small = [&]<bool Packed>() {
            constexpr int kRows = Packed ? 16 : 8;
            const int max_tiles = std::min(tokens * K, E) * (I / kRows);
            const int gate_grid = std::min(max_tiles, 4 * sms);
            with_shared_matrix(shared.weights.gate_up.weight, [&](auto matrix) {
                dispatch_small_gate_kernel<Packed>(x, experts.bank.gate_up, s,
                                                   ExpertSubsetKind::All, nullptr, gu_div, dn_div,
                                                   gate_grid, matrix, programmatic_input, stream);
            });
            with_shared_matrix(shared.weights.down.weight, [&](auto matrix) {
                const decode::SharedDownReader<decltype(matrix)> reader{
                    matrix, s.shared_activation_f32,
                    static_cast<const float*>(shared.coefficients.data)};
                dispatch_small_down_shared<Packed>(s, experts.bank.down, alpha,
                                                   ExpertSubsetKind::All, nullptr, tokens, dn_div,
                                                   split_out, reader, stream);
            });
        };
        if (is_a4) {
            run_small.template operator()<true>();
        } else {
            run_small.template operator()<false>();
        }
        return;
    }

    // Regime 3: T >= 17 (B=3..8 DFlash2 verify & prefill)
    const int assignments   = tokens * K;
    const bool is_a4        = use_a4(profile, experts.activation_calibration, tokens);
    const bool use_tma      = is_a4 && tma::supports_bank(experts.bank);
    const int columns       = use_tma ? tma_columns(tokens) : job_columns(tokens);
    bool prep_pdl_dependent = programmatic_input;
    if (tokens <= kSingleBlock) {
        if (!shared_prepared) {
            wide::group_small_h2048<<<1, E, 0, stream>>>(ids, ExpertSubsetKind::All, nullptr,
                                                         s.groups, s.gate_work_cursor,
                                                         s.down_work_cursor, assignments, columns);
            CUDA_CHECK(cudaGetLastError());
            prep_pdl_dependent = true;
        }
    } else {
        launch_group_tiles(ids, ExpertSubsetKind::All, nullptr, s, assignments, columns, execution);
        prep_pdl_dependent = true;
    }

    if (is_a4) {
        if (use_tma) {
            const float gu_div = experts.activation_calibration.gate_up.scalar_divisor();
            const float dn_div = experts.activation_calibration.down.scalar_divisor();
            const int max_jobs = std::min(assignments, E) + assignments / columns;
            if (prep_pdl_dependent) {
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(tokens), dim3(H / 16), 0, stream}, wide::prepare_tma_a4_input,
                    static_cast<const __nv_bfloat16*>(x.data), s.input_codes, s.input_scales,
                    s.groups, gu_div, tokens));
            } else {
                wide::prepare_tma_a4_input<<<tokens, H / 16, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(x.data), s.input_codes, s.input_scales,
                    s.groups, gu_div, tokens);
                CUDA_CHECK(cudaGetLastError());
            }
            tma::launch_contract(true, columns, experts.bank.gate_up, gu_div, dn_div, s, max_jobs,
                                 tokens, true, execution);
            tma::launch_contract(false, columns, experts.bank.down, gu_div, dn_div, s, max_jobs,
                                 tokens, true, execution);
        } else {
            launch_indexed_grouped_mma(x, experts, routes, s, columns, execution);
        }
    } else {
        const int max_jobs    = std::min(assignments, E) + assignments / columns;
        const int gate_blocks = std::min(max_jobs * (I / 8), 4 * sms);
        const int down_blocks = std::min(max_jobs * (H / 16), 4 * sms);
        wide::grouped_a16_gate<<<gate_blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), experts.bank.gate_up, s.groups,
            s.vector_product, columns);
        CUDA_CHECK(cudaGetLastError());
        wide::grouped_a16_down<<<down_blocks, 256, 0, stream>>>(
            s.vector_product, experts.bank.down, s.groups, s.contributions, columns);
        CUDA_CHECK(cudaGetLastError());
    }

    if (!shared_prepared) {
        launch_wide_shared_gate(x, shared, s, nullptr, nullptr, nullptr, false, validity,
                                execution);
    }
    const auto* input = static_cast<const __nv_bfloat16*>(x.data);
    const auto* beta  = static_cast<const float*>(shared.coefficients.data);
    const bool pdl_dep = shared_prepared && use_tma;
    with_shared_matrix(shared.weights.down.weight, [&](auto matrix) {
        const auto dispatch = [&]<bool Bf16>() {
            if (tokens <= kSingleBlock) {
                dispatch_wide_shared_down<32, 16, 64, 3, Bf16>(input, matrix, s, alpha, beta,
                                                               split_out, tokens, pdl_dep, stream);
            } else {
                dispatch_wide_shared_down<64, 64, 64, 2, Bf16>(input, matrix, s, alpha, beta,
                                                               split_out, tokens, pdl_dep, stream);
            }
        };
        if (use_tma) {
            dispatch.template operator()<true>();
        } else {
            dispatch.template operator()<false>();
        }
    });
}

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048
