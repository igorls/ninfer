#include "ops/moe/kernels/cuda/block_scaled/nvfp4/launch.h"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/compute.cuh"

#include <algorithm>

namespace ninfer::ops::detail::moe_cuda::block_scaled::nvfp4 {
namespace {
template <class G>
__global__ void quantize_input(const __nv_bfloat16* x, std::uint8_t* codes, std::uint8_t* scales,
                               float divisor, int tokens, int* counts, float* routed_sum,
                               bool clear_counts) {
    constexpr int kHidden = G::hidden, kExperts = G::experts;
    const int group = blockIdx.x * blockDim.x + threadIdx.x;
    if (routed_sum) {
        for (int i = group; i < tokens * kHidden; i += gridDim.x * blockDim.x) {
            routed_sum[i] = 0;
        }
    }
    if (counts && clear_counts && group < kExperts) { counts[group] = 0; }
    if (group < tokens * (kHidden / 16)) {
        const auto packed = common::quantize_nvfp4_k16(x + std::int64_t(group) * 16, divisor);
        *reinterpret_cast<uint2*>(codes + std::int64_t(group) * 8) =
            make_uint2(packed.codes_lo, packed.codes_hi);
        scales[group] = packed.scale;
    }
}

template <class G, bool Gate, int Columns, bool Atomic = false>
void launch_mma(const Tensor& x, const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
                const Storage& s, const Plan& plan, CudaExecutionView execution) {
    constexpr int kHidden = G::hidden, kIntermediate = G::intermediate;
    constexpr int kExperts = G::experts, kTopK = G::top_k;
    using S               = Schedule<G, Columns, Gate>;
    constexpr int rows    = Gate ? kIntermediate : kHidden;
    const int job_columns = plan.job_columns();
    const int subtiles    = job_columns / Columns;
    const int max_jobs    = (kTopK * x.ne[1] / job_columns + kExperts) * subtiles;
    const int blocks      = std::min(max_jobs * (rows / S::rows),
                                     execution.multiprocessor_count() * plan.queued_ctas_per_sm);
    grouped_mma<G, Columns, Gate, Atomic><<<blocks, S::threads, 0, execution.stream()>>>(
        Gate ? s.input_codes : s.product_codes,
        static_cast<const std::uint8_t*>(Gate ? s.input_scales : s.product_scales),
        Gate ? experts.bank.gate_up : experts.bank.down,
        Gate ? experts.activation_calibration.gate_up.scalar_divisor()
             : experts.activation_calibration.down.scalar_divisor(),
        experts.activation_calibration.down.scalar_divisor(), s.groups, s.product_codes,
        static_cast<std::uint8_t*>(s.product_scales), s.contributions,
        static_cast<const float*>(routes.coefficients.data), s.routed_sum, subtiles);
    CUDA_CHECK(cudaGetLastError());
}

template <bool Gate, class Function>
void with_columns(int columns, Function&& function) {
    switch (columns) {
    case 8:
        function.template operator()<8>();
        break;
    case 32:
        function.template operator()<32>();
        break;
    case 64:
        function.template operator()<64>();
        break;
    case 128:
        if constexpr (Gate) {
            function.template operator()<128>();
            break;
        }
        [[fallthrough]];
    default:
        throw std::logic_error("invalid NVFP4 MoE column tile");
    }
}

template <class G>
void launch_input_shape(const Tensor& x, const CudaSwiGLUExperts& experts, const Storage& s,
                        CudaExecutionView execution, bool clear_counts) {
    constexpr int kHidden = G::hidden, kExperts = G::experts;
    const auto stream = execution.stream();
    quantize_input<G><<<(std::max(x.ne[1] * (kHidden / 16), kExperts) + 255) / 256, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), s.input_codes,
        static_cast<std::uint8_t*>(s.input_scales),
        experts.activation_calibration.gate_up.scalar_divisor(), x.ne[1], s.groups.counts,
        s.routed_sum, clear_counts);
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void launch_experts_shape(const Tensor& x, const CudaSwiGLUExperts& experts,
                          const ExpertRoutes& routes, const Plan& plan, const Storage& s,
                          CudaExecutionView execution) {
    with_columns<true>(plan.gate_columns, [&]<int C>() {
        launch_mma<G, true, C>(x, experts, routes, s, plan, execution);
    });
    with_columns<false>(plan.down_columns, [&]<int C>() {
        if (plan.atomic_output) {
            launch_mma<G, false, C, true>(x, experts, routes, s, plan, execution);
        } else {
            launch_mma<G, false, C>(x, experts, routes, s, plan, execution);
        }
    });
}

template <class G>
bool launch_vector_shape(const Tensor& x, const CudaSwiGLUExperts& experts,
                         const ExpertRoutes& routes, ExpertSubset subset,
                         const ScaledSwiGLUTerm* shared, MoeEpilogue mode, Tensor& destination,
                         const Storage& s, const Plan& plan, CudaExecutionView execution,
                         bool shared_prepared, bool programmatic_input) {
    constexpr int kHidden = G::hidden, kIntermediate = G::intermediate, kTopK = G::top_k;
    const auto stream        = execution.stream();
    const auto* ids          = static_cast<const int*>(routes.ids.data);
    const auto* mask         = static_cast<const int*>(subset.mask.data);
    const auto* coefficients = static_cast<const float*>(routes.coefficients.data);
    const bool chained       = plan.programmatic_launch;
    launch_chained(chained && programmatic_input, dim3(kIntermediate / 4, x.ne[1] * kTopK),
                   dim3(128), stream, vector_gate<G>, static_cast<const __nv_bfloat16*>(x.data),
                   experts.bank.gate_up, ids, subset.kind, mask, s.vector_activation);
    if (shared && shared_prepared &&
        shared->weights.down.weight.qtype == QType::BF16 &&
        shared->weights.down.weight.n == kHidden &&
        shared->weights.down.weight.k == kIntermediate) {
        with_output(
            destination, mode,
            [&](auto output) {
                launch_chained(chained, dim3(kHidden, x.ne[1]), dim3((kTopK + 1) * 32), stream,
                               vector_down_shared_row<G, decltype(output)>, s.vector_activation,
                               experts.bank.down, ids, coefficients, subset.kind, mask,
                               static_cast<const float*>(s.shared_activation),
                               static_cast<const __nv_bfloat16*>(shared->weights.down.weight.qdata),
                               static_cast<const float*>(shared->coefficients.data), output);
            },
            s.token_validity);
        return true;
    }
    const auto down = [&](auto output) {
        launch_chained(chained, dim3(kHidden / 4, x.ne[1]), dim3(kTopK * 32), stream,
                       vector_down<G, 4, kTopK, decltype(output)>, s.vector_activation,
                       experts.bank.down, ids, coefficients, subset.kind, mask, output);
    };
    if (shared) {
        down(FloatContribution{s.routed_sum, s.token_validity});
    } else {
        with_output(destination, mode, down, s.token_validity);
    }
    return shared == nullptr;
}
} // namespace

void launch_input(const Tensor& x, const CudaSwiGLUExperts& experts, const Plan& plan,
                  const Storage& s, CudaExecutionView execution, bool clear_counts) {
    with_geometry(plan, [&]<class G>() {
        launch_input_shape<G>(x, experts, s, execution, clear_counts);
    });
}

void launch_experts(const Tensor& x, const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
                    const Plan& plan, const Storage& s, CudaExecutionView execution) {
    with_geometry(plan, [&]<class G>() {
        launch_experts_shape<G>(x, experts, routes, plan, s, execution);
    });
}

bool launch_vector(const Tensor& x, const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
                   ExpertSubset subset, const ScaledSwiGLUTerm* shared, MoeEpilogue mode,
                   Tensor& destination, const Storage& s, const Plan& plan,
                   CudaExecutionView execution, bool shared_prepared, bool programmatic_input) {
    return with_geometry(plan, [&]<class G>() {
        return launch_vector_shape<G>(x, experts, routes, subset, shared, mode, destination, s,
                                      plan, execution, shared_prepared, programmatic_input);
    });
}
} // namespace ninfer::ops::detail::moe_cuda::block_scaled::nvfp4
