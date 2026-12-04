#include "ops/moe/kernels/cuda/block_scaled/fp8/launch.h"
#include "ops/moe/kernels/cuda/block_scaled/fp8/compute.cuh"
#include "ops/common/host/launch.h"

#include <algorithm>

namespace ninfer::ops::detail::moe_cuda::block_scaled::fp8 {
namespace {
template <class G>
__global__ void quantize_input(const __nv_bfloat16* input, std::uint8_t* codes, float* scales,
                               int tokens, int* counts, float* routed_sum, bool clear_counts) {
    constexpr int kHidden = G::hidden, kExperts = G::experts;
    const int tid  = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = tid & 31, group = tid / 32;
    if (counts && clear_counts && tid < kExperts) { counts[tid] = 0; }
    if (routed_sum) {
        for (int i = tid; i < tokens * kHidden; i += gridDim.x * blockDim.x) { routed_sum[i] = 0; }
    }
    if (group < tokens * (kHidden / 128)) {
        const auto bits = load_vec<uint2>(input + std::int64_t(group) * 128 + lane * 4);
        const float2 lo = bf16x2_bits_to_float2(bits.x), hi = bf16x2_bits_to_float2(bits.y);
        const float maximum =
            warp_max(fmaxf(fmaxf(fabsf(lo.x), fabsf(lo.y)), fmaxf(fabsf(hi.x), fabsf(hi.y))));
        const float scale = fp8_fp32_scale(maximum);
        const unsigned packed =
            fp8_quant_fp32_pair(lo, scale) | (unsigned(fp8_quant_fp32_pair(hi, scale)) << 16);
        *reinterpret_cast<unsigned*>(codes + std::int64_t(group) * 128 + lane * 4) = packed;
        if (!lane) { scales[group] = scale; }
    }
}

template <class G, bool Gate, int Columns, bool Atomic = false>
void launch_mma(const Tensor& x, const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
                const Storage& s, const Plan& plan, CudaExecutionView execution) {
    constexpr int kHidden = G::hidden, kIntermediate = G::intermediate;
    constexpr int kExperts = G::experts, kTopK = G::top_k;
    using S               = Schedule<G, Columns, Gate, 2, Atomic>;
    constexpr int rows    = Gate ? kIntermediate : kHidden;
    const int job_columns = plan.job_columns();
    const int subtiles    = job_columns / Columns;
    const int max_jobs    = (kTopK * x.ne[1] / job_columns + kExperts) * subtiles;
    const int blocks      = std::min(max_jobs * (rows / 128),
                                     execution.multiprocessor_count() * plan.queued_ctas_per_sm);
    const int shared_bytes =
        common::prepare_shared<sizeof(TileStorage<S>), grouped_mma<G, Columns, Gate, Atomic>, true>();
    grouped_mma<G, Columns, Gate, Atomic><<<blocks, S::threads, shared_bytes, execution.stream()>>>(
        Gate ? s.input_codes : s.product_codes,
        static_cast<const float*>(Gate ? s.input_scales : s.product_scales),
        Gate ? experts.bank.gate_up : experts.bank.down, s.groups, s.product_codes,
        static_cast<float*>(s.product_scales), s.contributions,
        static_cast<const float*>(routes.coefficients.data), s.routed_sum, subtiles);
    CUDA_CHECK(cudaGetLastError());
}

template <bool Gate, class Function>
void with_columns(int columns, Function&& function) {
    switch (columns) {
    case 8:
        function.template operator()<8>();
        break;
    case 16:
        function.template operator()<16>();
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
        throw std::logic_error("invalid block FP8 MoE column tile");
    }
}

template <class G>
void launch_input_shape(const Tensor& x, const Storage& s, CudaExecutionView execution,
                        bool clear_counts) {
    constexpr int kHidden = G::hidden, kExperts = G::experts;
    quantize_input<G><<<(std::max(x.ne[1] * (kHidden / 4), kExperts) + 255) / 256, 256, 0,
                        execution.stream()>>>(static_cast<const __nv_bfloat16*>(x.data),
                                              s.input_codes, static_cast<float*>(s.input_scales),
                                              x.ne[1], s.groups.counts, s.routed_sum, clear_counts);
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
void launch_vector_shape(const Tensor& x, const CudaSwiGLUExperts& experts,
                         const ExpertRoutes& routes, ExpertSubset subset, bool shared,
                         MoeEpilogue mode, Tensor& destination, const Storage& s,
                         const Plan& plan, CudaExecutionView execution, bool programmatic_input) {
    constexpr int kHidden = G::hidden, kIntermediate = G::intermediate, kTopK = G::top_k;
    const auto stream        = execution.stream();
    const auto* ids          = static_cast<const int*>(routes.ids.data);
    const auto* mask         = static_cast<const int*>(subset.mask.data);
    const auto* coefficients = static_cast<const float*>(routes.coefficients.data);
    const bool chained       = plan.programmatic_launch;
    launch_chained(chained && programmatic_input, dim3(kIntermediate / 4, x.ne[1] * kTopK),
                   dim3(128), stream, vector_gate<G>, static_cast<const __nv_bfloat16*>(x.data),
                   experts.bank.gate_up, ids, subset.kind, mask, s.vector_activation);
    const auto down = [&](auto output) {
        launch_chained(chained, dim3(kHidden / 4, x.ne[1]), dim3(kTopK * 32), stream,
                       vector_down<G, 4, decltype(output)>, s.vector_activation,
                       experts.bank.down, ids, coefficients, subset.kind, mask, output);
    };
    if (shared) {
        down(FloatContribution{s.routed_sum});
    } else {
        with_output(destination, mode, down);
    }
}
} // namespace

void launch_input(const Tensor& x, const CudaSwiGLUExperts&, const Plan& plan, const Storage& s,
                  CudaExecutionView execution, bool clear_counts) {
    with_geometry(plan, [&]<class G>() { launch_input_shape<G>(x, s, execution, clear_counts); });
}

void launch_experts(const Tensor& x, const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
                    const Plan& plan, const Storage& s, CudaExecutionView execution) {
    with_geometry(plan, [&]<class G>() {
        launch_experts_shape<G>(x, experts, routes, plan, s, execution);
    });
}

void launch_vector(const Tensor& x, const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
                   ExpertSubset subset, bool shared, MoeEpilogue mode, Tensor& destination,
                   const Storage& s, const Plan& plan, CudaExecutionView execution,
                   bool programmatic_input) {
    with_geometry(plan, [&]<class G>() {
        launch_vector_shape<G>(x, experts, routes, subset, shared, mode, destination, s, plan,
                               execution, programmatic_input);
    });
}
} // namespace ninfer::ops::detail::moe_cuda::block_scaled::fp8
