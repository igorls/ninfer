#pragma once

#include "core/platform.h"
#include "ninfer/ops/moe.h"
#include "ops/moe/kernels/cuda/launch.h"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/schedule.h"

#include <stdexcept>

namespace ninfer::ops::detail::moe_cuda::block_scaled {

enum class SharedAlgorithm { Vector, Mma, SplitK, Tma };

struct Fp8LoadTuning {
    int maximum_small_load = 0;
    int large_gate_columns = 0, large_down_columns = 0;
    int large_queued_ctas_per_sm = 0;
    int maximum_large_load = 0, dense_queued_ctas_per_sm = 0;
};

struct Plan {
    // Policies select these widths from slice M, but each tile covers assignments
    // belonging to one expert. The entry policy owns the maximum slice size.
    QType format = QType::NVFP4;
    // Routed geometry selected by the shape policy. Kernels are instantiated per
    // SwiGLUShape and dispatched from these values by with_geometry().
    int hidden = 0, intermediate = 0, experts = 0, top_k = 0;
    int gate_columns = 0, down_columns = 0;
    bool vector                = false;
    bool atomic_output         = false;
    bool single_block_grouping = false;
    // GU consumes the original expert-major jobs; only down may reorder them.
    bool column_major_down      = false;
    bool preserve_balanced_down = false;

    SharedAlgorithm shared_algorithm = SharedAlgorithm::Vector;
    bool shared_split_activation     = true;
    // Complete may widen shared/control tiles independently of routed-shared.
    bool network_topk      = false;
    int shared_columns     = 32;
    int queued_ctas_per_sm = 0;
    // Launch the vector chain's consumer kernels as programmatic dependents of the kernel
    // launched immediately before them; each waits for it before reading anything.
    bool programmatic_launch = false;

    int pool_min_experts = 0, pool_expert_limit = 0, pool_columns = 0;
    int pool_row_window = 0, pool_queued_ctas_per_sm = 0;
    int pool_token_threshold = 0;

    Nvfp4Tuning nvfp4;
    std::optional<Nvfp4Tuning> nvfp4_down;
    Fp8LoadTuning fp8;
    int group_columns = 0, small_expert_limit = 0;
    Nvfp4LoadSchedule medium, large, dense;

    int job_columns() const {
        int columns = gate_columns > down_columns ? gate_columns : down_columns;
        if (fp8.maximum_small_load) {
            if (fp8.large_gate_columns > columns) columns = fp8.large_gate_columns;
            if (fp8.large_down_columns > columns) columns = fp8.large_down_columns;
        }
        return columns > group_columns ? columns : group_columns;
    }
};

struct Groups {
    int* counts;
    int* offsets;
    int* cursors;
    int* job_experts;
    int* job_columns;
    int* jobs;
    int* assignments;
    int* inverse;
    int* load_range;
};

struct Storage {
    std::uint8_t* input_codes   = nullptr;
    void* input_scales          = nullptr;
    std::uint8_t* product_codes = nullptr;
    void* product_scales        = nullptr;
    float* contributions        = nullptr;
    float* vector_activation    = nullptr;
    float* routed_sum           = nullptr;
    void* shared_activation     = nullptr;
    Groups groups{};
    TokenValidity token_validity;
};

struct Preparation {
    bool shared_activation = false;
    bool route_counts      = false;
    // The stream operation immediately before this launch is the kernel that selected the
    // routes, so the first expert kernel may be its programmatic dependent.
    bool programmatic_input = false;
};

void launch(const Tensor& x, const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
            ExpertSubset subset, const ScaledSwiGLUTerm* shared, MoeEpilogue mode,
            Tensor& destination, const Plan& plan, const Storage& storage,
            CudaExecutionView execution, Preparation prepared = {});
void launch_shared(const Tensor& x, const ScaledSwiGLUTerm& shared, const ExpertRoutes& routes,
                   MoeEpilogue mode, Tensor& destination, const Storage& storage, const Plan& plan,
                   CudaExecutionView execution, bool prepared = false);

void launch_control_shared(const Tensor& x, const MoeWeights& weights, const ExpertRoutes& routes,
                           ExpertSubset subset, const Tensor& shared, float* scores,
                           const Storage& storage, const Plan& plan, TokenValidity validity,
                           CudaExecutionView execution);

// Overwrites job_experts/job_columns after GU has finished on the same stream.
// Counts, offsets, packed assignments and all quantized payloads remain unchanged.
// Uses the plan's job columns and preserve_balanced_down choice.
void launch_column_jobs(Groups groups, int tokens, const Plan& plan, CudaExecutionView execution);

// Invokes function.template operator()<G>() with the SwiGLUShape registered for the
// plan's routed geometry. The H2560 shape also carries Spark's 320-wide routed
// variant, whose kernels select their intermediate width separately.
template <class Function>
decltype(auto) with_geometry(const Plan& plan, Function&& function) {
    if (plan.hidden == 2560 && plan.experts == 512 && plan.top_k == 10 &&
        (plan.intermediate == 640 || (NINFER_TARGET_SPARK && plan.intermediate == 320)))
        return function.template operator()<SwiGLUH2560I640E512K10>();
    if (plan.hidden == 2048 && plan.intermediate == 512 && plan.experts == 256 && plan.top_k == 8)
        return function.template operator()<SwiGLUH2048I512E256K8>();
    throw std::logic_error("block-scaled MoE: unregistered routed geometry");
}

} // namespace ninfer::ops::detail::moe_cuda::block_scaled
