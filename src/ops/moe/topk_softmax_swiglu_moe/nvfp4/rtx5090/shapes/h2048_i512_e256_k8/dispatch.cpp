#include "ops/moe/topk_softmax_swiglu_moe/dispatch.h"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_engine.h"

namespace ninfer::ops::detail::moe_complete {
namespace {
Plan select_plan(int, int, ExpertSubsetKind) {
    Plan plan;
    plan.implementation = kernel::ExpertImplementation::Nvfp4H2048;
    plan.router         = {.algorithm = RouterAlgorithm::Vector, .network_topk = true};
    return plan;
}
} // namespace

// Native 3-regime H=2048, I=512, E=256, K=8 NVFP4 MoE engine (PRO 6000 188-SM primary,
// RTX 5090 170-SM secondary): T=1 fused PDL decode, T=2..16 expert-grouped W4A4/A16,
// T>=17 persistent warp-specialized TMA W4A4 / grouped A16 with deterministic fixed-rank
// accumulation.
const ShapePolicy& nvfp4_h2048_i512_e256_k8() {
    static const ShapePolicy policy{
        .select                = select_plan,
        .allocation_boundaries = kernel::nvfp4_h2048::kAllocationBoundaries};
    return policy;
}
} // namespace ninfer::ops::detail::moe_complete
