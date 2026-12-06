#include "ops/moe/routed_swiglu/cuda/dispatch.h"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_engine.h"

namespace ninfer::ops::detail::moe_routed {
namespace {
Plan select_plan(const SwiGLUProfile&, int, int) {
    Plan plan;
    plan.implementation = Implementation::Nvfp4H2048;
    return plan;
}
} // namespace

// Native 3-regime H=2048, I=512, E=256, K=8 NVFP4 MoE engine (PRO 6000 188-SM primary,
// RTX 5090 170-SM secondary).
const ShapePolicy& nvfp4_h2048_i512_e256_k8() {
    static const ShapePolicy policy{
        .select                = select_plan,
        .allocation_boundaries = kernel::nvfp4_h2048::kAllocationBoundaries};
    return policy;
}
} // namespace ninfer::ops::detail::moe_routed
