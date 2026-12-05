#include "ops/moe/topk_softmax_swiglu_moe/dispatch.h"

namespace ninfer::ops::detail::moe_complete {
namespace {
Plan select_plan(int tokens, int, ExpertSubsetKind) {
    Plan plan;
    plan.implementation = kernel::ExpertImplementation::BlockScaled;
    const int gate      = tokens <= 16 ? 8 : tokens <= 64 ? 16 : tokens < 1024 ? 32 : tokens < 2048 ? 64 : 128;
    const int down      = tokens <= 16 ? 16 : tokens <= 64 ? 32 : 64;
    // The shared activation keeps its residual plane at every width, so launch width does not
    // select the shared expert's precision. FP8 routed sums accumulate atomically at every
    // width and are not reproducible bit for bit.
    plan.block_scaled   = {.format                = QType::FP8_E4M3FN_BLOCK128X128_BF16,
                           .hidden                = 2048,
                           .intermediate          = 512,
                           .experts               = 256,
                           .top_k                 = 8,
                           .gate_columns          = gate,
                           .down_columns          = down,
                           .vector                = tokens <= 4,
                           .atomic_output         = true,
                           .single_block_grouping = tokens <= 64,
                           .shared_algorithm      = tokens <= 16
                                                        ? kernel::block_scaled::SharedAlgorithm::Vector
                                                        : kernel::block_scaled::SharedAlgorithm::Mma,
                           .queued_ctas_per_sm    = 6,
                           .programmatic_launch   = true};
    return plan;
}
} // namespace

// Tuned on RTX PRO 6000 Blackwell (188 SMs) with ninfer_moe_block_scaled_bench --geometry 2048;
// not yet measured on RTX 5090. Token ranges without a measured point in between use the
// nearest measured choice.
const ShapePolicy& fp8_h2048_i512_e256_k8() {
    static constexpr int boundaries[]{5, 17, 65, 1024, 2048};
    static const ShapePolicy policy{.select = select_plan, .allocation_boundaries = boundaries};
    return policy;
}
} // namespace ninfer::ops::detail::moe_complete
