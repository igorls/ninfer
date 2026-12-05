#include "ops/moe/topk_softmax_swiglu_moe/dispatch.h"

namespace ninfer::ops::detail::moe_complete {
namespace {
Plan select_plan(int tokens, int, ExpertSubsetKind) {
    Plan plan;
    plan.implementation = kernel::ExpertImplementation::BlockScaled;
    // Through 48 tokens every row keeps the single-token A16 vector arithmetic, so its output
    // does not depend on the batch width. Wider batches quantize activations and use tiles.
    // Above the vector limit a row's arithmetic must not depend on the launch width either: a
    // prompt's prefill chunking must not change its scores. The routed sum therefore keeps the
    // fixed expert-rank order (atomic accumulation follows CTA scheduling) and the shared
    // activation keeps its residual plane at every width. Only tile widths follow the count.
    const int columns   = tokens <= 512 ? 32 : 64;
    plan.block_scaled   = {.format                = QType::NVFP4,
                           .hidden                = 2048,
                           .intermediate          = 512,
                           .experts               = 256,
                           .top_k                 = 8,
                           .gate_columns          = tokens >= 3584 ? 128 : columns,
                           .down_columns          = columns,
                           .vector                = tokens <= 48,
                           .atomic_output         = false,
                           .single_block_grouping = tokens <= 64,
                           .shared_algorithm      = tokens <= 48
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
const ShapePolicy& nvfp4_h2048_i512_e256_k8() {
    static constexpr int boundaries[]{2, 49, 65, 513, 3584};
    static const ShapePolicy policy{.select = select_plan, .allocation_boundaries = boundaries};
    return policy;
}
} // namespace ninfer::ops::detail::moe_complete
