#include "ops/linear_attention/gated_delta_net/input_conv/plan.h"
#include "ops/linear_attention/gated_delta_net/input_conv/workspace.h"
#include <algorithm>

namespace ninfer::ops::detail::gdn_input {

ProjectionPlan select_projection_plan(const WeightProfile& weights, std::int32_t columns) {
    if (weights.format == Format::Fp8 && allows_a8(weights.policy) && columns >= 17)
        return {Compute::A8};
    if (weights.format == Format::Nvfp4 && allows_a4(weights.policy)) return {Compute::A4};
    return {Compute::A16};
}

ConvPlan select_conv_plan(const WeightProfile& weights, Batch batch) {
    ConvPlan plan{select_projection_plan(weights, batch.columns())};
    // The FP32-scale parent's short A8 contraction loses too much precision for
    // convolution/state publication. Keep represented BF16 activations for short windows
    // (decode and verification widths at any batch) and small aggregates.
    if (weights.format == Format::Fp8 &&
        (weights.geometry.input_rows == 2560 || weights.geometry.input_rows == 2048) &&
        (batch.columns() <= 32 || batch.tokens <= 6))
        plan.projection.compute = Compute::A16;
    switch (weights.format) {
    case Format::Q4Q5:
        if (batch.rows == 1 && (batch.tokens <= 3 || batch.tokens == 5 || batch.tokens == 6))
            plan.kernel = ConvKernel::Q4Q5Fused;
        break;
    case Format::Q8:
        return select_q8_conv_plan(weights, batch);
    case Format::Fp8: {
        // The fused A16 kernels cover B=1 (W<=8 for K=5120/2048, W<=6 for K=2560) and, for the
        // FP32-scale 2048/2560 profiles, B<=8 with W<=6; K=2048 B=5..8 W=8 with AllowA8 fuses
        // directly into the 192-CTA A8 MMA epilogue.
        const int b1_max_tokens =
            (weights.geometry.input_rows == 5120 || weights.geometry.input_rows == 2048) ? 8 : 6;
        if ((batch.rows == 1 && batch.tokens <= b1_max_tokens) ||
            ((weights.geometry.input_rows == 2560 || weights.geometry.input_rows == 2048) &&
             batch.rows <= 8 && batch.tokens <= 6)) {
            plan.kernel = ConvKernel::Fp8Fused;
        } else if (weights.geometry.input_rows == 2048 && batch.rows >= 5 && batch.rows <= 8 &&
                   batch.tokens == 8 && plan.projection.compute == Compute::A8) {
            plan.kernel = ConvKernel::Fp8FusedA8;
        }
        break;
    }
    case Format::Nvfp4:
        if (batch.rows == 1) {
            if (batch.tokens == 1)
                plan.kernel = ConvKernel::Nvfp4Decode;
            else if (batch.tokens <= (allows_a4(weights.policy) ? 3 : 16))
                plan.kernel = ConvKernel::Nvfp4Window;
            // This strategy consumes BF16 projected values, independently of weight format.
            plan.post = ProjectedConvKernel::TokenParallel;
        }
        break;
    }
    if (!plan.materialized() && plan.kernel != ConvKernel::Fp8FusedA8)
        plan.projection.compute = Compute::A16;
    return plan;
}

std::size_t convolution_capacity(const WeightProfile& weights, Publication publication,
                                 std::int32_t batch, std::int32_t first, std::int32_t last) {
    validate_batch_interval(publication, batch, first, last);
    const auto at = [&](std::int32_t tokens) {
        const auto plan = select_conv_plan(weights, {tokens, batch});
        return workspace_bytes(weights, plan.projection, tokens * batch,
                               publication == Publication::Snapshot && plan.materialized());
    };
    std::size_t capacity = 0;
    // Short-window routes are not monotone. Above 16, B=1 always materializes and the
    // allocation recipe grows monotonically, so the upper endpoint covers that whole region.
    for (int tokens = first; tokens <= std::min(last, 16); ++tokens)
        capacity = std::max(capacity, at(tokens));
    if (last > 16) capacity = std::max(capacity, at(last));
    return capacity;
}

} // namespace ninfer::ops::detail::gdn_input
