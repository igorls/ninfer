#include "core/nvtx.h"
#include "core/platform.h"
#include "core/transfer.h"
#include "ninfer/ops/moe.h"
#include "ninfer/ops/overlay.h"
#include "ops/moe/kernels/cuda/block_scaled/workspace.h"
#if NINFER_TARGET_RTX5090
#    include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_engine.h"
#endif
#include "ops/moe/kernels/cuda/groupwise_int/workspace.h"
#include "ops/moe/operands.h"
#include "ops/moe/topk_softmax_swiglu_moe/dispatch.h"
#include "ops/moe/workspace.h"

namespace ninfer::ops {
namespace {
namespace kernel       = detail::moe_cuda;
namespace integer      = kernel::groupwise_int;
namespace block_scaled = kernel::block_scaled;
namespace routing      = kernel::routing;
namespace impl         = detail::moe_complete;

struct CallStorage {
    ExpertRoutes routes;
    Tensor shared;
    routing::RouteStorage route;
    integer::ExpertStorage experts;
    block_scaled::Storage block_scaled;
#if NINFER_TARGET_RTX5090
    kernel::nvfp4_h2048::Storage h2048;
#endif
};

template <class Arena>
CallStorage allocate(Arena& arena, const impl::Plan& plan, int tokens, const MoeProfile& profile,
                     ExpertSubsetKind subset) {
    CallStorage out;
    const auto& p     = profile.routed;
    const bool routed = subset != ExpertSubsetKind::None;
    if (routed) { out.routes = detail::allocate_routes(arena, p.top_k, tokens); }
    out.shared = arena.alloc(DType::FP32, {tokens});
    if (routed) {
        // Router scratch remains live during PDL overlap with expert activations.
        out.route = routing::allocate_route(arena, plan.router, tokens, p.experts);
    }
#if NINFER_TARGET_RTX5090
    if (plan.implementation == kernel::ExpertImplementation::Nvfp4H2048) {
        out.h2048 = kernel::nvfp4_h2048::allocate(arena, p.ffn, &profile.shared, tokens, subset);
        return out;
    }
#endif
    if (plan.implementation == kernel::ExpertImplementation::BlockScaled) {
        out.block_scaled = block_scaled::allocate(arena, plan.block_scaled, tokens, routed,
                                                  profile.shared.intermediate);
        return out;
    }
    if (!routed) {
        out.experts = integer::allocate_shared(arena, tokens);
        return out;
    }
    out.experts = plan.integer.grouped
                      ? integer::allocate_grouped(arena, tokens, plan.integer.group, true,
                                                  p.ffn.gate_up_type == QType::Q8_G32_FP16)
                      : integer::allocate_token(arena, tokens, true);
    if (plan.router.count_assignments) {
        out.route.local_ranks = out.experts.groups.local_ranks;
        out.route.tile_counts = out.experts.groups.tile_counts;
    }
    return out;
}
#if NINFER_TARGET_RTX5090
LoraMoeIntermediates build_h2048_lora_intermediates(const CallStorage& storage,
                                                    const RoutedSwiGLUProfile& p, int count,
                                                    const CudaSwiGLUExperts& routed) {
    LoraMoeIntermediates inter{};
    inter.shared_beta      = static_cast<const float*>(storage.shared.data);
    inter.route_ids        = static_cast<const std::int32_t*>(storage.routes.ids.data);
    inter.route_coeffs     = static_cast<const float*>(storage.routes.coefficients.data);
    inter.intermediate_dim = p.ffn.intermediate;
    inter.top_k            = p.top_k;
    const bool is_a4       =
        kernel::nvfp4_h2048::use_a4(p.ffn, routed.activation_calibration, count);
    inter.routed_down_divisor =
        is_a4 ? routed.activation_calibration.down.scalar_divisor() : 1.0F;

    if (count <= kernel::nvfp4_h2048::kSmallBatch) {
        inter.shared_format = LoraMoeActivationFormat::F32TokenMajor;
        inter.shared_act    = storage.h2048.shared_activation_f32;
    } else {
        inter.shared_format = LoraMoeActivationFormat::Bf16Split2;
        inter.shared_act    = storage.h2048.shared_activation_bf16;
    }

    if (count <= kernel::nvfp4_h2048::kDecode) {
        inter.routed_format = LoraMoeActivationFormat::F32TokenMajor;
        inter.routed_act    = storage.h2048.vector_product;
    } else if (count <= kernel::nvfp4_h2048::kSmallBatch) {
        if (is_a4) {
            inter.routed_format = LoraMoeActivationFormat::Nvfp4TokenMajor;
            inter.routed_act    = storage.h2048.small_product.codes;
            inter.routed_scales = storage.h2048.small_product.scales;
        } else {
            inter.routed_format = LoraMoeActivationFormat::F32TokenMajor;
            inter.routed_act    = storage.h2048.vector_product;
        }
    } else {
        inter.packed_inverse = storage.h2048.groups.inverse;
        if (is_a4) {
            inter.routed_format = LoraMoeActivationFormat::Nvfp4Packed;
            inter.routed_act    = storage.h2048.product_codes;
            inter.routed_scales = storage.h2048.product_scales;
        } else {
            inter.routed_format = LoraMoeActivationFormat::F32Packed;
            inter.routed_act    = storage.h2048.vector_product;
        }
    }
    return inter;
}
#endif
} // namespace

std::size_t topk_softmax_swiglu_moe_workspace_capacity_bytes(const MoeProfile& profile,
                                                             ExpertSubsetKind subset,
                                                             MoeEpilogue mode, int first,
                                                             int last) {
    const auto& shape = impl::shape_dispatch(profile);
    detail::validate_output(DType::BF16, mode);
    detail::validate_interval(first, last);
    detail::validate_subset_kind(subset);
    return detail::interval_capacity(
        first, last, shape.allocation_boundaries, shape.slice_tokens(subset), [&](int tokens) {
            WorkspaceLayoutBuilder layout;
            (void)allocate(layout, shape.select(tokens, profile.shared.intermediate, subset),
                           tokens, profile, subset);
            return layout.peak_bytes(1);
        });
}

void topk_softmax_swiglu_moe(const Tensor& x, const MoeProfile& profile, const MoeWeights& weights,
                             ExpertSubset subset, MoeEpilogue mode, Tensor& destination,
                             MoeTokenValidity validity, MemoryArena& workspace,
                             CudaExecutionView execution, const MoeExecutionHints& hints,
                             Tensor* selected_ids) {
    const auto& shape = impl::shape_dispatch(profile);
    if (destination.dtype != DType::BF16) {
        throw std::invalid_argument("complete MoE requires BF16 destination");
    }
    detail::MoeOperands operands("topk_softmax_swiglu_moe", execution);
    const auto& p    = profile.routed;
    const int tokens = operands.input(x, p.ffn.hidden);
    operands.validity(validity, tokens);
    operands.output(destination, p.ffn.hidden, tokens, mode);
    operands.control(weights.control, {p.ffn.hidden, p.experts, p.top_k});
    if (selected_ids && subset.kind == ExpertSubsetKind::None)
        throw std::invalid_argument("selected route observation requires routed execution");
    if (selected_ids) operands.route_ids(*selected_ids, p.top_k, tokens);
    operands.subset(subset, p.experts);
    if (subset.kind != ExpertSubsetKind::None) { operands.experts(weights.routed, p); }
    operands.shared(weights.shared, profile.shared);
    auto workspace_scope = workspace.scope();
    MemoryArena scratch(workspace.alloc_bytes(topk_softmax_swiglu_moe_workspace_capacity_bytes(
        profile, subset.kind, mode, tokens, tokens)));
    operands.workspace(scratch.storage());
    operands.finish();
    nvtx::ScopedRange range(nvtx::Name::TopkSoftmaxSwiGLUMoe, nvtx::Category::Moe, tokens);
    const int slice = shape.slice_tokens(subset.kind);
    for (std::int64_t start = 0; start < tokens; start += slice) {
        const int offset          = static_cast<int>(start);
        const int count           = std::min(tokens - offset, slice);
        const auto plan           = shape.select(count, profile.shared.intermediate, subset.kind);
        const auto input          = x.slice(1, offset, count);
        auto output               = destination.slice(1, offset, count);
        auto scope                = scratch.scope();
        auto storage              = allocate(scratch, plan, count, profile, subset.kind);
        const auto token_validity = kernel::token_validity(validity, offset);
        storage.experts.token_validity      = token_validity;
        storage.block_scaled.token_validity = token_validity;
        const ScaledSwiGLUTerm shared{weights.shared, storage.shared};
        const auto publish_routes = [&] {
            if (!selected_ids) return;
            auto target = selected_ids->slice(1, offset, count);
            copy_bytes_async({target.data, target.bytes(), execution.device()},
                             {storage.routes.ids.data, storage.routes.ids.bytes(), execution.device()},
                             execution);
        };
#if NINFER_TARGET_RTX5090
        if (plan.implementation == kernel::ExpertImplementation::Nvfp4H2048) {
            kernel::nvfp4_h2048::launch_control_shared(
                input, p.ffn, weights, storage.routes, subset, storage.shared, storage.route.scores,
                storage.h2048, token_validity, execution);
            publish_routes();
            const bool small_batch = subset.kind != ExpertSubsetKind::None &&
                                     count > kernel::nvfp4_h2048::kDecode &&
                                     count <= kernel::nvfp4_h2048::kSmallBatch;
            kernel::nvfp4_h2048::launch(
                input, p.ffn, weights.routed, storage.routes, subset, &shared, mode, output,
                storage.h2048, token_validity, execution, selected_ids == nullptr, true,
                small_batch,
                small_batch &&
                    kernel::nvfp4_h2048::use_a4(p.ffn, weights.routed.activation_calibration,
                                                count));
            continue;
        }
#endif
        if (plan.implementation == kernel::ExpertImplementation::BlockScaled) {
            block_scaled::launch_control_shared(
                input, weights, storage.routes, subset, storage.shared, storage.route.scores,
                storage.block_scaled, plan.block_scaled, token_validity, execution);
            publish_routes();
            block_scaled::launch(input, weights.routed, storage.routes, subset, &shared, mode,
                                 output, plan.block_scaled, storage.block_scaled, execution,
                                 {.shared_activation  = true,
                                  .route_counts       = storage.block_scaled.groups.counts != nullptr,
                                  // Publishing routes puts a copy between the two kernels.
                                  .programmatic_input = selected_ids == nullptr});
            continue;
        }
        if (subset.kind == ExpertSubsetKind::None) {
            routing::launch_shared_gate(input, weights.control, storage.shared, token_validity,
                                        execution);
            integer::launch_shared_swiglu(input, shared, mode, output, storage.experts,
                                          plan.integer.shared, execution);
            continue;
        }
        const MoeExecutionHints shared_prefetch{weights.shared.down.weight.qdata,
                                                std::size_t(p.ffn.hidden) *
                                                    profile.shared.intermediate};
        const MoeExecutionHints next_prefetch{
            hints.read_ahead, std::min(hints.read_ahead_bytes, std::size_t{8} << 20)};
        routing::launch_route(input, weights.control, storage.routes, storage.shared, plan.router,
                              storage.route, count == 1 ? shared_prefetch : MoeExecutionHints{},
                              token_validity, execution);
        publish_routes();
        if (plan.integer.grouped) {
            if (!plan.router.count_assignments) {
                integer::launch_group_count(storage.routes, subset, storage.experts.groups,
                                            execution);
            }
            integer::launch_group_scan(storage.routes, plan.integer.group, storage.experts.groups,
                                       execution);
            if (plan.integer.group.adaptive) {
                integer::launch_token_swiglu(input, p, weights.routed, storage.routes, subset,
                                             &shared, mode, output, plan.integer.token,
                                             storage.experts, {}, execution, true);
            }
            integer::launch_group_index(storage.routes, storage.experts.groups, execution);
            integer::launch_grouped_swiglu(input, p, weights.routed, storage.routes, &shared, mode,
                                           output, plan.integer.group, storage.experts, execution);
        } else {
            integer::launch_token_swiglu(input, p, weights.routed, storage.routes, subset, &shared,
                                         mode, output, plan.integer.token, storage.experts,
                                         count == 1 ? next_prefetch : MoeExecutionHints{},
                                         execution);
        }
    }
}

bool topk_softmax_swiglu_moe_supports_split3(const MoeProfile& profile) noexcept {
#if NINFER_TARGET_RTX5090
    try {
        const auto& shape = impl::shape_dispatch(profile);
        return shape.select(1, profile.shared.intermediate, ExpertSubsetKind::All).implementation ==
               kernel::ExpertImplementation::Nvfp4H2048;
    } catch (...) { return false; }
#else
    (void)profile;
    return false;
#endif
}

void topk_softmax_swiglu_moe_split3(const Tensor& x, const MoeProfile& profile,
                                    const MoeWeights& weights, const Tensor& expert_mask,
                                    MoeSplit3Outputs outputs, MoeTokenValidity validity,
                                    MemoryArena& workspace, CudaExecutionView execution,
                                    Tensor* selected_ids, const MoeLoraOverlayHook* lora_hook) {
#if NINFER_TARGET_RTX5090
    const auto& shape = impl::shape_dispatch(profile);
    if (outputs.shared.dtype != DType::BF16 || outputs.routed_ones.dtype != DType::BF16 ||
        outputs.routed_zeros.dtype != DType::BF16) {
        throw std::invalid_argument("split3 MoE requires BF16 destinations");
    }
    detail::MoeOperands operands("topk_softmax_swiglu_moe_split3", execution);
    const auto& p    = profile.routed;
    const int tokens = operands.input(x, p.ffn.hidden);
    operands.validity(validity, tokens);
    operands.output(outputs.shared, p.ffn.hidden, tokens, MoeEpilogue::Write);
    operands.output(outputs.routed_ones, p.ffn.hidden, tokens, MoeEpilogue::Write);
    operands.output(outputs.routed_zeros, p.ffn.hidden, tokens, MoeEpilogue::Write);
    operands.control(weights.control, {p.ffn.hidden, p.experts, p.top_k});
    if (selected_ids) operands.route_ids(*selected_ids, p.top_k, tokens);
    operands.subset({ExpertSubsetKind::MaskOnes, expert_mask}, p.experts);
    operands.experts(weights.routed, p);
    operands.shared(weights.shared, profile.shared);
    auto workspace_scope = workspace.scope();
    MemoryArena scratch(workspace.alloc_bytes(topk_softmax_swiglu_moe_workspace_capacity_bytes(
        profile, ExpertSubsetKind::All, MoeEpilogue::Write, tokens, tokens)));
    operands.workspace(scratch.storage());
    operands.finish();
    nvtx::ScopedRange range(nvtx::Name::TopkSoftmaxSwiGLUMoe, nvtx::Category::Moe, tokens);
    const int slice = shape.slice_tokens(ExpertSubsetKind::All);
    for (std::int64_t start = 0; start < tokens; start += slice) {
        const int offset          = static_cast<int>(start);
        const int count           = std::min(tokens - offset, slice);
        const auto plan           = shape.select(count, profile.shared.intermediate,
                                                 ExpertSubsetKind::All);
        if (plan.implementation != kernel::ExpertImplementation::Nvfp4H2048) {
            throw std::invalid_argument("split3 MoE requires the nvfp4_h2048 native backend");
        }
        const auto input = x.slice(1, offset, count);
        MoeSplit3Outputs slice_out{
            outputs.shared.slice(1, offset, count),
            outputs.routed_ones.slice(1, offset, count),
            outputs.routed_zeros.slice(1, offset, count),
        };
        auto scope                = scratch.scope();
        auto storage              = allocate(scratch, plan, count, profile, ExpertSubsetKind::All);
        const auto token_validity = kernel::token_validity(validity, offset);
        const ScaledSwiGLUTerm shared{weights.shared, storage.shared};
        kernel::nvfp4_h2048::launch_control_shared(
            input, p.ffn, weights, storage.routes, {ExpertSubsetKind::All, {}}, storage.shared,
            storage.route.scores, storage.h2048, token_validity, execution);
        if (selected_ids) {
            auto target = selected_ids->slice(1, offset, count);
            copy_bytes_async({target.data, target.bytes(), execution.device()},
                             {storage.routes.ids.data, storage.routes.ids.bytes(),
                              execution.device()},
                             execution);
        }
        const bool small_batch = count > kernel::nvfp4_h2048::kDecode &&
                                 count <= kernel::nvfp4_h2048::kSmallBatch;
        kernel::nvfp4_h2048::launch_split3(
            input, p.ffn, weights.routed, storage.routes, expert_mask, shared, slice_out,
            storage.h2048, token_validity, execution, selected_ids == nullptr, true, small_batch,
            small_batch &&
                kernel::nvfp4_h2048::use_a4(p.ffn, weights.routed.activation_calibration, count));
        if (lora_hook && lora_hook->device_slots && lora_hook->row_bindings) {
            const auto inter = build_h2048_lora_intermediates(storage, p, count, weights.routed);
            lora_moe_down_combine(&slice_out.shared, &slice_out.routed_ones, nullptr,
                                  LoraMoeOutputMode::Split3Patch, inter, lora_hook->layer,
                                  lora_hook->device_slots, lora_hook->row_bindings,
                                  lora_hook->tokens_per_row, lora_hook->token_to_row, offset,
                                  execution);
        }
    }
#else
    (void)x;
    (void)profile;
    (void)weights;
    (void)expert_mask;
    (void)outputs;
    (void)validity;
    (void)workspace;
    (void)execution;
    (void)selected_ids;
    (void)lora_hook;
    throw std::invalid_argument("split3 MoE is unavailable on this target");
#endif
}

void topk_softmax_swiglu_moe_lora_down(const Tensor& x, const MoeProfile& profile,
                                       const MoeWeights& weights, Tensor& destination,
                                       const MoeLoraOverlayHook& lora_hook, Tensor shared_scratch,
                                       Tensor routed_scratch, MoeTokenValidity validity,
                                       MemoryArena& workspace, CudaExecutionView execution,
                                       Tensor* selected_ids) {
#if NINFER_TARGET_RTX5090
    const auto& shape = impl::shape_dispatch(profile);
    if (destination.dtype != DType::BF16) {
        throw std::invalid_argument("lora_down MoE requires BF16 destination");
    }
    const bool use_split2 = (shared_scratch.data != nullptr && routed_scratch.data != nullptr);
    if (use_split2 &&
        (shared_scratch.dtype != DType::BF16 || routed_scratch.dtype != DType::BF16)) {
        throw std::invalid_argument("lora_down Split2 MoE requires BF16 scratch buffers");
    }
    detail::MoeOperands operands("topk_softmax_swiglu_moe_lora_down", execution);
    const auto& p    = profile.routed;
    const int tokens = operands.input(x, p.ffn.hidden);
    operands.validity(validity, tokens);
    operands.output(destination, p.ffn.hidden, tokens, MoeEpilogue::Write);
    if (use_split2) {
        operands.output(shared_scratch, p.ffn.hidden, tokens, MoeEpilogue::Write);
        operands.output(routed_scratch, p.ffn.hidden, tokens, MoeEpilogue::Write);
    }
    operands.control(weights.control, {p.ffn.hidden, p.experts, p.top_k});
    if (selected_ids) operands.route_ids(*selected_ids, p.top_k, tokens);
    operands.subset({ExpertSubsetKind::All, {}}, p.experts);
    operands.experts(weights.routed, p);
    operands.shared(weights.shared, profile.shared);
    auto workspace_scope = workspace.scope();
    MemoryArena scratch(workspace.alloc_bytes(topk_softmax_swiglu_moe_workspace_capacity_bytes(
        profile, ExpertSubsetKind::All, MoeEpilogue::Write, tokens, tokens)));
    operands.workspace(scratch.storage());
    operands.finish();
    nvtx::ScopedRange range(nvtx::Name::TopkSoftmaxSwiGLUMoe, nvtx::Category::Moe, tokens);
    const int slice = shape.slice_tokens(ExpertSubsetKind::All);
    for (std::int64_t start = 0; start < tokens; start += slice) {
        const int offset          = static_cast<int>(start);
        const int count           = std::min(tokens - offset, slice);
        const auto plan           = shape.select(count, profile.shared.intermediate,
                                                 ExpertSubsetKind::All);
        if (plan.implementation != kernel::ExpertImplementation::Nvfp4H2048) {
            throw std::invalid_argument(
                "Phase 3b MoE lora_v1 requires the nvfp4_h2048 native backend");
        }
        const auto input          = x.slice(1, offset, count);
        auto out_slice            = destination.slice(1, offset, count);
        auto scope                = scratch.scope();
        auto storage              = allocate(scratch, plan, count, profile, ExpertSubsetKind::All);
        const auto token_validity = kernel::token_validity(validity, offset);
        const ScaledSwiGLUTerm shared{weights.shared, storage.shared};
        kernel::nvfp4_h2048::launch_control_shared(
            input, p.ffn, weights, storage.routes, {ExpertSubsetKind::All, {}}, storage.shared,
            storage.route.scores, storage.h2048, token_validity, execution);
        if (selected_ids) {
            auto target = selected_ids->slice(1, offset, count);
            copy_bytes_async({target.data, target.bytes(), execution.device()},
                             {storage.routes.ids.data, storage.routes.ids.bytes(),
                              execution.device()},
                             execution);
        }
        const bool small_batch = count > kernel::nvfp4_h2048::kDecode &&
                                 count <= kernel::nvfp4_h2048::kSmallBatch;
        const auto inter = build_h2048_lora_intermediates(storage, p, count, weights.routed);
        if (use_split2) {
            auto sh_slice = shared_scratch.slice(1, offset, count);
            auto rt_slice = routed_scratch.slice(1, offset, count);
            MoeSplit3Outputs split2_out{sh_slice, rt_slice, Tensor{}};
            kernel::nvfp4_h2048::launch_split3(
                input, p.ffn, weights.routed, storage.routes, Tensor{}, shared, split2_out,
                storage.h2048, token_validity, execution, selected_ids == nullptr, true,
                small_batch,
                small_batch &&
                    kernel::nvfp4_h2048::use_a4(p.ffn, weights.routed.activation_calibration,
                                                count));
            lora_moe_down_combine(&sh_slice, &rt_slice, &out_slice,
                                  LoraMoeOutputMode::Split2Combine, inter, lora_hook.layer,
                                  lora_hook.device_slots, lora_hook.row_bindings,
                                  lora_hook.tokens_per_row, lora_hook.token_to_row, offset,
                                  execution);
        } else {
            kernel::nvfp4_h2048::launch(
                input, p.ffn, weights.routed, storage.routes, {ExpertSubsetKind::All, {}}, &shared,
                MoeEpilogue::Write, out_slice, storage.h2048, token_validity, execution,
                selected_ids == nullptr, true, small_batch,
                small_batch &&
                    kernel::nvfp4_h2048::use_a4(p.ffn, weights.routed.activation_calibration,
                                                count));
            lora_moe_down_combine(nullptr, nullptr, &out_slice, LoraMoeOutputMode::InPlaceAdd,
                                  inter, lora_hook.layer, lora_hook.device_slots,
                                  lora_hook.row_bindings, lora_hook.tokens_per_row,
                                  lora_hook.token_to_row, offset, execution);
        }
    }
#else
    (void)x;
    (void)profile;
    (void)weights;
    (void)destination;
    (void)lora_hook;
    (void)shared_scratch;
    (void)routed_scratch;
    (void)validity;
    (void)workspace;
    (void)execution;
    (void)selected_ids;
    throw std::invalid_argument("lora_down MoE is unavailable on this target");
#endif
}

} // namespace ninfer::ops
