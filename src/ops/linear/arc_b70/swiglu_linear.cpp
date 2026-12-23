#include "ninfer/ops/linear.h"
#include "ninfer/ops/packed_swiglu.h"
#include "ninfer/ops/residual_add_rmsnorm.h"
#include "ninfer/ops/rmsnorm.h"
#include "ops/common/host/operands.h"
#include "ops/linear/arc_b70/common.h"
#include "ops/normalization/arc_b70/rmsnorm_common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

bool validate_q4_g64_prequant_weight_and_backing(const Weight& w, const Tensor& out,
                                                 const Tensor& norm_scratch,
                                                 const Tensor* residual_out,
                                                 CudaExecutionView execution, const char* name) {
    namespace op = common::operand;
    if (w.device != execution.device() || w.qhigh != nullptr || w.high_plane_bytes != 0) {
        return false;
    }
    const std::uint64_t padded_k     = static_cast<std::uint64_t>(w.padded_shape[1]);
    const std::uint64_t groups_row   = padded_k / 64ULL;
    const std::uint64_t codes_bytes  = static_cast<std::uint64_t>(w.n) * (padded_k / 2ULL);
    const std::uint64_t scales_bytes = static_cast<std::uint64_t>(w.n) * groups_row * 2ULL;
    const auto backing               = op::range(w.payload, w.payload_bytes, name);
    const auto codes                 = op::range(w.qdata, codes_bytes, name);
    const auto scales                = op::range(w.scales, scales_bytes, name);
    if (codes.begin < backing.begin || codes.end > backing.end || scales.begin < backing.begin ||
        scales.end > backing.end || op::overlaps(codes, scales)) {
        throw std::invalid_argument(std::string(name) + ": weight planes exceed backing");
    }
    op::disjoint(op::range(out, name), backing, name);
    op::disjoint(op::range(norm_scratch, name), backing, name);
    if (residual_out != nullptr) { op::disjoint(op::range(*residual_out, name), backing, name); }
    return true;
}

} // namespace

void packed_swiglu_linear(const Tensor& gate_up, Tensor& activated_scratch, const Weight& weight,
                          Tensor& out, LinearPolicy policy, MemoryArena& workspace,
                          CudaExecutionView execution) {
    namespace op        = common::operand;
    constexpr auto name = "packed_swiglu_linear";
    const int total_t   = out.ne[1];
    if (valid_linear_policy(policy) && allows_a8(policy) &&
        (weight.qtype == QType::Q4_G64_FP16 || weight.qtype == QType::Q8_G32_FP16) &&
        weight.n > 0 && weight.k > 0 && (weight.k % 2) == 0 && total_t >= 1) {
        if (weight.device != execution.device() || workspace.device() != execution.device()) {
            throw std::invalid_argument("packed_swiglu_linear: operand device mismatch");
        }
        op::tensor(gate_up, DType::BF16, {2 * weight.k, total_t}, 2, name, "gate_up",
                   execution.device());
        op::tensor(activated_scratch, DType::BF16, {weight.k, total_t}, 16, name, "activated",
                   execution.device());
        op::tensor(out, DType::BF16, {weight.n, total_t}, 16, name, "output", execution.device());
        op::disjoint(op::range(gate_up, name), op::range(activated_scratch, name), name);
        op::disjoint(op::range(gate_up, name), op::range(out, name), name);
        op::disjoint(op::range(activated_scratch, name), op::range(out, name), name);

        const auto dispatch_chunk = [&](const Tensor& gu_t, Tensor& out_t) {
            if (weight.qtype == QType::Q4_G64_FP16) {
                arc_b70_linear::q4_g64_dispatch_fused_swiglu(gu_t, weight, out_t, workspace,
                                                             execution);
            } else {
                arc_b70_linear::q8_g32_dispatch_fused_swiglu(gu_t, weight, out_t, workspace,
                                                             execution);
            }
        };

        if (total_t <= arc_b70_linear::kMaxScratchTokens) {
            dispatch_chunk(gate_up, out);
            return;
        }

        const auto* gu_bytes = static_cast<const std::byte*>(gate_up.data);
        auto* out_bytes      = static_cast<std::byte*>(out.data);
        const std::size_t gu_col_stride =
            static_cast<std::size_t>(2) * static_cast<std::size_t>(weight.k) *
            sizeof(std::uint16_t);
        const std::size_t out_col_stride =
            static_cast<std::size_t>(weight.n) * sizeof(std::uint16_t);
        for (int col = 0; col < total_t;) {
            const int chunk = arc_b70_linear::next_token_chunk(
                total_t - col, arc_b70_linear::kMaxScratchTokens);
            Tensor gu_slice(
                const_cast<std::byte*>(gu_bytes + static_cast<std::size_t>(col) * gu_col_stride),
                gate_up.device, DType::BF16, {2 * weight.k, chunk});
            Tensor out_slice(out_bytes + static_cast<std::size_t>(col) * out_col_stride,
                             out.device, DType::BF16, {weight.n, chunk});
            dispatch_chunk(gu_slice, out_slice);
            col += chunk;
        }
        return;
    }

    packed_swiglu(gate_up, activated_scratch, execution);
    linear(activated_scratch, weight, out, policy, workspace, execution);
}

void gate_up_swiglu_down_linear(const Tensor& x, const Weight& w_gate_up, const Weight& w_down,
                                Tensor& out, MemoryArena& workspace, CudaExecutionView execution) {
    namespace op        = common::operand;
    constexpr auto name = "gate_up_swiglu_down_linear";
    if (w_gate_up.n <= 0 || w_gate_up.k <= 0 || w_down.n <= 0 || w_down.k <= 0 ||
        w_gate_up.n != 2 * w_down.k) {
        throw std::invalid_argument("gate_up_swiglu_down_linear: inconsistent MLP weight geometry");
    }
    const int total_t = x.ne[1];
    if (total_t <= 0) {
        throw std::invalid_argument("gate_up_swiglu_down_linear: tokens must be positive");
    }
    op::tensor(x, DType::BF16, {w_gate_up.k, total_t}, 16, name, "input", execution.device());
    op::tensor(out, DType::BF16, {w_down.n, total_t}, 16, name, "output", execution.device());
    op::disjoint(op::range(x, name), op::range(out, name), name);
    if (workspace.device() != execution.device()) {
        throw std::invalid_argument("gate_up_swiglu_down_linear: workspace device mismatch");
    }

    if (w_gate_up.qtype == QType::Q4_G64_FP16 && w_down.qtype == QType::Q4_G64_FP16 &&
        w_gate_up.device == execution.device() && w_down.device == execution.device()) {
        arc_b70_linear::q4_g64_dispatch_gate_up_swiglu_down(x, w_gate_up, w_down, out, workspace,
                                                            execution);
        return;
    }

    constexpr int kMaxChunk = 256;
    const int max_chunk     = std::min(total_t, kMaxChunk);
    auto scope              = workspace.scope();
    const std::size_t gu_bytes =
        static_cast<std::size_t>(w_gate_up.n) * static_cast<std::size_t>(max_chunk) * 2ULL;
    const std::size_t act_bytes =
        static_cast<std::size_t>(w_down.k) * static_cast<std::size_t>(max_chunk) * 2ULL;
    const MemorySpan gu_span  = workspace.alloc_bytes(gu_bytes, 256);
    const MemorySpan act_span = workspace.alloc_bytes(act_bytes, 256);

    const auto* x_bytes = static_cast<const std::byte*>(x.data);
    auto* out_bytes     = static_cast<std::byte*>(out.data);
    const std::size_t x_col_stride =
        static_cast<std::size_t>(w_gate_up.k) * sizeof(std::uint16_t);
    const std::size_t out_col_stride =
        static_cast<std::size_t>(w_down.n) * sizeof(std::uint16_t);

    for (int col = 0; col < total_t;) {
        const int chunk = arc_b70_linear::next_token_chunk(total_t - col, kMaxChunk);
        const std::size_t x_off   = static_cast<std::size_t>(col) * x_col_stride;
        const std::size_t out_off = static_cast<std::size_t>(col) * out_col_stride;
        Tensor x_slice(const_cast<std::byte*>(x_bytes + x_off), x.device, DType::BF16,
                       {w_gate_up.k, chunk});
        Tensor out_slice(out_bytes + out_off, out.device, DType::BF16, {w_down.n, chunk});
        Tensor gu_slice(gu_span.subspan(0, static_cast<std::size_t>(w_gate_up.n) *
                                               static_cast<std::size_t>(chunk) * 2ULL),
                        DType::BF16, {w_gate_up.n, chunk});
        Tensor act_slice(act_span.subspan(0, static_cast<std::size_t>(w_down.k) *
                                                 static_cast<std::size_t>(chunk) * 2ULL),
                         DType::BF16, {w_down.k, chunk});

        linear(x_slice, w_gate_up, gu_slice, LinearPolicy::AllowA4, workspace, execution);
        packed_swiglu_linear(gu_slice, act_slice, w_down, out_slice, LinearPolicy::AllowA4,
                             workspace, execution);
        col += chunk;
    }
}

void rmsnorm_linear(const Tensor& x, const Tensor& norm_weight, float epsilon, bool unit_offset,
                    Tensor& norm_scratch, const Weight& weight, Tensor& out, LinearPolicy policy,
                    MemoryArena& workspace, CudaExecutionView execution) {
    namespace op         = common::operand;
    constexpr auto name  = "rmsnorm_linear";
    constexpr int kD6656 = 6656;
    constexpr int kG6656 = kD6656 / 64;
    const int total_t    = out.ne[1];
    const int first_chunk =
        (total_t > 0) ? arc_b70_linear::next_token_chunk(total_t, arc_b70_linear::kMaxScratchTokens)
                      : 0;
    if (valid_linear_policy(policy) && allows_a8(policy) && weight.k == kD6656 &&
        total_t >= 1 && epsilon > 0.0f && std::isfinite(epsilon) &&
        arc_b70_linear::q4_g64_supports_esimd_prequantized(weight, first_chunk) &&
        x.dtype == DType::BF16 && norm_weight.dtype == DType::BF16 &&
        norm_scratch.dtype == DType::BF16 && out.dtype == DType::BF16 &&
        x.ne[0] == kD6656 && x.ne[1] == total_t && x.ne[2] == 1 && x.ne[3] == 1 &&
        norm_weight.ne[0] == kD6656 && norm_weight.ne[1] == 1 && norm_weight.ne[2] == 1 &&
        norm_weight.ne[3] == 1 && norm_scratch.ne[0] == kD6656 && norm_scratch.ne[1] == total_t &&
        norm_scratch.ne[2] == 1 && norm_scratch.ne[3] == 1 && out.ne[0] == weight.n &&
        out.ne[2] == 1 && out.ne[3] == 1 && x.is_contiguous() && norm_weight.is_contiguous() &&
        norm_scratch.is_contiguous() && out.is_contiguous() &&
        op::aligned(x.data, 16) && op::aligned(norm_weight.data, 16) &&
        op::aligned(norm_scratch.data, 16) && op::aligned(out.data, 16) &&
        x.device == execution.device() && norm_weight.device == execution.device() &&
        norm_scratch.device == execution.device() && out.device == execution.device() &&
        workspace.device() == execution.device() &&
        validate_q4_g64_prequant_weight_and_backing(weight, out, norm_scratch, nullptr, execution,
                                                    name)) {
        const auto x_r  = op::range(x, name);
        const auto nw_r = op::range(norm_weight, name);
        const auto ns_r = op::range(norm_scratch, name);
        const auto o_r  = op::range(out, name);
        op::disjoint(x_r, nw_r, name);
        op::disjoint(ns_r, x_r, name);
        op::disjoint(ns_r, nw_r, name);
        op::disjoint(o_r, x_r, name);
        op::disjoint(o_r, nw_r, name);
        op::disjoint(o_r, ns_r, name);

        auto& q             = sycl_detail::queue_from(execution);
        const auto* x_base  = static_cast<const std::uint16_t*>(x.data);
        const auto* nw_ptr  = static_cast<const std::uint16_t*>(norm_weight.data);
        auto* out_base      = static_cast<std::uint16_t*>(out.data);
        const int k_stride  = arc_b70_linear::small_t_k_stride(kD6656);

        for (int col = 0; col < total_t;) {
            const int chunk = arc_b70_linear::next_token_chunk(
                total_t - col, arc_b70_linear::kMaxScratchTokens);
            const int t_scale_stride = (chunk <= 16) ? arc_b70_linear::small_t_scale_stride(chunk)
                                                     : arc_b70_linear::padded_t_stride(chunk);
            auto scope = workspace.scope();
            const std::size_t i8_bytes = arc_b70_linear::align_up_size(
                static_cast<std::size_t>(chunk) * static_cast<std::size_t>(k_stride), 256);
            const std::size_t sc_bytes = arc_b70_linear::align_up_size(
                static_cast<std::size_t>(kG6656) * static_cast<std::size_t>(t_scale_stride) *
                    sizeof(float),
                256);
            auto* x_i8    = static_cast<std::int8_t*>(workspace.alloc_bytes(i8_bytes, 256).data);
            auto* x_scale = static_cast<float*>(workspace.alloc_bytes(sc_bytes, 256).data);

            arc_b70::norm::launch_rmsnorm_quant64_6656(
                q, x_base + static_cast<std::size_t>(col) * static_cast<std::size_t>(kD6656),
                nw_ptr, epsilon, unit_offset, x_i8, x_scale, chunk, k_stride, t_scale_stride);
            arc_b70_linear::q4_g64_dispatch_prequantized(
                q, weight, x_i8, x_scale,
                out_base + static_cast<std::size_t>(col) * static_cast<std::size_t>(weight.n),
                k_stride, chunk, t_scale_stride, workspace);
            col += chunk;
        }
        return;
    }

    rmsnorm(x, norm_weight, epsilon, unit_offset, norm_scratch, execution);
    linear(norm_scratch, weight, out, policy, workspace, execution);
}

void post_rmsnorm_residual_add_rmsnorm_linear(
    const Tensor& residual, const Tensor& branch, const Tensor& post_weight, float post_epsilon,
    bool post_unit_offset, const Tensor& next_weight, float next_epsilon, bool next_unit_offset,
    Tensor& residual_out, Tensor& norm_scratch, const Weight& weight, Tensor& out,
    LinearPolicy policy, MemoryArena& workspace, CudaExecutionView execution) {
    namespace op         = common::operand;
    constexpr auto name  = "post_rmsnorm_residual_add_rmsnorm_linear";
    constexpr int kD6656 = 6656;
    constexpr int kG6656 = kD6656 / 64;
    const int total_t    = out.ne[1];
    const int first_chunk =
        (total_t > 0) ? arc_b70_linear::next_token_chunk(total_t, arc_b70_linear::kMaxScratchTokens)
                      : 0;
    if (valid_linear_policy(policy) && allows_a8(policy) && weight.k == kD6656 &&
        total_t >= 1 && post_epsilon > 0.0f && std::isfinite(post_epsilon) &&
        next_epsilon > 0.0f && std::isfinite(next_epsilon) &&
        arc_b70_linear::q4_g64_supports_esimd_prequantized(weight, first_chunk) &&
        residual.dtype == DType::BF16 && branch.dtype == DType::BF16 &&
        post_weight.dtype == DType::BF16 && next_weight.dtype == DType::BF16 &&
        residual_out.dtype == DType::BF16 && norm_scratch.dtype == DType::BF16 &&
        out.dtype == DType::BF16 && residual.ne[0] == kD6656 && residual.ne[1] == total_t &&
        residual.ne[2] == 1 && residual.ne[3] == 1 && branch.ne[0] == kD6656 &&
        branch.ne[1] == total_t && branch.ne[2] == 1 && branch.ne[3] == 1 &&
        post_weight.ne[0] == kD6656 && post_weight.ne[1] == 1 && post_weight.ne[2] == 1 &&
        post_weight.ne[3] == 1 && next_weight.ne[0] == kD6656 && next_weight.ne[1] == 1 &&
        next_weight.ne[2] == 1 && next_weight.ne[3] == 1 && residual_out.ne[0] == kD6656 &&
        residual_out.ne[1] == total_t && residual_out.ne[2] == 1 && residual_out.ne[3] == 1 &&
        norm_scratch.ne[0] == kD6656 && norm_scratch.ne[1] == total_t &&
        norm_scratch.ne[2] == 1 && norm_scratch.ne[3] == 1 && out.ne[0] == weight.n &&
        out.ne[2] == 1 && out.ne[3] == 1 && residual.is_contiguous() && branch.is_contiguous() &&
        post_weight.is_contiguous() && next_weight.is_contiguous() &&
        residual_out.is_contiguous() && norm_scratch.is_contiguous() && out.is_contiguous() &&
        op::aligned(residual.data, 16) && op::aligned(branch.data, 16) &&
        op::aligned(post_weight.data, 16) && op::aligned(next_weight.data, 16) &&
        op::aligned(residual_out.data, 16) && op::aligned(norm_scratch.data, 16) &&
        op::aligned(out.data, 16) && residual.device == execution.device() &&
        branch.device == execution.device() && post_weight.device == execution.device() &&
        next_weight.device == execution.device() && residual_out.device == execution.device() &&
        norm_scratch.device == execution.device() && out.device == execution.device() &&
        workspace.device() == execution.device() &&
        validate_q4_g64_prequant_weight_and_backing(weight, out, norm_scratch, &residual_out,
                                                    execution, name)) {
        const auto res_r  = op::range(residual, name);
        const auto br_r   = op::range(branch, name);
        const auto pw_r   = op::range(post_weight, name);
        const auto nw_r   = op::range(next_weight, name);
        const auto rout_r = op::range(residual_out, name);
        const auto ns_r   = op::range(norm_scratch, name);
        const auto o_r    = op::range(out, name);
        op::disjoint(rout_r, br_r, name);
        op::disjoint(rout_r, pw_r, name);
        op::disjoint(rout_r, nw_r, name);
        op::disjoint(rout_r, ns_r, name);
        op::disjoint(rout_r, o_r, name);
        if (residual_out.data != residual.data) { op::disjoint(rout_r, res_r, name); }
        op::disjoint(ns_r, res_r, name);
        op::disjoint(ns_r, br_r, name);
        op::disjoint(ns_r, pw_r, name);
        op::disjoint(ns_r, nw_r, name);
        op::disjoint(ns_r, o_r, name);
        op::disjoint(o_r, res_r, name);
        op::disjoint(o_r, br_r, name);
        op::disjoint(o_r, pw_r, name);
        op::disjoint(o_r, nw_r, name);

        auto& q               = sycl_detail::queue_from(execution);
        const auto* res_base  = static_cast<const std::uint16_t*>(residual.data);
        const auto* br_base   = static_cast<const std::uint16_t*>(branch.data);
        const auto* pw_ptr    = static_cast<const std::uint16_t*>(post_weight.data);
        const auto* nw_ptr    = static_cast<const std::uint16_t*>(next_weight.data);
        auto* rout_base       = static_cast<std::uint16_t*>(residual_out.data);
        auto* out_base        = static_cast<std::uint16_t*>(out.data);
        const int k_stride    = arc_b70_linear::small_t_k_stride(kD6656);

        for (int col = 0; col < total_t;) {
            const int chunk = arc_b70_linear::next_token_chunk(
                total_t - col, arc_b70_linear::kMaxScratchTokens);
            const int t_scale_stride = (chunk <= 16) ? arc_b70_linear::small_t_scale_stride(chunk)
                                                     : arc_b70_linear::padded_t_stride(chunk);
            auto scope = workspace.scope();
            const std::size_t i8_bytes = arc_b70_linear::align_up_size(
                static_cast<std::size_t>(chunk) * static_cast<std::size_t>(k_stride), 256);
            const std::size_t sc_bytes = arc_b70_linear::align_up_size(
                static_cast<std::size_t>(kG6656) * static_cast<std::size_t>(t_scale_stride) *
                    sizeof(float),
                256);
            auto* x_i8    = static_cast<std::int8_t*>(workspace.alloc_bytes(i8_bytes, 256).data);
            auto* x_scale = static_cast<float*>(workspace.alloc_bytes(sc_bytes, 256).data);
            const std::size_t d_off =
                static_cast<std::size_t>(col) * static_cast<std::size_t>(kD6656);

            arc_b70::norm::launch_post_rmsnorm_residual_add_rmsnorm_quant64_6656(
                q, res_base + d_off, br_base + d_off, pw_ptr, post_epsilon, post_unit_offset,
                nw_ptr, next_epsilon, next_unit_offset, rout_base + d_off, x_i8, x_scale, chunk,
                k_stride, t_scale_stride);
            arc_b70_linear::q4_g64_dispatch_prequantized(
                q, weight, x_i8, x_scale,
                out_base + static_cast<std::size_t>(col) * static_cast<std::size_t>(weight.n),
                k_stride, chunk, t_scale_stride, workspace);
            col += chunk;
        }
        return;
    }

    post_rmsnorm_residual_add_rmsnorm(residual, branch, post_weight, post_epsilon, post_unit_offset,
                                      next_weight, next_epsilon, next_unit_offset, residual_out,
                                      norm_scratch, execution);
    linear(norm_scratch, weight, out, policy, workspace, execution);
}

} // namespace ninfer::ops
