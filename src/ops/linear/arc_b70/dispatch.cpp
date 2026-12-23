#include "ninfer/ops/linear.h"
#include "ninfer/ops/packed_swiglu.h"
#include "ops/linear/arc_b70/common.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

std::int64_t checked_numel(const Tensor& tensor, const char* label) {
    std::int64_t total = 1;
    for (const std::int32_t extent : tensor.ne) {
        if (extent <= 0) {
            throw std::invalid_argument(std::string("linear: ") + label +
                                        " dimensions must be positive");
        }
        if (total > std::numeric_limits<std::int64_t>::max() / extent) {
            throw std::overflow_error("linear: tensor size overflows int64");
        }
        total *= extent;
    }
    return total;
}

bool aligned_to(const void* pointer, std::uintptr_t alignment) noexcept {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void validate_linear_policy(LinearPolicy policy) {
    if (!valid_linear_policy(policy)) {
        throw std::invalid_argument("linear: invalid compute policy");
    }
}

void validate_linear_semantics(const Tensor& x, const Weight& w, const Tensor& out,
                               LinearPolicy policy, CudaExecutionView execution) {
    if (x.device != execution.device() || w.device != execution.device() ||
        out.device != execution.device()) {
        throw std::invalid_argument("linear: operands must belong to the execution device");
    }
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument("linear: x/out must be BF16");
    }
    (void)checked_numel(x, "x");
    (void)checked_numel(out, "out");
    if (x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument("linear: x must have shape [K,T]");
    }
    if (out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("linear: out must have shape [N,T]");
    }
    if (w.n <= 0 || w.k <= 0) {
        throw std::invalid_argument("linear: weight n/k must be positive");
    }
    if (x.ne[0] != w.k || out.ne[0] != w.n || out.ne[1] != x.ne[1]) {
        throw std::invalid_argument("linear: expected [K,T] x [N,K] -> [N,T]");
    }
    if (!x.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("linear: x/out must be contiguous");
    }
    if (!aligned_to(x.data, 16) || !aligned_to(out.data, 16)) {
        throw std::invalid_argument("linear: x/out must be non-null and 16-byte aligned");
    }
    validate_linear_policy(policy);
}

void dispatch_arc_b70_linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                             MemoryArena* workspace, CudaExecutionView execution) {
    switch (w.qtype) {
    case QType::Q4_G64_FP16:
        arc_b70_linear::q4_g64_dispatch(x, w, out, policy, workspace, execution);
        return;
    case QType::Q8_G32_FP16:
        arc_b70_linear::q8_g32_dispatch(x, w, out, policy, workspace, execution);
        return;
    case QType::BF16:
        arc_b70_linear::bf16_dispatch(x, w, out, policy, workspace, execution);
        return;
    case QType::NVFP4_MUL:
        arc_b70_linear::nvfp4_mul_dispatch(x, w, out, policy, workspace, execution);
        return;
    case QType::MXFP8:
        arc_b70_linear::mxfp8_dispatch(x, w, out, policy, workspace, execution);
        return;
    default:
        throw std::invalid_argument("linear: unsupported weight qtype for arc_b70");
    }
}

} // namespace

std::size_t linear_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                            std::int32_t input_rows, LinearPolicy policy,
                                            std::int32_t min_tokens, std::int32_t max_tokens) {
    validate_linear_policy(policy);
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("linear workspace: invalid token interval");
    }
    switch (qtype) {
    case QType::Q4_G64_FP16:
        return arc_b70_linear::q4_g64_workspace_bytes(output_rows, input_rows, policy, min_tokens,
                                                      max_tokens);
    case QType::Q8_G32_FP16:
        return arc_b70_linear::q8_g32_workspace_bytes(output_rows, input_rows, policy, min_tokens,
                                                      max_tokens);
    case QType::BF16:
        return arc_b70_linear::bf16_workspace_bytes(output_rows, input_rows, policy, min_tokens,
                                                    max_tokens);
    case QType::NVFP4_MUL:
        return arc_b70_linear::nvfp4_mul_workspace_bytes(output_rows, input_rows, policy,
                                                         min_tokens, max_tokens);
    case QType::MXFP8:
        return arc_b70_linear::mxfp8_workspace_bytes(output_rows, input_rows, policy, min_tokens,
                                                     max_tokens);
    default:
        throw std::invalid_argument("linear workspace: unsupported weight qtype for arc_b70");
    }
}

void linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
            MemoryArena& workspace, CudaExecutionView execution) {
    validate_linear_semantics(x, w, out, policy, execution);
    if (workspace.device() != execution.device()) {
        throw std::invalid_argument("linear: workspace belongs to another device");
    }
    dispatch_arc_b70_linear(x, w, out, policy, &workspace, execution);
}

void linear(const Tensor& x, const Weight& w, Tensor& out, CudaExecutionView execution) {
    validate_linear_semantics(x, w, out, LinearPolicy::A16Only, execution);
    dispatch_arc_b70_linear(x, w, out, LinearPolicy::A16Only, nullptr, execution);
}

std::size_t gate_up_swiglu_down_workspace_bytes(int tokens, int gate_up_k, int down_k) {
    if (tokens <= 0 || gate_up_k <= 0 || down_k <= 0) {
        throw std::invalid_argument("gate_up_swiglu_down_workspace_bytes: invalid extents");
    }
    constexpr int kChunk = 256;
    const int chunk      = std::min(tokens, kChunk);
    const std::size_t gu_bytes =
        arc_b70_linear::align_up_size(static_cast<std::size_t>(2) * static_cast<std::size_t>(down_k) *
                                          static_cast<std::size_t>(chunk) * 2ULL,
                                      256);
    const std::size_t act_bytes = arc_b70_linear::align_up_size(
        static_cast<std::size_t>(down_k) * static_cast<std::size_t>(chunk) * 2ULL, 256);
    // Reserve upper bound over any linear format (BF16 / Q4 / Q8 / NVFP4) for a single chunk,
    // including Split-K FP32 partials for T in [5, 16] on either gate_up (N <= 16368) or down.
    const std::size_t max_k = static_cast<std::size_t>(std::max(gate_up_k, down_k));
    const std::size_t max_sk_n =
        arc_b70_linear::align_up_size(static_cast<std::size_t>(std::max(
                                          gate_up_k, std::min(2 * down_k, 16384))),
                                      16);
    const std::size_t sk_small_bytes =
        arc_b70_linear::align_up_size(
            8ULL * static_cast<std::size_t>(std::min(chunk, 16)) * max_sk_n * sizeof(float), 256) +
        arc_b70_linear::align_up_size(arc_b70_linear::align_up_size(max_k, 64) * 16ULL, 256) +
        arc_b70_linear::align_up_size(((max_k + 31ULL) / 32ULL) * 16ULL * sizeof(float), 256);
    const std::size_t lin_bytes =
        std::max(arc_b70_linear::align_up_size(
                     arc_b70_linear::align_up_size(max_k, 128) *
                         static_cast<std::size_t>(arc_b70_linear::padded_t_stride(chunk)) * 2ULL,
                     256),
                 sk_small_bytes) +
        512;
    return gu_bytes + act_bytes + lin_bytes + 512;
}

} // namespace ninfer::ops
