#include "ninfer/ops/linear_geglu.h"

#include "core/platform.h"
#include "core/weight.h"
#include "ops/common/host/operands.h"
#include "ops/linear/common/operands.h"
#include "ops/linear/geglu/dispatch.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

void validate_policy(LinearPolicy policy) {
    switch (policy) {
    case LinearPolicy::A16Only:
    case LinearPolicy::AllowA8:
    case LinearPolicy::AllowA4:
        return;
    }
    throw std::invalid_argument("linear_geglu: invalid compute policy");
}

void execute_geglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out, LinearPolicy policy,
                   const MemoryArena* ws, CudaExecutionView execution) {
    validate_policy(policy);
    if (x.device != execution.device() || out.device != execution.device() ||
        gate_up_weight.device != execution.device() ||
        (ws != nullptr && ws->device() != execution.device())) {
        throw std::invalid_argument(
            "linear_geglu: operands and workspace must belong to execution");
    }
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument("linear_geglu: x/out must be BF16");
    }

    const auto& w = gate_up_weight;
    detail::validate_geglu_geometry(w.qtype, w.n, w.k);

    const std::int32_t t = x.ne[1];
    if (t <= 0 || x.ne[0] != w.k || out.ne[0] != w.n / 2 || x.ne[2] != 1 || x.ne[3] != 1 ||
        out.ne[1] != t || out.ne[2] != 1 || out.ne[3] != 1 || w.padded_shape[0] != w.n ||
        w.padded_shape[1] != w.k) {
        throw std::invalid_argument("linear_geglu: expected [K,T] and [M,T] for weight [2*M,K]");
    }
    if (!x.is_contiguous() || !out.is_contiguous() || !common::operand::aligned(x.data, 16) ||
        !common::operand::aligned(out.data, 16)) {
        throw std::invalid_argument("linear_geglu: x/out must be contiguous and 16-byte aligned");
    }

    detail::validate_bf16_projection(x, w, {&out, 1}, nullptr, execution, "linear_geglu");
#if NINFER_TARGET_RTX5090
    if (w.n == 4096 && w.k == 512) {
        detail::launch_bf16_geglu_n4096_k512(x, w, out, execution.stream());
        return;
    }
#endif
    throw std::invalid_argument("linear_geglu: unsupported BF16 shape on this target");
}

} // namespace

namespace detail {

void validate_geglu_geometry(QType qtype, std::int32_t gate_up_rows, std::int32_t input_rows) {
    if (qtype != QType::BF16) {
        throw std::invalid_argument("linear_geglu: unsupported weight format");
    }
#if NINFER_TARGET_RTX5090
    if (gate_up_rows == 4096 && input_rows == 512) { return; }
#endif
    throw std::invalid_argument("linear_geglu: unsupported shape");
}

} // namespace detail

std::size_t linear_geglu_workspace_capacity_bytes(QType qtype, std::int32_t gate_up_rows,
                                                  std::int32_t input_rows, LinearPolicy policy,
                                                  std::int32_t min_tokens,
                                                  std::int32_t max_tokens) {
    validate_policy(policy);
    if (min_tokens <= 0 || max_tokens < min_tokens || (gate_up_rows % 2) != 0) {
        throw std::invalid_argument("linear_geglu workspace: invalid profile or token interval");
    }
    detail::validate_geglu_geometry(qtype, gate_up_rows, input_rows);
    return 0;
}

void linear_geglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out, LinearPolicy policy,
                  MemoryArena& workspace, CudaExecutionView execution) {
    execute_geglu(x, gate_up_weight, out, policy, &workspace, execution);
}

void linear_geglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out,
                  CudaExecutionView execution) {
    execute_geglu(x, gate_up_weight, out, LinearPolicy::A16Only, nullptr, execution);
}

} // namespace ninfer::ops
