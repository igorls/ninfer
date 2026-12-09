#include "ninfer/ops/bidirectional_attention.h"

#include "ops/common/host/operands.h"
#include "ops/softmax_attention/bidirectional/launch.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kBidirectionalTileRows = 32;
constexpr std::size_t kTileDescriptorBytes    = 16;

void require_registered_geometry(AttentionHeadGeometry g, const char* op) {
    if (!detail::bidirectional::is_registered_geometry(g)) {
        throw std::invalid_argument(
            std::string(op) +
            ": unsupported geometry (registered: D=256,Hq=4,Hkv=2 and D=512,Hq=4,Hkv=1)");
    }
}

void require_plan_envelope(AttentionHeadGeometry g, std::int32_t max_tokens,
                           std::int32_t max_segments, const char* op) {
    require_registered_geometry(g, op);
    if (max_tokens <= 0 || max_segments <= 0 || max_segments > max_tokens) {
        throw std::invalid_argument(
            std::string(op) +
            ": invalid capacities (require max_tokens > 0, 1 <= max_segments <= max_tokens)");
    }
}

std::size_t plan_bytes_checked(AttentionHeadGeometry g, std::int32_t max_tokens,
                               std::int32_t max_segments, const char* op) {
    require_plan_envelope(g, max_tokens, max_segments, op);
    const std::int64_t tiles =
        (static_cast<std::int64_t>(max_tokens) + kBidirectionalTileRows - 1) /
            kBidirectionalTileRows +
        static_cast<std::int64_t>(max_segments) - 1;
    if (tiles <= 0 || tiles > std::numeric_limits<std::int32_t>::max()) {
        throw std::overflow_error(std::string(op) + ": tile count overflows int32");
    }
    return common::operand::bytes(static_cast<std::uint64_t>(tiles), kTileDescriptorBytes, op);
}

void require_plan_storage(const BidirectionalAttentionPlan& plan, Device device, const char* op) {
    const std::size_t required =
        plan_bytes_checked(plan.geometry, plan.max_tokens, plan.max_segments, op);
    common::operand::device(plan.storage.device, device, op, "plan.storage");
    if (!common::operand::aligned(plan.storage.data, 16) || plan.storage.bytes < required) {
        throw std::invalid_argument(
            std::string(op) + ": plan.storage must be 16-byte aligned with sufficient capacity");
    }
}

} // namespace

namespace detail::bidirectional {

bool is_registered_geometry(AttentionHeadGeometry g) noexcept {
    return (g.head_dim == 256 && g.query_heads == 4 && g.kv_heads == 2) ||
           (g.head_dim == 512 && g.query_heads == 4 && g.kv_heads == 1);
}

} // namespace detail::bidirectional

std::size_t bidirectional_attention_plan_bytes(AttentionHeadGeometry geometry,
                                               std::int32_t max_tokens,
                                               std::int32_t max_segments) {
    return plan_bytes_checked(geometry, max_tokens, max_segments,
                              "bidirectional_attention_plan_bytes");
}

void prepare_bidirectional_attention_plan(const DeviceRaggedBatch& batch,
                                          BidirectionalAttentionPlan& plan,
                                          CudaExecutionView execution) {
    constexpr const char* op = "prepare_bidirectional_attention_plan";
    const Device device      = execution.device();
    require_plan_storage(plan, device, op);

    const std::int32_t s_cap = batch.max_segments();
    if (s_cap != plan.max_segments) {
        throw std::invalid_argument(
            "prepare_bidirectional_attention_plan: batch.max_segments() must match plan.max_segments");
    }
    common::operand::tensor(batch.cu_seqlens, DType::I32, {s_cap + 1}, 4, op, "cu_seqlens", device);
    common::operand::tensor(batch.num_seqs, DType::I32, {1}, 4, op, "num_seqs", device);
    common::operand::tensor(batch.total_tokens, DType::I32, {1}, 4, op, "total_tokens", device);

    const auto plan_r = common::operand::range(plan.storage.data, plan.storage.bytes, op);
    common::operand::disjoint(plan_r, common::operand::range(batch.cu_seqlens, op), op);
    common::operand::disjoint(plan_r, common::operand::range(batch.num_seqs, op), op);
    common::operand::disjoint(plan_r, common::operand::range(batch.total_tokens, op), op);

    detail::bidirectional::launch_prepare_plan(batch, plan, execution.stream());
}

void bidirectional_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                             const BidirectionalAttentionPlan& plan, float scale,
                             std::int32_t half_window, Tensor& out, CudaExecutionView execution) {
    constexpr const char* op = "bidirectional_attention";
    const Device device      = execution.device();
    require_plan_storage(plan, device, op);

    if (!(scale > 0.0f) || !std::isfinite(scale)) {
        throw std::invalid_argument("bidirectional_attention: scale must be positive and finite");
    }
    if (half_window < kBidirectionalFullWindow) {
        throw std::invalid_argument(
            "bidirectional_attention: half_window must be kBidirectionalFullWindow (-1) or >= 0");
    }

    const auto g             = plan.geometry;
    const std::int32_t t_cap = plan.max_tokens;
    common::operand::tensor(q, DType::BF16, {g.head_dim, g.query_heads, t_cap}, 16, op, "q",
                            device);
    common::operand::tensor(k, DType::BF16, {g.head_dim, g.kv_heads, t_cap}, 16, op, "k", device);
    common::operand::tensor(v, DType::BF16, {g.head_dim, g.kv_heads, t_cap}, 16, op, "v", device);
    common::operand::tensor(out, DType::BF16, {g.head_dim, g.query_heads, t_cap}, 16, op, "out",
                            device);

    const auto out_r  = common::operand::range(out, op);
    const auto plan_r = common::operand::range(plan.storage.data, plan.storage.bytes, op);
    common::operand::disjoint(out_r, common::operand::range(q, op), op);
    common::operand::disjoint(out_r, common::operand::range(k, op), op);
    common::operand::disjoint(out_r, common::operand::range(v, op), op);
    common::operand::disjoint(out_r, plan_r, op);

    detail::bidirectional::launch_bidirectional_attention(q, k, v, plan, scale, half_window, out,
                                                          execution.stream());
}

} // namespace ninfer::ops
