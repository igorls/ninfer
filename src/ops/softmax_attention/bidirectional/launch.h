#pragma once

#include "ninfer/ops/bidirectional_attention.h"
#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::detail::bidirectional {

[[nodiscard]] bool is_registered_geometry(AttentionHeadGeometry g) noexcept;

void launch_prepare_plan(const DeviceRaggedBatch& batch, BidirectionalAttentionPlan& plan,
                         cudaStream_t stream);

void launch_bidirectional_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                    const BidirectionalAttentionPlan& plan, float scale,
                                    std::int32_t half_window, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops::detail::bidirectional
