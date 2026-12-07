#pragma once

#include "models/qwen4_exp/execution/batch.h"
#include "models/qwen4_exp/execution/parameters.h"
#include "core/linear_attention_state.h"
#include "ninfer/ops/overlay.h"

namespace ninfer::models::qwen4_exp::execution {

struct LoraAttnOutHook {
    const ops::LoraOverlayDeviceSlot* device_slots = nullptr;
    const ops::RowOverlayBinding* row_bindings     = nullptr;
    const std::int32_t* token_to_row               = nullptr;
    std::int32_t tokens_per_row                    = 1;
    std::uint32_t layer                            = 0;
};

void gdn(const Tensor& input, const GdnConfig& c, const GdnParameters&, const BatchView&,
         const LinearAttentionStateView&, std::uint32_t layer, const StateUpdate&, float epsilon,
         Tensor& output, MemoryArena&, CudaExecutionView,
         const LoraAttnOutHook* lora_attn_out = nullptr);

} // namespace ninfer::models::qwen4_exp::execution
