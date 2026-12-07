#pragma once

#include "ninfer/ops/overlay.h"
#include "ninfer/types.h"
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace ninfer::runtime {

// A bounded tokenizer or partial media plan supplies a lower bound, not the full prompt length.
[[nodiscard]] inline std::string context_length_error_message(std::size_t tokens,
                                                              std::size_t max_context,
                                                              bool lower_bound = false) {
    return "maximum context length is " + std::to_string(max_context) +
           " tokens, but the prepared prompt has " + (lower_bound ? "at least " : "") +
           std::to_string(tokens) + " tokens";
}

// Engine has applied explicit overrides to the Frontend-selected preset and validated the result.
struct ResolvedExecutionOptions {
    ResolvedSamplingParameters sampling;
    std::uint32_t requested_output_tokens = 0;
    bool allow_prefix_reuse               = true;
    bool allow_prefix_publication         = true;
    bool allow_packed_prefill             = false;
    ThinkingControlOptions thinking;
    TokenLogprobOptions logprobs;
    // Prompt position whose final-normalized hidden row the Program copies out during prefill.
    std::optional<std::uint32_t> reasoning_feature_position;
    // Prompt-wide BF16 hidden readout (empty defaults to {kHiddenStateTapFinalNorm}).
    bool capture_prompt_hidden_states           = false;
    std::vector<std::int32_t> hidden_states_layers;
    HiddenStateTapPoint hidden_states_tap_point = HiddenStateTapPoint::PostLayer;
    // Resolved per-request runtime overlays (default = Stock / disabled).
    ops::RowOverlayBinding overlay_binding{};
    std::array<std::uint64_t, 2> overlay_signature{0, 0};
    std::shared_ptr<void> overlay_lease;
};

struct ResolvedRequestOptions {
    std::optional<OutputConstraint> constraint;
    ToolChoice tool_choice;
    ResolvedExecutionOptions execution;
    StopPolicy stop;
    OutputOptions output;
};

enum class ContinuationAction : std::uint8_t {
    Decode,
    ApplyTargetControl,
};

struct OutputDecision {
    std::uint32_t accepted_tokens   = 0;
    FinishReason finish_reason      = FinishReason::None;
    ContinuationAction continuation = ContinuationAction::Decode;

    [[nodiscard]] bool finished() const noexcept { return finish_reason != FinishReason::None; }
};

// Non-owning cancellation observation used while the worker advances a context transaction. The
// request record owns the flag for longer than Program can retain this view.
struct CancellationFlagView {
    const std::atomic<bool>* flag = nullptr;

    [[nodiscard]] bool requested() const noexcept {
        return flag != nullptr && flag->load(std::memory_order_acquire);
    }
};

struct RequestPlanSummary {
    std::uint32_t prompt_tokens           = 0;
    std::uint32_t requested_output_tokens = 0;
    std::uint32_t effective_output_tokens = 0;
    FinishReason effective_limit_reason   = FinishReason::None;
    bool publish_continuation             = true;
};

} // namespace ninfer::runtime
