#pragma once

#include "ninfer/types.h"

#include <vector>

namespace ninfer::models::qwen4_exp {

inline constexpr std::uint32_t kLookupNeuralDepth = 2;

struct ExecutionShape {
    std::uint32_t max_context, max_concurrency, prefill_chunk, draft_tokens;
    KvCacheStorage kv_storage;
    EnginePurpose purpose;
    bool context_cache = false;
    bool cuda_graph    = false;
    bool gpu_timing    = false;
    SpeculativeLengthPolicy length_policy = SpeculativeLengthPolicy::Adaptive;
    LinearStateDType linear_state_dtype   = LinearStateDType::Float32;
    std::uint32_t lookup_min_match        = 0;
    SpeculativeBackend speculative_backend = SpeculativeBackend::None;
    bool dflash2_shortlist                = false;

    [[nodiscard]] std::vector<std::uint32_t> mtp_verify_widths() const {
        if (speculative_backend == SpeculativeBackend::Mtp && lookup_min_match &&
            draft_tokens > kLookupNeuralDepth)
            return {kLookupNeuralDepth + 1, draft_tokens + 1};
        return {};
    }

    bool operator==(const ExecutionShape&) const = default;
};

} // namespace ninfer::models::qwen4_exp
