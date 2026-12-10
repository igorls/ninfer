#pragma once

#include "core/layout.h"
#include "models/common/context/directory.h"
#include "models/qwen4_exp/execution_shape.h"
#include "models/common/batch.h"
#include "models/common/speculative/round_plan.h"

#include <algorithm>
#include <cstdint>
#include <optional>

namespace ninfer::models::qwen4_exp {

inline constexpr std::uint32_t kAdaptiveConcurrentPrefillChunk = 2048U;

// Cap prefill chunk size to 2048 tokens whenever a resident decode lane is active so large
// solo prefill chunks (e.g. 4096) accelerate solo prefill without regressing concurrent ITL.
[[nodiscard]] constexpr std::uint32_t
adaptive_prefill_chunk(std::uint32_t configured_chunk, bool competing_decode_lane) noexcept {
    return competing_decode_lane ? std::min(configured_chunk, kAdaptiveConcurrentPrefillChunk)
                                 : configured_chunk;
}

struct ExecutionPlan;

struct SessionPlan {
    ExecutionShape shape;
    std::shared_ptr<const BatchExecutionPlan> batches;
    context::ContextDirectorySpec context;
    std::optional<LayoutRegion> dflash2_kv;
    std::uint32_t vision_max_features = 0;
    std::uint32_t checkpoint_interval = 8192;
    bool route_trace = false;

    std::shared_ptr<const speculative::DecodeGraphRoutes> decode_routes;
    ExecutionPath decode_path = ExecutionPath::Eager;

    bool operator==(const SessionPlan& other) const {
        return decode_path == other.decode_path && shape == other.shape &&
               context == other.context && dflash2_kv == other.dflash2_kv &&
               vision_max_features == other.vision_max_features &&
               checkpoint_interval == other.checkpoint_interval && batches && other.batches &&
               batches->spec() == other.batches->spec();
    }
};

[[nodiscard]] SessionPlan plan_session(const ExecutionPlan&);
[[nodiscard]] runtime::ContextMetadataPlan session_metadata_plan(const ExecutionPlan&,
                                                                 const ContextPoolGeometry&);

} // namespace ninfer::models::qwen4_exp
