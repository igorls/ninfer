#pragma once

#include "models/common/batch.h"

#include "models/common/moe/schedule.h"
#include "models/common/graph_preparation.h"
#include "models/qwen4_exp/execution/parameters.h"
#include "models/qwen4_exp/session/planning.h"
#include "ninfer/ops/context_bucket.h"

#include <compare>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::models::qwen4_exp {

struct PrefillGraphKey {
    std::uint32_t tokens      = 0;
    ops::ContextBucket bucket = ops::ContextBucket::K2;
    auto operator<=>(const PrefillGraphKey&) const = default;
};

struct PrefillGraphSupport {
    bool cuda_graph             = false;
    bool generation_purpose     = false;
    bool device_ple             = false;
    bool resident_experts       = false;
    bool single_rank            = false;
    std::uint32_t prefill_chunk = 0;
    std::uint32_t max_context   = 0;
};

struct PrefillGraphRequest {
    bool graphs_ready      = false;
    bool is_prefill        = false;
    bool packed_mode       = false;
    bool host_ple          = false;
    bool offloaded_experts = false;
    bool parallel          = false;
    bool any_subspace      = false;
    bool any_lora          = false;
    std::uint32_t segments = 0;
    std::uint32_t tokens   = 0;
    std::uint32_t visible  = 0;
};

[[nodiscard]] bool prefill_graph_env_disabled() noexcept;
[[nodiscard]] bool prefill_graphs_supported(const PrefillGraphSupport&) noexcept;
[[nodiscard]] std::vector<std::uint32_t> prefill_graph_widths(std::uint32_t prefill_chunk);
[[nodiscard]] ops::ContextBucketRange prefill_graph_buckets(std::uint32_t width,
                                                            std::uint32_t max_context);
[[nodiscard]] std::vector<ops::ContextBucket>
prefill_graph_warmup_buckets(std::uint32_t width, std::uint32_t max_context);
[[nodiscard]] std::optional<PrefillGraphKey>
select_prefill_graph_key(const PrefillGraphRequest&, std::span<const std::uint32_t> captured_widths,
                         std::uint32_t max_context);

struct GraphPreparationPlan {
    bool enabled = false, offload = false;
    std::uint32_t max_context = 0, max_concurrency = 0, draft_tokens = 0, prefill_chunk = 0;
    KvCacheStorage kv_cache{};
    LinearStateDType linear_state_dtype{};
    BatchExecutionSpec batches;
    bool vision = false;
    std::vector<moe::GraphPlan> ordinary, verify;
    friend bool operator==(const GraphPreparationPlan&, const GraphPreparationPlan&) = default;
};

struct GraphCalibration {
    GraphPreparationPlan plan;
    GraphMemorySummary memory;
};

[[nodiscard]] GraphPreparationPlan
describe_graph_preparation(const EngineOptions&, const BatchExecutionPlan&, const moe::Plan*);
[[nodiscard]] GraphCalibration calibrate_graphs(const execution::Parameters&, DeviceContext&,
                                                const EngineOptions&,
                                                std::shared_ptr<const BatchExecutionPlan>,
                                                std::shared_ptr<const moe::Plan>);

} // namespace ninfer::models::qwen4_exp
