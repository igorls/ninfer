#pragma once

#include "models/common/token_input.h"
#include "models/common/batch.h"
#include "models/common/speculative/round_plan.h"

#include "models/common/context/contract.h"
#include "models/qwen4_exp/route_trace.h"
#include "models/common/context/directory/state.h"
#include "models/common/context/directory/history.h"
#include "models/qwen4_exp/execution_shape.h"
#include "models/common/qwen/vision/control.h"
#include "ninfer/ops/overlay.h"
#include "ninfer/types.h"
#include "runtime/contract/resources.h"
#include "runtime/executor/contract.h"

#include <array>
#include <memory>
#include <map>
#include <optional>
#include <span>
#include <variant>
#include <vector>

namespace ninfer::models::qwen {
struct VisionExecutionInput;
}

namespace ninfer::models::qwen4_exp {

using StateBindings  = std::map<std::uint32_t, context::StateSelectors>;
using ContextActions = std::map<std::uint32_t, context::ContextActions>;

[[nodiscard]] const context::ContextActions& local_actions(const ContextActions&,
                                                           std::uint32_t rank);

struct WorkRow {
    runtime::ExecutionMember member;
    StateBindings states;
    context::TableRow main_table, mtp_table;
    std::uint32_t main_frontier = 0;
    std::uint32_t mtp_frontier  = 0;
    std::int32_t rope_delta     = 0;
    std::array<TokenId, 2> ple_raw_tail{};
    std::vector<TokenId> ids;
    std::optional<TokenId> control_last_token;
    // Axis-major [3,T], where T is ids.size().
    std::vector<std::int32_t> rope_positions;
    std::array<std::int32_t, 3> previous_rope{};
    ResolvedSamplingParameters sampling;
    std::uint32_t sampling_position = 0;
    bool constrained                = false;
    bool sample                     = false;
    TokenLogprobOptions logprobs;
    ops::RowOverlayBinding overlay{};
};

struct PromptReadout {
    TokenLogprobOptions options;
    std::vector<TokenId> next_ids;
    std::optional<std::uint32_t> feature_position;
    // Hidden taps in output order: a block index, kHiddenStateTapEmbedding for the residual
    // stream before block 0, or kHiddenStateTapFinalNorm alone. Empty requests no capture.
    std::vector<std::int32_t> hidden_layers;
    HiddenStateTapPoint hidden_tap_point = HiddenStateTapPoint::PostLayer;
};

// The final normalized output is one hidden row wide and is read alone; every other tap reads
// the residual stream, which is hidden x streams wide.
[[nodiscard]] inline bool final_hidden_tap(std::span<const std::int32_t> layers) noexcept {
    return layers.size() == 1 && layers.front() == kHiddenStateTapFinalNorm;
}

struct PlePrefetch {
    runtime::ExecutionMember member;
    std::uint32_t frontier = 0;
    std::array<TokenId, 2> raw_tail{};
    std::vector<TokenId> ids;
};

enum class ForwardKind : std::uint8_t { Prefill, Replay, Ordinary, Control };
enum class SampleKind : std::uint8_t { None, FirstToken, NextToken };

struct ForwardWork {
    ForwardKind kind  = ForwardKind::Prefill;
    SampleKind sample = SampleKind::None;
    std::vector<WorkRow> rows;
    std::optional<PlePrefetch> prefetch;
    std::optional<PromptReadout> readout;
    std::optional<qwen::VisionWork> visual;
    PhysicalBatchShape shape;
    std::shared_ptr<const SpeculativeExecutionGeometry> speculative;
    // False when no row in this forward can later read the speculative context ring (e.g.
    // read-only max_tokens=1 branches or non-tail prefill chunks overwritten before any
    // checkpoint or decode).
    bool need_speculative_context = true;
};

struct MtpWork {
    std::vector<WorkRow> rows;
    std::vector<std::uint32_t> draft_extents;
    PhysicalBatchShape shape;
    std::shared_ptr<const SpeculativeExecutionGeometry> speculative;
    std::vector<std::vector<TokenId>> shortlist_tails;
    // Lane-major verified candidates. Empty selects the neural proposer.
    std::vector<TokenId> lookup_drafts;
    // DFlash2 lookup-first bypass: when true, skip the 5-layer neural drafter inside the graph
    // and publish lookup_drafts directly while keeping target feature capture & KV context hot.
    bool bypass_neural_proposal = false;
};

struct ResidencyBinding {
    runtime::ExecutionMember member;
    ResolvedSamplingParameters sampling;
    TokenCounts counts;
    std::vector<TokenId> prompt_tokens;
};

struct ContextWork {
    std::vector<ResidencyBinding> bindings;
    std::vector<runtime::ResidencyId> releases;
};

struct ScoreWork {
    WorkRow row;
    std::vector<TokenId> targets;
    std::uint32_t first_target_column = 0;
    CausalScoreReadout readout;
    PhysicalBatchShape shape;
};

struct Work {
    ContextActions actions;
    std::variant<ForwardWork, MtpWork, ContextWork, ScoreWork> operation;
};

struct RowResult {
    std::uint32_t processed       = 0;
    std::uint32_t drafts          = 0;
    std::uint32_t accepted_drafts = 0;
    std::vector<TokenId> tokens;
    std::uint32_t dead_positions = 0;
    std::vector<TokenLogprobs> logprobs, prompt_logprobs;
    std::vector<float> reasoning_features;
    // Token-major BF16 [processed, hidden taps, prompt_hidden_size] of a capturing prefill.
    std::uint32_t prompt_hidden_size = 0;
    std::vector<std::uint16_t> prompt_hidden_rows;
    std::vector<float> draft_confidences;
    std::optional<float> target_top1_probability;
};

struct ComputeResult {
    std::vector<RowResult> rows;
    std::vector<execution::RouteTraceRecord> routes;
};

struct ContextResult {
    std::vector<runtime::ContextTransferObservation> transfers;
};

struct ScoreResult {
    std::uint32_t processed = 0;
    CausalScores scores;
};

using Result = std::variant<ComputeResult, ContextResult, ScoreResult>;

struct CommitRow {
    runtime::ExecutionMember member;
    StateBindings states;
    std::uint32_t accepted = 0;
    bool terminal          = false;
    bool cancelled         = false;
    bool failed            = false;
};

struct Commit {
    std::vector<CommitRow> rows;
    ContextActions actions;
};

struct ExecutionTypes {
    [[nodiscard]] static ExecutionWork describe_work(const qwen4_exp::Work&);
    using Work   = qwen4_exp::Work;
    using Result = qwen4_exp::Result;
    using Commit = qwen4_exp::Commit;
};

// Value-level execution requirements shared by the coordinator and rank. Residency ownership,
// physical ranges and current device stages are checked by RankProgram.
struct WorkContract {
    ExecutionShape shape;
    std::uint32_t vocabulary, public_tokens;
    bool mtp, vision;
    std::uint32_t control_token_limit = 0;
    std::shared_ptr<const BatchExecutionPlan> batches;

    std::shared_ptr<const speculative::DecodeGraphRoutes> decode_routes;
    [[nodiscard]] runtime::WorkPayloadCapacity payload_capacity(std::uint32_t rank_count) const;
    void validate(const Work&, runtime::FrameKind) const;
    void validate(const Work&, const Result&, const Commit&) const;
    void validate_commit(const Work&, std::span<const RowResult>, const Commit&) const;
    void validate(const Work&, const runtime::DecisionRequest&,
                  const runtime::DecisionInput&) const;
};

[[nodiscard]] std::span<const WorkRow> work_rows(const Work&);
[[nodiscard]] const PhysicalBatchShape& work_shape(const Work&);
void plan_work_batch(Work&, const BatchExecutionPlan&);
void validate_decision_rows(const runtime::DecisionInput&, std::uint32_t stage,
                            std::uint32_t vocabulary, std::span<const std::uint32_t> positions);

} // namespace ninfer::models::qwen4_exp
