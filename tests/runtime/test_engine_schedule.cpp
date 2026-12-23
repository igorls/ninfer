#include "models/common/context/recovery.h"
#include "models/common/context/release_inventory.h"
#include "runtime/engine/context_cache/context_cost.h"
#include "runtime/engine/engine_core.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace {

using namespace ninfer;
namespace rt = ninfer::runtime;
using Key    = std::vector<TokenId>;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

// Lightweight header-only prefix store for MockSession (zero dependency on ninfer_model_control).
struct MockPrefixStore {
    std::vector<Key> entries;

    rt::PrefixId endpoint(const Key& tokens) {
        for (std::uint32_t i = 0; i < entries.size(); ++i) {
            if (entries[i] == tokens) { return {this, i + 1U, 1U}; }
        }
        entries.push_back(tokens);
        return {this, static_cast<std::uint32_t>(entries.size()), 1U};
    }

    [[nodiscard]] bool is_prefix(rt::PrefixId a, rt::PrefixId b) const {
        if (a.owner != this || b.owner != this || a.index == 0 || b.index == 0 ||
            a.index > entries.size() || b.index > entries.size()) {
            return false;
        }
        const auto& ka = entries[a.index - 1U];
        const auto& kb = entries[b.index - 1U];
        return ka.size() <= kb.size() && std::equal(ka.begin(), ka.end(), kb.begin());
    }

    [[nodiscard]] std::vector<rt::PrefixRelation>
    relations(std::span<const rt::PrefixId> ids) const {
        std::vector<rt::PrefixRelation> out(ids.size());
        for (std::size_t i = 0; i < ids.size(); ++i) {
            std::uint32_t rep = static_cast<std::uint32_t>(i);
            std::optional<std::size_t> best_parent;
            std::size_t best_len = 0;
            const auto& ki       = entries[ids[i].index - 1U];
            for (std::size_t j = 0; j < ids.size(); ++j) {
                if (i == j) continue;
                const auto& kj = entries[ids[j].index - 1U];
                if (kj == ki && j < rep) { rep = static_cast<std::uint32_t>(j); }
                if (kj.size() < ki.size() && std::equal(kj.begin(), kj.end(), ki.begin())) {
                    if (!best_parent || kj.size() > best_len) {
                        best_parent = j;
                        best_len    = kj.size();
                    }
                }
            }
            out[i].representative = rep;
            if (best_parent) { out[i].parent = static_cast<std::uint32_t>(*best_parent); }
        }
        return out;
    }
};

struct MockUsage {
    std::size_t device_bytes = 0;
    std::size_t host_bytes   = 0;
    std::vector<std::uint32_t> records;

    void merge(const MockUsage& other) {
        device_bytes += other.device_bytes;
        host_bytes += other.host_bytes;
        records.insert(records.end(), other.records.begin(), other.records.end());
    }

    void subtract(const MockUsage& other) {
        device_bytes -= other.device_bytes;
        host_bytes -= other.host_bytes;
        for (const auto id : other.records) {
            const auto it = std::find(records.begin(), records.end(), id);
            if (it != records.end()) records.erase(it);
        }
    }

    [[nodiscard]] bool empty() const noexcept {
        return !device_bytes && !host_bytes && records.empty();
    }
};

struct MockDemand {
    std::size_t device_bytes = 0;
    std::size_t host_bytes   = 0;
};

struct MockAssessment {
    MockDemand demand;
    bool available          = true;
    bool exceeds_capacity   = false;
    bool pending_dependency = false;

    [[nodiscard]] bool ready() const noexcept { return available; }
    [[nodiscard]] bool feasible() const noexcept { return available; }
    [[nodiscard]] bool requires_maintenance() const noexcept { return false; }
    [[nodiscard]] bool waiting() const noexcept { return pending_dependency; }
    [[nodiscard]] bool impossible() const noexcept { return exceeds_capacity; }
};

struct MockHandle {
    std::uint32_t index = 0;
    friend constexpr bool operator==(MockHandle, MockHandle) noexcept = default;
};

struct MockOpportunity {
    PromptCacheMarkerKind kind       = PromptCacheMarkerKind::SharedStablePrefix;
    SharedCandidateEvidence evidence = SharedCandidateEvidence::DefaultAutomatic;
    std::uint32_t frontier           = 0;
};

struct MockContextCacheAdvice {
    bool update_session_index = true;
    std::optional<std::uint64_t> session_key;
    bool automatic_checkpoints = true;
    std::vector<MockOpportunity> opportunities;
};

struct MockPreparedPrompt {
    Key tokens;
    MockContextCacheAdvice advice;
    std::optional<std::uint32_t> input_replay_frontier; // defaults to tokens.size()
    bool publish_continuation = true;

    [[nodiscard]] PromptSummary summary() const {
        return PromptSummary{.prompt_tokens = static_cast<std::uint32_t>(tokens.size())};
    }
};

struct MockBasePlan {
    struct Summary {
        std::uint32_t prompt_tokens           = 0;
        std::uint32_t effective_output_tokens = 1;
        FinishReason effective_limit_reason   = FinishReason::OutputLimit;
        bool publish_continuation             = true;
    };

    Key tokens;
    MockContextCacheAdvice advice;
    std::optional<std::uint32_t> input_replay_frontier;
    Summary plan_summary;

    [[nodiscard]] const Summary& summary() const noexcept { return plan_summary; }
    [[nodiscard]] const MockContextCacheAdvice& context_cache() const noexcept { return advice; }

    [[nodiscard]] std::optional<Key> prefix_key(std::uint32_t frontier) const {
        if (frontier > tokens.size()) return std::nullopt;
        return Key(tokens.begin(), tokens.begin() + frontier);
    }

    [[nodiscard]] std::uint32_t common_prefix_frontier(const MockBasePlan& other) const noexcept {
        const std::size_t n = std::min(tokens.size(), other.tokens.size());
        std::size_t i       = 0;
        while (i < n && tokens[i] == other.tokens[i]) ++i;
        return static_cast<std::uint32_t>(i);
    }
};

struct MockResumeState {
    Key tokens;
    std::uint32_t current_frontier = 0;
    std::optional<MockHandle> snapshot;

    [[nodiscard]] std::uint32_t frontier() const noexcept { return current_frontier; }
    [[nodiscard]] bool has_snapshot() const noexcept { return snapshot.has_value(); }
    [[nodiscard]] std::optional<MockHandle> snapshot_handle() const noexcept { return snapshot; }
};

struct MockSource {
    std::optional<MockHandle> checkpoint;
    rt::PlacementId placement{};
    std::uint32_t reused_tokens = 0;
    rt::PrefillWork remaining_work{};
    std::vector<rt::ContextTransferRequirement> transfers;
    bool local_device   = true;
    bool consume_source = false;
    bool take_private   = false;
    std::vector<MockHandle> retired_points;
    std::vector<MockHandle> private_points;
};

using MockPublishedOutput = std::vector<OutputEvent>;

struct MockOutputError {
    [[nodiscard]] std::exception_ptr exception() const noexcept { return nullptr; }
};

struct MockOutputSession {
    std::uint32_t remaining = 1;

    void validate_generation_capacity(std::uint32_t max_tokens) { remaining = max_tokens; }
    [[nodiscard]] std::uint32_t model_token_budget_remaining(std::uint32_t total) const noexcept {
        return total;
    }
    [[nodiscard]] std::span<const TokenId> pending_control_tokens() const noexcept { return {}; }
    [[nodiscard]] rt::OutputDecision preview_model(std::span<const TokenId> tokens,
                                                   std::uint32_t budget_remaining,
                                                   FinishReason limit_reason) const {
        const std::uint32_t accepted =
            std::min<std::uint32_t>(static_cast<std::uint32_t>(tokens.size()), budget_remaining);
        rt::OutputDecision d;
        d.accepted_tokens = accepted;
        if (accepted >= budget_remaining) d.finish_reason = limit_reason;
        return d;
    }
    [[nodiscard]] rt::OutputDecision preview_control(std::span<const TokenId>,
                                                     std::uint32_t) const {
        return {};
    }
    [[nodiscard]] rt::OutputDecision preview_terminal(FinishReason reason) const {
        return {.finish_reason = reason};
    }
    [[nodiscard]] MockPublishedOutput commit_preview() {
        return {OutputDelta{.channel = OutputChannel::Content, .text = "x"}};
    }
    void discard_preview() {}
    [[nodiscard]] bool constrained() const noexcept { return false; }
    void observe_constraint(bool, double) noexcept {}
    void constraint_uploaded(std::size_t) noexcept {}
    [[nodiscard]] std::optional<ConstraintObservation> constraint_observation() const {
        return std::nullopt;
    }
    void grammar_masks(std::span<const TokenId>, rt::DecisionInput::Row&) {}
    [[nodiscard]] std::vector<GeneratedToolCall> take_tool_calls() noexcept { return {}; }
    [[nodiscard]] std::optional<MockOutputError> output_error() const { return std::nullopt; }
    [[nodiscard]] ToolCallParseDiagnostics tool_call_parse_diagnostics() const noexcept {
        return {};
    }
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept { return 0; }
    [[nodiscard]] ThinkingBudgetStats thinking_stats() const noexcept { return {}; }
    [[nodiscard]] std::optional<std::string> matched_stop_string() const { return std::nullopt; }
};

struct MockFrontend {
    [[nodiscard]] MockOutputSession
    make_output_session(const MockPreparedPrompt&, const StopPolicy&, const OutputOptions&,
                        const ThinkingControlOptions&, const std::optional<OutputConstraint>&,
                        const ToolChoice&) const {
        return {};
    }
};

struct MockExecutor {
    std::vector<RankSnapshot> obs;
    ExecutionStatistics exec_stats{};
    std::vector<ExecutionCounters> decode_stats{8};

    void bind_to_current_thread() {}
    [[nodiscard]] rt::ExecutionCapacity capacity() const noexcept { return {2, 2}; }
    [[nodiscard]] std::span<const RankSnapshot> observations() const noexcept { return obs; }
    void observe_in_flight(std::vector<ExecutionProgress>& out) const { out.clear(); }
    [[nodiscard]] bool has_pending_work() const noexcept { return false; }
    void flush() {}
    void wait_for_progress() { std::this_thread::sleep_for(std::chrono::microseconds(200)); }
    [[nodiscard]] const ExecutionStatistics& execution_statistics() const noexcept {
        return exec_stats;
    }
    [[nodiscard]] std::span<const ExecutionCounters> decode_statistics() const noexcept {
        return decode_stats;
    }
    void measure(const rt::MeasurementCommand&) {}
    [[nodiscard]] bool failed() const noexcept { return false; }
    void fail(const std::string&) {}
};

struct MockSession {
    using CheckpointHandle = MockHandle;
    using SequenceHandle   = std::uint64_t;
    using ExecutionUnitKind = ExecutionKind;

    struct ExecutionUnit {
        SequenceHandle sequence = 0;
        ExecutionKind kind      = ExecutionKind::Prefill;
        std::uint32_t tokens    = 0;
    };

    struct MockHostRequirement {
        std::size_t bytes = 0;
        [[nodiscard]] bool empty() const noexcept { return bytes == 0; }
    };

    using ContextDemand     = MockDemand;
    using ContextAssessment = MockAssessment;
    using ContextReleaseSet = MockUsage;
    using HostRequirement   = MockHostRequirement;

    struct CapturePoint {
        std::uint32_t frontier           = 0;
        rt::CheckpointRole role          = rt::CheckpointRole::SharedPrefix;
        rt::CheckpointOrigin origin      = rt::CheckpointOrigin::Semantic;
        SharedCandidateEvidence evidence = SharedCandidateEvidence::DefaultAutomatic;
        bool is_input                    = false;
    };

    struct CapturePreparation {
        std::uint32_t frontier = 0;
        bool reserved          = false;
        MockAssessment assessment;
        HostRequirement host;
        rt::CheckpointOrigin origin      = rt::CheckpointOrigin::Semantic;
        SharedCandidateEvidence evidence = SharedCandidateEvidence::None;
        std::vector<MockHandle> retired_points;
    };

    using CaptureCost = rt::CaptureCostQuote;

    struct Checkpoint {
        Key tokens;
        rt::CheckpointRole role          = rt::CheckpointRole::SharedPrefix;
        rt::CheckpointOrigin origin      = rt::CheckpointOrigin::Semantic;
        SharedCandidateEvidence evidence = SharedCandidateEvidence::None;
        rt::PlacementId placement{};
        bool alive       = true;
        bool evictable   = true;
        std::size_t size = 1;
    };

    struct Sequence {
        SequenceHandle handle = 0;
        rt::LaneId lane{};
        MockBasePlan plan;
        std::size_t bound_bytes          = 0;
        std::uint32_t reused             = 0;
        std::uint32_t frontier           = 0;
        std::uint32_t permitted_frontier = 0;
        std::uint32_t generated          = 0;
        std::vector<CapturePoint> captures;
        std::size_t next_capture = 0;
        bool capture_reserved    = false;
        bool capture_pending     = false;
        std::optional<std::uint32_t> retry_frontier;
        bool exec_pending        = false;
        bool prefilling          = true;
    };

    struct BindingReservation {
        bool ok                = false;
        bool source_valid      = true;
        bool capacity_possible = true;
        MockAssessment assessment;
        std::vector<MockHandle> retired_points;
        std::optional<MockHandle> consumed_source;
        explicit operator bool() const noexcept { return ok; }
    };

    struct ResourceReservation {
        rt::UnitReservationStatus status = rt::UnitReservationStatus::Granted;
        MockAssessment assessment;
        explicit operator bool() const noexcept {
            return status == rt::UnitReservationStatus::Granted;
        }
    };

    struct PendingBatch {
        rt::ExecutionTicket ticket{};
        ExecutionKind kind = ExecutionKind::Prefill;
        std::vector<SequenceHandle> members;
        ExecutionSample sample{};
        std::vector<std::int32_t> counts;
        std::vector<TokenId> flat_tokens;
        std::vector<bool> sampled_flags;

        void add_row(SequenceHandle h, std::optional<TokenId> tok) {
            members.push_back(h);
            if (tok) {
                counts.push_back(1);
                flat_tokens.push_back(*tok);
                sampled_flags.push_back(true);
            } else {
                counts.push_back(0);
                flat_tokens.push_back(0);
                sampled_flags.push_back(false);
            }
        }

        [[nodiscard]] const ExecutionSample& execution_sample() const noexcept { return sample; }
        [[nodiscard]] std::size_t row_count() const noexcept { return members.size(); }
        [[nodiscard]] std::uint32_t row_stride() const noexcept { return 1; }
        [[nodiscard]] std::span<const std::int32_t> row_counts() const noexcept { return counts; }
        [[nodiscard]] std::span<const TokenId> tokens() const noexcept { return flat_tokens; }
        [[nodiscard]] bool row_sampled(std::size_t row) const noexcept {
            return sampled_flags[row];
        }
        [[nodiscard]] bool constraint_failed(std::size_t) const noexcept { return false; }
    };

    struct DiscardResult {
        rt::ConsumeStatus status = rt::ConsumeStatus::Consumed;
    };

    struct CommitResult {
        struct Row {
            rt::CommitDisposition disposition = rt::CommitDisposition::Active;
            SpeculativeStats speculative;
            bool capture_ready = false;
        };
        std::vector<Row> rows;
    };

    struct PrefillProgress {
        struct Row {
            std::uint32_t processed_prompt_tokens = 0;
            bool complete                         = false;
            bool capture_ready                    = false;
            rt::BeginSummary summary{};
        };
        std::vector<Row> rows;
        std::optional<PendingBatch> pending;
    };

    struct ReplayProgress {
        std::uint32_t frontier         = 0;
        std::uint32_t processed_tokens = 0;
        bool capture_ready             = false;
        bool complete                  = false;
    };

    struct ControlComplete {};

    struct ContextProgress {
        enum class Kind : std::uint8_t { Bind, Capture, Demote, Pause, Maintenance };
        Kind kind      = Kind::Bind;
        bool complete  = true;
        bool published = true;
        std::optional<SequenceHandle> sequence;
        std::optional<rt::ResidencyId> residency;
        std::vector<MockHandle> captured_checkpoints;
        std::vector<MockHandle> retired_checkpoints;
        std::vector<MockHandle> private_points;
        std::optional<MockResumeState> paused;
        RecoveryProgress recovery{};
        std::vector<rt::ContextTransferObservation> transfers;
        rt::ContextOperationCounts operations;
        SpeculativeStats request_speculative;
    };

    struct Event {
        rt::ExecutionTicket ticket{};
        std::vector<SequenceHandle> members;
        std::variant<rt::DecisionRequest, rt::DecisionConsumed, ContextProgress,
                     rt::ExecutionComplete, PendingBatch, PrefillProgress, ReplayProgress,
                     ControlComplete>
            result;
    };

    struct FinishResult {
        rt::ConsumeStatus status = rt::ConsumeStatus::Consumed;
        std::optional<MockHandle> checkpoint;
        SpeculativeStats speculative;
    };

    struct AbortResult {
        rt::ConsumeStatus status = rt::ConsumeStatus::Consumed;
        SpeculativeStats speculative;
    };

    struct Metadata {
        std::uint32_t frontier           = 0;
        rt::CheckpointRole role          = rt::CheckpointRole::SharedPrefix;
        bool leased                      = false;
        rt::CheckpointOrigin origin      = rt::CheckpointOrigin::Semantic;
        SharedCandidateEvidence evidence = SharedCandidateEvidence::None;
        rt::PlacementId placement{};
    };

    struct Summary {
        Key key;
        std::uint32_t frontier = 0;
        bool fully_device      = true;
        MockUsage evictable_resources;
        bool leased             = false;
        rt::CheckpointRole role = rt::CheckpointRole::SharedPrefix;
    };

    struct PhysicalUsage {
        std::vector<ContextPoolUsage> pools;
        std::vector<ContextResourceUsage> resources;
        ContextMetadataUsage metadata;
        std::uint64_t state_objects          = 0;
        std::uint64_t history_objects        = 0;
        std::vector<std::uint64_t> kv_page_groups{0};
    };

    struct Demotion {
        std::vector<MockHandle> sources;
        MockUsage released;
        std::size_t host_bytes = 0;
    };

    struct Release {
        std::vector<MockHandle> sources;
        MockUsage released;
    };

    using ReleaseInventory = models::context::ReleaseInventory<MockUsage, MockHandle>;

    struct ReclaimPlan {
        std::vector<Demotion> demotions;
        std::vector<Release> releases;
        std::shared_ptr<const ReleaseInventory> inventory;
    };

    struct PauseOption {
        rt::PauseAction action = {.kind = rt::PauseKind::ReleaseAndReplay, .placement = {0}};
        MockDemand demand{};
        MockUsage released{};
        std::optional<HostRequirement> host_write;
        std::vector<MockHandle> sources;
    };

    using RecoveryAccount  = models::context::MetadataAccount;
    using RecoveryTopology = models::context::RecoveryIndex<rt::RecoveryHandle>;
    using RecoveryPoint    = rt::RecoveryPoint<MockHandle>;

    struct ValueWork final : rt::RecoveryWork {
        std::uint32_t frontier = 0;
        explicit ValueWork(std::uint32_t f) : frontier(f) {}
        rt::PrefillWork rebuild(std::uint32_t begin) const override {
            return rt::make_prefill_work(begin, frontier - begin, 0, 0, 1024);
        }
    };

    // Configurable knobs & telemetry counters for unit tests.
    std::atomic<std::size_t> device_capacity{64};
    std::atomic<std::size_t> host_capacity{0};
    std::atomic<bool> stepped_demotions{false};
    std::atomic<bool> proactive_demote_enabled{false};
    std::atomic<std::size_t> proactive_demote_threshold{0};
    std::uint32_t prefill_chunk = 512;
    std::chrono::milliseconds prepare_capture_delay{0};
    std::chrono::milliseconds start_prefill_delay{0};
    std::atomic<std::int64_t> block_next_prefill_ms{0};
    std::atomic<std::int64_t> release_checkpoint_delay_ms{0};
    std::atomic<std::int64_t> decode_step_delay_ms{0};
    std::atomic<std::size_t> bind_device_demand{1}; // bytes needed to bind a fresh sequence
    std::atomic<std::uint32_t> inject_resident_decode_pressure{0};

    // Observable telemetry written on Engine worker thread and read after completion.
    std::atomic<std::uint64_t> post_ttft_captures{0};
    std::atomic<std::uint64_t> first_tokens_emitted{0};
    std::atomic<std::uint64_t> finish_calls{0};
    std::atomic<std::uint64_t> abort_calls{0};
    std::atomic<std::uint32_t> prefill_calls{0};
    std::atomic<std::uint64_t> decode_steps{0};
    std::atomic<std::uint64_t> release_calls{0};
    std::atomic<std::uint64_t> release_calls_before_first_token{0};
    std::atomic<std::uint64_t> poll_calls{0};
    std::mutex trace_mutex;
    std::vector<std::string> timeline;
    std::vector<std::uint32_t> published_capture_frontiers;
    std::vector<std::size_t> prefill_batch_sizes;
    std::vector<std::size_t> decode_batch_sizes;

    // Internal state
    struct PlacementDesc {
        std::uint32_t id = 0;
    };
    std::vector<rt::PlacementId> available_placements{{0}};
    std::vector<rt::KvPoolDescriptor> pools{{{0}, "main"}};
    std::vector<PlacementDesc> placement_descs{{0}};
    std::vector<Checkpoint> checkpoints;
    std::map<SequenceHandle, Sequence> sequences;
    std::deque<Event> events;
    std::uint64_t next_seq_id         = 1;
    std::uint64_t next_ticket         = 1;
    std::uint64_t checkpoint_revision = 1;
    bool context_op_active            = false;
    mutable models::context::MetadataBudget metadata{16ULL << 20};
    mutable MockPrefixStore prefixes;

    void record_timeline(std::string tag) {
        std::lock_guard lock(trace_mutex);
        timeline.push_back(std::move(tag));
    }

    [[nodiscard]] std::size_t occupied_device() const noexcept {
        std::size_t used = 0;
        for (const auto& c : checkpoints)
            if (c.alive) used += c.size;
        for (const auto& [_, s] : sequences) {
            used += s.bound_bytes;
            if (s.capture_reserved) used += 1;
        }
        return used;
    }

    // ---- Session queries ----
    [[nodiscard]] std::span<const rt::KvPoolDescriptor> kv_pools() const noexcept { return pools; }
    [[nodiscard]] std::span<const PlacementDesc>
    placement_descriptions() const noexcept {
        return placement_descs;
    }
    [[nodiscard]] std::vector<std::uint32_t> decode_target_widths() const { return {1}; }
    [[nodiscard]] std::span<const rt::PlacementId> placements(const MockBasePlan&) const noexcept {
        return available_placements;
    }
    [[nodiscard]] rt::PlacementId placement(SequenceHandle) const noexcept { return {0}; }
    [[nodiscard]] std::uint64_t load_tokens(SequenceHandle h) const {
        const auto it = sequences.find(h);
        return it == sequences.end() ? 0ULL : static_cast<std::uint64_t>(it->second.frontier);
    }

    [[nodiscard]] MockBasePlan plan_request(MockPreparedPrompt prompt,
                                            const rt::ResolvedExecutionOptions& exec) {
        MockBasePlan plan;
        plan.tokens                           = std::move(prompt.tokens);
        plan.advice                           = std::move(prompt.advice);
        plan.input_replay_frontier            = prompt.input_replay_frontier;
        plan.plan_summary.prompt_tokens       = static_cast<std::uint32_t>(plan.tokens.size());
        plan.plan_summary.effective_output_tokens = exec.requested_output_tokens;
        plan.plan_summary.effective_limit_reason  = FinishReason::OutputLimit;
        plan.plan_summary.publish_continuation =
            exec.allow_prefix_publication && prompt.publish_continuation;
        return plan;
    }

    // ---- Prefix & Recovery contract for ResourceManager ----
    [[nodiscard]] rt::PrefixId checkpoint_prefix(MockHandle h) const {
        return prefixes.endpoint(checkpoints.at(h.index).tokens);
    }

    [[nodiscard]] std::vector<rt::PrefixId> matching_prefixes(const MockBasePlan& base) const {
        std::vector<std::pair<std::size_t, rt::PrefixId>> matches;
        for (std::uint32_t i = 0; i < checkpoints.size(); ++i) {
            const auto& c = checkpoints[i];
            if (c.alive && c.tokens.size() <= base.tokens.size() &&
                std::equal(c.tokens.begin(), c.tokens.end(), base.tokens.begin())) {
                matches.emplace_back(c.tokens.size(), checkpoint_prefix({i}));
            }
        }
        std::stable_sort(matches.begin(), matches.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        std::vector<rt::PrefixId> out;
        for (const auto& [sz, id] : matches)
            if (std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
        return out;
    }

    [[nodiscard]] std::vector<rt::PrefixRelation>
    recovery_relations(std::span<const rt::PrefixId> ids) const {
        return prefixes.relations(ids);
    }

    [[nodiscard]] bool recovery_precedes(rt::PrefixId a, std::uint32_t af, rt::PrefixId b,
                                         std::uint32_t bf) const {
        return af <= bf && prefixes.is_prefix(a, b);
    }

    [[nodiscard]] std::optional<std::uint32_t>
    checkpoint_recovery_frontier(MockHandle h, const MockBasePlan& base,
                                 std::uint32_t frontier) const {
        if (!valid_checkpoint(h)) return std::nullopt;
        const auto& c = checkpoints[h.index];
        if (c.tokens.size() > frontier || c.tokens.size() > base.tokens.size() ||
            !std::equal(c.tokens.begin(), c.tokens.end(), base.tokens.begin())) {
            return std::nullopt;
        }
        return static_cast<std::uint32_t>(c.tokens.size());
    }

    [[nodiscard]] models::context::MetadataBudget& recovery_budget() const { return metadata; }

    [[nodiscard]] std::vector<RecoveryPoint>
    recovery_points(const MockUsage& = {}, std::span<const MockHandle> selected = {}) const {
        std::vector<RecoveryPoint> result;
        for (std::uint32_t i = 0; i < checkpoints.size(); ++i) {
            const MockHandle h{i};
            if (!valid_checkpoint(h)) continue;
            if (!selected.empty() &&
                std::find(selected.begin(), selected.end(), h) == selected.end())
                continue;
            auto desc       = std::make_shared<rt::RecoveryDescription>();
            desc->prefix    = checkpoint_prefix(h);
            desc->frontier  = static_cast<std::uint32_t>(checkpoints[i].tokens.size());
            desc->work      = std::make_shared<ValueWork>(desc->frontier);
            desc->placement = checkpoints[i].placement;
            desc->restores.push_back({checkpoints[i].placement, {}});
            result.push_back({h, std::move(desc)});
        }
        return result;
    }

    [[nodiscard]] std::shared_ptr<const rt::RecoveryDescription>
    recovery_target(const MockBasePlan& base, std::uint32_t frontier, rt::PlacementId pl,
                    rt::CaptureStorage = rt::CaptureStorage::Device) const {
        auto desc       = std::make_shared<rt::RecoveryDescription>();
        desc->prefix    = prefixes.endpoint(Key(base.tokens.begin(), base.tokens.begin() + frontier));
        desc->frontier  = frontier;
        desc->work      = std::make_shared<ValueWork>(frontier);
        desc->placement = pl;
        desc->restores.push_back({pl, {}});
        return desc;
    }

    [[nodiscard]] std::size_t checkpoint_extent() const noexcept { return checkpoints.size(); }
    [[nodiscard]] std::uint64_t checkpoint_catalog_revision() const noexcept {
        return checkpoint_revision;
    }
    [[nodiscard]] bool valid_checkpoint(MockHandle h) const noexcept {
        return h.index < checkpoints.size() && checkpoints[h.index].alive;
    }
    [[nodiscard]] Metadata checkpoint_metadata(MockHandle h) const {
        const auto& c = checkpoints.at(h.index);
        return {static_cast<std::uint32_t>(c.tokens.size()), c.role, false, c.origin, c.evidence,
                c.placement};
    }
    [[nodiscard]] Summary checkpoint_summary(MockHandle h) const {
        const auto& c = checkpoints.at(h.index);
        MockUsage u{.device_bytes = c.size, .records = {h.index}};
        return {c.tokens, static_cast<std::uint32_t>(c.tokens.size()), true,
                c.evictable ? u : MockUsage{}, false, c.role};
    }
    [[nodiscard]] Key checkpoint_key(MockHandle h) const { return checkpoints.at(h.index).tokens; }
    [[nodiscard]] std::vector<rt::ContextTransferRequirement>
    checkpoint_restore_requirements(MockHandle) const {
        return {};
    }
    [[nodiscard]] PhysicalUsage physical_usage() const {
        PhysicalUsage usage;
        usage.kv_page_groups = {0};
        return usage;
    }
    [[nodiscard]] MockAssessment assess(MockDemand demand,
                                        const MockUsage& released = {}) const {
        const std::size_t cap  = device_capacity.load(std::memory_order_relaxed);
        const std::size_t hcap = host_capacity.load(std::memory_order_relaxed);
        const std::size_t occ  = occupied_device();
        const std::size_t free = (cap > occ ? cap - occ : 0) + released.device_bytes;
        return {demand, demand.device_bytes <= free && demand.host_bytes <= hcap,
                demand.device_bytes > cap || demand.host_bytes > hcap, false};
    }
    [[nodiscard]] MockDemand host_demand(const HostRequirement& req) const noexcept {
        return {.host_bytes = req.bytes};
    }
    [[nodiscard]] bool has_host_context() const noexcept {
        return host_capacity.load(std::memory_order_relaxed) > 0;
    }
    [[nodiscard]] bool device_needs_proactive_demote() const noexcept {
        if (!proactive_demote_enabled.load(std::memory_order_relaxed) || !has_host_context())
            return false;
        const std::size_t cap = device_capacity.load(std::memory_order_relaxed);
        const std::size_t occ = occupied_device();
        const std::size_t free = cap > occ ? cap - occ : 0;
        return free <= proactive_demote_threshold.load(std::memory_order_relaxed);
    }
    [[nodiscard]] bool can_place_host(const HostRequirement& req,
                                      const MockUsage& = {}) const noexcept {
        return req.bytes <= host_capacity.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::size_t host_write_bytes(const HostRequirement& req) const noexcept {
        return req.bytes;
    }
    [[nodiscard]] bool releases_metadata(const MockUsage&, const MockAssessment&) const noexcept {
        return false;
    }
    [[nodiscard]] std::size_t released_bytes(const MockUsage& r,
                                             const MockAssessment& a) const noexcept {
        return a.demand.device_bytes ? r.device_bytes : 0;
    }
    [[nodiscard]] std::size_t useful_release_bytes(const MockUsage& r,
                                                   const MockAssessment& a) const noexcept {
        const std::size_t cap  = device_capacity.load(std::memory_order_relaxed);
        const std::size_t occ  = occupied_device();
        const std::size_t free = cap > occ ? cap - occ : 0;
        const std::size_t need = a.demand.device_bytes > free ? a.demand.device_bytes - free : 0;
        return std::min(r.device_bytes, need);
    }
    [[nodiscard]] std::vector<std::uint64_t> release_limits(const MockAssessment& a) const {
        const std::size_t cap  = device_capacity.load(std::memory_order_relaxed);
        const std::size_t occ  = occupied_device();
        const std::size_t free = cap > occ ? cap - occ : 0;
        return {a.demand.device_bytes > free ? a.demand.device_bytes - free : 0, 0};
    }
    [[nodiscard]] rt::ContextReleaseMeasure release_measure(const MockUsage& r,
                                                            const MockAssessment& a) const {
        return {{a.demand.device_bytes ? r.device_bytes : 0, 0}};
    }
    [[nodiscard]] std::vector<rt::ContextTransferRequirement>
    maintenance_work(const MockAssessment&) const {
        return {};
    }
    [[nodiscard]] rt::ContextStart start_maintenance(const MockAssessment&) {
        return rt::ContextStart::Stale;
    }
    [[nodiscard]] bool release_redundant_host(std::span<const MockHandle>,
                                              std::optional<SequenceHandle> = {}) {
        return false;
    }

    bool release_checkpoint(MockHandle h) {
        auto& c = checkpoints.at(h.index);
        if (!c.alive || !c.evictable) return false;
        const auto delay_ms = release_checkpoint_delay_ms.load(std::memory_order_relaxed);
        if (delay_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
        }
        c.alive = false;
        ++checkpoint_revision;
        release_calls.fetch_add(1, std::memory_order_relaxed);
        if (first_tokens_emitted.load(std::memory_order_relaxed) == 0) {
            release_calls_before_first_token.fetch_add(1, std::memory_order_relaxed);
        }
        record_timeline("reclaim:" + std::to_string(h.index));
        return true;
    }

    [[nodiscard]] ReclaimPlan plan_releases(std::span<const MockHandle> allowed,
                                            std::span<const MockHandle> excluded,
                                            MockDemand) const {
        auto inv = std::make_shared<ReleaseInventory>(checkpoints.size());
        std::vector<Release> releases;
        for (const auto h : allowed) {
            if (!valid_checkpoint(h) || !checkpoints[h.index].evictable) continue;
            if (std::find(excluded.begin(), excluded.end(), h) != excluded.end()) continue;
            inv->include(h);
            MockUsage u{.device_bytes = checkpoints[h.index].size, .records = {h.index}};
            inv->add({h}, u);
            releases.push_back({{h}, u});
        }
        return {{}, std::move(releases), std::move(inv)};
    }

    [[nodiscard]] ReclaimPlan plan_reclaim(std::span<const MockHandle> allowed,
                                           std::span<const MockHandle> excluded,
                                           MockDemand demand) const {
        auto plan = plan_releases(allowed, excluded, demand);
        if (stepped_demotions.load(std::memory_order_relaxed)) {
            for (const auto& rel : plan.releases) {
                plan.demotions.push_back(Demotion{
                    .sources    = rel.sources,
                    .released   = rel.released,
                    .host_bytes = 1,
                });
            }
        }
        return plan;
    }

    [[nodiscard]] HostRequirement demotion_host_requirements(const Demotion& d) const noexcept {
        return {.bytes = d.host_bytes};
    }
    [[nodiscard]] Demotion combine_demotions(std::span<const Demotion> parts) const {
        Demotion out;
        for (const auto& p : parts) {
            out.sources.insert(out.sources.end(), p.sources.begin(), p.sources.end());
            out.released.merge(p.released);
            out.host_bytes += p.host_bytes;
        }
        return out;
    }
    [[nodiscard]] rt::ContextStart start_demote(const Demotion& plan,
                                                std::span<const MockHandle> = {}) {
        if (!stepped_demotions.load(std::memory_order_relaxed) || plan.sources.empty()) {
            return rt::ContextStart::Stale;
        }
        bool any = false;
        for (const auto h : plan.sources) { any |= release_checkpoint(h); }
        return any ? rt::ContextStart::Started : rt::ContextStart::Stale;
    }
    [[nodiscard]] std::vector<rt::ContextTransferRequirement>
    demotion_work(const Demotion&, std::span<const MockHandle> = {}) const {
        return {};
    }

    [[nodiscard]] std::optional<MockSource>
    inspect_source(const MockBasePlan& base, std::optional<MockHandle> handle, bool consume = false,
                   std::span<const MockHandle> = {}, std::span<const MockHandle> retired = {},
                   rt::PlacementId target = {}, const MockResumeState* = nullptr) const {
        MockSource s{.checkpoint = handle, .placement = target};
        s.consume_source = consume;
        s.take_private   = consume;
        s.retired_points.assign(retired.begin(), retired.end());
        if (handle) {
            if (!valid_checkpoint(*handle)) return std::nullopt;
            const auto& c = checkpoints[handle->index];
            if (c.tokens.size() > base.tokens.size() ||
                !std::equal(c.tokens.begin(), c.tokens.end(), base.tokens.begin())) {
                return std::nullopt;
            }
            s.reused_tokens = static_cast<std::uint32_t>(c.tokens.size());
        }
        s.remaining_work.tokens = base.tokens.size() - s.reused_tokens;
        return s;
    }

    // ---- Binding & Capture ----
    [[nodiscard]] BindingReservation assess_binding(const MockBasePlan&, rt::LaneId,
                                                    const MockSource&, const MockResumeState*,
                                                    ExecutionKind, std::uint32_t) const {
        const auto demand = bind_device_demand.load(std::memory_order_relaxed);
        const auto a      = assess(MockDemand{.device_bytes = demand});
        return {.ok = a.ready(), .source_valid = true, .capacity_possible = !a.impossible(),
                .assessment = a};
    }

    [[nodiscard]] BindingReservation start_binding(const MockBasePlan& plan, rt::LaneId lane,
                                                   const MockSource& source, const MockResumeState*,
                                                   ExecutionKind, std::uint32_t) {
        const auto demand = bind_device_demand.load(std::memory_order_relaxed);
        const auto a      = assess(MockDemand{.device_bytes = demand});
        if (!a.ready()) {
            return {.ok = false, .source_valid = true, .capacity_possible = !a.impossible(),
                    .assessment = a};
        }
        const SequenceHandle seq_id = next_seq_id++;
        Sequence seq;
        seq.handle      = seq_id;
        seq.lane        = lane;
        seq.plan        = plan;
        seq.bound_bytes = demand;
        seq.reused      = source.reused_tokens;
        seq.frontier    = source.reused_tokens;
        // Build capture points sorted by frontier, mirroring Qwen4Exp Session::plan_request.
        const auto add_cap = [&](std::uint32_t f, rt::CheckpointRole role,
                                 SharedCandidateEvidence ev, bool is_input) {
            if (f == 0 || f <= seq.reused || f > plan.summary().prompt_tokens) return;
            for (auto& existing : seq.captures) {
                if (existing.frontier == f) {
                    existing.evidence |= ev;
                    existing.is_input |= is_input;
                    if (role == rt::CheckpointRole::InputReplay) existing.role = role;
                    return;
                }
            }
            seq.captures.push_back({f, role, rt::CheckpointOrigin::Semantic, ev, is_input});
        };
        if (plan.summary().publish_continuation) {
            const std::uint32_t replay_f =
                plan.input_replay_frontier.value_or(plan.summary().prompt_tokens);
            add_cap(replay_f, rt::CheckpointRole::InputReplay, SharedCandidateEvidence::None, true);
            for (const auto& opp : plan.advice.opportunities) {
                add_cap(opp.frontier,
                        opp.kind == PromptCacheMarkerKind::PrivateLongAnchor
                            ? rt::CheckpointRole::LongAnchor
                            : rt::CheckpointRole::SharedPrefix,
                        opp.evidence, false);
            }
            std::sort(seq.captures.begin(), seq.captures.end(),
                      [](const auto& a, const auto& b) { return a.frontier < b.frontier; });
        }
        sequences.emplace(seq_id, std::move(seq));
        context_op_active = true;
        ContextProgress prog;
        prog.kind      = ContextProgress::Kind::Bind;
        prog.complete  = true;
        prog.published = true;
        prog.sequence  = seq_id;
        prog.residency = rt::ResidencyId{lane, seq_id};
        events.push_back({rt::ExecutionTicket{{}, next_ticket++}, {seq_id}, std::move(prog)});
        return {.ok = true, .source_valid = true, .capacity_possible = true, .assessment = a};
    }

    [[nodiscard]] bool has_context_operation() const noexcept { return context_op_active; }
    [[nodiscard]] bool context_blocks(SequenceHandle) const noexcept { return false; }
    void cancel_context() noexcept {}

    [[nodiscard]] bool execution_pending(SequenceHandle h) const {
        const auto it = sequences.find(h);
        return it != sequences.end() && it->second.exec_pending;
    }
    [[nodiscard]] bool recovery_pending(SequenceHandle) const noexcept { return false; }

    [[nodiscard]] rt::PrefillBudgetPolicy prefill_budget_policy() const noexcept {
        return {.max_tokens_global           = prefill_chunk,
                .max_tokens_per_placement    = prefill_chunk,
                .max_sequences_per_step      = 4,
                .max_sequences_per_placement = 4,
                .chunk_alignment             = 64};
    }
    [[nodiscard]] std::optional<SequenceHandle> prefill_continuation() const noexcept {
        return std::nullopt;
    }
    void yield_prefill(SequenceHandle) noexcept {}

    [[nodiscard]] rt::PrefillCandidateInfo prefill_candidate(SequenceHandle h) const {
        const auto& s     = sequences.at(h);
        const auto prompt = s.plan.summary().prompt_tokens;
        std::uint32_t end = std::min(prompt, s.frontier + prefill_chunk);
        if (s.capture_reserved && s.next_capture < s.captures.size()) {
            end = std::min(end, s.captures[s.next_capture].frontier);
        }
        return {.placement         = {0},
                .remaining_tokens  = prompt - s.frontier,
                .unit_max_tokens   = end - s.frontier,
                .exclusive         = false,
                .zero_token_sample = (s.frontier == prompt && !s.capture_reserved)};
    }

    [[nodiscard]] ResourceReservation reserve_units(std::span<const ExecutionUnit> units) {
        for (const auto& u : units) {
            auto& s = sequences.at(u.sequence);
            if (u.kind == ExecutionKind::Decode) {
                std::uint32_t pending_pressure =
                    inject_resident_decode_pressure.load(std::memory_order_relaxed);
                while (pending_pressure > 0 &&
                       !inject_resident_decode_pressure.compare_exchange_weak(
                           pending_pressure, pending_pressure - 1, std::memory_order_relaxed)) {}
                if (pending_pressure > 0) {
                    return {.status     = rt::UnitReservationStatus::ContextUnavailable,
                            .assessment = MockAssessment{MockDemand{.device_bytes = 1}, false,
                                                         false, false}};
                }
            }
            if (u.kind == ExecutionKind::Prefill) {
                const auto prompt    = s.plan.summary().prompt_tokens;
                const auto cap       = u.tokens ? std::min(prompt, s.frontier + u.tokens) : prompt;
                s.permitted_frontier = std::min(cap, s.frontier + prefill_chunk);
            }
        }
        return {.status = rt::UnitReservationStatus::Granted};
    }
    void release_units(std::span<const SequenceHandle>) noexcept {}
    [[nodiscard]] bool reclaim_capture_reservation(const MockAssessment&) noexcept { return false; }

    // ---- Capture preparation & execution ----
    [[nodiscard]] std::optional<CapturePreparation>
    prepare_capture(SequenceHandle h, std::span<const MockHandle> victims = {},
                    rt::CaptureStorage = rt::CaptureStorage::Automatic) {
        auto& s = sequences.at(h);
        if (!s.plan.summary().publish_continuation) return std::nullopt;
        if (prepare_capture_delay.count() > 0 && victims.empty() && !s.capture_reserved) {
            std::this_thread::sleep_for(prepare_capture_delay);
        }
        while (!s.capture_pending && !s.capture_reserved && s.next_capture < s.captures.size() &&
               s.captures[s.next_capture].frontier <= s.frontier) {
            ++s.next_capture;
        }
        if (s.next_capture >= s.captures.size()) return std::nullopt;
        const auto& pt = s.captures[s.next_capture];
        const std::uint32_t limit = s.capture_pending ? s.frontier : s.permitted_frontier;
        if (pt.frontier > limit) return std::nullopt;
        if (s.capture_reserved) {
            return CapturePreparation{.frontier = pt.frontier,
                                      .reserved = true,
                                      .origin   = pt.origin,
                                      .evidence = pt.evidence};
        }
        if (!victims.empty()) {
            std::vector<MockHandle> retired;
            for (const auto v : victims) {
                if (release_checkpoint(v)) retired.push_back(v);
            }
            s.capture_reserved = true;
            return CapturePreparation{.frontier       = pt.frontier,
                                      .reserved       = true,
                                      .origin         = pt.origin,
                                      .evidence       = pt.evidence,
                                      .retired_points = std::move(retired)};
        }
        const auto a = assess(MockDemand{.device_bytes = 1});
        if (a.ready()) {
            s.capture_reserved = true;
            return CapturePreparation{.frontier = pt.frontier,
                                      .reserved = true,
                                      .origin   = pt.origin,
                                      .evidence = pt.evidence};
        }
        return CapturePreparation{.frontier   = pt.frontier,
                                  .reserved   = false,
                                  .assessment = a,
                                  .origin     = pt.origin,
                                  .evidence   = pt.evidence};
    }

    [[nodiscard]] CaptureCost capture_cost(SequenceHandle h, std::uint32_t frontier,
                                           rt::CaptureStorage = rt::CaptureStorage::Device) const {
        const auto& s = sequences.at(h);
        return {.retained = recovery_target(s.plan, frontier, {0}), .work = {}};
    }

    [[nodiscard]] bool capture_is_shared(SequenceHandle h) const {
        const auto& s = sequences.at(h);
        return s.next_capture < s.captures.size() && !s.captures[s.next_capture].is_input &&
               s.captures[s.next_capture].role == rt::CheckpointRole::SharedPrefix;
    }

    [[nodiscard]] bool capture_is_input(SequenceHandle h) const {
        const auto& s = sequences.at(h);
        return s.next_capture < s.captures.size() && s.captures[s.next_capture].is_input;
    }

    [[nodiscard]] bool capture_is_discovered_prefix(SequenceHandle h) const {
        const auto& s = sequences.at(h);
        return s.next_capture < s.captures.size() &&
               !s.captures[s.next_capture].is_input &&
               has_shared_candidate_evidence(s.captures[s.next_capture].evidence,
                                             SharedCandidateEvidence::EngineStructural);
    }

    [[nodiscard]] std::optional<std::uint32_t> discovered_shared_frontier(SequenceHandle) const {
        return std::nullopt;
    }

    [[nodiscard]] std::vector<std::uint32_t> upcoming_shared_captures(SequenceHandle h) const {
        const auto& s = sequences.at(h);
        std::vector<std::uint32_t> out;
        for (std::size_t i = s.next_capture; i < s.captures.size(); ++i) {
            if (!s.captures[i].is_input) out.push_back(s.captures[i].frontier);
        }
        return out;
    }

    bool add_shared_capture(SequenceHandle, std::uint32_t) { return false; }

    [[nodiscard]] std::vector<std::uint32_t> capture_frontiers(SequenceHandle h,
                                                               std::uint32_t begin,
                                                               std::uint32_t end) const {
        const auto& s = sequences.at(h);
        std::vector<std::uint32_t> out;
        for (const auto& pt : s.captures) {
            if (pt.frontier > begin && pt.frontier <= end) out.push_back(pt.frontier);
        }
        return out;
    }

    [[nodiscard]] std::vector<MockHandle> share_capture(SequenceHandle, MockHandle) { return {}; }

    void skip_capture(SequenceHandle h,
                      rt::CaptureSkip reason = rt::CaptureSkip::Unavailable) {
        auto& s = sequences.at(h);
        if (!s.capture_pending && reason == rt::CaptureSkip::Unavailable &&
            s.next_capture < s.captures.size()) {
            s.retry_frontier = s.captures[s.next_capture].frontier;
        }
        s.capture_reserved = false;
        s.capture_pending  = false;
        if (s.next_capture < s.captures.size()) ++s.next_capture;
    }

    [[nodiscard]] bool retry_capture(SequenceHandle h) {
        auto& s          = sequences.at(h);
        const auto retry = std::exchange(s.retry_frontier, std::nullopt);
        if (!retry || s.capture_reserved || s.next_capture == 0 || *retry != s.frontier ||
            s.captures[s.next_capture - 1].frontier != *retry) {
            return false;
        }
        --s.next_capture;
        s.capture_pending = true;
        return true;
    }

    [[nodiscard]] rt::ContextStart start_capture(SequenceHandle h) {
        auto& s = sequences.at(h);
        if (s.next_capture >= s.captures.size()) return rt::ContextStart::Stale;
        const auto pt = s.captures[s.next_capture];
        const MockHandle ch{static_cast<std::uint32_t>(checkpoints.size())};
        checkpoints.push_back(Checkpoint{
            .tokens    = Key(s.plan.tokens.begin(), s.plan.tokens.begin() + pt.frontier),
            .role      = pt.role,
            .origin    = pt.origin,
            .evidence  = pt.evidence,
            .placement = {0},
            .alive     = true,
            .evictable = true,
            .size      = 1});
        ++checkpoint_revision;
        {
            std::lock_guard lock(trace_mutex);
            published_capture_frontiers.push_back(pt.frontier);
        }
        if (first_tokens_emitted.load(std::memory_order_relaxed) > 0) {
            post_ttft_captures.fetch_add(1, std::memory_order_relaxed);
        }
        s.capture_reserved = false;
        s.capture_pending  = false;
        ++s.next_capture;
        context_op_active = true;
        ContextProgress prog;
        prog.kind                 = ContextProgress::Kind::Capture;
        prog.complete             = true;
        prog.published            = true;
        prog.captured_checkpoints = {ch};
        events.push_back({rt::ExecutionTicket{{}, next_ticket++}, {h}, std::move(prog)});
        return rt::ContextStart::Started;
    }

    // ---- Execution (Prefill / Decode / Control / Replay) ----
    [[nodiscard]] std::optional<rt::ExecutionTicket>
    start_prefill(std::span<const SequenceHandle> members,
                  std::span<const rt::PrefillGrant> grants) {
        {
            std::lock_guard lock(trace_mutex);
            prefill_batch_sizes.push_back(members.size());
        }
        prefill_calls.fetch_add(1, std::memory_order_release);
        if (const auto once_ms = block_next_prefill_ms.exchange(0, std::memory_order_acq_rel);
            once_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(once_ms));
        }
        if (start_prefill_delay.count() > 0) {
            std::this_thread::sleep_for(start_prefill_delay);
        }
        const rt::ExecutionTicket ticket{{}, next_ticket++};
        std::vector<SequenceHandle> member_vec(members.begin(), members.end());
        PrefillProgress prog;
        PendingBatch pending;
        pending.ticket                 = ticket;
        pending.kind                   = ExecutionKind::Prefill;
        pending.sample.work.kind       = ExecutionKind::Prefill;
        pending.sample.latency.total_ns = 1000;
        bool any_sampled               = false;
        for (std::size_t i = 0; i < members.size(); ++i) {
            auto& s           = sequences.at(members[i]);
            s.exec_pending    = true;
            const auto info   = prefill_candidate(members[i]);
            const auto tokens = std::min(grants[i].max_tokens, info.unit_max_tokens);
            const auto prompt = s.plan.summary().prompt_tokens;
            const auto next_f = std::min(prompt, s.frontier + tokens);
            const auto proc   = next_f - s.frontier;
            s.frontier        = next_f;
            const bool done   = (s.frontier == prompt);
            const bool cap_ready =
                s.capture_reserved && s.next_capture < s.captures.size() &&
                s.captures[s.next_capture].frontier == s.frontier;
            rt::BeginSummary begin{
                .prompt_tokens        = prompt,
                .reused_prompt_tokens = s.reused,
                .prefix_reuse_path =
                    s.reused > 0 ? PrefixReusePath::Checkpoint : PrefixReusePath::Root};
            prog.rows.push_back({proc, done, cap_ready, begin});
            if (done) {
                any_sampled = true;
                pending.add_row(members[i], 42);
            } else {
                pending.add_row(members[i], std::nullopt);
            }
        }
        if (any_sampled) {
            prog.pending = std::move(pending);
            events.push_back({ticket, member_vec, std::move(prog)});
        } else {
            ExecutionSample sample;
            sample.work.kind        = ExecutionKind::Prefill;
            sample.latency.total_ns = 1000;
            events.push_back(
                {ticket, member_vec, rt::ExecutionComplete{sample, member_vec.size()}});
            events.push_back({ticket, member_vec, std::move(prog)});
        }
        return ticket;
    }

    [[nodiscard]] std::optional<rt::ExecutionTicket> start_replay(SequenceHandle) {
        return std::nullopt;
    }

    [[nodiscard]] std::optional<rt::ExecutionTicket>
    start_decode(std::span<const SequenceHandle> members, std::span<const rt::RoundBudget>,
                 std::span<const std::uint8_t>) {
        const auto delay_ms = decode_step_delay_ms.load(std::memory_order_relaxed);
        if (delay_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
        }
        const rt::ExecutionTicket ticket{{}, next_ticket++};
        std::vector<SequenceHandle> member_vec(members.begin(), members.end());
        PendingBatch pending;
        pending.ticket                  = ticket;
        pending.kind                    = ExecutionKind::Decode;
        pending.sample.work.kind        = ExecutionKind::Decode;
        pending.sample.latency.total_ns = 1000;
        for (const auto h : members) {
            auto& s        = sequences.at(h);
            s.exec_pending = true;
            s.frontier += 1;
            s.generated += 1;
            pending.add_row(h, 43);
        }
        const auto step = decode_steps.fetch_add(1, std::memory_order_relaxed) + 1;
        {
            std::lock_guard lock(trace_mutex);
            decode_batch_sizes.push_back(members.size());
        }
        record_timeline("decode:" + std::to_string(step));
        events.push_back({ticket, member_vec, std::move(pending)});
        return ticket;
    }

    [[nodiscard]] std::optional<rt::ExecutionTicket>
    start_control(std::span<const SequenceHandle>, std::span<const TokenId>, std::size_t) {
        return std::nullopt;
    }

    void supply(rt::ExecutionTicket, rt::DecisionInput) {}

    [[nodiscard]] CommitResult commit(PendingBatch&& pending,
                                      std::span<const rt::CommitDecision> decisions) {
        CommitResult res;
        res.rows.resize(decisions.size());
        for (std::size_t idx = 0; idx < decisions.size(); ++idx) {
            const auto h  = pending.members.at(idx);
            const auto& d = decisions[idx];
            const auto disp =
                d.failed      ? rt::CommitDisposition::FailedReleased
                : d.cancelled ? rt::CommitDisposition::CancelledReleased
                : d.terminal  ? rt::CommitDisposition::Finishable
                              : rt::CommitDisposition::Active;
            res.rows[idx].disposition = disp;
            if (const auto it = sequences.find(h); it != sequences.end()) {
                auto& s = it->second;
                if (s.prefilling && d.accepted_tokens > 0) {
                    first_tokens_emitted.fetch_add(1, std::memory_order_relaxed);
                    s.prefilling = false;
                }
                const bool cap_ready =
                    pending.kind == ExecutionKind::Prefill &&
                    disp == rt::CommitDisposition::Active && s.capture_reserved &&
                    s.next_capture < s.captures.size() &&
                    s.captures[s.next_capture].frontier == s.frontier;
                res.rows[idx].capture_ready = cap_ready;
                s.exec_pending              = false;
                if (disp == rt::CommitDisposition::CancelledReleased ||
                    disp == rt::CommitDisposition::FailedReleased) {
                    sequences.erase(it);
                }
            }
        }
        events.push_back(
            {pending.ticket, pending.members,
             rt::ExecutionComplete{pending.sample, decisions.size()}});
        return res;
    }

    [[nodiscard]] DiscardResult discard(PendingBatch&& pending) {
        for (const auto h : pending.members) {
            if (const auto it = sequences.find(h); it != sequences.end()) {
                it->second.exec_pending = false;
            }
        }
        return {};
    }

    [[nodiscard]] std::span<const TokenLogprobs> round_token_logprobs(std::uint32_t) const {
        static const std::array<TokenLogprobs, 1> kOne{};
        return kOne;
    }

    [[nodiscard]] std::optional<Event> poll() {
        poll_calls.fetch_add(1, std::memory_order_relaxed);
        if (events.empty()) return std::nullopt;
        auto ev = std::move(events.front());
        events.pop_front();
        if (std::holds_alternative<ContextProgress>(ev.result)) {
            context_op_active = false;
        } else if (std::holds_alternative<rt::ExecutionComplete>(ev.result)) {
            for (const auto h : ev.members) {
                if (const auto it = sequences.find(h); it != sequences.end()) {
                    it->second.exec_pending = false;
                }
            }
        }
        return ev;
    }

    // ---- Pause / Finish / Abort ----
    [[nodiscard]] std::vector<PauseOption> pause_options(SequenceHandle) const { return {}; }
    [[nodiscard]] bool pause_contributes(SequenceHandle, const PauseOption&,
                                         const MockAssessment&) const noexcept {
        return false;
    }
    [[nodiscard]] rt::PauseCostQuote pause_cost(SequenceHandle, const PauseOption&,
                                                std::span<const MockHandle>,
                                                std::span<const MockHandle>) const {
        return {};
    }
    [[nodiscard]] bool prepare_pause(SequenceHandle, rt::PauseAction,
                                     std::span<const MockHandle>) {
        return false;
    }
    [[nodiscard]] bool start_pause(SequenceHandle, rt::PauseAction) { return false; }
    [[nodiscard]] bool revoke_snapshot(MockResumeState&) noexcept { return false; }

    [[nodiscard]] FinishResult finish(SequenceHandle h) {
        finish_calls.fetch_add(1, std::memory_order_relaxed);
        const auto it = sequences.find(h);
        FinishResult res;
        if (it != sequences.end()) {
            const auto& s = it->second;
            if (s.plan.summary().publish_continuation) {
                const MockHandle ch{static_cast<std::uint32_t>(checkpoints.size())};
                checkpoints.push_back(Checkpoint{.tokens    = s.plan.tokens,
                                                 .role      = rt::CheckpointRole::Continuation,
                                                 .origin    = rt::CheckpointOrigin::Semantic,
                                                 .evidence  = SharedCandidateEvidence::None,
                                                 .placement = {0},
                                                 .alive     = true,
                                                 .evictable = true,
                                                 .size      = 1});
                ++checkpoint_revision;
                res.checkpoint = ch;
            }
            sequences.erase(it);
        }
        return res;
    }

    [[nodiscard]] AbortResult abort(SequenceHandle h) {
        abort_calls.fetch_add(1, std::memory_order_relaxed);
        sequences.erase(h);
        return {};
    }

    void fail_all_cleanup() noexcept {
        sequences.clear();
        events.clear();
        context_op_active = false;
    }
};

struct MockContract {
    using Session           = MockSession;
    using Frontend          = MockFrontend;
    using OutputSession     = MockOutputSession;
    using PreparedPrompt    = MockPreparedPrompt;
    using PublishedOutput   = MockPublishedOutput;
    using RequestBasePlan   = MockBasePlan;
    using ResumeState       = MockResumeState;
    using SourceCandidate   = MockSource;
    using CheckpointHandle  = MockHandle;
    using CacheSessionKey   = std::uint64_t;
    using SequenceHandle    = std::uint64_t;
    using ExecutionUnit     = MockSession::ExecutionUnit;
    using ExecutionUnitKind = ExecutionKind;
    using PendingBatch      = MockSession::PendingBatch;
    using CommitResult      = MockSession::CommitResult;
    using PrefillProgress   = MockSession::PrefillProgress;
    using ReplayProgress    = MockSession::ReplayProgress;
    using ContextProgress   = MockSession::ContextProgress;
    using ControlComplete   = MockSession::ControlComplete;
};

struct MockInstance {
    using ModelContract = MockContract;
    MockFrontend frontend;
    std::unique_ptr<MockExecutor> executor = std::make_unique<MockExecutor>();
    std::unique_ptr<MockSession> session   = std::make_unique<MockSession>();
};

} // namespace

namespace ninfer::runtime {
template <>
std::optional<SpeculativeCalibrationResult>
calibrate_speculative<MockInstance>(MockInstance&, const StartupObserver&, std::string_view) {
    return std::nullopt;
}
} // namespace ninfer::runtime

namespace {

struct EngineFixture {
    MockInstance instance;
    std::unique_ptr<rt::EngineCore<MockInstance>> core;

    explicit EngineFixture(std::function<void(MockSession&)> configure = nullptr,
                           std::uint32_t max_concurrency               = 4) {
        if (configure) configure(*instance.session);
        EngineOptions opts;
        opts.max_context          = 4096;
        opts.max_concurrency      = max_concurrency;
        opts.max_pending_requests = 32;
        opts.pending_timeout_ms   = 10000;
        opts.context_cache.enabled = true;
        core = std::make_unique<rt::EngineCore<MockInstance>>(
            instance, opts, rt::generic_context_machine_cost_model());
    }

    ~EngineFixture() { core.reset(); }

    rt::EngineCore<MockInstance>::Submission
    submit_with_options(MockPreparedPrompt prompt, rt::ResolvedRequestOptions opts) {
        const auto summary = prompt.summary();
        return core->submit(std::move(prompt), summary, 0.0, std::move(opts),
                            OutputConsumerMode::Aggregate, {});
    }

    rt::EngineCore<MockInstance>::Submission
    submit(MockPreparedPrompt prompt, std::uint32_t max_tokens = 2,
           bool allow_publish = true) {
        rt::ResolvedRequestOptions opts;
        opts.execution.requested_output_tokens  = max_tokens;
        opts.execution.allow_prefix_reuse       = true;
        opts.execution.allow_prefix_publication = allow_publish;
        return submit_with_options(std::move(prompt), std::move(opts));
    }

    GenerationResult run_with_options(MockPreparedPrompt prompt, rt::ResolvedRequestOptions opts) {
        return submit_with_options(std::move(prompt), std::move(opts)).wait(nullptr, {});
    }

    GenerationResult run(MockPreparedPrompt prompt, std::uint32_t max_tokens = 2,
                         bool allow_publish = true) {
        return submit(std::move(prompt), max_tokens, allow_publish).wait(nullptr, {});
    }
};

Key make_seq(std::uint32_t len, std::uint32_t seed) {
    Key out(len);
    for (std::uint32_t i = 0; i < len; ++i) {
        out[i] = static_cast<TokenId>(1 + ((i * 17 + seed * 41) % 200));
    }
    return out;
}

// 1) schedule_prefill() telemetry: capture preparation work is accounted in engine_boundary,
//    and start_prefill() session_call is NOT double-counted into engine_boundary.
void test_schedule_prefill_telemetry() {
    EngineFixture fx([](MockSession& s) {
        s.prepare_capture_delay = std::chrono::milliseconds(10);
        s.start_prefill_delay   = std::chrono::milliseconds(40);
    });
    MockPreparedPrompt p;
    p.tokens = make_seq(128, 1);
    const auto res = fx.run(std::move(p), 1);
    const double boundary = res.stats.engine_timing.engine_boundary_exposed_seconds;
    const double session  = res.stats.engine_timing.session_call_exposed_seconds;
    require(boundary >= 0.008,
            "schedule_prefill() prepare_capture CPU was not recorded in engine_boundary");
    require(session >= 0.030,
            "start_prefill() session_call timing was not recorded");
    require(boundary < 0.030,
            "schedule_prefill() boundary scope appears to have double-counted start_prefill()");
}

// 2) Tiny-suffix mid-suffix split suppression (< 100 uncached tokens) vs ExplicitBoundary,
//    EngineStructural, and substantial TurnClosure (>= 100 uncached tokens).
void test_tiny_suffix_and_marker_preservation() {
    // 2a) Tiny suffix (28 uncached tokens) with DefaultAutomatic capture at prompt - 7:
    //     must NOT split into 2 prefill launches even when capture headroom is free.
    {
        EngineFixture fx([](MockSession& s) { s.device_capacity.store(64); });
        const auto base = make_seq(500, 10);
        fx.run(MockPreparedPrompt{.tokens = base}, 1);

        auto turn = base;
        auto tail = make_seq(28, 11);
        turn.insert(turn.end(), tail.begin(), tail.end());
        MockPreparedPrompt p;
        p.tokens = turn;
        p.advice.opportunities.push_back(
            {PromptCacheMarkerKind::SharedStablePrefix, SharedCandidateEvidence::DefaultAutomatic,
             521});
        const auto res = fx.run(std::move(p), 2);
        require(res.stats.reused_prompt_tokens == 500,
                "tiny-suffix turn did not reuse cached 500-token prefix");
        require(res.stats.engine_timing.prefill_units == 1,
                "tiny-suffix DefaultAutomatic capture split 28-token prefill into multiple units");
        require(std::find(fx.instance.session->published_capture_frontiers.begin(),
                          fx.instance.session->published_capture_frontiers.end(),
                          521U) == fx.instance.session->published_capture_frontiers.end(),
                "tiny-suffix DefaultAutomatic mid-suffix frontier 521 should have been skipped");
    }

    // 2b) Same 28-token tiny suffix with ExplicitBoundary at 521: explicit user marker MUST hold.
    {
        EngineFixture fx([](MockSession& s) { s.device_capacity.store(64); });
        const auto base = make_seq(500, 12);
        fx.run(MockPreparedPrompt{.tokens = base}, 1);

        auto turn = base;
        auto tail = make_seq(28, 13);
        turn.insert(turn.end(), tail.begin(), tail.end());
        MockPreparedPrompt p;
        p.tokens = turn;
        p.advice.opportunities.push_back(
            {PromptCacheMarkerKind::SharedStablePrefix, SharedCandidateEvidence::ExplicitBoundary,
             521});
        const auto res = fx.run(std::move(p), 2);
        require(res.stats.reused_prompt_tokens == 500, "explicit tiny-suffix lost base hit");
        require(res.stats.engine_timing.prefill_units == 2,
                "explicit PromptCacheMarker on tiny suffix was unexpectedly suppressed");
        require(std::find(fx.instance.session->published_capture_frontiers.begin(),
                          fx.instance.session->published_capture_frontiers.end(),
                          521U) != fx.instance.session->published_capture_frontiers.end(),
                "explicit frontier 521 was not published");
    }

    // 2c) Substantial uncached suffix (150 >= 100) with TurnClosure (InputReplay at prompt - 7)
    //     on a FULL cache: reclaim IS allowed so multi-turn thinking reuse is preserved.
    {
        EngineFixture fx([](MockSession& s) { s.device_capacity.store(64); });
        // Populate 2 real ResourceManager-tracked evictable checkpoints (40 tokens each).
        fx.run(MockPreparedPrompt{.tokens = make_seq(40, 90)}, 1);
        fx.run(MockPreparedPrompt{.tokens = make_seq(40, 91)}, 1);
        // Set capacity = occupied(2) + bind(1) = 3 so binding succeeds with 0 free bytes left.
        fx.instance.session->device_capacity.store(fx.instance.session->occupied_device() + 1);
        {
            std::lock_guard lock(fx.instance.session->trace_mutex);
            fx.instance.session->published_capture_frontiers.clear();
        }
        MockPreparedPrompt p;
        p.tokens                = make_seq(150, 14);
        p.input_replay_frontier = 143; // TurnClosure 7 tokens before prompt_tokens
        const auto res          = fx.run(std::move(p), 2);
        require(res.stats.computed_prefill_tokens == 150, "TurnClosure turn failed prefill");
        require(fx.instance.session->release_calls.load() >= 1,
                "substantial TurnClosure on full cache did not reclaim a smaller checkpoint");
        require(std::find(fx.instance.session->published_capture_frontiers.begin(),
                          fx.instance.session->published_capture_frontiers.end(),
                          143U) != fx.instance.session->published_capture_frontiers.end(),
                "substantial TurnClosure InputReplay frontier 143 was not captured on full cache");
    }

    // 2d) Cold prompt (>= 100 uncached tokens) with strictly DefaultAutomatic mid-prompt capture
    //     within a tiny tail (< 32 tokens, e.g. chat generation-header suffix at prompt - 6):
    //     must NOT split into 2 prefill launches; prompt-end InputReplay still publishes.
    {
        EngineFixture fx([](MockSession& s) { s.device_capacity.store(64); });
        MockPreparedPrompt p;
        p.tokens = make_seq(200, 15);
        p.advice.opportunities.push_back(
            {PromptCacheMarkerKind::SharedStablePrefix, SharedCandidateEvidence::DefaultAutomatic,
             194});
        const auto res = fx.run(std::move(p), 2);
        require(res.stats.reused_prompt_tokens == 0 && res.stats.computed_prefill_tokens == 200,
                "cold prompt did not prefill all 200 tokens");
        require(res.stats.engine_timing.prefill_units == 1,
                "cold DefaultAutomatic tiny-tail capture split prefill into multiple units");
        require(std::find(fx.instance.session->published_capture_frontiers.begin(),
                          fx.instance.session->published_capture_frontiers.end(),
                          194U) == fx.instance.session->published_capture_frontiers.end(),
                "cold DefaultAutomatic tiny-tail frontier 194 should have been skipped");
        require(std::find(fx.instance.session->published_capture_frontiers.begin(),
                          fx.instance.session->published_capture_frontiers.end(),
                          200U) != fx.instance.session->published_capture_frontiers.end(),
                "prompt-end InputReplay frontier 200 was not published");
    }

    // 2e) Cold prompt with ExplicitBoundary, RequestedAutomatic, or EngineStructural within a
    //     tiny tail (< 32 tokens) MUST still split and publish that exact frontier.
    for (const auto evidence : {SharedCandidateEvidence::ExplicitBoundary,
                                SharedCandidateEvidence::RequestedAutomatic,
                                SharedCandidateEvidence::EngineStructural}) {
        EngineFixture fx([](MockSession& s) { s.device_capacity.store(64); });
        MockPreparedPrompt p;
        p.tokens = make_seq(200, 16);
        p.advice.opportunities.push_back(
            {PromptCacheMarkerKind::SharedStablePrefix, evidence, 194});
        const auto res = fx.run(std::move(p), 2);
        require(res.stats.engine_timing.prefill_units == 2,
                "protected tiny-tail shared marker was unexpectedly suppressed");
        require(std::find(fx.instance.session->published_capture_frontiers.begin(),
                          fx.instance.session->published_capture_frontiers.end(),
                          194U) != fx.instance.session->published_capture_frontiers.end(),
                "protected tiny-tail frontier 194 was not published");
    }

    // 2f) Cold prompt with DefaultAutomatic far from the prompt end (tail 50 >= 32) still captures
    //     when headroom is free.
    {
        EngineFixture fx([](MockSession& s) { s.device_capacity.store(64); });
        MockPreparedPrompt p;
        p.tokens = make_seq(200, 17);
        p.advice.opportunities.push_back(
            {PromptCacheMarkerKind::SharedStablePrefix, SharedCandidateEvidence::DefaultAutomatic,
             150});
        const auto res = fx.run(std::move(p), 2);
        require(res.stats.engine_timing.prefill_units == 2,
                "substantial-tail DefaultAutomatic capture was unexpectedly suppressed");
        require(std::find(fx.instance.session->published_capture_frontiers.begin(),
                          fx.instance.session->published_capture_frontiers.end(),
                          150U) != fx.instance.session->published_capture_frontiers.end(),
                "substantial-tail DefaultAutomatic frontier 150 was not published");
    }

    // 2g) Continuation split-head pattern (automatic_checkpoints=false, InputReplay at prompt - 17,
    //     SharedPrefix at prompt_tokens): suppresses the redundant tiny-tail InputReplay split and
    //     publishes the prompt-end SharedPrefix in 1 unit; automatic_checkpoints=true keeps it.
    {
        EngineFixture fx([](MockSession& s) { s.device_capacity.store(64); });
        const auto prompt = make_seq(338, 18);
        MockPreparedPrompt box;
        box.tokens                       = prompt;
        box.input_replay_frontier        = 321;
        box.advice.automatic_checkpoints = false;
        box.advice.opportunities.push_back({PromptCacheMarkerKind::SharedStablePrefix,
                                            SharedCandidateEvidence::RequestedAutomatic, 338});
        const auto res = fx.run(std::move(box), 4);
        require(res.stats.engine_timing.prefill_units == 1,
                "explicit split-head continuation split on redundant tiny-tail InputReplay");
        require(std::find(fx.instance.session->published_capture_frontiers.begin(),
                          fx.instance.session->published_capture_frontiers.end(),
                          321U) == fx.instance.session->published_capture_frontiers.end(),
                "redundant tiny-tail InputReplay frontier 321 should have been skipped");
        require(std::find(fx.instance.session->published_capture_frontiers.begin(),
                          fx.instance.session->published_capture_frontiers.end(),
                          338U) != fx.instance.session->published_capture_frontiers.end(),
                "prompt-end SharedPrefix frontier 338 was not published");

        auto followup = prompt;
        followup.push_back(77);
        const auto r2 = fx.run(MockPreparedPrompt{.tokens = followup}, 1, false);
        require(r2.stats.reused_prompt_tokens == 338,
                "follow-up continuation read did not reuse prompt-end SharedPrefix at 338");
    }
    {
        EngineFixture fx([](MockSession& s) { s.device_capacity.store(64); });
        MockPreparedPrompt auto_cont;
        auto_cont.tokens                       = make_seq(338, 19);
        auto_cont.input_replay_frontier        = 321;
        auto_cont.advice.automatic_checkpoints = true;
        auto_cont.advice.opportunities.push_back({PromptCacheMarkerKind::SharedStablePrefix,
                                                  SharedCandidateEvidence::RequestedAutomatic,
                                                  338});
        const auto res = fx.run(std::move(auto_cont), 4);
        require(res.stats.engine_timing.prefill_units == 2 &&
                    std::find(fx.instance.session->published_capture_frontiers.begin(),
                              fx.instance.session->published_capture_frontiers.end(),
                              321U) != fx.instance.session->published_capture_frontiers.end(),
                "automatic_checkpoints=true continuation unexpectedly suppressed InputReplay 321");
    }
}

// 3) Optional capture decoupling on a full cache: schedule_prefill() skips pre-TTFT reclaim for
//    DefaultAutomatic mid-prompt and prompt-end InputReplay captures, launches in 1 unit, and
//    retries the prompt-end capture post-TTFT after delivering token 1.
void test_optional_capture_decoupled_retries_post_ttft() {
    EngineFixture fx([](MockSession& s) { s.device_capacity.store(64); });
    // Populate 2 real ResourceManager-tracked evictable checkpoints (40 tokens each).
    fx.run(MockPreparedPrompt{.tokens = make_seq(40, 200)}, 1);
    fx.run(MockPreparedPrompt{.tokens = make_seq(40, 201)}, 1);
    // Set capacity = occupied + bind(1) so cache is full right after binding.
    fx.instance.session->device_capacity.store(fx.instance.session->occupied_device() + 1);
    fx.instance.session->first_tokens_emitted.store(0);
    fx.instance.session->post_ttft_captures.store(0);
    fx.instance.session->release_calls.store(0);
    fx.instance.session->release_calls_before_first_token.store(0);
    {
        std::lock_guard lock(fx.instance.session->trace_mutex);
        fx.instance.session->published_capture_frontiers.clear();
    }
    MockPreparedPrompt p;
    p.tokens = make_seq(300, 20);
    p.advice.opportunities.push_back(
        {PromptCacheMarkerKind::SharedStablePrefix, SharedCandidateEvidence::DefaultAutomatic,
         150});
    const auto res = fx.run(std::move(p), 2);
    require(res.stats.engine_timing.prefill_units == 1,
            "optional full-cache capture split prefill instead of launching in 1 unit");
    require(fx.instance.session->release_calls_before_first_token.load() == 0,
            "optional full-cache capture triggered synchronous reclaim before first token (TTFT)");
    require(fx.instance.session->release_calls.load() >= 1,
            "post-TTFT prompt-end capture retry did not reclaim a smaller checkpoint");
    require(fx.instance.session->post_ttft_captures.load() >= 1,
            "prompt-end capture did not retry post-TTFT via commit_pending()->retry_capture()");
    require(std::find(fx.instance.session->published_capture_frontiers.begin(),
                      fx.instance.session->published_capture_frontiers.end(),
                      300U) != fx.instance.session->published_capture_frontiers.end(),
            "prompt-end capture frontier 300 was not published post-TTFT");
}

// 4) Packed candidate-logprob 1-token scoring branch (SystemOne Wave-0 pattern) vs normal chat:
//    4a) Packed candidate-logprob scoring with mid-prompt-only shared marker publishes state at 100,
//        skips InputReplay at 128, and aborts instead of detaching a Continuation leaf.
//    4b) Normal max_tokens=1 chat with automatic_checkpoints=false and explicit SharedStablePrefix
//        marker (allow_packed_prefill=false) STILL calls finish() and preserves Continuation.
//    4c) Packed scoring branch with a shared marker at prompt_tokens is NOT aborted.
void test_explicit_single_token_branch_skips_leaves() {
    // 4a) Packed candidate-logprob Wave-0 scoring branch skips leaves, Wave-1 reuses state.
    {
        EngineFixture fx([](MockSession& s) { s.device_capacity.store(64); });
        const auto state = make_seq(100, 30);
        auto prompt0     = state;
        auto q0          = make_seq(28, 31);
        prompt0.insert(prompt0.end(), q0.begin(), q0.end());

        MockPreparedPrompt wave0;
        wave0.tokens                       = prompt0;
        wave0.advice.automatic_checkpoints = false;
        wave0.advice.opportunities.push_back({PromptCacheMarkerKind::SharedStablePrefix,
                                              SharedCandidateEvidence::RequestedAutomatic, 100});
        rt::ResolvedRequestOptions scoring_opts;
        scoring_opts.execution.requested_output_tokens  = 1;
        scoring_opts.execution.allow_prefix_reuse       = true;
        scoring_opts.execution.allow_prefix_publication = true;
        scoring_opts.execution.allow_packed_prefill     = true;
        scoring_opts.execution.logprobs.enabled         = true;
        scoring_opts.execution.logprobs.candidates      = {42, 43};
        const auto r0 = fx.run_with_options(std::move(wave0), std::move(scoring_opts));
        require(r0.finish_reason == FinishReason::OutputLimit && r0.generated_token_ids.size() == 1,
                "Wave-0 scoring branch did not finish cleanly with 1 token");
        require(std::find(fx.instance.session->published_capture_frontiers.begin(),
                          fx.instance.session->published_capture_frontiers.end(),
                          100U) != fx.instance.session->published_capture_frontiers.end(),
                "Wave-0 state checkpoint at 100 was not published");
        require(std::find(fx.instance.session->published_capture_frontiers.begin(),
                          fx.instance.session->published_capture_frontiers.end(),
                          128U) == fx.instance.session->published_capture_frontiers.end(),
                "Wave-0 scoring branch unexpectedly published InputReplay leaf at 128");
        require(fx.instance.session->finish_calls.load() == 0 &&
                    fx.instance.session->abort_calls.load() == 1,
                "Wave-0 scoring branch detached a Continuation leaf instead of aborting cleanly");

        // Wave-1 sibling hits Wave-0's published state checkpoint at 100.
        auto prompt1 = state;
        auto q1      = make_seq(24, 32);
        prompt1.insert(prompt1.end(), q1.begin(), q1.end());
        MockPreparedPrompt wave1;
        wave1.tokens                       = prompt1;
        wave1.advice.automatic_checkpoints = false;
        const auto r1                      = fx.run(std::move(wave1), 1, /*allow_publish=*/false);
        require(r1.stats.reused_prompt_tokens == 100,
                "Wave-1 sibling did not reuse Wave-0's published state checkpoint (100)");
    }

    // 4b) Normal chat request (max_tokens=1, automatic_checkpoints=false, allow_packed_prefill=false)
    //     with an explicit SharedStablePrefix marker MUST still finish() and keep its Continuation.
    {
        EngineFixture fx([](MockSession& s) { s.device_capacity.store(64); });
        const auto prompt = make_seq(128, 33);
        MockPreparedPrompt chat;
        chat.tokens                       = prompt;
        chat.advice.automatic_checkpoints = false;
        chat.advice.opportunities.push_back({PromptCacheMarkerKind::SharedStablePrefix,
                                             SharedCandidateEvidence::ExplicitBoundary, 100});
        const auto r = fx.run(std::move(chat), 1, /*allow_publish=*/true);
        require(r.finish_reason == FinishReason::OutputLimit && r.generated_token_ids.size() == 1,
                "normal max_tokens=1 chat did not finish cleanly");
        require(fx.instance.session->finish_calls.load() == 1 &&
                    fx.instance.session->abort_calls.load() == 0,
                "normal max_tokens=1 chat with explicit cache_control was wrongly aborted");
        // Follow-up request extending the full 128-token prompt reuses the preserved Continuation.
        auto followup = prompt;
        auto extra    = make_seq(16, 34);
        followup.insert(followup.end(), extra.begin(), extra.end());
        const auto r2 = fx.run(MockPreparedPrompt{.tokens = followup}, 1, false);
        require(r2.stats.reused_prompt_tokens == 128,
                "normal max_tokens=1 chat Continuation checkpoint at 128 was not preserved");
    }

    // 4c) Packed scoring branch with a shared marker at prompt_tokens MUST NOT be aborted.
    {
        EngineFixture fx([](MockSession& s) { s.device_capacity.store(64); });
        MockPreparedPrompt end_marker;
        end_marker.tokens                       = make_seq(128, 35);
        end_marker.advice.automatic_checkpoints = false;
        end_marker.advice.opportunities.push_back({PromptCacheMarkerKind::SharedStablePrefix,
                                                   SharedCandidateEvidence::ExplicitBoundary, 128});
        rt::ResolvedRequestOptions opts;
        opts.execution.requested_output_tokens  = 1;
        opts.execution.allow_prefix_reuse       = true;
        opts.execution.allow_prefix_publication = true;
        opts.execution.allow_packed_prefill     = true;
        opts.execution.logprobs.enabled         = true;
        opts.execution.logprobs.candidates      = {42, 43};
        const auto r = fx.run_with_options(std::move(end_marker), std::move(opts));
        require(r.finish_reason == FinishReason::OutputLimit,
                "prompt-end marker scoring branch did not finish");
        require(fx.instance.session->finish_calls.load() == 1 &&
                    fx.instance.session->abort_calls.load() == 0,
                "packed scoring branch with prompt-end shared marker was wrongly aborted");
    }
}

// 5) Bounded admission reclaim yields to active resident decode lanes instead of starving them.
void test_bounded_admission_reclaim_yields_to_active_decode() {
    // 5a) Per-cycle reclaim wall-clock budget interleaves decode with multi-step reclaim
    //     (modeling fragmented/host-evicting multi-round ReclaimProgress::Changed loops).
    {
        EngineFixture fx([](MockSession& s) { s.device_capacity.store(64); });
        // Populate 10 real ResourceManager-tracked evictable checkpoints.
        for (std::uint32_t i = 0; i < 10; ++i) {
            fx.run(MockPreparedPrompt{.tokens = make_seq(40, 300 + i)}, 1);
        }
        const std::size_t fillers = fx.instance.session->occupied_device();
        require(fillers >= 10, "expected >= 10 tracked filler checkpoints");
        // Set capacity = fillers + 1 so lane 0 binds cleanly, leaving 0 free bytes.
        // host_capacity = 1 + stepped_demotions = true makes each reclaim() step demote
        // 1 checkpoint (3 ms) and return ReclaimProgress::Changed, requiring 6 loop steps.
        fx.instance.session->device_capacity.store(fillers + 1);
        fx.instance.session->host_capacity.store(1);
        fx.instance.session->stepped_demotions.store(true);
        fx.instance.session->release_checkpoint_delay_ms.store(3);
        fx.instance.session->decode_step_delay_ms.store(2);
        // Budget 2 ms when active => yields after each 3 ms reclaim step so lane 0
        // steps decode between reclaim slices!
        fx.core->set_admission_reclaim_budgets(std::chrono::milliseconds(2),
                                               std::chrono::milliseconds(50));

        // Submit lane 0 (binds 1 byte -> free == 0, enters decode for 20 tokens).
        auto sub_decode = fx.submit(MockPreparedPrompt{.tokens = make_seq(32, 400)}, 20, false);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (fx.instance.session->decode_steps.load() < 1 &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        require(fx.instance.session->decode_steps.load() >= 1,
                "resident decode lane did not start decoding");

        // Now require 6 bytes for the next fresh admission so it must reclaim 6 fillers
        // (6 * 3 ms = 18 ms total reclaim) while lane 0 is actively decoding!
        fx.instance.session->bind_device_demand.store(6);
        {
            std::lock_guard lock(fx.instance.session->trace_mutex);
            fx.instance.session->timeline.clear();
        }
        auto sub_heavy = fx.submit(MockPreparedPrompt{.tokens = make_seq(32, 401)}, 1, false);

        const auto res_decode = sub_decode.wait(nullptr, {});
        const auto res_heavy  = sub_heavy.wait(nullptr, {});
        require(res_decode.generated_token_ids.size() == 20 &&
                    res_heavy.generated_token_ids.size() == 1,
                "interleaved decode or heavy admission did not complete cleanly");

        std::vector<std::string> trace;
        {
            std::lock_guard lock(fx.instance.session->trace_mutex);
            trace = fx.instance.session->timeline;
        }
        std::size_t first_reclaim = trace.size();
        std::size_t last_reclaim  = 0;
        std::size_t reclaim_count = 0;
        for (std::size_t i = 0; i < trace.size(); ++i) {
            if (trace[i].rfind("reclaim:", 0) == 0) {
                first_reclaim = std::min(first_reclaim, i);
                last_reclaim  = i;
                ++reclaim_count;
            }
        }
        std::size_t decodes_between_reclaims = 0;
        for (std::size_t i = first_reclaim + 1; i < last_reclaim; ++i) {
            if (trace[i].rfind("decode:", 0) == 0) ++decodes_between_reclaims;
        }
        require(reclaim_count >= 5, "expected heavy admission to perform multiple reclaim steps");
        require(decodes_between_reclaims >= 2,
                "active decode lane was starved instead of interleaving between admission reclaim slices");
    }

    // 5b) At most 1 reclaim-requiring admission per cycle while resident decode is active.
    {
        EngineFixture fx([](MockSession& s) { s.device_capacity.store(64); });
        for (std::uint32_t i = 0; i < 10; ++i) {
            fx.run(MockPreparedPrompt{.tokens = make_seq(40, 500 + i)}, 1);
        }
        const std::size_t fillers = fx.instance.session->occupied_device();
        require(fillers >= 10, "expected >= 10 tracked filler checkpoints (5b)");
        fx.instance.session->device_capacity.store(fillers + 1);
        fx.instance.session->release_checkpoint_delay_ms.store(1);
        fx.instance.session->decode_step_delay_ms.store(2);
        // Generous wall-clock budget (50 ms) so ONLY the 1-reclaim-admission-per-cycle cap triggers!
        fx.core->set_admission_reclaim_budgets(std::chrono::milliseconds(50),
                                               std::chrono::milliseconds(50));

        auto sub_decode = fx.submit(MockPreparedPrompt{.tokens = make_seq(32, 600)}, 20, false);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (fx.instance.session->decode_steps.load() < 1 &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        require(fx.instance.session->decode_steps.load() >= 1,
                "resident decode lane did not start decoding (5b)");

        // Each queued request needs 2 bytes (2 reclaims each) -> free returns to 0 after sub_a binds.
        fx.instance.session->bind_device_demand.store(2);
        {
            std::lock_guard lock(fx.instance.session->trace_mutex);
            fx.instance.session->timeline.clear();
        }
        auto sub_a = fx.submit(MockPreparedPrompt{.tokens = make_seq(32, 601)}, 2, false);
        auto sub_b = fx.submit(MockPreparedPrompt{.tokens = make_seq(32, 602)}, 2, false);

        const auto rd = sub_decode.wait(nullptr, {});
        const auto ra = sub_a.wait(nullptr, {});
        const auto rb = sub_b.wait(nullptr, {});
        require(rd.generated_token_ids.size() == 20 && ra.generated_token_ids.size() == 2 &&
                    rb.generated_token_ids.size() == 2,
                "bounded multi-admission test requests did not finish cleanly");

        std::vector<std::string> trace;
        {
            std::lock_guard lock(fx.instance.session->trace_mutex);
            trace = fx.instance.session->timeline;
        }
        std::size_t first_reclaim = trace.size();
        std::size_t last_reclaim  = 0;
        std::size_t reclaim_count = 0;
        for (std::size_t i = 0; i < trace.size(); ++i) {
            if (trace[i].rfind("reclaim:", 0) == 0) {
                first_reclaim = std::min(first_reclaim, i);
                last_reclaim  = i;
                ++reclaim_count;
            }
        }
        std::size_t decodes_between_reclaims = 0;
        for (std::size_t i = first_reclaim + 1; i < last_reclaim; ++i) {
            if (trace[i].rfind("decode:", 0) == 0) ++decodes_between_reclaims;
        }
        require(reclaim_count >= 4, "expected both queued admissions to reclaim checkpoints (5b)");
        const auto work = fx.core->snapshot().runtime.host_work;
        // One admission reclaim can retire both requested checkpoints in a single call.
        require(work.reclaim_admit_invocations >= 2 && work.reclaim_admit_ns > 0 &&
                    work.candidates_invocations > 0 &&
                    work.reclaim_calls ==
                        work.reclaim_admit_invocations + work.reclaim_exec_invocations,
                "queued admission reclaim and source lookups missing from the published snapshot");
        require(decodes_between_reclaims >= 1,
                "begin_cycle admitted >1 reclaim-requiring request without yielding to decode");
    }
}

// 6) Interrupted yielded admission_decision_ (cancellation, resident pressure, quiescence) resets
//    cleanly and never causes a 100% CPU busy-spin when idle or gated off.
void test_yielded_admission_interruption_and_idle_non_spin() {
    // 6a) Cancelling a pending request mid-yielded reclaim clears admission_decision_ cleanly
    //     and lets subsequent requests admit normally without idle busy-spinning.
    {
        EngineFixture fx([](MockSession& s) { s.device_capacity.store(64); });
        for (std::uint32_t i = 0; i < 10; ++i) {
            fx.run(MockPreparedPrompt{.tokens = make_seq(40, 700 + i)}, 1);
        }
        const std::size_t fillers = fx.instance.session->occupied_device();
        fx.instance.session->device_capacity.store(fillers + 1);
        fx.instance.session->host_capacity.store(1);
        fx.instance.session->stepped_demotions.store(true);
        fx.instance.session->release_checkpoint_delay_ms.store(4);
        fx.instance.session->decode_step_delay_ms.store(2);
        fx.core->set_admission_reclaim_budgets(std::chrono::milliseconds(2),
                                               std::chrono::milliseconds(50));

        auto sub_decode = fx.submit(MockPreparedPrompt{.tokens = make_seq(32, 750)}, 20, false);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (fx.instance.session->decode_steps.load() < 1 &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        require(fx.instance.session->decode_steps.load() >= 1, "6a decode did not start");

        fx.instance.session->bind_device_demand.store(6);
        fx.instance.session->release_calls.store(0);
        std::optional<rt::EngineCore<MockInstance>::Submission> sub_cancel;
        sub_cancel.emplace(fx.submit(MockPreparedPrompt{.tokens = make_seq(32, 751)}, 1, false));
        while (fx.instance.session->release_calls.load() < 1 &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        require(fx.instance.session->release_calls.load() >= 1,
                "6a pending request did not enter yielded reclaim");
        // Abandon the pending request mid-reclaim so admission_decision_ holds a cancelled req.
        sub_cancel.reset();

        const auto rd = sub_decode.wait(nullptr, {});
        require(rd.generated_token_ids.size() == 20, "6a decode lane failed after pending cancel");

        // Follow-up request must still admit cleanly (not blocked by stale admission_decision_).
        fx.instance.session->bind_device_demand.store(1);
        const auto rf = fx.run(MockPreparedPrompt{.tokens = make_seq(32, 752)}, 1, false);
        require(rf.generated_token_ids.size() == 1,
                "6a follow-up request failed after cancelling yielded admission");

        // Idle non-spin check: worker_loop() must sleep instead of spinning at 100% CPU.
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const auto polls_before = fx.instance.session->poll_calls.load(std::memory_order_relaxed);
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        const auto polls_after = fx.instance.session->poll_calls.load(std::memory_order_relaxed);
        require(polls_after - polls_before <= 250,
                "worker_loop() appears to be busy-spinning while idle after yielded admission");
    }

    // 6b) Resident decode pressure (setting scheduler_.progress_owner()) during a yielded
    //     fresh-admission reclaim slice resets fresh admission_decision_ cleanly and completes
    //     both requests without hanging or spinning.
    {
        EngineFixture fx([](MockSession& s) { s.device_capacity.store(64); });
        for (std::uint32_t i = 0; i < 10; ++i) {
            fx.run(MockPreparedPrompt{.tokens = make_seq(40, 800 + i)}, 1);
        }
        const std::size_t fillers = fx.instance.session->occupied_device();
        fx.instance.session->device_capacity.store(fillers + 1);
        fx.instance.session->host_capacity.store(1);
        fx.instance.session->stepped_demotions.store(true);
        fx.instance.session->release_checkpoint_delay_ms.store(4);
        fx.instance.session->decode_step_delay_ms.store(2);
        fx.core->set_admission_reclaim_budgets(std::chrono::milliseconds(2),
                                               std::chrono::milliseconds(50));

        auto sub_decode = fx.submit(MockPreparedPrompt{.tokens = make_seq(32, 850)}, 20, false);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (fx.instance.session->decode_steps.load() < 1 &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        require(fx.instance.session->decode_steps.load() >= 1, "6b decode did not start");

        // Trigger a transient resident decode reservation miss (sets progress_owner() on the
        // resident lane) while sub_heavy has a yielded fresh admission_decision_.
        fx.instance.session->bind_device_demand.store(6);
        fx.instance.session->release_calls.store(0);
        fx.instance.session->inject_resident_decode_pressure.store(2);
        auto sub_heavy = fx.submit(MockPreparedPrompt{.tokens = make_seq(32, 851)}, 1, false);

        const auto rd = sub_decode.wait(nullptr, {});
        const auto rh = sub_heavy.wait(nullptr, {});
        require(rd.generated_token_ids.size() == 20 && rh.generated_token_ids.size() == 1,
                "6b resident pressure during yielded admission failed to complete cleanly");

        // Also exercise quiescence fence after admission reclaim yields and confirm idle sleep.
        bool quiescence_ran = false;
        (void)fx.core->run_at_quiescence([&]() { quiescence_ran = true; }).get();
        require(quiescence_ran, "6b quiescence callback did not run");

        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const auto polls_before = fx.instance.session->poll_calls.load(std::memory_order_relaxed);
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        const auto polls_after = fx.instance.session->poll_calls.load(std::memory_order_relaxed);
        require(polls_after - polls_before <= 250,
                "worker_loop() appears to be busy-spinning after resident pressure / quiescence");
    }
}

// 7) Compute-shadow proactive demotion: when Device free space drops below the proactive
//    watermark during active decode, try_proactive_demote demotes cold-only checkpoints in the
//    compute shadow without touching reused checkpoints.
void test_compute_shadow_proactive_demote() {
    EngineFixture fx([](MockSession& s) { s.device_capacity.store(64); });
    // Create 1 hot (reused) checkpoint and 4 cold checkpoints.
    const Key hot_key = make_seq(40, 900);
    fx.run(MockPreparedPrompt{.tokens = hot_key}, 1);
    fx.run(MockPreparedPrompt{.tokens = hot_key}, 1); // marks hot_key reused
    for (std::uint32_t i = 1; i <= 4; ++i) {
        fx.run(MockPreparedPrompt{.tokens = make_seq(40, 900 + i)}, 1);
    }
    const std::size_t occ_before = fx.instance.session->occupied_device();
    require(occ_before >= 5, "7 expected >= 5 occupied checkpoints before proactive demote");

    fx.instance.session->device_capacity.store(occ_before + 4);
    fx.instance.session->host_capacity.store(64);
    fx.instance.session->stepped_demotions.store(true);
    fx.instance.session->proactive_demote_enabled.store(true);
    fx.instance.session->proactive_demote_threshold.store(4);
    fx.instance.session->decode_step_delay_ms.store(2);

    const auto r = fx.run(MockPreparedPrompt{.tokens = make_seq(32, 950)}, 6, false);
    require(r.generated_token_ids.size() == 6, "7 decode request did not complete cleanly");

    const auto work = fx.core->snapshot().runtime.host_work;
    require(work.start_demote_started >= 1,
            "7 compute-shadow proactive demotion did not start any demotion");
    require(fx.instance.session->occupied_device() < occ_before,
            "7 proactive demotion did not free cold checkpoints from Device");
    // Reused hot_key must still be present (cold-only invariant).
    const auto r_hot = fx.run(MockPreparedPrompt{.tokens = hot_key}, 1, false);
    require(r_hot.generated_token_ids.size() == 1, "7 hot follow-up failed");
}

// 8) Idle burst of C=4 requests arriving simultaneously on a full cache admits all 4 in one
//    begin_cycle() (not breaking after request #0 while it is only in Prefill), packs them into
//    one prefill, and drains all 4 post-TTFT prompt-end captures in one begin_cycle() so the
//    very first decode round executes at batch=4.
void test_idle_full_cache_burst_packs_prefill_and_drains_captures() {
    EngineFixture fx([](MockSession& s) { s.device_capacity.store(64); });
    for (std::uint32_t i = 0; i < 16; ++i) {
        fx.run(MockPreparedPrompt{.tokens = make_seq(40, 1000 + i)}, 1);
    }
    const std::size_t fillers = fx.instance.session->occupied_device();
    require(fillers >= 16, "8 expected >= 16 tracked filler checkpoints");

    fx.instance.session->device_capacity.store(fillers + 1);
    fx.instance.session->bind_device_demand.store(1);
    fx.instance.session->prefill_calls.store(0, std::memory_order_release);
    fx.instance.session->block_next_prefill_ms.store(30, std::memory_order_release);
    fx.core->set_admission_reclaim_budgets(std::chrono::milliseconds(2),
                                           std::chrono::milliseconds(50));

    // Pause the worker thread inside start_prefill() so all 4 burst submissions queue together.
    auto blocker = fx.submit(MockPreparedPrompt{.tokens = make_seq(32, 1050)}, 1, false);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (fx.instance.session->prefill_calls.load(std::memory_order_acquire) < 1 &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    require(fx.instance.session->prefill_calls.load(std::memory_order_acquire) >= 1,
            "8 blocker did not enter start_prefill");

    fx.instance.session->bind_device_demand.store(2);
    fx.instance.session->release_calls.store(0, std::memory_order_relaxed);
    fx.instance.session->post_ttft_captures.store(0, std::memory_order_relaxed);
    fx.instance.session->first_tokens_emitted.store(0, std::memory_order_relaxed);
    {
        std::lock_guard lock(fx.instance.session->trace_mutex);
        fx.instance.session->prefill_batch_sizes.clear();
        fx.instance.session->decode_batch_sizes.clear();
    }

    std::vector<rt::EngineCore<MockInstance>::Submission> burst;
    burst.reserve(4);
    for (std::uint32_t i = 0; i < 4; ++i) {
        burst.push_back(fx.submit(MockPreparedPrompt{.tokens = make_seq(128, 1100 + i)}, 4, true));
    }

    const auto rb = blocker.wait(nullptr, {});
    require(rb.generated_token_ids.size() == 1, "8 blocker did not finish cleanly");
    for (std::size_t i = 0; i < burst.size(); ++i) {
        const auto r = burst[i].wait(nullptr, {});
        require(r.generated_token_ids.size() == 4, "8 burst request did not generate 4 tokens");
        require(r.stats.engine_timing.prefill_units == 1,
                "8 burst request did not complete prefill in 1 unit");
    }

    std::vector<std::size_t> prefills;
    std::vector<std::size_t> decodes;
    {
        std::lock_guard lock(fx.instance.session->trace_mutex);
        prefills = fx.instance.session->prefill_batch_sizes;
        decodes  = fx.instance.session->decode_batch_sizes;
    }
    require(fx.instance.session->release_calls.load(std::memory_order_relaxed) >= 7,
            "8 expected full-cache burst admissions to reclaim filler checkpoints");
    require(prefills.size() == 1 && prefills[0] == 4,
            "8 idle full-cache burst did not admit and pack all 4 requests into one prefill");
    require(fx.instance.session->post_ttft_captures.load(std::memory_order_relaxed) >= 4,
            "8 expected all 4 post-TTFT prompt-end captures to publish");
    require(!decodes.empty() && decodes[0] == 4,
            "8 post-TTFT captures did not drain in one cycle before the first decode round");
}

} // namespace

int main() {
    try {
        test_schedule_prefill_telemetry();
        test_tiny_suffix_and_marker_preservation();
        test_optional_capture_decoupled_retries_post_ttft();
        test_explicit_single_token_branch_skips_leaves();
        test_bounded_admission_reclaim_yields_to_active_decode();
        test_yielded_admission_interruption_and_idle_non_spin();
        test_compute_shadow_proactive_demote();
        test_idle_full_cache_burst_packs_prefill_and_drains_captures();
        std::cout << "ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
