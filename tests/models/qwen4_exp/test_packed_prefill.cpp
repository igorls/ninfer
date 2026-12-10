#include "artifact/fixture.h"
#include "models/common/qwen/frontend/test_access.h"
#include "models/qwen4_exp/definition.h"
#include "models/qwen4_exp/runtime_types.h"
#include "models/qwen4_exp/session/internal.h"
#include "models/qwen4_exp/session/planning.h"
#include "models/qwen4_exp/session/session.h"
#include "models/qwen4_exp/work.h"
#include "runtime/engine/context_cache/resource_manager.h"
#include "runtime/engine/engine_core.h"
#include "runtime/engine/instance.h"
#include "runtime/executor/execution_pool.h"
#if NINFER_ENABLE_DISTRIBUTED
#    include "models/qwen4_exp/wire.h"
#endif

#include <chrono>
#include <deque>
#include <iostream>
#include <numeric>
#include <thread>

namespace {
using namespace ninfer;
namespace q4 = models::qwen4_exp;
namespace rt = runtime;
using test::artifact_fixture::rejects;
using test::artifact_fixture::require;
constexpr std::uint32_t batch = 4, chunk = 12;

q4::WorkContract contract() {
    return {{.max_context     = 128,
             .max_concurrency = batch,
             .prefill_chunk   = chunk,
             .draft_tokens    = 0,
             .kv_storage      = KvCacheStorage::BFloat16,
             .purpose         = EnginePurpose::Generation,
             .context_cache   = true},
            257,
            257,
            false,
            false,
            128,
            std::make_shared<const models::BatchExecutionPlan>(
                models::make_batch_execution_spec(batch, 1, false))};
}

void work_contract() {
    const auto spec = contract();
    q4::ForwardWork forward;
    forward.sample = q4::SampleKind::FirstToken;
    forward.rows.resize(batch);
    for (std::uint32_t b = 0; b < batch; ++b) {
        auto& row      = forward.rows[b];
        row.member     = {{b + 1, 1}, {{b}, 1}};
        row.states     = {{0, {b * 512, b * 512 + 256}}, {1, {b * 1024, b * 1024 + 512}}};
        row.main_table = {0, b, 1};
    }
    forward.rows[0].ids            = {1, 2, 3};
    forward.rows[0].rope_positions = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    forward.rows[0].sample = forward.rows[0].constrained = true;
    forward.rows[1].ids.assign(8, 80);
    forward.rows[2].sample        = true;
    forward.rows[2].main_frontier = 9;
    forward.rows[3].ids           = {11};
    forward.prefetch =
        q4::PlePrefetch{forward.rows[1].member, 8, {80, 80}, std::vector<TokenId>(chunk, 81)};
    forward.need_speculative_context = false;
    q4::Work work{{}, forward};
    q4::plan_work_batch(work, *spec.batches);
    spec.validate(work, rt::FrameKind::Compute);
    ExecutionCounters counters;
    counters.observe({q4::ExecutionTypes::describe_work(work), {}, {}});
    require(counters.units == 1 && counters.rows == batch && counters.input_tokens == chunk &&
                counters.scheduled_positions == chunk,
            "prefill counters lost the packed row or token count");

    const rt::DecisionRequest request{.vocabulary = spec.public_tokens, .rows = {{0, {}}}};
    rt::DecisionInput input{.rows = {{0, 1, 0, 1, 0, std::vector<std::uint32_t>(9, ~0U)}}};
    spec.validate(work, request, input);
    spec.validate(work, request, rt::DecisionInput{.rows = {{0, 1, 0, 0, 0, {}}}});
    spec.validate(work, request,
                  rt::DecisionInput{.rows = {{0, 1, 0, 1, 7, std::vector<std::uint32_t>(9, ~0U)}}});
    auto result = q4::ComputeResult{
        {{.processed = 3, .tokens = {5}}, {.processed = 8}, {.tokens = {6}}, {.processed = 1}}};
    q4::Commit commit;
    for (const auto& row : forward.rows) commit.rows.push_back({row.member, row.states});
    commit.rows[0].accepted = 1;
    commit.rows[1].accepted = 8;
    commit.rows[2].accepted = 1;
    commit.rows[3].terminal = commit.rows[3].cancelled = true;
    spec.validate(work, result, commit);
#if NINFER_ENABLE_DISTRIBUTED
    for (auto rank : {0U, 1U}) {
        q4::VisionInputBindings vision;
        distributed::wire::Encoder work_out, commit_out;
        q4::encode_work(work_out, work, vision, rank);
        q4::encode_commit(commit_out, commit, rank);
        const auto work_bytes   = std::move(work_out).take();
        const auto commit_bytes = std::move(commit_out).take();
        const auto capacity     = spec.payload_capacity(2);
        require(work_bytes.size() <= capacity.compute_work &&
                    commit_bytes.size() <= capacity.commit,
                "packed prefill exceeded its wire reservation");
        distributed::wire::Decoder work_in(work_bytes), commit_in(commit_bytes);
        const auto decoded = q4::decode_work(work_in, vision);
        const auto adopted = q4::decode_commit(commit_in);
        work_in.finish();
        commit_in.finish();
        spec.validate(decoded, rt::FrameKind::Compute);
        spec.validate(decoded, request, input);
        spec.validate(decoded, result, adopted);
        const auto& op = std::get<q4::ForwardWork>(decoded.operation);
        require(!op.need_speculative_context,
                "wire lost need_speculative_context=false flag");
        require(op.prefetch && op.prefetch->member.sequence == forward.rows[1].member.sequence &&
                    op.prefetch->ids == forward.prefetch->ids,
                "wire lost the nonprimary prefetch");
        for (std::size_t b = 0; b < op.rows.size(); ++b) {
            const auto& before = forward.rows[b];
            const auto& after  = op.rows[b];
            require(after.ids == before.ids && after.rope_positions == before.rope_positions &&
                        after.sample == before.sample && after.constrained == before.constrained &&
                        after.states.at(rank).source == before.states.at(rank).source,
                    "wire changed a packed row");
        }
    }
#endif
    const auto reject_work = [&](auto mutate, const char* message) {
        auto invalid = work;
        mutate(std::get<q4::ForwardWork>(invalid.operation));
        rejects<std::invalid_argument>([&] { spec.validate(invalid, rt::FrameKind::Compute); },
                                       message);
    };
    reject_work([](auto& w) { w.rows[1].ids.push_back(0); }, "accepted excess packed tokens");
    reject_work([](auto& w) { w.rows[1].constrained = true; }, "masked an unsampled row");
    reject_work([](auto& w) { w.rows[2].main_frontier = 0; }, "sampled an empty root");
    reject_work([](auto& w) { w.rows[2].sample = false; }, "accepted an unsampled empty row");
    reject_work([](auto& w) { w.sample = q4::SampleKind::None; }, "lost its sample purpose");
    reject_work([](auto& w) { w.prefetch->frontier++; }, "accepted a mismatched prefetch frontier");
    reject_work([](auto& w) { w.rows[1].states[1].source = w.rows[0].states[1].destination; },
                "accepted a cross-row read after write");
    reject_work([](auto& w) { w.rows[1].states[1].destination = w.rows[0].states[1].source; },
                "accepted a cross-row write after read");
    reject_work([](auto& w) { w.rows[1].states[1].destination = w.rows[0].states[1].destination; },
                "accepted a cross-row double write");
    input.rows[0].member = 1;
    rejects<std::invalid_argument>([&] { spec.validate(work, request, input); },
                                   "accepted a mask for an unsampled member");
    auto bad_commit             = commit;
    bad_commit.rows[1].accepted = 3;
    rejects<std::invalid_argument>([&] { spec.validate(work, result, bad_commit); },
                                   "accepted a partial unsampled row");
    result.rows[1].tokens = {13};
    rejects<std::invalid_argument>([&] { spec.validate(work, result, commit); },
                                   "accepted generated output on an unsampled row");
    auto hits       = work;
    auto& operation = std::get<q4::ForwardWork>(hits.operation);
    operation.prefetch.reset();
    for (auto& row : operation.rows) {
        row.ids.clear();
        row.rope_positions.clear();
        row.states        = {{0, {0, 0}}, {1, {0, 0}}};
        row.main_frontier = 9;
        row.sample        = true;
    }
    spec.validate(hits, rt::FrameKind::Compute);
}

// Drive the production Session through result, commit and retirement without device weights.
class Executor final : public rt::Executor<q4::ExecutionTypes> {
public:
    explicit Executor(q4::WorkContract contract, std::chrono::milliseconds prefill_delay = {})
        : rt::Executor<q4::ExecutionTypes>(batch), contract_(std::move(contract)),
          prefill_delay_(prefill_delay) {}

    void bind_to_current_thread() override {}

    rt::SessionEpoch epoch() const noexcept override { return {1}; }

    rt::ExecutionCapacity capacity() const noexcept override { return {1, 1}; }

    std::optional<rt::ExecutionReservation> try_reserve(rt::FrameKind kind) override {
        return frames_.try_reserve(kind);
    }

    rt::ExecutionTicket submit(rt::ExecutionReservation reservation, q4::Work work) override {
        contract_.validate(work, reservation.frame().kind);
        const rt::ExecutionTicket ticket{epoch(), ++command_,
                                         frames_.accept(std::move(reservation))};
        if (std::holds_alternative<q4::ContextWork>(work.operation)) {
            last_context_actions = work.actions;
            events_.emplace_back(rt::ResultReady<q4::ExecutionTypes>{ticket, q4::ContextResult{}});
            retire(ticket);
        } else {
            const auto* fwd = std::get_if<q4::ForwardWork>(&work.operation);
            if (prefill_delay_.count() > 0 && fwd && fwd->kind == q4::ForwardKind::Prefill) {
                std::this_thread::sleep_for(prefill_delay_);
            }
            work_ = std::move(work);
            result_.rows.clear();
            const auto* forward = std::get_if<q4::ForwardWork>(&work_.operation);
            hidden_layers       = forward && forward->readout ? forward->readout->hidden_layers
                                                              : std::vector<std::int32_t>{};
            for (const auto& row : q4::work_rows(work_)) {
                auto& output     = result_.rows.emplace_back();
                output.processed = row.ids.size();
                if (row.sample || (forward && forward->sample == q4::SampleKind::NextToken)) {
                    const auto sampled = static_cast<TokenId>(10 + result_.rows.size());
                    output.tokens      = {sampled};
                    if (row.logprobs.enabled) {
                        TokenLogprobs dist;
                        dist.sampled = {.token = sampled, .logprob = -0.25F, .raw_logprob = -0.25F};
                        output.logprobs.push_back(std::move(dist));
                    }
                }
                if (hidden_layers.empty()) continue;
                output.prompt_hidden_size = hidden_width;
                for (std::uint32_t t = 0; t < output.processed; ++t)
                    for (std::uint32_t k = 0; k < hidden_layers.size(); ++k)
                        for (std::uint32_t j = 0; j < hidden_width; ++j)
                            output.prompt_hidden_rows.push_back(
                                hidden_word(row.main_frontier + t, k, j));
            }
            events_.emplace_back(rt::ResultReady<q4::ExecutionTypes>{
                ticket, result_, {q4::ExecutionTypes::describe_work(work_), {}, {}}});
        }
        return ticket;
    }

    void supply(rt::ExecutionTicket, rt::DecisionInput) override {
        throw std::logic_error("unexpected decision in the Session fixture");
    }

    rt::CommitReceipt commit(rt::ExecutionTicket ticket, q4::Commit value) override {
        contract_.validate_commit(work_, result_.rows, value);
        committed = std::move(value.rows);
        retire(ticket);
        return {ticket, {command_}};
    }

    void discard(rt::ExecutionTicket ticket) override { retire(ticket); }

    std::optional<rt::ExecutionEvent<q4::ExecutionTypes>> poll() override {
        if (events_.empty()) return {};
        auto event = std::move(events_.front());
        events_.pop_front();
        if (auto* retired = std::get_if<rt::DeviceRetired>(&event))
            frames_.retire(retired->ticket.frame);
        return event;
    }

    void flush() override {}

    void drain() override {
        events_.clear();
        frames_.retire_submitted();
    }

    void fail(std::string) override { failed_ = true; }

    bool failed() const noexcept override { return failed_; }

    bool has_pending_work() const noexcept override { return frames_.in_flight(); }

    void measure(rt::MeasurementCommand) override {}

    void observe_in_flight(std::vector<ExecutionProgress>&) const override {}

    // The rows a capturing Program would return: one word per position, tap slot and column.
    static constexpr std::uint32_t hidden_width = 3;
    static std::uint16_t hidden_word(std::uint32_t position, std::uint32_t slot,
                                     std::uint32_t column) {
        return static_cast<std::uint16_t>(position * 64 + slot * 8 + column);
    }

    std::vector<q4::CommitRow> committed;
    std::vector<std::int32_t> hidden_layers;
    q4::ContextActions last_context_actions;

private:
    void retire(rt::ExecutionTicket ticket) {
        events_.emplace_back(rt::DeviceRetired{ticket, {++command_}, {}});
    }

    q4::WorkContract contract_;
    q4::Work work_;
    q4::ComputeResult result_;
    rt::ExecutionPool frames_{{1, 1}};
    std::deque<rt::ExecutionEvent<q4::ExecutionTypes>> events_;
    std::uint64_t command_ = 0;
    bool failed_           = false;
    std::chrono::milliseconds prefill_delay_{};
};

template <class Event>
Event next(q4::Session& session) {
    for (int i = 0; i < 32; ++i)
        if (auto event = session.poll())
            if (auto* result = std::get_if<Event>(&event->result)) return std::move(*result);
    throw std::runtime_error("prefill Session event did not arrive");
}

void mixed_session(const std::shared_ptr<const q4::ModelDefinition>& definition) {
    const auto spec = contract();
    q4::SessionPlan plan{spec.shape, spec.batches};
    plan.context = {.ranks                 = {{0, 1 << 20, 0}},
                    .state                 = {32, {{0, {{0, 256, 256}}}}},
                    .pools                 = {{.pool_id       = 0,
                                               .logical_pages = 64,
                                               .histories     = 32,
                                               .page_capacity = 2,
                                               .table_rows    = batch,
                                               .parts         = {{0, {512, 256}}}}},
                    .metadata_budget_bytes = 4 << 20};
    Executor executor(spec);
    q4::Session session(q4::prepare_session(definition, std::move(plan)), executor);
    const auto bind = [&](std::uint32_t lane, std::uint32_t count, bool capture = false,
                          bool allow_packed = true, bool logprobs_enabled = false) {
        models::qwen::PreparedPromptData prompt;
        prompt.token_ids.assign(count, static_cast<TokenId>(lane));
        prompt.token_types.resize(count);
        prompt.positions.resize(3 * count);
        for (std::uint32_t axis = 0; axis < 3; ++axis)
            std::iota(prompt.positions.begin() + axis * count,
                      prompt.positions.begin() + (axis + 1) * count, 0);
        rt::ResolvedExecutionOptions opts{.requested_output_tokens = 4,
                                          .allow_prefix_reuse      = capture,
                                          .allow_packed_prefill    = allow_packed};
        opts.logprobs.enabled = logprobs_enabled;
        auto base = session.plan_request(models::qwen::FrontendTestAccess::from_data(std::move(prompt)),
                                         opts);
        const auto source = session.inspect_source(base, {});
        require(source && session.start_binding(base, {lane}, *source, nullptr,
                                                q4::ExecutionUnitKind::Prefill, count),
                "could not reserve a prefill binding");
        auto progress = next<q4::ContextProgress>(session);
        require(progress.published && progress.sequence, "prefill binding was not published");
        return *progress.sequence;
    };
    // Default requests (allow_packed_prefill=false) stay exclusive to preserve Chat width
    // invariance; opt-in packed requests with generated-token logprobs are packable.
    const auto chat_solo = bind(0, 3, false, false, false);
    require(session.prefill_candidate(chat_solo).exclusive,
            "default non-packed request escaped exclusivity");
    require(session.abort(chat_solo).status == rt::ConsumeStatus::Consumed,
            "could not release default exclusivity probe");

    const std::array members{bind(0, 2, false, true, true), bind(1, 9, false, true, false),
                             bind(2, 6, true, true, true), bind(3, 8, false, true, false)};
    require(!session.prefill_candidate(members[0]).exclusive &&
                !session.prefill_candidate(members[2]).exclusive,
            "opt-in packed logprobs request was marked exclusive");
    const q4::ExecutionUnit boundary{members[2], q4::ExecutionUnitKind::Prefill, 6};
    require(bool(session.reserve_units({&boundary, 1})),
            "could not reserve the checkpoint-boundary prefill");
    const auto capture = session.prepare_capture(members[2]);
    require(capture && capture->reserved, "could not prepare the input capture");
    require(session.start_prefill(members[2]).has_value(), "could not start the boundary prefill");
    auto initial = next<q4::PrefillProgress>(session);
    require(initial.rows[0].capture_ready && !initial.pending,
            "checkpoint boundary sampled before its capture");
    session.skip_capture(members[2]);
    require(session.prefill_candidate(members[2]).zero_token_sample, "expected a zero-token hit");

    const std::array grants{rt::PrefillGrant{2}, rt::PrefillGrant{3}, rt::PrefillGrant{0},
                            rt::PrefillGrant{4}};
    std::array<q4::ExecutionUnit, batch> units;
    for (std::size_t b = 0; b < batch; ++b)
        units[b] = {members[b], q4::ExecutionUnitKind::Prefill, grants[b].max_tokens};
    // Opt-in packed prefill admits up to max_concurrency sequences per step; default Chat
    // requests stay exclusive via prefill_candidate().
    require(session.prefill_budget_policy().max_sequences_per_step == batch,
            "the prefill policy did not admit max_concurrency sequences per step");
    require(session.reserve_units(units) && session.start_prefill(members, grants),
            "mixed prefill could not start all members");
    auto progress = next<q4::PrefillProgress>(session);
    require(progress.pending && progress.rows.size() == batch, "mixed prefill omitted its result");
    auto& pending = *progress.pending;
    require(pending.row_stride() == 1 &&
                std::ranges::equal(pending.row_counts(), std::array{1, 0, 1, 0}) &&
                std::ranges::equal(pending.tokens(), std::array<TokenId, batch>{11, 0, 13, 0}),
            "mixed prefill changed sampled membership");
    for (std::size_t b = 0; b < batch; ++b)
        require(progress.rows[b].processed_prompt_tokens == grants[b].max_tokens &&
                    progress.rows[b].complete == pending.row_sampled(b),
                "mixed prefill changed a row extent");
    const std::array decisions{rt::CommitDecision{.accepted_tokens = 1}, rt::CommitDecision{},
                               rt::CommitDecision{.accepted_tokens = 1, .terminal = true},
                               rt::CommitDecision{.terminal = true, .cancelled = true}};
    const auto committed = session.commit(std::move(pending), decisions);
    require(committed.rows[0].disposition == rt::CommitDisposition::Active &&
                committed.rows[1].disposition == rt::CommitDisposition::Active &&
                committed.rows[2].disposition == rt::CommitDisposition::Finishable &&
                committed.rows[3].disposition == rt::CommitDisposition::CancelledReleased &&
                executor.committed[0].accepted == 1 && executor.committed[1].accepted == 3 &&
                executor.committed[2].accepted == 1 && executor.committed[3].accepted == 0,
            "mixed commit confused generated, processed and cancelled tokens");
    (void)next<rt::ExecutionComplete>(session);
    require(session.prefill_candidate(members[1]).remaining_tokens == 6 &&
                session.decode_frontier(members[0]) == 2 &&
                session.finish(members[2]).status == rt::ConsumeStatus::Consumed &&
                session.abort(members[3]).status == rt::ConsumeStatus::InvariantMismatch,
            "mixed commit lost a frontier or left a cancelled request resident");
}

// Fork: the discovered-prefix admission gate reads the Sequence's next capture point. An
// intermediate point that the Sequence inserts ahead of an Engine-discovered shared prefix
// carries no discovery evidence, and the discovered prefix keeps its own once it is next.
void discovered_prefix_gate_follows_inserted_points(
    const std::shared_ptr<const q4::ModelDefinition>& definition) {
    constexpr std::uint32_t prompt_tokens = 40, discovered = 24;
    const auto spec = contract();
    q4::SessionPlan plan{spec.shape, spec.batches};
    plan.checkpoint_interval = 8;
    plan.context             = {.ranks                 = {{0, 1 << 20, 0}},
                                .state                 = {32, {{0, {{0, 256, 256}}}}},
                                .pools                 = {{.pool_id       = 0,
                                                           .logical_pages = 64,
                                                           .histories     = 32,
                                                           .page_capacity = 2,
                                                           .table_rows    = batch,
                                                           .parts         = {{0, {512, 256}}}}},
                                .metadata_budget_bytes = 4 << 20};
    Executor executor(spec);
    q4::Session session(q4::prepare_session(definition, std::move(plan)), executor);

    models::qwen::PreparedPromptData prompt;
    prompt.token_ids.assign(prompt_tokens, 7);
    prompt.token_types.resize(prompt_tokens);
    prompt.positions.resize(3 * prompt_tokens);
    for (std::uint32_t axis = 0; axis < 3; ++axis)
        std::iota(prompt.positions.begin() + axis * prompt_tokens,
                  prompt.positions.begin() + (axis + 1) * prompt_tokens, 0);
    prompt.context_cache.opportunities.push_back(
        {.kind     = PromptCacheMarkerKind::SharedStablePrefix,
         .evidence = SharedCandidateEvidence::EngineStructural,
         .frontier = discovered});
    const auto base =
        session.plan_request(models::qwen::FrontendTestAccess::from_data(std::move(prompt)),
                             {.requested_output_tokens = 4, .allow_prefix_reuse = true});
    const auto source = session.inspect_source(base, {});
    require(source && session.start_binding(base, {0}, *source, nullptr,
                                            q4::ExecutionUnitKind::Prefill, chunk),
            "could not reserve the discovered-prefix binding");
    auto bound = next<q4::ContextProgress>(session);
    require(bound.published && bound.sequence, "discovered-prefix binding was not published");
    const auto member = *bound.sequence;

    // The first window ends 12 tokens short of the discovered prefix, so the Sequence inserts
    // an intermediate point there ahead of the request's own capture points.
    const q4::ExecutionUnit window{member, q4::ExecutionUnitKind::Prefill, chunk};
    require(bool(session.reserve_units({&window, 1})), "could not reserve the first window");
    const auto intermediate = session.prepare_capture(member);
    require(intermediate && intermediate->frontier == chunk &&
                intermediate->origin == rt::CheckpointOrigin::Intermediate &&
                intermediate->evidence == SharedCandidateEvidence::None,
            "the first window did not prepare an intermediate capture");
    require(session.capture_is_shared(member) && !session.capture_is_discovered_prefix(member),
            "an inserted intermediate point was gated as a discovered shared prefix");
    session.skip_capture(member);
    require(session.start_prefill(member).has_value(), "could not start the first window");
    (void)next<rt::ExecutionComplete>(session);

    require(bool(session.reserve_units({&window, 1})), "could not reserve the second window");
    const auto prefix = session.prepare_capture(member);
    require(prefix && prefix->frontier == discovered &&
                prefix->evidence == SharedCandidateEvidence::EngineStructural,
            "the second window did not prepare the discovered prefix");
    require(session.capture_is_discovered_prefix(member),
            "a discovered shared prefix after an inserted point escaped the admission gate");
    session.skip_capture(member);
    require(session.abort(member).status == rt::ConsumeStatus::Consumed,
            "the discovered-prefix request did not release");
}
// Fork: a hidden-state request prefills alone and without reuse, each window's Work names the
// taps, and the Session returns the windows' rows as one token-major sequence.
void hidden_capture_accumulates_windows(
    const std::shared_ptr<const q4::ModelDefinition>& definition) {
    constexpr std::uint32_t prompt_tokens = 30;
    const std::vector<std::int32_t> taps{kHiddenStateTapEmbedding, 0};
    const auto spec = contract();
    q4::SessionPlan plan{spec.shape, spec.batches};
    plan.context = {.ranks                 = {{0, 1 << 20, 0}},
                    .state                 = {32, {{0, {{0, 256, 256}}}}},
                    .pools                 = {{.pool_id       = 0,
                                               .logical_pages = 64,
                                               .histories     = 32,
                                               .page_capacity = 2,
                                               .table_rows    = batch,
                                               .parts         = {{0, {512, 256}}}}},
                    .metadata_budget_bytes = 4 << 20};
    Executor executor(spec);
    q4::Session session(q4::prepare_session(definition, std::move(plan)), executor);
    const auto prompt = [&] {
        models::qwen::PreparedPromptData data;
        data.token_ids.resize(prompt_tokens);
        std::iota(data.token_ids.begin(), data.token_ids.end(), 40);
        data.token_types.resize(prompt_tokens);
        data.positions.resize(3 * prompt_tokens);
        for (std::uint32_t axis = 0; axis < 3; ++axis)
            std::iota(data.positions.begin() + axis * prompt_tokens,
                      data.positions.begin() + (axis + 1) * prompt_tokens, 0);
        return models::qwen::FrontendTestAccess::from_data(std::move(data));
    };
    const auto refused = [&](std::vector<std::int32_t> layers, bool capture = true) {
        try {
            (void)session.plan_request(prompt(), {.requested_output_tokens      = 4,
                                                  .capture_prompt_hidden_states = capture,
                                                  .hidden_states_layers = std::move(layers)});
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    // The fixture has one block: the final output cannot share a frame with a residual tap.
    require(session.prompt_hidden_layer_count() == 1 && refused({0, kHiddenStateTapFinalNorm}) &&
                refused({1}) && refused({-3}) && refused({0}, false) &&
                refused(std::vector<std::int32_t>(kMaximumHiddenStateTapLayers + 1, 0)),
            "an unsupported hidden-state layer list was planned");
    const auto plan_capture = [&](bool reuse) {
        return session.plan_request(prompt(), {.requested_output_tokens      = 4,
                                               .allow_prefix_reuse           = reuse,
                                               .capture_prompt_hidden_states = true,
                                               .hidden_states_layers         = taps});
    };
    // Every prompt token is read, so even a caller that allows reuse skips no prefix.
    const auto reusing = plan_capture(true);
    for (std::uint32_t frontier = 1; frontier <= prompt_tokens; ++frontier)
        require(!reusing.prefix_key(frontier), "a hidden-state request offered a reusable prefix");
    const auto base = plan_capture(false);
    const auto source = session.inspect_source(base, {});
    require(source && session.start_binding(base, {0}, *source, nullptr,
                                            q4::ExecutionUnitKind::Prefill, chunk),
            "could not reserve the hidden-state binding");
    auto bound = next<q4::ContextProgress>(session);
    require(bound.published && bound.sequence, "hidden-state binding was not published");
    const auto member = *bound.sequence;
    require(session.prefill_candidate(member).exclusive,
            "a hidden-state request may share its prefill");

    const q4::ExecutionUnit window{member, q4::ExecutionUnitKind::Prefill, chunk};
    const auto expected = [&](std::uint32_t tokens) {
        std::vector<std::uint16_t> rows;
        for (std::uint32_t t = 0; t < tokens; ++t)
            for (std::uint32_t k = 0; k < taps.size(); ++k)
                for (std::uint32_t j = 0; j < Executor::hidden_width; ++j)
                    rows.push_back(Executor::hidden_word(t, k, j));
        return rows;
    };
    for (const std::uint32_t frontier : {chunk, 2 * chunk}) {
        require(bool(session.reserve_units({&window, 1})) &&
                    session.start_prefill(member).has_value(),
                "could not start a hidden-state window");
        const auto step = next<q4::PrefillProgress>(session);
        require(!step.pending && step.rows.size() == 1 && !step.rows[0].complete &&
                    step.rows[0].processed_prompt_tokens == chunk,
                "a hidden-state window sampled before the prompt end");
        require(executor.hidden_layers == taps &&
                    std::ranges::equal(session.prompt_hidden_rows(0), expected(frontier)),
                "a hidden-state window lost its taps or rows");
    }
    require(bool(session.reserve_units({&window, 1})) && session.start_prefill(member).has_value(),
            "could not start the sampling hidden-state window");
    auto progress = next<q4::PrefillProgress>(session);
    require(progress.pending && progress.rows.size() == 1 && progress.rows[0].complete,
            "the last hidden-state window did not sample");
    const std::array decisions{rt::CommitDecision{.accepted_tokens = 1}};
    (void)session.commit(std::move(*progress.pending), decisions);
    (void)next<rt::ExecutionComplete>(session);
    const auto ids = session.prompt_token_ids(0);
    require(session.prompt_hidden_size(0) == Executor::hidden_width && ids.size() == prompt_tokens &&
                ids.front() == 40 && ids.back() == 40 + prompt_tokens - 1 &&
                session.prompt_token_types(0).size() == prompt_tokens &&
                session.take_prompt_hidden_rows(0) == expected(prompt_tokens) &&
                session.prompt_hidden_rows(0).empty(),
            "the hidden-state request did not return every prompt token once");
    require(session.abort(member).status == rt::ConsumeStatus::Consumed,
            "the hidden-state request did not release");
}

void dflash2_kv_copied_on_fork_and_device_capture(
    const std::shared_ptr<const q4::ModelDefinition>& definition) {
    constexpr std::size_t state_bytes = 256;
    constexpr LayoutRegion dflash2_region{128, 64, 64};

    const auto state_copies = [](const q4::ContextActions& actions) {
        std::vector<models::context::RecordCopy> out;
        if (const auto it = actions.find(0); it != actions.end())
            for (const auto& op : it->second.operations)
                if (const auto* copy = std::get_if<models::context::RecordCopy>(&op);
                    copy && copy->image_count != 0)
                    out.push_back(*copy);
        return out;
    };

    const auto make_prompt = [](std::uint32_t count) {
        models::qwen::PreparedPromptData data;
        data.token_ids.assign(count, 42);
        data.token_types.resize(count);
        data.positions.resize(3 * count);
        for (std::uint32_t axis = 0; axis < 3; ++axis)
            std::iota(data.positions.begin() + axis * count,
                      data.positions.begin() + (axis + 1) * count, 0);
        return models::qwen::FrontendTestAccess::from_data(std::move(data));
    };

    const auto run_case = [&](std::optional<LayoutRegion> region, bool with_host) {
        const auto spec = contract();
        q4::SessionPlan plan{spec.shape, spec.batches};
        plan.dflash2_kv = region;
        plan.context    = {.ranks = {{0, 1 << 20, with_host ? (1ULL << 20) : 0ULL}},
                           .state = {32, {{0, {{0, state_bytes, state_bytes}}}}},
                           .pools = {{.pool_id       = 0,
                                      .logical_pages = 64,
                                      .histories     = 32,
                                      .page_capacity = 2,
                                      .table_rows    = batch,
                                      .parts         = {{0, {512, 256}}}}},
                           .metadata_budget_bytes = 16 << 20};
        Executor executor(spec);
        q4::Session session(q4::prepare_session(definition, std::move(plan)), executor);

        // 1. Root binding clears state and emits no state copy.
        const auto base0 = session.plan_request(
            make_prompt(8), {.requested_output_tokens = 4, .allow_prefix_reuse = true});
        const auto src0 = session.inspect_source(base0, {});
        require(src0 && session.start_binding(base0, {0}, *src0, nullptr,
                                              q4::ExecutionUnitKind::Prefill, 8),
                "could not bind root sequence for dflash2_kv test");
        auto bound0 = next<q4::ContextProgress>(session);
        require(bound0.published && bound0.sequence, "root sequence binding was not published");
        require(state_copies(executor.last_context_actions).empty(),
                "root binding unexpectedly copied state");
        const auto seq0 = *bound0.sequence;

        // 2. Device-only Capture must copy dflash2_kv from source to write_destination.
        const q4::ExecutionUnit unit0{seq0, q4::ExecutionUnitKind::Prefill, 8};
        require(bool(session.reserve_units({&unit0, 1})), "could not reserve prefill unit");
        const auto cap0 = session.prepare_capture(seq0, {}, rt::CaptureStorage::Device);
        require(cap0 && cap0->reserved, "could not reserve device capture");
        require(session.start_prefill(seq0).has_value(), "could not start prefill before capture");
        const auto pf0 = next<q4::PrefillProgress>(session);
        require(pf0.rows[0].capture_ready && !pf0.pending, "prefill did not stop at capture");
        require(session.start_capture(seq0) == rt::ContextStart::Started,
                "could not start device capture");
        const auto cap0_done = next<q4::ContextProgress>(session);
        require(cap0_done.published && !cap0_done.captured_checkpoints.empty(),
                "device capture did not publish checkpoint");
        const auto cap0_copies = state_copies(executor.last_context_actions);
        if (region) {
            require(cap0_copies.size() == 1 &&
                        cap0_copies[0].source.memory == models::context::ContextMemory::Device &&
                        cap0_copies[0].destination.memory ==
                            models::context::ContextMemory::Device &&
                        cap0_copies[0].source.bytes == region->bytes &&
                        cap0_copies[0].destination.bytes == region->bytes &&
                        static_cast<std::size_t>(cap0_copies[0].source.offset) % state_bytes ==
                            region->offset &&
                        static_cast<std::size_t>(cap0_copies[0].destination.offset) % state_bytes ==
                            region->offset &&
                        cap0_copies[0].source.offset != cap0_copies[0].destination.offset,
                    "device capture did not schedule exact dflash2_kv D2D copy");
        } else {
            require(cap0_copies.empty(), "non-dflash2 device capture unexpectedly copied state");
        }

        // 3. Fork binding from the device checkpoint must copy dflash2_kv from source to destination.
        const auto cp0   = cap0_done.captured_checkpoints.front();
        const auto base1 = session.plan_request(
            make_prompt(12), {.requested_output_tokens = 4, .allow_prefix_reuse = true});
        const auto src1 = session.inspect_source(base1, cp0, /*consume=*/false);
        require(src1 && session.start_binding(base1, {1}, *src1, nullptr,
                                              q4::ExecutionUnitKind::Prefill, 4),
                "could not start fork binding");
        const auto bound1 = next<q4::ContextProgress>(session);
        require(bound1.published && bound1.sequence && bound1.operations.state_forks == 1,
                "fork binding did not publish a state fork");
        const auto fork_copies = state_copies(executor.last_context_actions);
        if (region) {
            require(fork_copies.size() == 1 &&
                        fork_copies[0].source.memory == models::context::ContextMemory::Device &&
                        fork_copies[0].destination.memory ==
                            models::context::ContextMemory::Device &&
                        fork_copies[0].source.bytes == region->bytes &&
                        fork_copies[0].destination.bytes == region->bytes &&
                        static_cast<std::size_t>(fork_copies[0].source.offset) % state_bytes ==
                            region->offset &&
                        static_cast<std::size_t>(fork_copies[0].destination.offset) % state_bytes ==
                            region->offset &&
                        fork_copies[0].source.offset != fork_copies[0].destination.offset,
                    "fork binding did not schedule exact dflash2_kv D2D copy");
        } else {
            require(fork_copies.empty(), "non-dflash2 fork binding unexpectedly copied state");
        }
        const auto seq1 = *bound1.sequence;

        // 4. Host-backed Capture copies the full image D2H and must NOT emit an extra D2D copy.
        if (with_host) {
            const q4::ExecutionUnit unit1{seq1, q4::ExecutionUnitKind::Prefill, 4};
            require(bool(session.reserve_units({&unit1, 1})),
                    "could not reserve forked prefill unit");
            const auto cap1 = session.prepare_capture(seq1, {}, rt::CaptureStorage::Host);
            require(cap1 && cap1->reserved, "could not reserve host capture");
            require(session.start_prefill(seq1).has_value(),
                    "could not start forked prefill before host capture");
            const auto pf1 = next<q4::PrefillProgress>(session);
            require(pf1.rows[0].capture_ready && !pf1.pending,
                    "forked prefill did not stop at host capture");
            require(session.start_capture(seq1) == rt::ContextStart::Started,
                    "could not start host capture");
            const auto cap1_done = next<q4::ContextProgress>(session);
            require(cap1_done.published && !cap1_done.captured_checkpoints.empty(),
                    "host capture did not publish checkpoint");
            const auto host_copies = state_copies(executor.last_context_actions);
            require(host_copies.size() == 1 &&
                        host_copies[0].source.memory == models::context::ContextMemory::Device &&
                        host_copies[0].destination.memory ==
                            models::context::ContextMemory::Host &&
                        host_copies[0].source.bytes == state_bytes &&
                        host_copies[0].destination.bytes == state_bytes,
                    "host capture did not perform sole full-image D2H copy");
        }

        require(session.abort(seq1).status == rt::ConsumeStatus::Consumed &&
                    session.abort(seq0).status == rt::ConsumeStatus::Consumed,
                "could not release dflash2_kv test sequences");
    };

    run_case(dflash2_region, true);
    run_case(std::nullopt, false);
}

struct StubOutputSession {
    [[nodiscard]] rt::OutputDecision preview_model(std::span<const TokenId> tokens,
                                                   std::uint32_t total_budget_remaining,
                                                   FinishReason limit_reason) const {
        const auto accepted =
            static_cast<std::uint32_t>(std::min<std::size_t>(tokens.size(), total_budget_remaining));
        const bool done = accepted >= total_budget_remaining;
        return {.accepted_tokens = accepted,
                .finish_reason   = done ? limit_reason : FinishReason::None};
    }
    [[nodiscard]] std::uint32_t model_token_budget_remaining(std::uint32_t rem) const noexcept {
        return rem;
    }
    [[nodiscard]] std::span<const TokenId> pending_control_tokens() const noexcept { return {}; }
    [[nodiscard]] rt::OutputDecision preview_control(std::span<const TokenId>,
                                                     std::uint32_t) const {
        return {};
    }
    void validate_generation_capacity(std::uint32_t) const {}
    [[nodiscard]] rt::OutputDecision preview_terminal(FinishReason reason) const {
        return {.finish_reason = reason};
    }
    [[nodiscard]] models::frontend::PublishedOutput commit_preview() { return {}; }
    void discard_preview() {}
    [[nodiscard]] bool constrained() const noexcept { return false; }
    void observe_constraint(bool, double) noexcept {}
    void constraint_uploaded(std::size_t) noexcept {}
    [[nodiscard]] std::optional<ConstraintObservation> constraint_observation() const { return {}; }
    void grammar_masks(std::span<const TokenId>, rt::DecisionInput::Row&) {}
    [[nodiscard]] std::vector<GeneratedToolCall> take_tool_calls() noexcept { return {}; }
    [[nodiscard]] std::optional<models::frontend::ToolOutputError> output_error() const {
        return {};
    }
    [[nodiscard]] ToolCallParseDiagnostics tool_call_parse_diagnostics() const noexcept {
        return {};
    }
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept { return 0; }
    [[nodiscard]] ThinkingBudgetStats thinking_stats() const noexcept { return {}; }
    [[nodiscard]] std::optional<std::string> matched_stop_string() const { return {}; }
};

struct StubFrontend {
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view) const { return {1}; }
    [[nodiscard]] models::qwen::PreparedPrompt prepare_tokens(std::vector<TokenId> ids,
                                                              bool = true) const {
        models::qwen::PreparedPromptData data;
        data.token_ids = std::move(ids);
        data.token_types.assign(data.token_ids.size(), 0);
        data.positions.resize(3 * data.token_ids.size());
        return models::qwen::FrontendTestAccess::from_data(std::move(data));
    }
    [[nodiscard]] StubOutputSession
    make_output_session(const models::qwen::PreparedPrompt&, const StopPolicy&,
                        const OutputOptions&, const ThinkingControlOptions&,
                        const std::optional<OutputConstraint>&, const ToolChoice&) const {
        return {};
    }
};

struct StubContract : q4::RuntimeTypes {
    using Frontend      = StubFrontend;
    using OutputSession = StubOutputSession;
};

struct StubInstance {
    using ModelContract = StubContract;
    std::shared_ptr<const q4::ModelDefinition> definition;
    StubFrontend frontend;
    std::unique_ptr<rt::Executor<q4::ExecutionTypes>> executor;
    std::unique_ptr<q4::Session> session;

    ~StubInstance() {
        try {
            if (executor) {
                executor->bind_to_current_thread();
                executor->drain();
            }
        } catch (...) {}
        session.reset();
        executor.reset();
    }
};

struct CoreFixture {
    using Instance = StubInstance;
    using Core     = rt::EngineCore<Instance>;

    std::unique_ptr<Instance> instance;
    std::unique_ptr<Core> core;

    CoreFixture(const std::shared_ptr<const q4::ModelDefinition>& definition,
                std::uint32_t max_ctx, std::uint32_t prefill_chunk, std::size_t device_bytes,
                std::size_t host_bytes, std::chrono::milliseconds prefill_delay = {}) {
        q4::WorkContract spec{
            {.max_context     = max_ctx,
             .max_concurrency = batch,
             .prefill_chunk   = prefill_chunk,
             .draft_tokens    = 0,
             .kv_storage      = KvCacheStorage::BFloat16,
             .purpose         = EnginePurpose::Generation,
             .context_cache   = true},
            257,
            257,
            false,
            false,
            max_ctx,
            std::make_shared<const models::BatchExecutionPlan>(
                models::make_batch_execution_spec(batch, 1, false))};
        q4::SessionPlan plan{spec.shape, spec.batches};
        plan.checkpoint_interval = 8192;
        plan.context             = {.ranks                 = {{0, device_bytes, host_bytes}},
                                    .state                 = {256, {{0, {{0, 65536, 256}}}}},
                                    .pools                 = {{.pool_id       = 0,
                                                               .logical_pages = 8192,
                                                               .histories     = 256,
                                                               .page_capacity = max_ctx / 16,
                                                               .table_rows    = batch,
                                                               .parts         = {{0, {512, 64}}}}},
                                    .metadata_budget_bytes = 128ULL << 20};
        auto exec = std::make_unique<Executor>(spec, prefill_delay);
        auto prep = q4::prepare_session(definition, std::move(plan));
        instance  = std::make_unique<Instance>();
        instance->definition = definition;
        instance->executor   = std::move(exec);
        instance->session    = std::make_unique<q4::Session>(std::move(prep), *instance->executor);
        EngineOptions opts;
        opts.max_context          = max_ctx;
        opts.max_concurrency      = batch;
        opts.max_pending_requests = 32;
        opts.pending_timeout_ms   = 30000;
        opts.context_cache.enabled = true;
        core = std::make_unique<Core>(*instance, opts, rt::generic_context_machine_cost_model());
    }

    ~CoreFixture() {
        core.reset();
        instance.reset();
    }

    using Opportunity = decltype(models::frontend::PreparedContextCache::opportunities)::value_type;

    static models::qwen::PreparedPrompt
    make_prompt(const std::vector<TokenId>& ids, std::vector<Opportunity> opps = {},
                bool automatic_checkpoints = true) {
        models::qwen::PreparedPromptData data;
        data.token_ids = ids;
        data.token_types.assign(ids.size(), 0);
        data.positions.resize(3 * ids.size());
        for (std::size_t axis = 0; axis < 3; ++axis)
            std::iota(data.positions.begin() + static_cast<std::ptrdiff_t>(axis * ids.size()),
                      data.positions.begin() + static_cast<std::ptrdiff_t>((axis + 1) * ids.size()),
                      0);
        data.context_cache.automatic_checkpoints = automatic_checkpoints;
        data.context_cache.opportunities         = std::move(opps);
        return models::qwen::FrontendTestAccess::from_data(std::move(data));
    }

    Core::Submission submit_tokens(const std::vector<TokenId>& ids,
                                   std::vector<Opportunity> opps = {},
                                   bool automatic_checkpoints    = true,
                                   std::uint32_t max_tokens      = 2) {
        auto prompt  = make_prompt(ids, std::move(opps), automatic_checkpoints);
        auto summary = prompt.summary();
        rt::ResolvedRequestOptions opts;
        opts.execution.requested_output_tokens  = max_tokens;
        opts.execution.allow_prefix_reuse       = true;
        opts.execution.allow_prefix_publication = true;
        return core->submit(std::move(prompt), summary, 0.0, std::move(opts),
                            OutputConsumerMode::Aggregate, {});
    }

    GenerationResult run_tokens(const std::vector<TokenId>& ids,
                                std::vector<Opportunity> opps = {},
                                bool automatic_checkpoints    = true,
                                std::uint32_t max_tokens      = 2) {
        auto sub = submit_tokens(ids, std::move(opps), automatic_checkpoints, max_tokens);
        return sub.wait(nullptr, {});
    }
};

std::vector<TokenId> make_seq(std::uint32_t len, std::uint32_t seed) {
    std::vector<TokenId> out(len);
    for (std::uint32_t i = 0; i < len; ++i)
        out[i] = static_cast<TokenId>(1 + ((i * 13 + seed * 37) % 240));
    return out;
}

void intra_message_shared_prefix_discovery(const std::shared_ptr<const q4::ModelDefinition>& def) {
    CoreFixture fx(def, 1024, 128, 32ULL * 65536, 32ULL * 65536);
    const auto sys    = make_seq(16, 1);
    const auto shared = make_seq(256, 2);
    const auto build  = [&](std::uint32_t q_seed) {
        auto ids = sys;
        ids.insert(ids.end(), shared.begin(), shared.end());
        auto q = make_seq(32, q_seed);
        ids.insert(ids.end(), q.begin(), q.end());
        return ids;
    };
    const std::vector<CoreFixture::Opportunity> sys_only{
        {.kind     = PromptCacheMarkerKind::SharedStablePrefix,
         .evidence = SharedCandidateEvidence::EngineStructural,
         .frontier = 16}};

    // k=1 warms [sys(16) + shared(256) + Q1(32)].
    const auto r1 = fx.run_tokens(build(10), sys_only);
    require(r1.stats.reused_prompt_tokens == 0, "issue78: k=1 should miss cold");

    // k=2 with automatic_checkpoints=false must NOT inject the mid-user divergence frontier.
    const auto r2_explicit = fx.run_tokens(build(20), sys_only, /*automatic_checkpoints=*/false);
    require(r2_explicit.stats.reused_prompt_tokens == 16,
            "issue78: explicit-mode k=2 should reuse only sys(16)");
    const auto r3_explicit = fx.run_tokens(build(30), sys_only, /*automatic_checkpoints=*/false);
    require(r3_explicit.stats.reused_prompt_tokens == 16,
            "issue78: explicit-mode k=2 unexpectedly published divergence frontier");

    // k=2 with automatic_checkpoints=true discovers divergence frontier 272 and captures it.
    const auto r2 = fx.run_tokens(build(40), sys_only, /*automatic_checkpoints=*/true);
    require(r2.stats.reused_prompt_tokens == 16, "issue78: k=2 should bind from sys(16)");

    // k=3 now hits the auto-discovered intra-message shared prefix at 272!
    const auto r3 = fx.run_tokens(build(50), sys_only, /*automatic_checkpoints=*/true);
    require(r3.stats.reused_prompt_tokens == 272,
            "issue78: k=3 did not reuse the auto-discovered intra-message shared prefix (272)");
}

void one_hit_structural_admission_preserves_turn_chain(
    const std::shared_ptr<const q4::ModelDefinition>& def) {
    // Saturated pool: enough for ~10 checkpoints across Device+Host so fillers fill the cache.
    CoreFixture fx(def, 1024, 128, 8ULL * 65536, 8ULL * 65536);
    for (std::uint32_t i = 0; i < 16; ++i) {
        (void)fx.run_tokens(make_seq(112, 100 + i));
    }

    const auto sys = make_seq(320, 77);
    auto turn1     = sys;
    auto u1        = make_seq(16, 78);
    turn1.insert(turn1.end(), u1.begin(), u1.end());
    const std::vector<CoreFixture::Opportunity> turn1_opps{
        {.kind     = PromptCacheMarkerKind::SharedStablePrefix,
         .evidence = SharedCandidateEvidence::EngineStructural,
         .frontier = 320},
        {.kind     = PromptCacheMarkerKind::SharedStablePrefix,
         .evidence = SharedCandidateEvidence::DefaultAutomatic,
         .frontier = 334}};

    // Turn 1 captures BOTH sys(320) AND turn1 closure(334/336) despite full cache.
    const auto r1 = fx.run_tokens(turn1, turn1_opps);
    require(r1.stats.reused_prompt_tokens == 0, "issue79a: turn 1 should start cold");

    // Turn 2 extends Turn 1: must resume from Turn 1's closure (>= 334), not collapse to 320!
    auto turn2 = turn1;
    turn2.insert(turn2.end(), r1.generated_token_ids.begin(), r1.generated_token_ids.end());
    auto u2 = make_seq(16, 79);
    turn2.insert(turn2.end(), u2.begin(), u2.end());
    const auto r2 = fx.run_tokens(turn2, turn1_opps);
    require(r2.stats.reused_prompt_tokens >= 334,
            "issue79a: turn 2 collapsed to system prefix instead of resuming from turn 1 closure");

    // Independent client with SAME system prompt and DIFFERENT user message hits 320 on its
    // very first request (1-hit structural prefix admission, no 2nd cold miss).
    auto client_b = sys;
    auto ub       = make_seq(20, 80);
    client_b.insert(client_b.end(), ub.begin(), ub.end());
    const auto rb = fx.run_tokens(client_b,
                                  {{.kind     = PromptCacheMarkerKind::SharedStablePrefix,
                                    .evidence = SharedCandidateEvidence::EngineStructural,
                                    .frontier = 320}});
    require(rb.stats.reused_prompt_tokens == 320,
            "issue79a: independent client did not hit leading structural prefix after 1st request");
}

void single_flight_prefix_warming(const std::shared_ptr<const q4::ModelDefinition>& def) {
    // Case A: 4 concurrent cold requests sharing structural system(256) + 1 unrelated request.
    {
        CoreFixture fx(def, 1024, 64, 32ULL * 65536, 32ULL * 65536, std::chrono::milliseconds(15));
        const auto sys = make_seq(256, 300);
        const std::vector<CoreFixture::Opportunity> sys_opp{
            {.kind     = PromptCacheMarkerKind::SharedStablePrefix,
             .evidence = SharedCandidateEvidence::EngineStructural,
             .frontier = 256}};
        std::vector<CoreFixture::Core::Submission> subs;
        for (std::uint32_t k = 0; k < 4; ++k) {
            auto ids = sys;
            auto q   = make_seq(24, 310 + k);
            ids.insert(ids.end(), q.begin(), q.end());
            subs.push_back(fx.submit_tokens(ids, sys_opp));
        }
        auto unrelated_sub = fx.submit_tokens(make_seq(160, 400));

        std::uint32_t cold_count = 0, hit_count = 0;
        for (auto& sub : subs) {
            const auto res = sub.wait(nullptr, {});
            if (res.stats.reused_prompt_tokens == 0) ++cold_count;
            else if (res.stats.reused_prompt_tokens == 256) ++hit_count;
        }
        const auto unrelated = unrelated_sub.wait(nullptr, {});
        require(unrelated.stats.reused_prompt_tokens == 0, "issue79b: unrelated request failed");
        require(cold_count == 1 && hit_count == 3,
                "issue79b: concurrent system-prefix batch did not single-flight (expected 1 cold + 3 hits)");
    }

    // Case B: 4 concurrent cold requests sharing an unmarked intra-user prefix(256).
    {
        CoreFixture fx(def, 1024, 64, 32ULL * 65536, 32ULL * 65536, std::chrono::milliseconds(15));
        const auto shared = make_seq(256, 500);
        std::vector<CoreFixture::Core::Submission> subs;
        for (std::uint32_t k = 0; k < 4; ++k) {
            auto ids = shared;
            auto q   = make_seq(24, 510 + k);
            ids.insert(ids.end(), q.begin(), q.end());
            subs.push_back(fx.submit_tokens(ids));
        }
        std::uint32_t cold_count = 0, hit_count = 0;
        for (auto& sub : subs) {
            const auto res = sub.wait(nullptr, {});
            if (res.stats.reused_prompt_tokens == 0) ++cold_count;
            else if (res.stats.reused_prompt_tokens == 256) ++hit_count;
        }
        require(cold_count == 1 && hit_count == 3,
                "issue79b+78: concurrent unmarked shared-prefix batch did not warm on wave 1");
    }

    // Case C: Leader cancelled mid-prefill wakes follower cleanly with no deadlock.
    {
        CoreFixture fx(def, 1024, 64, 32ULL * 65536, 32ULL * 65536, std::chrono::milliseconds(25));
        const auto sys = make_seq(256, 600);
        const std::vector<CoreFixture::Opportunity> sys_opp{
            {.kind     = PromptCacheMarkerKind::SharedStablePrefix,
             .evidence = SharedCandidateEvidence::EngineStructural,
             .frontier = 256}};
        auto ids1 = sys;
        auto q1   = make_seq(24, 610);
        ids1.insert(ids1.end(), q1.begin(), q1.end());
        auto ids2 = sys;
        auto q2   = make_seq(24, 620);
        ids2.insert(ids2.end(), q2.begin(), q2.end());

        auto leader   = fx.submit_tokens(ids1, sys_opp);
        auto follower = fx.submit_tokens(ids2, sys_opp);
        std::atomic<bool> cancel_flag{false};
        CancellationView cancel([&] { return cancel_flag.load(std::memory_order_acquire); });
        std::thread canceller([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            cancel_flag.store(true, std::memory_order_release);
        });
        try {
            (void)leader.wait(nullptr, cancel);
        } catch (const RequestError&) {
            // Expected cancellation.
        }
        canceller.join();
        const auto follower_res = follower.wait(nullptr, {});
        require(!follower_res.generated_token_ids.empty(),
                "issue79b: follower did not complete after leader cancellation");
    }
}

void qwen4_exp_main_kv_demotion_zero_collateral_mtp(
    const std::shared_ptr<const q4::ModelDefinition>& definition) {
    constexpr std::size_t kBlockBytes = 65536;
    constexpr std::size_t kMainBytes  = 4096; // 16 MainKV pages per 64 KiB block
    constexpr std::size_t kMtpBytes   = 512;  // 128 MTP pages per 64 KiB block
    constexpr std::uint32_t kMaxCtx   = 4096;
    constexpr std::uint32_t kChunk    = 2048;

    q4::WorkContract spec{{.max_context     = kMaxCtx,
                           .max_concurrency = batch,
                           .prefill_chunk   = kChunk,
                           .draft_tokens    = 0,
                           .kv_storage      = KvCacheStorage::BFloat16,
                           .purpose         = EnginePurpose::Generation,
                           .context_cache   = true},
                          257,
                          257,
                          false,
                          false,
                          kMaxCtx,
                          std::make_shared<const models::BatchExecutionPlan>(
                              models::make_batch_execution_spec(batch, 1, false))};
    q4::SessionPlan plan{spec.shape, spec.batches};
    // 8 Device blocks: 3 States (3 blks) + 64 MainKV pages (4 blks) + 64 MTP pages (1 blk).
    // 8 Host blocks free (ample space for MainKV, MTP, and State).
    plan.context = {.ranks                 = {{0, 8ULL * kBlockBytes, 8ULL * kBlockBytes}},
                    .state                 = {32, {{0, {{0, kBlockBytes, 256}}}}},
                    .pools                 = {{.pool_id       = 0,
                                               .logical_pages = 256,
                                               .histories     = 32,
                                               .page_capacity = kMaxCtx / 64,
                                               .table_rows    = batch,
                                               .parts         = {{0, {kMainBytes, 256}}}},
                                              {.pool_id       = 1,
                                               .logical_pages = 256,
                                               .histories     = 32,
                                               .page_capacity = kMaxCtx / 64,
                                               .table_rows    = batch,
                                               .parts         = {{0, {kMtpBytes, 256}}}}},
                    .metadata_budget_bytes = 32ULL << 20};
    Executor executor(spec);
    q4::detail::SessionImpl p(definition, std::move(plan));
    p.executor            = &executor;
    p.identity_generation = executor.epoch().value;

    const auto run_tx = [&](models::context::ContextTransaction& tx) {
        tx.prepare_actions();
        tx.mark_submitted();
        tx.mark_completed();
        tx.publish();
    };

    const auto settle_demote = [&] {
        while (p.operation) {
            bool saw_result = false;
            while (auto ev = executor.poll()) {
                if (auto* ready = std::get_if<rt::ResultReady<q4::ExecutionTypes>>(&*ev)) {
                    p.operation->result.emplace(std::get<q4::ContextResult>(std::move(ready->result)));
                    saw_result = true;
                } else if (std::holds_alternative<rt::DeviceRetired>(*ev)) {
                    require(saw_result, "reclaim-mtp: context op retired before result");
                    const auto done = p.complete_context();
                    require(!done.complete || (done.published && !p.operation),
                            "reclaim-mtp: demotion did not publish cleanly");
                }
            }
        }
    };

    const auto make_two_pool_cp = [&](std::uint32_t seed, std::uint32_t frontier) {
        std::array<models::context::HistoryOwner, 2> owners;
        {
            auto tx = p.directory.begin_transaction();
            models::context::ContextDemand d;
            std::array<models::context::ContextDemandId, 2> ids;
            for (std::uint16_t pool = 0; pool < 2; ++pool) {
                ids[pool] = d.add_history(
                    pool, p.directory.pool(pool).histories().binding_demand(
                              nullptr, 0, frontier - pool));
            }
            auto res = p.directory.reserve(d);
            require(res && res.reservation->ready(), "reclaim-mtp: history reserve failed");
            for (std::uint16_t pool = 0; pool < 2; ++pool) {
                tx.add_binding(pool, p.directory.pool(pool).histories().prepare_binding(
                                         nullptr, 0, frontier - pool, 0,
                                         res.reservation->take(ids[pool])));
            }
            run_tx(tx);
            for (std::uint16_t pool = 0; pool < 2; ++pool) owners[pool] = tx.binding(pool)->commit();
        }
        {
            auto tx = p.directory.begin_transaction();
            for (std::uint16_t pool = 0; pool < 2; ++pool)
                p.directory.pool(pool).histories().prepare_write(owners[pool], 0, frontier - pool,
                                                                 tx);
            run_tx(tx);
            for (std::uint16_t pool = 0; pool < 2; ++pool)
                p.directory.pool(pool).histories().commit_frontier(owners[pool].handle(),
                                                                   frontier - pool);
        }
        const auto img = p.directory.states().reserve_destination();
        require(img.has_value(), "reclaim-mtp: state reserve failed");
        p.directory.states().complete_initialization(*img);
        p.directory.states().freeze(*img);
        std::vector<models::context::HistoryPrefix> h_prefixes;
        for (std::uint16_t pool = 0; pool < 2; ++pool)
            h_prefixes.push_back(p.directory.pool(pool).histories().retain_prefix(
                owners[pool].handle(), frontier - pool));
        const auto tokens = make_seq(frontier, seed);
        auto identity =
            p.prefixes.prepare(0, {.tokens = models::context::TokenView(tokens)}, frontier);
        const auto handle = *p.checkpoints.reserve();
        p.checkpoints.publish(
            handle,
            {q4::detail::Snapshot(
                 p.directory.states(),
                 {*img, {.main_frontier = frontier, .mtp_frontier = frontier - 1}},
                 std::move(h_prefixes), std::move(identity)),
             rt::CheckpointRole::Continuation});
        return handle;
    };

    // Two cold 2-pool checkpoints of 1536 tokens (24 MainKV + 24 MTP + 1 State each).
    const auto cp0 = make_two_pool_cp(10, 1536);
    const auto cp1 = make_two_pool_cp(20, 1536);

    // One pinned active history + state (1024 tokens: 1 State + 16 MainKV + 16 MTP) saturating
    // Device at 8/8 blocks (3 States, 64/64 MainKV, 64/128 MTP -> 0 free MainKV, 64 free MTP).
    std::array<models::context::HistoryOwner, 2> filler_owners;
    {
        auto tx = p.directory.begin_transaction();
        models::context::ContextDemand d;
        std::array<models::context::ContextDemandId, 2> ids;
        for (std::uint16_t pool = 0; pool < 2; ++pool) {
            ids[pool] = d.add_history(
                pool, p.directory.pool(pool).histories().binding_demand(nullptr, 0, 1024 - pool));
        }
        auto res = p.directory.reserve(d);
        require(res && res.reservation->ready(), "reclaim-mtp: filler history reserve failed");
        for (std::uint16_t pool = 0; pool < 2; ++pool) {
            tx.add_binding(pool, p.directory.pool(pool).histories().prepare_binding(
                                     nullptr, 0, 1024 - pool, 1,
                                     res.reservation->take(ids[pool])));
        }
        run_tx(tx);
        for (std::uint16_t pool = 0; pool < 2; ++pool)
            filler_owners[pool] = tx.binding(pool)->commit();
    }
    {
        auto tx = p.directory.begin_transaction();
        for (std::uint16_t pool = 0; pool < 2; ++pool)
            p.directory.pool(pool).histories().prepare_write(filler_owners[pool], 0, 1024 - pool,
                                                             tx);
        run_tx(tx);
        for (std::uint16_t pool = 0; pool < 2; ++pool)
            p.directory.pool(pool).histories().commit_frontier(filler_owners[pool].handle(),
                                                               1024 - pool);
    }
    const auto filler_state = p.directory.states().reserve_destination();
    require(filler_state.has_value(), "reclaim-mtp: filler state reserve failed");
    p.directory.states().complete_initialization(*filler_state);

    models::context::ContextDemand main_demand;
    main_demand.add_history(0, 1, models::context::ContextMemory::Device);
    const auto assess_before = p.directory.assess(main_demand);
    require(assess_before.status == models::context::ContextAvailability::NeedsReclaim,
            "reclaim-mtp: Device MainKV was not saturated as expected");

    // 1. Direct plan_reclaim under MainKV deficit: every demotion must be single-class with
    //    ZERO collateral MTP pages (both MainKV direct-deficit candidates and whole-block State
    //    donors are clean single-class quotes; MTP pool is completely untouched).
    const std::array allowed{cp0, cp1};
    const auto direct_plan = p.plan_reclaim(allowed, {}, main_demand);
    require(!direct_plan.demotions.empty(), "reclaim-mtp: plan_reclaim returned no demotions");
    std::size_t main_kv_candidates = 0;
    const q4::ContextDemotion* first_main_dm = nullptr;
    for (const auto& dm : direct_plan.demotions) {
        const auto hreq = p.host_requirements(*dm.impl);
        require(hreq.kv_pages.size() == 2 && hreq.kv_pages[1] == 0,
                "reclaim-mtp: MainKV deficit quoted collateral MTP pages");
        const int classes = (hreq.kv_pages[0] > 0 ? 1 : 0) + (hreq.kv_pages[1] > 0 ? 1 : 0) +
                            (hreq.state_images > 0 ? 1 : 0);
        require(classes == 1, "reclaim-mtp: demotion mixed multiple physical record classes");
        if (hreq.kv_pages[0] > 0) {
            require(hreq.kv_pages[0] == 1,
                    "reclaim-mtp: MainKV deficit quote did not target exact 1-page deficit");
            ++main_kv_candidates;
            if (!first_main_dm) first_main_dm = &dm;
        }
    }
    require(main_kv_candidates == 2 && first_main_dm != nullptr,
            "reclaim-mtp: expected 2 MainKV-only demotion candidates (one per cold cohort)");

    // 1b. Multi-block deficit check (1 State + 1 MainKV -> max_excess_blocks = 2, rpb = 16):
    //     plan_reclaim must quote 1 + 16 = 17 MainKV pages for a 24-page cohort so a single cohort
    //     satisfies the entire 2-block demand (assess(two_block_demand, dm.released).feasible()).
    {
        models::context::ContextDemand two_block_demand;
        two_block_demand.add_state({.count = 1});
        two_block_demand.add_history(0, 1, models::context::ContextMemory::Device);
        const auto two_plan = p.plan_reclaim(allowed, {}, two_block_demand);
        std::size_t feasible_17pg_cohorts = 0;
        for (const auto& dm : two_plan.demotions) {
            const auto hreq = p.host_requirements(*dm.impl);
            require(hreq.kv_pages.size() == 2 && hreq.kv_pages[1] == 0,
                    "reclaim-mtp: 2-block demand quoted collateral MTP pages");
            if (hreq.kv_pages[0] > 0) {
                require(hreq.kv_pages[0] == 17,
                        "reclaim-mtp: 1-State+1-MainKV demand did not quote 1+16=17 MainKV pages");
                require(p.directory.assess(two_block_demand, dm.released).feasible(),
                        "reclaim-mtp: 17-page single-cohort quote did not satisfy 2-block demand");
                ++feasible_17pg_cohorts;
            }
        }
        require(feasible_17pg_cohorts == 2,
                "reclaim-mtp: expected 2 feasible 17-page MainKV cohorts for 2-block demand");
    }

    // 2. Expand winning MainKV cohort for execution headroom (target=32, cohort has 24 MainKV pages)
    //    and execute real start_demote: verify 24 MainKV pages D2H, 0 MTP pages D2H, 0 State D2H.
    executor.last_context_actions.clear();
    const auto expanded = p.expand_demotion_for_headroom(*first_main_dm, 32, {});
    require(p.start_demote(expanded, {}) == rt::ContextStart::Started,
            "reclaim-mtp: start_demote failed on MainKV headroom-expanded quote");
    settle_demote();

    std::uint32_t d2h_main_pages = 0, d2h_mtp_pages = 0, d2h_states = 0;
    if (const auto it = executor.last_context_actions.find(0);
        it != executor.last_context_actions.end()) {
        for (const auto& op : it->second.operations) {
            const auto* copy = std::get_if<models::context::RecordCopy>(&op);
            if (!copy || copy->source.memory != models::context::ContextMemory::Device ||
                copy->destination.memory != models::context::ContextMemory::Host)
                continue;
            d2h_states += copy->image_count;
            if (copy->page_groups != 0) {
                if (copy->source.bytes == kMainBytes)
                    d2h_main_pages += copy->page_groups;
                else if (copy->source.bytes == kMtpBytes)
                    d2h_mtp_pages += copy->page_groups;
            }
        }
    }
    require(d2h_main_pages == 24,
            "reclaim-mtp: expected P0-B1 headroom to spill all 24 MainKV pages of winning cohort");
    require(d2h_mtp_pages == 0, "reclaim-mtp: MainKV demotion spilled collateral MTP pages");
    require(d2h_states == 0, "reclaim-mtp: MainKV demotion unexpectedly spilled State images");
    require(p.directory.assess(main_demand).ready(),
            "reclaim-mtp: MainKV demand was not satisfied after demotion");

    // 3. Also verify already_ready contract (matching test_reclaim_real.cpp): when demand is
    //    already satisfied, plan_reclaim emits partial KV demotions and leaves State images on
    //    Device so combine_demotions + demotion(all) still finds remaining State images!
    const auto ready_plan = p.plan_reclaim(allowed, {}, main_demand);
    require(!ready_plan.demotions.empty(), "reclaim-mtp: already_ready plan emitted no demotions");
    const auto combined = p.combine_demotions(ready_plan.demotions);
    require(combined.impl && combined.impl->images.empty(),
            "reclaim-mtp: already_ready combine_demotions unexpectedly included State images");
    require(p.start_demote(combined, {}) == rt::ContextStart::Started,
            "reclaim-mtp: already_ready combined KV demotion failed");
    settle_demote();
    const auto remaining = p.demotion(allowed);
    require(remaining && !remaining->images.empty(),
            "reclaim-mtp: State images were lost during already_ready partial KV demotion");

    // Cleanly release fixture owners/state before SessionImpl destruction.
    for (auto& o : filler_owners) o.reset();
    require(p.directory.states().release(*filler_state), "reclaim-mtp: filler state release failed");
    p.checkpoints.clear();
}

void qwen4_exp_execution_headroom_batching_and_capture_exactness(
    const std::shared_ptr<const q4::ModelDefinition>& definition) {
    constexpr std::size_t kBlockBytes = 65536;
    constexpr std::size_t kMainBytes  = 4096; // 16 MainKV pages per block
    constexpr std::uint32_t kMaxCtx   = 4096;
    constexpr std::uint32_t kChunk    = 3072;

    const auto run_headroom_case = [&](std::size_t cp_main_blocks, std::size_t host_blocks,
                                       rt::ReclaimPurpose purpose,
                                       std::uint32_t expected_main_d2h) {
        q4::WorkContract spec{{.max_context     = kMaxCtx,
                               .max_concurrency = batch,
                               .prefill_chunk   = kChunk,
                               .draft_tokens    = 0,
                               .kv_storage      = KvCacheStorage::BFloat16,
                               .purpose         = EnginePurpose::Generation,
                               .context_cache   = true},
                              257,
                              257,
                              false,
                              false,
                              kMaxCtx,
                              std::make_shared<const models::BatchExecutionPlan>(
                                  models::make_batch_execution_spec(batch, 1, false))};
        q4::SessionPlan plan{spec.shape, spec.batches};
        // Device blocks = 2 States + (cp_main_blocks + 1) MainKV = cp_main_blocks + 3.
        const std::size_t dev_blocks = cp_main_blocks + 3;
        plan.context = {.ranks                 = {{0, dev_blocks * kBlockBytes,
                                                   host_blocks * kBlockBytes}},
                        .state                 = {32, {{0, {{0, kBlockBytes, 256}}}}},
                        .pools                 = {{.pool_id       = 0,
                                                   .logical_pages = 256,
                                                   .histories     = 32,
                                                   .page_capacity = kMaxCtx / 64,
                                                   .table_rows    = batch,
                                                   .parts         = {{0, {kMainBytes, 256}}}}},
                        .metadata_budget_bytes = 32ULL << 20};
        Executor executor(spec);
        q4::Session session(q4::prepare_session(definition, std::move(plan)), executor);
        rt::ResourceManager<q4::RuntimeTypes> rm(true, rt::generic_context_machine_cost_model());

        // Capture one cold checkpoint of cp_main_blocks * 16 pages (= cp_main_blocks * 1024 tokens).
        const auto cp_tokens = static_cast<std::uint32_t>(cp_main_blocks * 1024);
        auto base = session.plan_request(CoreFixture::make_prompt(make_seq(cp_tokens, 55)),
                                         {.requested_output_tokens  = 2,
                                          .allow_prefix_reuse       = true,
                                          .allow_prefix_publication = true});
        const auto src = session.inspect_source(base, {});
        require(src && session.start_binding(base, {0}, *src, nullptr,
                                             q4::ExecutionUnitKind::Prefill, cp_tokens),
                "headroom: cold binding failed");
        const auto bound = next<q4::ContextProgress>(session);
        const auto seq   = *bound.sequence;
        const q4::ExecutionUnit u{seq, q4::ExecutionUnitKind::Prefill, cp_tokens};
        require(bool(session.reserve_units({&u, 1})), "headroom: reserve_units failed");
        const auto cap = session.prepare_capture(seq, {}, rt::CaptureStorage::Device);
        require(cap && cap->reserved, "headroom: prepare_capture failed");
        require(session.start_prefill(seq).has_value(), "headroom: start_prefill failed");
        const auto pf = next<q4::PrefillProgress>(session);
        require(pf.rows.size() == 1 && pf.rows[0].capture_ready, "headroom: capture not ready");
        require(session.start_capture(seq) == rt::ContextStart::Started,
                "headroom: start_capture failed");
        const auto cap_done = next<q4::ContextProgress>(session);
        const auto cp       = cap_done.captured_checkpoints.front();
        const auto owner    = rm.adopt(session, {.source = *src}, base, 1, false);
        rm.publish(session, owner, cp);
        rm.finish(session, owner, base, 1);
        require(session.abort(seq).status == rt::ConsumeStatus::Consumed,
                "headroom: abort cold failed");

        // Bind pinned filler (1 State + 16 MainKV) to saturate Device at 100%.
        auto fill_base = session.plan_request(CoreFixture::make_prompt(make_seq(1024, 66)),
                                              {.requested_output_tokens = 2});
        const auto fill_src = session.inspect_source(fill_base, {});
        require(fill_src && session.start_binding(fill_base, {1}, *fill_src, nullptr,
                                                  q4::ExecutionUnitKind::Prefill, 1024),
                "headroom: filler bind failed");
        const auto fill_bound = next<q4::ContextProgress>(session);
        const auto fill_seq   = *fill_bound.sequence;

        models::context::ContextDemand demand;
        demand.add_history(0, 1, models::context::ContextMemory::Device);
        const auto assess = session.assess(demand);
        require(assess.status == models::context::ContextAvailability::NeedsReclaim,
                "headroom: Device MainKV not saturated");

        executor.last_context_actions.clear();
        auto cursor           = rm.begin_reclaim(session);
        cursor.rights.purpose = purpose;
        const auto progress   = rm.reclaim(session, assess, {}, cursor);
        require(progress == rt::ReclaimProgress::Transferring,
                "headroom: reclaim did not start demotion");
        const auto settled = next<q4::ContextProgress>(session);
        require(settled.published, "headroom: demotion did not publish");

        std::uint32_t d2h_main = 0, d2h_states = 0;
        if (const auto it = executor.last_context_actions.find(0);
            it != executor.last_context_actions.end()) {
            for (const auto& op : it->second.operations) {
                const auto* copy = std::get_if<models::context::RecordCopy>(&op);
                if (!copy || copy->source.memory != models::context::ContextMemory::Device ||
                    copy->destination.memory != models::context::ContextMemory::Host)
                    continue;
                d2h_states += copy->image_count;
                if (copy->page_groups != 0 && copy->source.bytes == kMainBytes)
                    d2h_main += copy->page_groups;
            }
        }
        require(d2h_main == expected_main_d2h,
                "headroom: demoted MainKV page count differed from expected batching policy");
        require(d2h_states == 0,
                "headroom: unexpected State spill during MainKV headroom batching");
        require(session.valid_checkpoint(cp),
                "headroom: cold checkpoint was evicted instead of demoted");
        require(session.abort(fill_seq).status == rt::ConsumeStatus::Consumed,
                "headroom: filler abort failed");
    };

    // A: 32 MainKV pages on Device, 1 Host block (= 16 free MainKV slots) -> expands 1 -> 16 pages.
    run_headroom_case(/*cp_main_blocks=*/2, /*host_blocks=*/1, rt::ReclaimPurpose::Execution, 16);
    // B: 48 MainKV pages on Device, 8 Host blocks (128 free slots) -> caps at kExecutionHeadroomPages=32.
    run_headroom_case(/*cp_main_blocks=*/3, /*host_blocks=*/8, rt::ReclaimPurpose::Execution, 32);
    // C: OptionalWrite preserves exact-minimum 1-page demotion even with 128 free Host slots.
    run_headroom_case(/*cp_main_blocks=*/3, /*host_blocks=*/8, rt::ReclaimPurpose::OptionalWrite, 1);
}

void qwen4_exp_valid_demotion_non_catalog_holders_and_foreign_catalog(
    const std::shared_ptr<const q4::ModelDefinition>& definition) {
    constexpr std::size_t kBlockBytes = 65536;
    constexpr std::size_t kMainBytes  = 4096;
    constexpr std::uint32_t kMaxCtx   = 2048;
    constexpr std::uint32_t kChunk    = 1024;

    q4::WorkContract spec{{.max_context     = kMaxCtx,
                           .max_concurrency = batch,
                           .prefill_chunk   = kChunk,
                           .draft_tokens    = 0,
                           .kv_storage      = KvCacheStorage::BFloat16,
                           .purpose         = EnginePurpose::Generation,
                           .context_cache   = true},
                          257,
                          257,
                          false,
                          false,
                          kMaxCtx,
                          std::make_shared<const models::BatchExecutionPlan>(
                              models::make_batch_execution_spec(batch, 1, false))};
    q4::SessionPlan plan{spec.shape, spec.batches};
    plan.context = {.ranks                 = {{0, 8ULL * kBlockBytes, 8ULL * kBlockBytes}},
                    .state                 = {32, {{0, {{0, kBlockBytes, 256}}}}},
                    .pools                 = {{.pool_id       = 0,
                                               .logical_pages = 256,
                                               .histories     = 32,
                                               .page_capacity = kMaxCtx / 64,
                                               .table_rows    = batch,
                                               .parts         = {{0, {kMainBytes, 256}}}}},
                    .metadata_budget_bytes = 32ULL << 20};
    Executor executor(spec);
    q4::detail::SessionImpl p(definition, std::move(plan));
    p.executor            = &executor;
    p.identity_generation = executor.epoch().value;

    const auto run_tx = [](models::context::ContextTransaction& tx) {
        tx.prepare_actions();
        tx.mark_submitted();
        tx.mark_completed();
        tx.publish();
    };
    const auto settle_demote = [&] {
        while (p.operation) {
            bool saw_result = false;
            while (auto ev = executor.poll()) {
                if (auto* ready = std::get_if<rt::ResultReady<q4::ExecutionTypes>>(&*ev)) {
                    p.operation->result.emplace(std::get<q4::ContextResult>(std::move(ready->result)));
                    saw_result = true;
                } else if (std::holds_alternative<rt::DeviceRetired>(*ev)) {
                    require(saw_result, "valid-demote: retired before result");
                    const auto done = p.complete_context();
                    require(!done.complete || (done.published && !p.operation),
                            "valid-demote: demotion did not publish");
                }
            }
        }
    };

    // Build a history whose HistoryOwner stays ALIVE (owned == true, active_references == 0) and
    // whose StateId also has an extra non-catalog ContextSnapshot reference (paused ResumeState).
    models::context::HistoryOwner kept_owner;
    {
        auto tx = p.directory.begin_transaction();
        models::context::ContextDemand d;
        const auto id =
            d.add_history(0, p.directory.pool(0).histories().binding_demand(nullptr, 0, 256));
        auto res = p.directory.reserve(d);
        require(res && res.reservation->ready(), "valid-demote: reserve failed");
        tx.add_binding(0, p.directory.pool(0).histories().prepare_binding(
                              nullptr, 0, 256, 0, res.reservation->take(id)));
        run_tx(tx);
        kept_owner = tx.binding(0)->commit();
    }
    {
        auto tx = p.directory.begin_transaction();
        p.directory.pool(0).histories().prepare_write(kept_owner, 0, 256, tx);
        run_tx(tx);
        p.directory.pool(0).histories().commit_frontier(kept_owner.handle(), 256);
    }
    {
        auto tx = p.directory.begin_transaction();
        p.directory.pool(0).histories().deactivate(kept_owner.handle(), tx);
        run_tx(tx);
    }
    const auto img0 = p.directory.states().reserve_destination();
    require(img0.has_value(), "valid-demote: state reserve failed");
    p.directory.states().complete_initialization(*img0);
    p.directory.states().freeze(*img0);
    const auto tok0 = make_seq(256, 71);
    auto make_snap0 = [&] {
        std::vector<models::context::HistoryPrefix> hp;
        hp.push_back(p.directory.pool(0).histories().retain_prefix(kept_owner.handle(), 256));
        auto id = p.prefixes.prepare(0, {.tokens = models::context::TokenView(tok0)}, 256);
        return q4::detail::Snapshot(p.directory.states(), {*img0, {.main_frontier = 256}},
                                    std::move(hp), std::move(id));
    };
    const auto cp0 = *p.checkpoints.reserve();
    p.checkpoints.publish(cp0, {make_snap0(), rt::CheckpointRole::Continuation});
    // Non-catalog external snapshot holder (simulating a paused ResumeState) + kept_owner (owned=true).
    std::optional<q4::detail::Snapshot> external_holder(make_snap0());
    require(p.directory.states().checkpoint_references(*img0) == 2,
            "valid-demote: expected 2 state refs (catalog + external)");

    // Unrestricted plan_reclaim quotes BOTH KV pages and State image for {cp0}.
    const std::array only_cp0{cp0};
    const auto plan0 = p.plan_reclaim(only_cp0, {}, {});
    const q4::ContextDemotion* kv_dm0    = nullptr;
    const q4::ContextDemotion* state_dm0 = nullptr;
    for (const auto& dm : plan0.demotions) {
        if (dm.impl && !dm.impl->pages[0].empty()) kv_dm0 = &dm;
        if (dm.impl && !dm.impl->images.empty()) state_dm0 = &dm;
    }
    require(kv_dm0 && state_dm0, "valid-demote: missing KV or State demotion for cp0");
    // Both MUST succeed despite kept_owner (hist.owned==true) and external_holder!
    require(p.start_demote(*kv_dm0, {}) == rt::ContextStart::Started,
            "valid-demote: rejected valid KV demotion with deactivated owned history");
    settle_demote();
    require(p.start_demote(*state_dm0, {}) == rt::ContextStart::Started,
            "valid-demote: rejected valid State demotion with non-catalog ContextSnapshot holder");
    settle_demote();
    external_holder.reset();
    kept_owner.reset();

    // Now test the negative case: a newly published FOREIGN catalog checkpoint sharing State + KV
    // MUST cause start_demote() to return ContextStart::Stale!
    models::context::HistoryOwner owner1;
    {
        auto tx = p.directory.begin_transaction();
        models::context::ContextDemand d;
        const auto id =
            d.add_history(0, p.directory.pool(0).histories().binding_demand(nullptr, 0, 256));
        auto res = p.directory.reserve(d);
        tx.add_binding(0, p.directory.pool(0).histories().prepare_binding(
                              nullptr, 0, 256, 0, res.reservation->take(id)));
        run_tx(tx);
        owner1 = tx.binding(0)->commit();
    }
    {
        auto tx = p.directory.begin_transaction();
        p.directory.pool(0).histories().prepare_write(owner1, 0, 256, tx);
        run_tx(tx);
        p.directory.pool(0).histories().commit_frontier(owner1.handle(), 256);
    }
    const auto img1 = p.directory.states().reserve_destination();
    p.directory.states().complete_initialization(*img1);
    p.directory.states().freeze(*img1);
    const auto tok1 = make_seq(256, 82);
    auto make_snap1 = [&] {
        std::vector<models::context::HistoryPrefix> hp;
        hp.push_back(p.directory.pool(0).histories().retain_prefix(owner1.handle(), 256));
        auto id = p.prefixes.prepare(0, {.tokens = models::context::TokenView(tok1)}, 256);
        return q4::detail::Snapshot(p.directory.states(), {*img1, {.main_frontier = 256}},
                                    std::move(hp), std::move(id));
    };
    const auto cp1 = *p.checkpoints.reserve();
    p.checkpoints.publish(cp1, {make_snap1(), rt::CheckpointRole::Continuation});
    owner1.reset();
    const std::array only_cp1{cp1};
    const auto plan1 = p.plan_reclaim(only_cp1, {}, {});
    const q4::ContextDemotion* kv_dm1    = nullptr;
    const q4::ContextDemotion* state_dm1 = nullptr;
    for (const auto& dm : plan1.demotions) {
        if (dm.impl && !dm.impl->pages[0].empty()) kv_dm1 = &dm;
        if (dm.impl && !dm.impl->images.empty()) state_dm1 = &dm;
    }
    require(kv_dm1 && state_dm1, "valid-demote: missing KV or State demotion for cp1");

    // Publish foreign catalog checkpoint sharing the same State + KV pages.
    const auto cp1_foreign = *p.checkpoints.reserve();
    p.checkpoints.publish(cp1_foreign, p.checkpoints.at(cp1));
    require(p.start_demote(*kv_dm1, {}) == rt::ContextStart::Stale,
            "valid-demote: accepted KV demotion shared with foreign catalog checkpoint");
    require(p.start_demote(*state_dm1, {}) == rt::ContextStart::Stale,
            "valid-demote: accepted State demotion shared with foreign catalog checkpoint");
    p.checkpoints.clear();
}

void qwen4_exp_state_shortage_hot_state_uses_cold_partial_main_kv_donors(
    const std::shared_ptr<const q4::ModelDefinition>& definition) {
    constexpr std::size_t kBlockBytes = 65536;
    constexpr std::size_t kMainBytes  = 4096; // 16 MainKV pages per 64 KiB block
    constexpr std::uint32_t kMaxCtx   = 2048;
    constexpr std::uint32_t kChunk    = 2048;

    q4::WorkContract spec{{.max_context     = kMaxCtx,
                           .max_concurrency = batch,
                           .prefill_chunk   = kChunk,
                           .draft_tokens    = 0,
                           .kv_storage      = KvCacheStorage::BFloat16,
                           .purpose         = EnginePurpose::Generation,
                           .context_cache   = true},
                          257,
                          257,
                          false,
                          false,
                          kMaxCtx,
                          std::make_shared<const models::BatchExecutionPlan>(
                              models::make_batch_execution_spec(batch, 1, false))};
    q4::SessionPlan plan{spec.shape, spec.batches};
    // Device = 5 blocks: we'll end up with 2 State blocks (cp_hot + active filler) + 3 MainKV blocks
    // (cp_hot 1pg + cp_cold_0 8pg + cp_cold_1 8pg + cp_cold_2 8pg + filler 23pg = 48/48 MainKV).
    // The 3 cold checkpoints will have their States captured on Host (Device-only KV pages), so the
    // ONLY checkpoint State on Device belongs to cp_hot (HOT), while each cold cohort holds only
    // 8 MainKV pages (< 16 free_block_records)!
    plan.context = {.ranks                 = {{0, 5ULL * kBlockBytes, 12ULL * kBlockBytes}},
                    .state                 = {32, {{0, {{0, kBlockBytes, 256}}}}},
                    .pools                 = {{.pool_id       = 0,
                                               .logical_pages = 256,
                                               .histories     = 32,
                                               .page_capacity = kMaxCtx / 64,
                                               .table_rows    = batch,
                                               .parts         = {{0, {kMainBytes, 256}}}}},
                    .metadata_budget_bytes = 32ULL << 20};
    Executor executor(spec);
    q4::Session session(q4::prepare_session(definition, std::move(plan)), executor);
    rt::ResourceManager<q4::RuntimeTypes> rm(true, rt::generic_context_machine_cost_model());

    const auto capture_cp = [&](std::uint32_t seed, std::uint32_t tokens, std::uint64_t order,
                                rt::CaptureStorage storage, bool make_hot) {
        const auto prompt_len = make_hot ? tokens + 1 : tokens;
        const auto seq_ids    = make_seq(prompt_len, seed);
        std::vector<CoreFixture::Opportunity> opps;
        if (make_hot) {
            opps.push_back({.kind     = PromptCacheMarkerKind::SharedStablePrefix,
                            .evidence = SharedCandidateEvidence::EngineStructural,
                            .frontier = tokens});
        }
        auto base = session.plan_request(CoreFixture::make_prompt(seq_ids, std::move(opps)),
                                         {.requested_output_tokens  = 2,
                                          .allow_prefix_reuse       = true,
                                          .allow_prefix_publication = true});
        const auto src = session.inspect_source(base, {});
        require(src && session.start_binding(base, {0}, *src, nullptr,
                                             q4::ExecutionUnitKind::Prefill, prompt_len),
                "hot-state-donor: bind failed");
        const auto bound = next<q4::ContextProgress>(session);
        const auto seq   = *bound.sequence;
        const q4::ExecutionUnit u{seq, q4::ExecutionUnitKind::Prefill, tokens};
        require(bool(session.reserve_units({&u, 1})), "hot-state-donor: reserve_units failed");
        const auto cap = session.prepare_capture(seq, {}, storage);
        require(cap && cap->reserved, "hot-state-donor: prepare_capture failed");
        require(session.start_prefill(seq).has_value(), "hot-state-donor: start_prefill failed");
        const auto pf = next<q4::PrefillProgress>(session);
        require(pf.rows.size() == 1 && pf.rows[0].capture_ready,
                "hot-state-donor: capture not ready");
        require(session.start_capture(seq) == rt::ContextStart::Started,
                "hot-state-donor: start_capture failed");
        const auto done  = next<q4::ContextProgress>(session);
        const auto cp    = done.captured_checkpoints.front();
        const auto owner = rm.adopt(session, {.source = *src}, base, order, false);
        rm.publish(session, owner, cp);
        rm.finish(session, owner, base, order);
        require(session.abort(seq).status == rt::ConsumeStatus::Consumed,
                "hot-state-donor: abort failed");
        if (make_hot) {
            auto hot_ids = std::vector<TokenId>(seq_ids.begin(), seq_ids.begin() + tokens);
            auto suffix  = make_seq(32, seed + 500);
            hot_ids.insert(hot_ids.end(), suffix.begin(), suffix.end());
            auto hot_base = session.plan_request(CoreFixture::make_prompt(hot_ids),
                                                 {.requested_output_tokens = 2,
                                                  .allow_prefix_reuse      = true});
            const auto cands = rm.candidates(session, hot_base);
            require(!cands.empty() && cands.front().source.checkpoint == cp,
                    "hot-state-donor: hot adoption candidate missing");
            const auto hot_owner = rm.adopt(session, cands.front(), hot_base, order + 100, false);
            rm.finish(session, hot_owner, hot_base, order + 100);
            require(session.valid_checkpoint(cp), "hot-state-donor: cp_hot was retired by hot adopt");
        }
        return cp;
    };

    // Capture 3 cold checkpoints with State on Host (CaptureStorage::Host -> State lives on Host,
    // KV pages live on Device!) each owning 8 MainKV pages (< 16 free_block_records).
    const auto cp_cold0 = capture_cp(11, 512, 1, rt::CaptureStorage::Host, false);
    const auto cp_cold1 = capture_cp(22, 512, 2, rt::CaptureStorage::Host, false);
    const auto cp_cold2 = capture_cp(33, 512, 3, rt::CaptureStorage::Host, false);
    // Capture 1 HOT checkpoint with State on Device (1 State + 1 MainKV page).
    const auto cp_hot = capture_cp(44, 64, 4, rt::CaptureStorage::Device, true);

    // Active filler sequence occupying 1 State + 23 MainKV pages (1472 tokens) fills Device to
    // 5/5 blocks (2 State blocks + 48/48 MainKV pages = 3 MainKV blocks -> 0 free blocks).
    auto fill_base = session.plan_request(CoreFixture::make_prompt(make_seq(1472, 99)),
                                          {.requested_output_tokens = 2});
    const auto fill_src = session.inspect_source(fill_base, {});
    require(fill_src && session.start_binding(fill_base, {1}, *fill_src, nullptr,
                                              q4::ExecutionUnitKind::Prefill, 1472),
            "hot-state-donor: filler bind failed");
    const auto fill_bound = next<q4::ContextProgress>(session);
    const auto fill_seq   = *fill_bound.sequence;
    const q4::ExecutionUnit fu{fill_seq, q4::ExecutionUnitKind::Prefill, 1472};
    require(bool(session.reserve_units({&fu, 1})), "hot-state-donor: filler reserve failed");
    require(session.start_prefill(fill_seq).has_value(), "hot-state-donor: filler prefill failed");
    auto fpf = next<q4::PrefillProgress>(session);
    require(fpf.pending.has_value(), "hot-state-donor: filler prefill did not complete");
    const std::array fdec{rt::CommitDecision{.accepted_tokens = 1}};
    (void)session.commit(std::move(*fpf.pending), fdec);
    (void)next<rt::ExecutionComplete>(session);

    // Verify Device is saturated (5/5 blocks) and cp_hot is fully Device-resident.
    models::context::ContextDemand state_demand;
    state_demand.add_state({.count = 1});
    const auto assess_before = session.assess(state_demand);
    require(assess_before.status == models::context::ContextAvailability::NeedsReclaim,
            "hot-state-donor: Device was not saturated for State demand");
    require(session.checkpoint_restore_requirements(cp_hot).empty(),
            "hot-state-donor: cp_hot was not Device-resident before reclaim");

    // Reclaim for 1 State: MUST combine cold partial MainKV donors (8+8=16 pages = 1 full block)
    // and leave cp_hot completely untouched & Device-resident!
    auto cursor         = rm.begin_reclaim(session);
    const auto progress = rm.reclaim(session, assess_before, {}, cursor);
    require(progress == rt::ReclaimProgress::Transferring,
            "hot-state-donor: reclaim did not start cold partial MainKV demotion");
    const auto settled = next<q4::ContextProgress>(session);
    require(settled.published, "hot-state-donor: cold partial MainKV demotion did not settle");
    require(session.assess(state_demand).ready(),
            "hot-state-donor: combined cold partial MainKV demotion did not satisfy State demand");
    require(session.valid_checkpoint(cp_hot) &&
                session.checkpoint_restore_requirements(cp_hot).empty(),
            "hot-state-donor: HOT State checkpoint was demoted/evicted instead of cold partial MainKV donors");
    require(session.valid_checkpoint(cp_cold0) && session.valid_checkpoint(cp_cold1) &&
                session.valid_checkpoint(cp_cold2),
            "hot-state-donor: cold checkpoints were evicted instead of demoted");
    require(session.abort(fill_seq).status == rt::ConsumeStatus::Consumed,
            "hot-state-donor: filler abort failed");
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "expected a synthetic definition path");
        const artifact::Reader reader(argv[1]);
        const auto definition = q4::read_definition(reader);
        work_contract();
        mixed_session(definition);
        discovered_prefix_gate_follows_inserted_points(definition);
        hidden_capture_accumulates_windows(definition);
        dflash2_kv_copied_on_fork_and_device_capture(definition);
        intra_message_shared_prefix_discovery(definition);
        one_hit_structural_admission_preserves_turn_chain(definition);
        single_flight_prefix_warming(definition);
        qwen4_exp_main_kv_demotion_zero_collateral_mtp(definition);
        qwen4_exp_execution_headroom_batching_and_capture_exactness(definition);
        qwen4_exp_valid_demotion_non_catalog_holders_and_foreign_catalog(definition);
        qwen4_exp_state_shortage_hot_state_uses_cold_partial_main_kv_donors(definition);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
