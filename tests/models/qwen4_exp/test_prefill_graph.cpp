#include "artifact/fixture.h"
#include "models/common/qwen/frontend/test_access.h"
#include "models/qwen4_exp/definition.h"
#include "models/qwen4_exp/program/graph_preparation.h"
#include "models/qwen4_exp/runtime_types.h"
#include "models/qwen4_exp/session/planning.h"
#include "models/qwen4_exp/session/session.h"
#include "models/qwen4_exp/work.h"
#include "runtime/executor/execution_pool.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ninfer;
namespace q4 = models::qwen4_exp;
namespace rt = runtime;
using test::artifact_fixture::rejects;
using test::artifact_fixture::require;

constexpr std::uint32_t kBatch      = 4;
constexpr std::uint32_t kMaxContext = 16384;

struct ScopedEnvVar {
    std::string name;
    std::optional<std::string> previous;

    explicit ScopedEnvVar(const char* key) : name(key) {
        if (const char* current = std::getenv(key)) previous = current;
    }

    ~ScopedEnvVar() {
        if (previous)
            set(previous->c_str());
        else
            clear();
    }

    void set(const char* value) const {
#if defined(_WIN32)
        _putenv_s(name.c_str(), value);
#else
        setenv(name.c_str(), value, 1);
#endif
    }

    void clear() const {
#if defined(_WIN32)
        _putenv_s(name.c_str(), "");
#else
        unsetenv(name.c_str());
#endif
    }
};

void test_prefill_graph_widths() {
    require(q4::prefill_graph_widths(0).empty(), "zero prefill_chunk yielded widths");
    require(q4::prefill_graph_widths(8) == std::vector<std::uint32_t>{8},
            "chunk=8 widths mismatch");
    require(q4::prefill_graph_widths(256) == std::vector<std::uint32_t>{256},
            "chunk=256 widths mismatch");
    require(q4::prefill_graph_widths(1024) == std::vector<std::uint32_t>{1024},
            "chunk=1024 widths mismatch");
    require(q4::prefill_graph_widths(2048) == std::vector<std::uint32_t>{2048},
            "chunk=2048 should capture only workhorse width 2048");
    require(q4::prefill_graph_widths(3072) == std::vector<std::uint32_t>({2048, 3072}),
            "chunk=3072 should capture adaptive 2048 and 3072");
    require(q4::prefill_graph_widths(4096) == std::vector<std::uint32_t>({2048, 4096}),
            "chunk=4096 should capture adaptive 2048 and 4096");
    require(q4::prefill_graph_widths(8192) == std::vector<std::uint32_t>({2048, 8192}),
            "chunk=8192 should capture adaptive 2048 and 8192");
}

void test_prefill_graph_warmup_buckets() {
    require(q4::prefill_graph_warmup_buckets(2048, 262144) ==
                std::vector<ops::ContextBucket>(
                    {ops::ContextBucket::K2, ops::ContextBucket::K8, ops::ContextBucket::K256}),
            "2048@256K warmup buckets should be {K2, K8, K256}");
    require(q4::prefill_graph_warmup_buckets(4096, 262144) ==
                std::vector<ops::ContextBucket>({ops::ContextBucket::K8, ops::ContextBucket::K256}),
            "4096@256K warmup buckets should be {K8, K256}");
    require(q4::prefill_graph_warmup_buckets(2048, 2048) ==
                std::vector<ops::ContextBucket>({ops::ContextBucket::K2}),
            "2048@2K warmup buckets should be {K2}");
    require(q4::prefill_graph_warmup_buckets(2048, 8192) ==
                std::vector<ops::ContextBucket>({ops::ContextBucket::K2, ops::ContextBucket::K8}),
            "2048@8K warmup buckets should be {K2, K8}");
    require(q4::prefill_graph_warmup_buckets(2048, 16384) ==
                std::vector<ops::ContextBucket>(
                    {ops::ContextBucket::K2, ops::ContextBucket::K8, ops::ContextBucket::K16}),
            "2048@16K warmup buckets should be {K2, K8, K16}");
    rejects<std::invalid_argument>([&] { (void)q4::prefill_graph_warmup_buckets(0, 16384); },
                                   "warmup buckets accepted zero width");
    rejects<std::invalid_argument>([&] { (void)q4::prefill_graph_warmup_buckets(4096, 2048); },
                                   "warmup buckets accepted width > max_context");
}

void test_prefill_graph_buckets() {
    const auto collect = [](ops::ContextBucketRange range) {
        std::vector<ops::ContextBucket> out;
        range.for_each([&](ops::ContextBucket b) { out.push_back(b); });
        return out;
    };

    const auto b16_256k = collect(q4::prefill_graph_buckets(16, 262144));
    require(b16_256k.size() == 7 && b16_256k.front() == ops::ContextBucket::K2 &&
                b16_256k.back() == ops::ContextBucket::K256,
            "width=16 at 256K should span K2..K256");

    const auto b2048_256k = collect(q4::prefill_graph_buckets(2048, 262144));
    require(b2048_256k.size() == 7 && b2048_256k.front() == ops::ContextBucket::K2 &&
                b2048_256k.back() == ops::ContextBucket::K256,
            "width=2048 at 256K should span K2..K256");

    const auto b4096_256k = collect(q4::prefill_graph_buckets(4096, 262144));
    require(b4096_256k.size() == 6 && b4096_256k.front() == ops::ContextBucket::K8 &&
                b4096_256k.back() == ops::ContextBucket::K256,
            "width=4096 at 256K should skip unreachable K2 and span K8..K256");

    const auto b2048_16k = collect(q4::prefill_graph_buckets(2048, 16384));
    require(b2048_16k.size() == 3 && b2048_16k.front() == ops::ContextBucket::K2 &&
                b2048_16k.back() == ops::ContextBucket::K16,
            "width=2048 at 16K should span K2..K16");

    rejects<std::invalid_argument>([&] { (void)q4::prefill_graph_buckets(0, 16384); },
                                   "accepted zero width");
    rejects<std::invalid_argument>([&] { (void)q4::prefill_graph_buckets(16, 0); },
                                   "accepted zero max_context");
    rejects<std::invalid_argument>([&] { (void)q4::prefill_graph_buckets(4096, 2048); },
                                   "accepted width exceeding max_context");
}

void test_prefill_graph_support_and_env() {
    const q4::PrefillGraphSupport base{.cuda_graph         = true,
                                       .generation_purpose = true,
                                       .device_ple         = true,
                                       .resident_experts   = true,
                                       .single_rank        = true,
                                       .prefill_chunk      = 4096,
                                       .max_context        = 262144};
    require(q4::prefill_graphs_supported(base), "valid Device-PLE config was rejected");

    const auto check_disabled = [&](auto mutate, const char* msg) {
        auto copy = base;
        mutate(copy);
        require(!q4::prefill_graphs_supported(copy), msg);
    };
    check_disabled([](auto& s) { s.cuda_graph = false; }, "allowed prefill graphs with cuda_graph=false");
    check_disabled([](auto& s) { s.generation_purpose = false; }, "allowed prefill graphs for non-generation");
    check_disabled([](auto& s) { s.device_ple = false; }, "allowed prefill graphs with Host/Disk PLE");
    check_disabled([](auto& s) { s.resident_experts = false; }, "allowed prefill graphs with offloaded experts");
    check_disabled([](auto& s) { s.single_rank = false; }, "allowed prefill graphs for multi-rank parallel");
    check_disabled([](auto& s) { s.prefill_chunk = 0; }, "allowed zero prefill_chunk");
    check_disabled([](auto& s) { s.prefill_chunk = s.max_context + 1; }, "allowed chunk > max_context");

    ScopedEnvVar env("CUDA_GRAPH_DISABLE");
    env.clear();
    require(!q4::prefill_graph_env_disabled(), "unset CUDA_GRAPH_DISABLE reported disabled");
    env.set("0");
    require(!q4::prefill_graph_env_disabled(), "CUDA_GRAPH_DISABLE=0 reported disabled");
    env.set("1");
    require(q4::prefill_graph_env_disabled(), "CUDA_GRAPH_DISABLE=1 did not disable prefill graphs");
}

void test_prefill_graph_selection_and_fallbacks() {
    constexpr std::uint32_t max_ctx = 262144;
    const auto widths               = q4::prefill_graph_widths(4096);
    const q4::PrefillGraphRequest eligible{.graphs_ready      = true,
                                           .is_prefill        = true,
                                           .packed_mode       = true,
                                           .host_ple          = false,
                                           .offloaded_experts = false,
                                           .parallel          = false,
                                           .any_subspace      = false,
                                           .any_lora          = false,
                                           .segments          = 1,
                                           .tokens            = 2048,
                                           .visible           = 2048};

    // Exact width & bucket matching across adaptive 2048 and full 4096 workhorse widths.
    const std::array<std::tuple<std::uint32_t, std::uint32_t, ops::ContextBucket>, 7> cases{{
        {2048, 2048, ops::ContextBucket::K2},
        {2048, 2049, ops::ContextBucket::K8},
        {2048, 16385, ops::ContextBucket::K32},
        {2048, 262144, ops::ContextBucket::K256},
        {4096, 4096, ops::ContextBucket::K8},
        {4096, 65536, ops::ContextBucket::K64},
        {4096, 262144, ops::ContextBucket::K256},
    }};
    for (const auto& [tok, vis, expected_bucket] : cases) {
        auto req    = eligible;
        req.tokens  = tok;
        req.visible = vis;
        const auto key = q4::select_prefill_graph_key(req, widths, max_ctx);
        require(key.has_value() && key->tokens == tok && key->bucket == expected_bucket,
                "eligible single-segment prefill did not select expected PrefillGraphKey");
    }

    // Non-workhorse widths (including short tails) MUST fall back to eager (zero unsafe padding
    // that could corrupt GDN/KV state).
    for (const std::uint32_t uncaptured :
         {1U, 16U, 32U, 64U, 128U, 256U, 512U, 1000U, 2047U, 2049U, 3000U, 4095U}) {
        auto req    = eligible;
        req.tokens  = uncaptured;
        req.visible = std::max(uncaptured, 4096U);
        require(!q4::select_prefill_graph_key(req, widths, max_ctx).has_value(),
                "uncaptured prefill width unexpectedly matched a graph instead of falling back");
    }

    // Unsupported modes MUST cleanly fall back to eager.
    const auto check_fallback = [&](auto mutate, const char* msg) {
        auto req = eligible;
        mutate(req);
        require(!q4::select_prefill_graph_key(req, widths, max_ctx).has_value(), msg);
    };
    check_fallback([](auto& r) { r.graphs_ready = false; }, "matched when graphs not ready");
    check_fallback([](auto& r) { r.is_prefill = false; }, "matched non-prefill forward");
    check_fallback([](auto& r) { r.packed_mode = false; }, "matched unpacked vision/readout mode");
    check_fallback([](auto& r) { r.host_ple = true; }, "matched Host/Disk PLE mode");
    check_fallback([](auto& r) { r.offloaded_experts = true; }, "matched offloaded experts");
    check_fallback([](auto& r) { r.parallel = true; }, "matched multi-rank parallel");
    check_fallback([](auto& r) { r.any_subspace = true; }, "matched subspace overlay request");
    check_fallback([](auto& r) { r.any_lora = true; }, "matched LoRA overlay request");
    check_fallback([](auto& r) { r.segments = 0; }, "matched zero segments");
    check_fallback([](auto& r) { r.segments = 2; }, "matched B=2 packed prefill");
    check_fallback([](auto& r) { r.segments = 4; }, "matched B=4 packed prefill");
    check_fallback([](auto& r) { r.tokens = 0; }, "matched zero tokens");
    check_fallback([](auto& r) { r.visible = r.tokens - 1; }, "matched visible < tokens");
    check_fallback([](auto& r) { r.visible = max_ctx + 1; }, "matched visible > max_context");
    require(!q4::select_prefill_graph_key(eligible, {}, max_ctx).has_value(),
            "matched with empty captured_widths");
}

void test_adaptive_chunk_policy() {
    require(q4::kAdaptiveConcurrentPrefillChunk == 2048U, "concurrent chunk cap must be 2048");
    for (const std::uint32_t small : {0U, 256U, 1024U, 2048U}) {
        require(q4::adaptive_prefill_chunk(small, false) == small &&
                    q4::adaptive_prefill_chunk(small, true) == small,
                "configured_chunk <= 2048 should remain invariant");
    }
    for (const std::uint32_t large : {3072U, 4096U, 8192U}) {
        require(q4::adaptive_prefill_chunk(large, false) == large,
                "solo prefill did not receive full configured_chunk");
        require(q4::adaptive_prefill_chunk(large, true) == 2048U,
                "concurrent prefill with active decode did not throttle to 2048");
    }
}

q4::WorkContract make_contract(std::uint32_t prefill_chunk) {
    return {{.max_context     = kMaxContext,
             .max_concurrency = kBatch,
             .prefill_chunk   = prefill_chunk,
             .draft_tokens    = 0,
             .kv_storage      = KvCacheStorage::BFloat16,
             .purpose         = EnginePurpose::Generation,
             .context_cache   = true},
            257,
            257,
            false,
            false,
            kMaxContext,
            std::make_shared<const models::BatchExecutionPlan>(
                models::make_batch_execution_spec(kBatch, 1, false))};
}

class StubExecutor final : public rt::Executor<q4::ExecutionTypes> {
public:
    explicit StubExecutor(q4::WorkContract contract)
        : rt::Executor<q4::ExecutionTypes>(kBatch), contract_(std::move(contract)) {}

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
            events_.emplace_back(rt::ResultReady<q4::ExecutionTypes>{ticket, q4::ContextResult{}});
            retire(ticket);
            return ticket;
        }
        work_ = std::move(work);
        result_.rows.clear();
        last_prefill_row_tokens.clear();
        const auto* forward = std::get_if<q4::ForwardWork>(&work_.operation);
        for (const auto& row : q4::work_rows(work_)) {
            auto& output     = result_.rows.emplace_back();
            output.processed = row.ids.size();
            if (forward && forward->kind == q4::ForwardKind::Prefill)
                last_prefill_row_tokens.push_back(static_cast<std::uint32_t>(row.ids.size()));
            if (row.sample || (forward && forward->sample == q4::SampleKind::NextToken)) {
                output.tokens = {static_cast<TokenId>(10 + result_.rows.size())};
            }
        }
        events_.emplace_back(rt::ResultReady<q4::ExecutionTypes>{
            ticket, result_, {q4::ExecutionTypes::describe_work(work_), {}, {}}});
        return ticket;
    }

    void supply(rt::ExecutionTicket, rt::DecisionInput) override {
        throw std::logic_error("unexpected decision in StubExecutor");
    }

    rt::CommitReceipt commit(rt::ExecutionTicket ticket, q4::Commit value) override {
        contract_.validate_commit(work_, result_.rows, value);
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

    std::vector<std::uint32_t> last_prefill_row_tokens;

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
};

template <class Event>
Event next_event(q4::Session& session) {
    for (int i = 0; i < 64; ++i)
        if (auto event = session.poll())
            if (auto* result = std::get_if<Event>(&event->result)) return std::move(*result);
    throw std::runtime_error("expected Session event did not arrive");
}

q4::SessionPlan make_session_plan(const q4::WorkContract& spec) {
    q4::SessionPlan plan{spec.shape, spec.batches};
    plan.checkpoint_interval = 16384;
    plan.context = {.ranks                 = {{0, 2ULL << 20, 0}},
                    .state                 = {32, {{0, {{0, 256, 256}}}}},
                    .pools                 = {{.pool_id       = 0,
                                               .logical_pages = 1024,
                                               .histories     = 32,
                                               .page_capacity = 256,
                                               .table_rows    = kBatch,
                                               .parts         = {{0, {512, 256}}}}},
                    .metadata_budget_bytes = 16ULL << 20};
    return plan;
}

models::qwen::PreparedPrompt make_prompt(std::uint32_t count, TokenId fill,
                                         std::vector<std::uint32_t> explicit_captures = {}) {
    models::qwen::PreparedPromptData data;
    data.token_ids.assign(count, fill);
    data.token_types.resize(count);
    data.positions.resize(3 * count);
    for (std::uint32_t axis = 0; axis < 3; ++axis)
        std::iota(data.positions.begin() + axis * count,
                  data.positions.begin() + (axis + 1) * count, 0);
    for (const auto frontier : explicit_captures) {
        data.context_cache.opportunities.push_back(
            {.kind     = PromptCacheMarkerKind::SharedStablePrefix,
             .evidence = SharedCandidateEvidence::EngineStructural,
             .frontier = frontier});
    }
    return models::qwen::FrontendTestAccess::from_data(std::move(data));
}

q4::SequenceHandle bind_lane(q4::Session& session, std::uint32_t lane, std::uint32_t count,
                         bool allow_packed = false, bool allow_reuse = false,
                         std::vector<std::uint32_t> explicit_captures = {}) {
    rt::ResolvedExecutionOptions opts{.requested_output_tokens = 8,
                                      .allow_prefix_reuse      = allow_reuse,
                                      .allow_packed_prefill    = allow_packed};
    auto base = session.plan_request(
        make_prompt(count, static_cast<TokenId>(20 + lane), std::move(explicit_captures)), opts);
    const auto source = session.inspect_source(base, {});
    require(source && session.start_binding(base, {lane}, *source, nullptr,
                                            q4::ExecutionUnitKind::Prefill, count),
            "could not start prefill binding");
    auto progress = next_event<q4::ContextProgress>(session);
    require(progress.published && progress.sequence, "binding was not published");
    return *progress.sequence;
}

void test_adaptive_session_solo_vs_concurrent(
    const std::shared_ptr<const q4::ModelDefinition>& definition) {
    const auto spec = make_contract(4096);
    StubExecutor executor(spec);
    q4::Session session(q4::prepare_session(definition, make_session_plan(spec)), executor);

    // 1. Solo prefill gets full 4096 chunk.
    const auto lane_a = bind_lane(session, 0, 14000);
    require(session.prefill_budget_policy().max_tokens_global == 4096 &&
                session.prefill_budget_policy().max_tokens_per_placement == 4096,
            "solo prefill budget policy was not 4096");
    require(session.prefill_candidate(lane_a).unit_max_tokens == 4096,
            "solo prefill candidate did not advertise 4096 tokens");
    const q4::ExecutionUnit unit_a_4096{lane_a, q4::ExecutionUnitKind::Prefill, 4096};
    require(bool(session.reserve_units({&unit_a_4096, 1})) &&
                session.start_prefill(lane_a).has_value(),
            "solo 4096 prefill failed to start");
    const auto step1 = next_event<q4::PrefillProgress>(session);
    require(step1.rows.size() == 1 && step1.rows[0].processed_prompt_tokens == 4096 &&
                executor.last_prefill_row_tokens == std::vector<std::uint32_t>{4096},
            "solo prefill did not execute full 4096 chunk");
    require(session.decode_frontier(lane_a) == 4096, "lane_a frontier after solo step != 4096");

    // 2. A second lane still in Phase::Prefill must NOT throttle solo 4096.
    const auto lane_b = bind_lane(session, 1, 64);
    require(session.prefill_budget_policy().max_tokens_global == 4096 &&
                session.prefill_candidate(lane_a).unit_max_tokens == 4096,
            "peer in Phase::Prefill should not throttle 4096 chunk");

    // 3. Reserve a 4096 permit for lane_a BEFORE lane_b transitions into Phase::Active, then
    // transition lane_b to Phase::Active (decode-ready).
    require(bool(session.reserve_units({&unit_a_4096, 1})),
            "could not reserve solo 4096 permit on lane_a");
    const q4::ExecutionUnit unit_b{lane_b, q4::ExecutionUnitKind::Prefill, 64};
    require(bool(session.reserve_units({&unit_b, 1})) && session.start_prefill(lane_b).has_value(),
            "lane_b short prefill failed");
    auto b_done = next_event<q4::PrefillProgress>(session);
    require(b_done.pending && b_done.rows[0].complete, "lane_b did not sample first token");
    const std::array active_decision{rt::CommitDecision{.accepted_tokens = 1}};
    const auto b_committed = session.commit(std::move(*b_done.pending), active_decision);
    require(b_committed.rows[0].disposition == rt::CommitDisposition::Active,
            "lane_b did not enter Phase::Active");
    (void)next_event<rt::ExecutionComplete>(session);

    // 4. With lane_b in Phase::Active, prefill immediately throttles to 2048 even on lane_a's
    // pre-existing 4096 permit.
    require(session.prefill_budget_policy().max_tokens_global == 2048 &&
                session.prefill_budget_policy().max_tokens_per_placement == 2048,
            "active decode lane did not throttle prefill_budget_policy to 2048");
    require(session.prefill_candidate(lane_a).unit_max_tokens == 2048,
            "active decode lane did not throttle prefill_candidate to 2048");
    require(session.start_prefill(lane_a).has_value(),
            "downgraded prefill from pre-existing 4096 permit failed");
    const auto step2 = next_event<q4::PrefillProgress>(session);
    require(step2.rows[0].processed_prompt_tokens == 2048 &&
                executor.last_prefill_row_tokens == std::vector<std::uint32_t>{2048},
            "downgraded prefill did not execute 2048 tokens");
    require(session.decode_frontier(lane_a) == 6144, "lane_a frontier != 6144");

    // 5. Fresh reservation while lane_b is Active also executes exact 2048 tokens.
    require(bool(session.reserve_units({&unit_a_4096, 1})) &&
                session.start_prefill(lane_a).has_value(),
            "concurrent 2048 prefill failed");
    const auto step3 = next_event<q4::PrefillProgress>(session);
    require(step3.rows[0].processed_prompt_tokens == 2048 &&
                executor.last_prefill_row_tokens == std::vector<std::uint32_t>{2048},
            "fresh concurrent prefill did not execute 2048 tokens");
    require(session.decode_frontier(lane_a) == 8192, "lane_a frontier != 8192");

    // 6. Reserve a 2048-capped permit while lane_b is Active, then abort lane_b so decode clears;
    // re-reserving grows the permit to 4096 and resumes full solo 4096 chunking.
    require(bool(session.reserve_units({&unit_a_4096, 1})),
            "could not reserve concurrent permit before aborting decode lane");
    require(session.abort(lane_b).status == rt::ConsumeStatus::Consumed,
            "could not abort active decode lane_b");
    require(session.prefill_budget_policy().max_tokens_global == 4096 &&
                session.prefill_candidate(lane_a).unit_max_tokens == 4096,
            "aborting decode lane did not restore solo 4096 chunk");
    require(bool(session.reserve_units({&unit_a_4096, 1})) &&
                session.start_prefill(lane_a).has_value(),
            "growing permit from 2048 to 4096 after decode exit failed");
    const auto step4 = next_event<q4::PrefillProgress>(session);
    require(step4.rows[0].processed_prompt_tokens == 4096 &&
                executor.last_prefill_row_tokens == std::vector<std::uint32_t>{4096},
            "restored solo prefill did not execute 4096 tokens");
    require(session.decode_frontier(lane_a) == 12288, "lane_a frontier != 12288");

    // 7. A resident lane in Phase::Finished must NOT throttle solo 4096.
    const auto lane_c = bind_lane(session, 2, 32);
    const q4::ExecutionUnit unit_c{lane_c, q4::ExecutionUnitKind::Prefill, 32};
    require(bool(session.reserve_units({&unit_c, 1})) && session.start_prefill(lane_c).has_value(),
            "lane_c short prefill failed");
    auto c_done = next_event<q4::PrefillProgress>(session);
    require(c_done.pending && c_done.rows[0].complete, "lane_c did not sample");
    const std::array finish_decision{
        rt::CommitDecision{.accepted_tokens = 1, .terminal = true}};
    const auto c_committed = session.commit(std::move(*c_done.pending), finish_decision);
    require(c_committed.rows[0].disposition == rt::CommitDisposition::Finishable,
            "lane_c did not enter Phase::Finished");
    (void)next_event<rt::ExecutionComplete>(session);
    require(session.prefill_budget_policy().max_tokens_global == 4096,
            "Phase::Finished lane unexpectedly throttled solo 4096 budget");
    require(session.finish(lane_c).status == rt::ConsumeStatus::Consumed &&
                session.abort(lane_a).status == rt::ConsumeStatus::Consumed,
            "cleanup failed");
}

void test_adaptive_session_packed_and_capture(
    const std::shared_ptr<const q4::ModelDefinition>& definition) {
    const auto spec = make_contract(4096);
    StubExecutor executor(spec);
    q4::Session session(q4::prepare_session(definition, make_session_plan(spec)), executor);

    // Packed opt-in prefill shares the 4096 solo budget and caps at 2048 when decode is Active.
    const auto p0 = bind_lane(session, 0, 6000, true);
    const auto p1 = bind_lane(session, 1, 6000, true);
    const std::array packed_members{p0, p1};
    const std::array units_2048{q4::ExecutionUnit{p0, q4::ExecutionUnitKind::Prefill, 2048},
                                q4::ExecutionUnit{p1, q4::ExecutionUnitKind::Prefill, 2048}};
    const std::array grants_2048{rt::PrefillGrant{2048}, rt::PrefillGrant{2048}};
    require(bool(session.reserve_units(units_2048)) &&
                session.start_prefill(packed_members, grants_2048).has_value(),
            "solo packed prefill failed to submit combined 4096 tokens");
    const auto packed_solo = next_event<q4::PrefillProgress>(session);
    require(packed_solo.rows.size() == 2 && packed_solo.rows[0].processed_prompt_tokens == 2048 &&
                packed_solo.rows[1].processed_prompt_tokens == 2048,
            "solo packed prefill did not advance 2048+2048");

    // Transition lane 2 into Phase::Active.
    const auto dec = bind_lane(session, 2, 32);
    const q4::ExecutionUnit unit_dec{dec, q4::ExecutionUnitKind::Prefill, 32};
    require(bool(session.reserve_units({&unit_dec, 1})) && session.start_prefill(dec).has_value(),
            "decode lane prefill failed");
    auto dec_done = next_event<q4::PrefillProgress>(session);
    const std::array active_decision{rt::CommitDecision{.accepted_tokens = 1}};
    (void)session.commit(std::move(*dec_done.pending), active_decision);
    (void)next_event<rt::ExecutionComplete>(session);

    // Combined grants > 2048 are rejected while decode is active; 1024+1024 = 2048 succeeds.
    require(bool(session.reserve_units(units_2048)), "could not reserve concurrent packed units");
    rejects<std::logic_error>(
        [&] { (void)session.start_prefill(packed_members, grants_2048); },
        "concurrent packed prefill exceeded throttled 2048 token budget");
    const std::array grants_1024{rt::PrefillGrant{1024}, rt::PrefillGrant{1024}};
    require(session.start_prefill(packed_members, grants_1024).has_value(),
            "concurrent packed prefill at 1024+1024=2048 failed");
    const auto packed_conc = next_event<q4::PrefillProgress>(session);
    require(packed_conc.rows[0].processed_prompt_tokens == 1024 &&
                packed_conc.rows[1].processed_prompt_tokens == 1024,
            "concurrent packed prefill did not advance 1024+1024");
    require(session.abort(p0).status == rt::ConsumeStatus::Consumed &&
                session.abort(p1).status == rt::ConsumeStatus::Consumed &&
                session.abort(dec).status == rt::ConsumeStatus::Consumed,
            "packed cleanup failed");

    // Capture boundary at 3000 reserved while solo survives throttling to 2048 and hits cleanly at
    // 3000 on the following chunk.
    const auto cap_lane = bind_lane(session, 0, 5000, false, true, {3000});
    const q4::ExecutionUnit cap_unit{cap_lane, q4::ExecutionUnitKind::Prefill, 4096};
    require(bool(session.reserve_units({&cap_unit, 1})), "could not reserve capture window");
    const auto cap = session.prepare_capture(cap_lane);
    require(cap && cap->reserved && cap->frontier == 3000, "did not reserve capture at 3000");

    const auto dec2 = bind_lane(session, 1, 16);
    const q4::ExecutionUnit unit_dec2{dec2, q4::ExecutionUnitKind::Prefill, 16};
    require(bool(session.reserve_units({&unit_dec2, 1})) &&
                session.start_prefill(dec2).has_value(),
            "dec2 prefill failed");
    auto dec2_done = next_event<q4::PrefillProgress>(session);
    (void)session.commit(std::move(*dec2_done.pending), active_decision);
    (void)next_event<rt::ExecutionComplete>(session);

    // First step is throttled to 2048 (stops before capture 3000, does not set capture_ready).
    require(session.start_prefill(cap_lane).has_value(), "throttled pre-capture step failed");
    const auto pre_cap = next_event<q4::PrefillProgress>(session);
    require(pre_cap.rows[0].processed_prompt_tokens == 2048 && !pre_cap.rows[0].capture_ready,
            "pre-capture throttled step did not stop cleanly at 2048");

    // Second step advances 2048 -> 3000 (952 tokens) and hits the reserved capture boundary!
    require(bool(session.reserve_units({&cap_unit, 1})), "could not reserve 2048..3000 step");
    const auto cap_again = session.prepare_capture(cap_lane);
    require(cap_again && cap_again->reserved && cap_again->frontier == 3000,
            "reserved capture at 3000 did not survive throttled step");
    require(session.start_prefill(cap_lane).has_value(), "capture-boundary step failed");
    const auto at_cap = next_event<q4::PrefillProgress>(session);
    require(at_cap.rows[0].processed_prompt_tokens == 952 && at_cap.rows[0].capture_ready &&
                !at_cap.pending,
            "capture boundary did not trigger at exact frontier 3000");
    session.skip_capture(cap_lane);
    require(session.abort(cap_lane).status == rt::ConsumeStatus::Consumed &&
                session.abort(dec2).status == rt::ConsumeStatus::Consumed,
            "capture test cleanup failed");
}

void test_fixed_2048_session_invariant(
    const std::shared_ptr<const q4::ModelDefinition>& definition) {
    const auto spec = make_contract(2048);
    StubExecutor executor(spec);
    q4::Session session(q4::prepare_session(definition, make_session_plan(spec)), executor);

    const auto a = bind_lane(session, 0, 6000);
    require(session.prefill_budget_policy().max_tokens_global == 2048 &&
                session.prefill_candidate(a).unit_max_tokens == 2048,
            "fixed 2048 solo policy mismatch");
    const auto b = bind_lane(session, 1, 16);
    const q4::ExecutionUnit ub{b, q4::ExecutionUnitKind::Prefill, 16};
    require(bool(session.reserve_units({&ub, 1})) && session.start_prefill(b).has_value(),
            "fixed 2048 decode probe failed");
    auto b_done = next_event<q4::PrefillProgress>(session);
    const std::array active_decision{rt::CommitDecision{.accepted_tokens = 1}};
    (void)session.commit(std::move(*b_done.pending), active_decision);
    (void)next_event<rt::ExecutionComplete>(session);

    require(session.prefill_budget_policy().max_tokens_global == 2048 &&
                session.prefill_candidate(a).unit_max_tokens == 2048,
            "fixed 2048 concurrent policy mismatch");
    require(session.abort(a).status == rt::ConsumeStatus::Consumed &&
                session.abort(b).status == rt::ConsumeStatus::Consumed,
            "fixed 2048 cleanup failed");
}

void test_adaptive_session_replay_and_single_segment_packed(
    const std::shared_ptr<const q4::ModelDefinition>& definition) {
    const auto spec = make_contract(4096);
    StubExecutor executor(spec);
    q4::Session session(q4::prepare_session(definition, make_session_plan(spec)), executor);
    const std::array active_decision{rt::CommitDecision{.accepted_tokens = 1}};

    // 1. Replay adaptive throttling: advance a sequence to frontier 8192, pause with
    // ReleaseAndReplay, then resume into Phase::Replay while another lane is Phase::Active.
    // Concurrent replay MUST throttle to 2048; once the active decode lane exits, solo replay
    // restores full 4096 chunks.
    const auto replay_base = session.plan_request(
        make_prompt(8192, 33),
        {.requested_output_tokens = 8, .allow_prefix_reuse = false, .allow_packed_prefill = false});
    const auto replay_src = session.inspect_source(replay_base, {});
    require(replay_src && session.start_binding(replay_base, {0}, *replay_src, nullptr,
                                                q4::ExecutionUnitKind::Prefill, 8192),
            "could not bind sequence for replay test");
    auto bound0 = next_event<q4::ContextProgress>(session);
    require(bound0.published && bound0.sequence, "replay test binding was not published");
    const auto seq0 = *bound0.sequence;

    const q4::ExecutionUnit u4096{seq0, q4::ExecutionUnitKind::Prefill, 4096};
    require(bool(session.reserve_units({&u4096, 1})) && session.start_prefill(seq0).has_value(),
            "first 4096 prefill for replay setup failed");
    (void)next_event<q4::PrefillProgress>(session);
    require(bool(session.reserve_units({&u4096, 1})) && session.start_prefill(seq0).has_value(),
            "second 4096 prefill for replay setup failed");
    auto prefill_done = next_event<q4::PrefillProgress>(session);
    require(prefill_done.pending && prefill_done.rows[0].complete,
            "replay setup sequence did not finish prefill");
    (void)session.commit(std::move(*prefill_done.pending), active_decision);
    (void)next_event<rt::ExecutionComplete>(session);
    require(session.decode_frontier(seq0) == 8192, "replay setup frontier != 8192");

    const rt::PauseAction release_replay{.kind = rt::PauseKind::ReleaseAndReplay};
    require(session.start_pause(seq0, release_replay), "could not start ReleaseAndReplay pause");
    auto paused_evt = next_event<q4::ContextProgress>(session);
    require(paused_evt.published && paused_evt.paused && paused_evt.paused->frontier() == 8192,
            "ReleaseAndReplay pause did not emit ResumeState at frontier 8192");
    auto resume_state = std::move(*paused_evt.paused);

    // Put lane 1 into Phase::Active before resuming seq0 into Phase::Replay.
    const auto dec = bind_lane(session, 1, 16);
    const q4::ExecutionUnit u_dec{dec, q4::ExecutionUnitKind::Prefill, 16};
    require(bool(session.reserve_units({&u_dec, 1})) && session.start_prefill(dec).has_value(),
            "replay test decode peer prefill failed");
    auto dec_done = next_event<q4::PrefillProgress>(session);
    (void)session.commit(std::move(*dec_done.pending), active_decision);
    (void)next_event<rt::ExecutionComplete>(session);

    const auto resume_src =
        session.inspect_source(replay_base, {}, false, {}, {}, {}, &resume_state);
    require(resume_src &&
                session.start_binding(replay_base, {0}, *resume_src, &resume_state,
                                      q4::ExecutionUnitKind::Decode, 1),
            "could not re-bind paused sequence for replay");
    auto resumed = next_event<q4::ContextProgress>(session);
    require(resumed.published && resumed.sequence &&
                resumed.recovery.route == GenerationRecoveryRoute::Replay,
            "re-bound paused sequence did not enter Replay recovery");
    const auto seq_replay = *resumed.sequence;

    const q4::ExecutionUnit u_replay{seq_replay, q4::ExecutionUnitKind::Replay, 4096};
    require(bool(session.reserve_units({&u_replay, 1})) &&
                session.start_replay(seq_replay).has_value(),
            "concurrent replay step failed to start");
    const auto rep_conc = next_event<q4::ReplayProgress>(session);
    require(rep_conc.processed_tokens == 2048 && !rep_conc.complete && rep_conc.frontier == 2048,
            "active decode lane did not throttle start_replay to 2048 tokens");

    // Abort the active decode lane; solo replay must immediately restore 4096-token chunks.
    require(session.abort(dec).status == rt::ConsumeStatus::Consumed,
            "could not abort decode lane during replay test");
    require(bool(session.reserve_units({&u_replay, 1})) &&
                session.start_replay(seq_replay).has_value(),
            "solo replay step failed to start");
    const auto rep_solo = next_event<q4::ReplayProgress>(session);
    require(rep_solo.processed_tokens == 4096 && !rep_solo.complete && rep_solo.frontier == 6144,
            "solo start_replay did not restore full 4096-token chunk");
    require(session.abort(seq_replay).status == rt::ConsumeStatus::Consumed,
            "replay test cleanup failed");

    // 2. B=2 packed batch with 1 active 2048-token segment + 1 zero-token sampled cache hit
    // (produces packed.segments.size() == 1 in RankProgramImpl, matching prefill graph eligibility
    // while sampling the zero-token hit row eagerly in prepare_decision).
    const auto active_row = bind_lane(session, 0, 5000, true);
    const auto hit_row    = bind_lane(session, 1, 32, true, true, {32});
    const q4::ExecutionUnit u_hit{hit_row, q4::ExecutionUnitKind::Prefill, 32};
    require(bool(session.reserve_units({&u_hit, 1})), "could not reserve hit_row boundary");
    const auto hit_cap = session.prepare_capture(hit_row);
    require(hit_cap && hit_cap->reserved, "could not prepare hit_row capture");
    require(session.start_prefill(hit_row).has_value(), "hit_row boundary prefill failed");
    const auto hit_pf = next_event<q4::PrefillProgress>(session);
    require(hit_pf.rows[0].capture_ready && !hit_pf.pending,
            "hit_row did not stop at capture boundary");
    session.skip_capture(hit_row);
    require(session.prefill_candidate(hit_row).zero_token_sample,
            "hit_row did not become zero-token sample candidate");

    // Add a competing decode lane so the shared budget is throttled to 2048.
    const auto dec2 = bind_lane(session, 2, 16);
    const q4::ExecutionUnit u_dec2{dec2, q4::ExecutionUnitKind::Prefill, 16};
    require(bool(session.reserve_units({&u_dec2, 1})) && session.start_prefill(dec2).has_value(),
            "dec2 prefill failed");
    auto dec2_done = next_event<q4::PrefillProgress>(session);
    (void)session.commit(std::move(*dec2_done.pending), active_decision);
    (void)next_event<rt::ExecutionComplete>(session);

    const std::array mixed_members{active_row, hit_row};
    const std::array mixed_units{q4::ExecutionUnit{active_row, q4::ExecutionUnitKind::Prefill, 2048},
                                 q4::ExecutionUnit{hit_row, q4::ExecutionUnitKind::Prefill, 0}};
    const std::array mixed_grants{rt::PrefillGrant{2048}, rt::PrefillGrant{0}};
    require(bool(session.reserve_units(mixed_units)) &&
                session.start_prefill(mixed_members, mixed_grants).has_value(),
            "B=2 packed batch (1 active 2048-tok segment + 1 zero-token hit) failed to start");
    auto mixed = next_event<q4::PrefillProgress>(session);
    require(mixed.pending && mixed.rows.size() == 2 &&
                mixed.rows[0].processed_prompt_tokens == 2048 && !mixed.rows[0].complete &&
                mixed.rows[1].processed_prompt_tokens == 0 && mixed.rows[1].complete &&
                executor.last_prefill_row_tokens == std::vector<std::uint32_t>({2048, 0}),
            "B=2 single-active-segment packed prefill misreported extents or sampling");
    const std::array mixed_decisions{rt::CommitDecision{},
                                     rt::CommitDecision{.accepted_tokens = 1, .terminal = true}};
    const auto mixed_commit = session.commit(std::move(*mixed.pending), mixed_decisions);
    require(mixed_commit.rows[0].disposition == rt::CommitDisposition::Active &&
                mixed_commit.rows[1].disposition == rt::CommitDisposition::Finishable,
            "B=2 single-active-segment packed commit disposition mismatch");
    (void)next_event<rt::ExecutionComplete>(session);
    require(session.finish(hit_row).status == rt::ConsumeStatus::Consumed &&
                session.abort(active_row).status == rt::ConsumeStatus::Consumed &&
                session.abort(dec2).status == rt::ConsumeStatus::Consumed,
            "B=2 packed test cleanup failed");
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("expected one Qwen4Exp fixture path");
        test_prefill_graph_widths();
        test_prefill_graph_buckets();
        test_prefill_graph_warmup_buckets();
        test_prefill_graph_support_and_env();
        test_prefill_graph_selection_and_fallbacks();
        test_adaptive_chunk_policy();

        const artifact::Reader reader(argv[1]);
        const auto definition = q4::read_definition(reader);
        test_adaptive_session_solo_vs_concurrent(definition);
        test_adaptive_session_packed_and_capture(definition);
        test_fixed_2048_session_invariant(definition);
        test_adaptive_session_replay_and_single_segment_packed(definition);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
