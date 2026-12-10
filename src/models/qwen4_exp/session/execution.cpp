#include "models/qwen4_exp/session/internal.h"

#include "models/common/speculative/growth.h"

#include <algorithm>

namespace ninfer::models::qwen4_exp {
namespace {
using Kind = detail::ComputeTransaction::Kind;

void submit(detail::SessionImpl& session, runtime::ExecutionReservation reservation, Work work) {
    auto& tx = *session.compute;
    plan_work_batch(work, *session.plan.batches);
    tx.context.prepare_actions();
    work.actions = session.actions(tx.context);
    tx.ticket    = session.executor->submit(std::move(reservation), std::move(work));
    for (auto h : tx.members) session.sequence(h).computing = true;
    tx.context.mark_submitted();
    if (tx.vision_id) session.vision_window.submitted(tx.vision_id, tx.ticket);
}

std::optional<PlePrefetch> prefetch(const detail::SessionImpl& p, const detail::Sequence& s,
                                    std::uint32_t begin, std::uint32_t limit) {
    const auto end = p.window_end(s, begin, limit);
    if (end == begin) return {};
    const auto eos = p.definition->config().text.ple.eos;
    std::vector<TokenId> tokens;
    s.ledger.copy(begin, end, tokens);
    return PlePrefetch{p.member(s),
                       begin,
                       {begin >= 2 ? s.ledger[begin - 2] : eos, begin ? s.ledger[begin - 1] : eos},
                       std::move(tokens)};
}

bool needs_dflash2_prefill_context(const detail::SessionImpl& p, const detail::Sequence& s,
                                   std::uint32_t begin, std::uint32_t end) noexcept {
    const auto& dflash2 = p.definition->config().dflash2;
    if (!dflash2 || p.shape.speculative_backend != SpeculativeBackend::DFlash2 ||
        p.shape.draft_tokens == 0 || end <= begin || dflash2->sliding_window == 0)
        return false;
    const std::uint64_t window = dflash2->sliding_window;
    const auto prompt          = s.request->summary.prompt_tokens;
    const bool publish         = s.request->summary.publish_continuation;
    const bool decode_after    = s.request->summary.requested_output_tokens > 1;
    // Read-only single-token requests neither decode nor publish a reusable checkpoint.
    if (!decode_after && !publish) return false;
    if (prompt >= end && std::uint64_t(prompt - end) < window) return true;
    if (!publish) return false;
    for (std::size_t i = s.next_capture; i < s.captures.size(); ++i) {
        const auto frontier = s.captures[i].frontier;
        if (frontier >= end && std::uint64_t(frontier - end) < window) return true;
    }
    const auto& advice = s.request->prompt.context_cache;
    if (advice.automatic_checkpoints) {
        const std::uint64_t interval = p.plan.checkpoint_interval;
        if (interval == 0) return true;
        // runtime::intermediate_capture can pick a semantic boundary up to interval/4 before
        // last_saved + interval; keep DFlash2 active once end is within window of that earliest
        // possible automatic checkpoint.
        const std::uint64_t next_target = std::uint64_t(s.last_saved) + interval;
        if (std::uint64_t(end) + window + interval / 4 >= next_target) return true;
    }
    return false;
}

bool needs_dflash2_replay_context(const detail::SessionImpl& p, const detail::Sequence& s,
                                  std::uint32_t begin, std::uint32_t end) noexcept {
    const auto& dflash2 = p.definition->config().dflash2;
    if (!dflash2 || p.shape.speculative_backend != SpeculativeBackend::DFlash2 ||
        p.shape.draft_tokens == 0 || end <= begin || dflash2->sliding_window == 0)
        return false;
    const std::uint64_t window = dflash2->sliding_window;
    return end >= s.replay_target || std::uint64_t(s.replay_target - end) < window;
}
bool has_competing_decode_lane(const detail::SessionImpl& p) noexcept {
    return std::ranges::any_of(p.sequences, [](const auto& seq) {
        return seq && seq->phase == detail::Phase::Active;
    });
}

std::uint32_t effective_prefill_chunk(const detail::SessionImpl& p) noexcept {
    return adaptive_prefill_chunk(p.shape.prefill_chunk, has_competing_decode_lane(p));
}
} // namespace

// Fork: opt-in multi-sequence packed prefill. Default Chat/Anthropic/Responses requests set
// allow_packed_prefill=false and remain exclusive (one request per prefill step), preserving
// single-request width invariance. Multi-branch scoring workloads (System One, /v1/rerank,
// /v1/score) set allow_packed_prefill=true so eligible branches coalesce up to max_concurrency.
runtime::PrefillBudgetPolicy Session::prefill_budget_policy() const noexcept {
    const auto& shape = impl_->shape;
    const auto chunk  = effective_prefill_chunk(*impl_);
    return {.max_tokens_global           = chunk,
            .max_tokens_per_placement    = chunk,
            .max_sequences_per_step      = shape.max_concurrency,
            .max_sequences_per_placement = shape.max_concurrency};
}

runtime::PrefillCandidateInfo Session::prefill_candidate(SequenceHandle handle) const {
    const auto& p = *impl_;
    const auto& s = p.sequence(handle);
    if (s.phase != detail::Phase::Prefill)
        throw std::logic_error("prefill candidate is outside prefill");
    const auto begin   = s.continuation.metadata.main_frontier;
    const auto prompt  = s.request->summary.prompt_tokens;
    const auto end     = p.unit_end(s, ExecutionUnitKind::Prefill, 0);
    const bool capture = s.capture && s.captures[s.next_capture].frontier == begin;
    // Prompt-wide readouts (prompt_positions, reasoning feature, hidden taps) run alone through
    // the unpacked prefill route. Generated-token logprobs are supported in packed prefill when
    // allow_packed_prefill is set; default Chat requests stay exclusive.
    const bool prompt_readouts = !s.request->logprobs.prompt_positions.empty() ||
                                 s.request->reasoning_feature_position.has_value() ||
                                 !s.request->hidden_layers.empty();
    const bool exclusive =
        !s.request->allow_packed_prefill || prompt_readouts ||
        (s.request->vision && begin < end &&
         std::ranges::any_of(s.request->vision->units, [&](const models::vision::Unit& unit) {
             return unit.token_begin < end && begin < unit.end();
         }));
    return {.placement         = placement(handle),
            .remaining_tokens  = prompt - begin,
            .unit_max_tokens   = end - begin,
            .exclusive         = exclusive,
            .zero_token_sample = begin == prompt && !capture};
}

std::optional<runtime::ExecutionTicket> Session::start_prefill(SequenceHandle handle,
                                                               bool constrained) {
    if (impl_->compute) return {};
    const runtime::PrefillGrant grant{prefill_candidate(handle).unit_max_tokens, constrained};
    return start_prefill({&handle, 1}, {&grant, 1});
}

std::optional<runtime::ExecutionTicket>
Session::start_prefill(std::span<const SequenceHandle> members,
                       std::span<const runtime::PrefillGrant> grants) {
    auto& p = *impl_;
    if (p.compute) return {};
    if (members.empty() || members.size() > p.shape.max_concurrency ||
        grants.size() != members.size())
        throw std::logic_error("invalid prefill membership");
    std::vector<std::uint32_t> ends;
    ends.reserve(members.size());
    const auto mark         = p.next_membership_mark();
    std::uint32_t remaining = effective_prefill_chunk(p);
    for (std::size_t b = 0; b < members.size(); ++b) {
        auto& s = p.sequence(members[b]);
        if (s.phase != detail::Phase::Prefill || !s.permit ||
            s.permit->kind != ExecutionUnitKind::Prefill || s.capture_pending ||
            s.membership_mark == mark)
            throw std::logic_error("prefill has no distinct executable unit");
        s.membership_mark = mark;
        const auto info   = prefill_candidate(members[b]);
        const auto begin  = s.continuation.metadata.main_frontier;
        const auto tokens = std::min(grants[b].max_tokens, info.unit_max_tokens);
        const auto end    = std::min(s.permitted_frontier, begin + tokens);
        if ((info.exclusive && members.size() > 1) || (end == begin && !info.zero_token_sample))
            throw std::logic_error("prefill grant has no executable window");
        if (end - begin > remaining)
            throw std::logic_error("prefill grants exceed the shared token budget");
        remaining -= end - begin;
        ends.push_back(end);
    }
    auto reservation = p.executor->try_reserve(runtime::FrameKind::Compute);
    if (!reservation) return {};
    p.compute = std::make_unique<detail::ComputeTransaction>(Kind::Prefill, p.directory);
    auto& tx  = *p.compute;
    try {
        tx.members.assign(members.begin(), members.end());
        tx.rows.reserve(members.size());
        ForwardWork forward;
        forward.kind                     = ForwardKind::Prefill;
        forward.need_speculative_context = false;
        for (std::size_t b = 0; b < members.size(); ++b) {
            auto& s            = p.sequence(members[b]);
            const auto begin   = s.continuation.metadata.main_frontier;
            const auto end     = ends[b];
            const bool capture = s.capture && s.captures[s.next_capture].frontier == end;
            forward.need_speculative_context |= needs_dflash2_prefill_context(p, s, begin, end);
            if (end > begin) p.prepare_write(s, end, tx.context);
            auto row              = p.work_row(s, end - begin);
            row.sample            = end == s.request->summary.prompt_tokens && !capture;
            row.constrained       = row.sample && grants[b].constrained;
            row.sampling_position = end;
            if (row.sample) forward.sample = SampleKind::FirstToken;
            tx.rows.push_back(std::move(row));
            if (auto visual = p.prepare_visual(s, begin, end)) {
                tx.vision_id   = visual->window.id;
                forward.visual = std::move(visual);
            }
            if (members.size() == 1)
                forward.prefetch = prefetch(p, s, end, s.request->summary.prompt_tokens);
            // Fork prompt readouts; readout-bearing requests are exclusive, so at most one.
            if (!s.request->logprobs.prompt_positions.empty() ||
                s.request->reasoning_feature_position || !s.request->hidden_layers.empty()) {
                auto& readout            = forward.readout.emplace();
                readout.hidden_layers    = s.request->hidden_layers;
                readout.hidden_tap_point = s.request->hidden_tap_point;
                readout.options          = s.request->logprobs;
                readout.options.prompt_positions.clear();
                for (auto position : s.request->logprobs.prompt_positions) {
                    if (position < begin || position >= end) continue;
                    readout.options.prompt_positions.push_back(position);
                    readout.next_ids.push_back(s.request->prompt.token_ids.at(position + 1));
                }
                if (s.request->reasoning_feature_position &&
                    *s.request->reasoning_feature_position >= begin &&
                    *s.request->reasoning_feature_position < end)
                    readout.feature_position = s.request->reasoning_feature_position;
            }
        }
        forward.rows = tx.rows;
        submit(p, std::move(*reservation), {{}, std::move(forward)});
        return tx.ticket;
    } catch (const std::exception& error) {
        p.executor->fail(error.what());
        throw;
    }
}

std::optional<runtime::ExecutionTicket> Session::start_replay(SequenceHandle handle) {
    auto& p = *impl_;
    auto& s = p.sequence(handle);
    if (p.compute) return {};
    if (s.phase != detail::Phase::Replay || !s.permit || s.capture_pending)
        throw std::logic_error("replay has no executable unit");
    const auto begin = s.continuation.metadata.main_frontier;
    const auto end   = p.window_end(s, begin, std::min(s.permitted_frontier, s.replay_target));
    if (end <= begin) throw std::logic_error("replay has no missing input window");
    auto reservation = p.executor->try_reserve(runtime::FrameKind::Compute);
    if (!reservation) return {};
    p.compute = std::make_unique<detail::ComputeTransaction>(Kind::Replay, p.directory);
    auto& tx  = *p.compute;
    tx.members.push_back(handle);
    try {
        if (end > begin) p.prepare_write(s, end, tx.context);
        tx.rows.push_back(p.work_row(s, end - begin));
        ForwardWork forward;
        forward.kind                     = ForwardKind::Replay;
        forward.need_speculative_context = needs_dflash2_replay_context(p, s, begin, end);
        forward.rows                     = tx.rows;
        forward.visual = p.prepare_visual(s, begin, end);
        if (forward.visual) tx.vision_id = forward.visual->window.id;
        forward.prefetch = prefetch(p, s, end, s.replay_target);
        submit(p, std::move(*reservation), {{}, std::move(forward)});
        return tx.ticket;
    } catch (const std::exception& error) {
        p.executor->fail(error.what());
        throw;
    }
}

std::optional<runtime::ExecutionTicket>
Session::start_decode(std::span<const SequenceHandle> members,
                      std::span<const runtime::RoundBudget> budgets,
                      std::span<const std::uint8_t> constrained) {
    return start_decode_round(members, {.budgets = budgets}, constrained);
}

std::optional<runtime::ExecutionTicket>
Session::start_decode_round(std::span<const SequenceHandle> members,
                            speculative::DecodeRoundRequest selection,
                            std::span<const std::uint8_t> constrained) {
    auto& p = *impl_;
    if (p.compute) return {};
    if (members.empty() || members.size() > p.shape.max_concurrency ||
        !selection.valid_membership(members.size()) ||
        (!constrained.empty() && constrained.size() != members.size()))
        throw std::logic_error("invalid decode members");
    auto reservation = p.executor->try_reserve(runtime::FrameKind::Compute);
    if (!reservation) return {};
    auto pending  = std::make_unique<detail::ComputeTransaction>(Kind::Ordinary, p.directory);
    auto& tx      = *pending;
    bool prepared = false;
    try {
        tx.members.assign(members.begin(), members.end());
        const auto& options   = p.definition->options();
        const bool spec_active = options.mtp() || options.dflash2();
        const bool adaptive_length =
            p.shape.draft_tokens && selection.uses_adaptive_length(p.shape.length_policy);
        const bool measure_cost =
            p.shape.draft_tokens && (adaptive_length || selection.budgets.empty());
        std::vector<speculative::RoundMember> limits;
        std::vector<speculative::AdaptiveRowInput> adaptive;
        std::vector<std::uint32_t> frontiers;
        limits.reserve(members.size());
        if (adaptive_length) adaptive.reserve(members.size());
        if (measure_cost) frontiers.reserve(members.size());
        std::vector<speculative::RowGrowth> growth(members.size());
        const auto mark = p.next_membership_mark();
        for (std::size_t b = 0; b < members.size(); ++b) {
            auto& s      = p.sequence(members[b]);
            const auto f = s.continuation.metadata.main_frontier;
            if (s.phase != detail::Phase::Active || !s.permit ||
                s.permit->kind != ExecutionUnitKind::Decode || s.ledger.size() != f + 1 ||
                f >= p.shape.max_context || s.permitted_frontier < f + 1 ||
                s.membership_mark == mark)
                throw std::logic_error("decode row is not executable");
            s.membership_mark = mark;
            const auto hard   = spec_active && f
                                    ? std::min({p.shape.draft_tokens, selection.draft_budget(b),
                                                p.shape.max_context - f - 1})
                                    : 0U;
            limits.push_back({0, hard, hard});
            if (measure_cost) frontiers.push_back(f);
            if (adaptive_length) adaptive.push_back({limits.back(), f, &s.speculative_state});
            if (hard) {
                growth[b].text.emplace(p.directory.pool(0).histories(), s.histories[0].handle(), f,
                                       f + 1);
                if (options.mtp()) {
                    growth[b].backend.emplace(p.directory.pool(1).histories(),
                                              s.histories[1].handle(),
                                              *s.continuation.metadata.mtp_frontier,
                                              mtp_history_frontier(f + 1));
                }
            }
        }
        grant_windows(p.directory, growth, limits);
        std::vector<speculative::LookupDrafts> candidates;
        if (p.shape.lookup_min_match && !selection.budgets.empty() &&
            std::ranges::any_of(limits, &speculative::RoundMember::granted_limit)) {
            if (options.dflash2()) {
                // DFlash2 supports BOTH in-graph lookup-first bypass (skipping the 5L neural
                // drafter when every active row has a strong >=12-token match that beats the
                // drafter in LookupArbiter) AND hybrid fallback via merge_lookup_proposals.
                tx.lookup_choices.resize(members.size());
                const std::uint32_t bypass_min =
                    std::max(p.shape.lookup_min_match, kDFlash2LookupBypassMinMatch);
                bool any_speculative   = false;
                bool all_prefer_bypass = true;
                for (std::size_t b = 0; b < members.size(); ++b) {
                    auto& s          = p.sequence(members[b]);
                    const auto depth = limits[b].granted_limit;
                    if (!depth) continue;
                    any_speculative = true;
                    if (!s.lookup) s.lookup.emplace(p.shape.lookup_min_match, p.shape.max_context);
                    s.lookup->index.sync(s.ledger.view());
                    auto& choice        = tx.lookup_choices[b];
                    const auto proposed = std::span(choice.drafts.tokens).first(depth);
                    const auto match    = s.lookup->index.propose(proposed);
                    if (match && !std::ranges::any_of(proposed, [&](TokenId id) {
                            return static_cast<std::uint32_t>(id) >=
                                   p.definition->resources().text.public_token_count;
                        })) {
                        choice.match        = match;
                        choice.drafts.count = depth;
                        if (match >= bypass_min && s.lookup->arbiter.prefer_lookup(match, depth)) {
                            choice.used = true;
                        } else {
                            all_prefer_bypass = false;
                        }
                    } else {
                        all_prefer_bypass = false;
                    }
                }
                tx.used_lookup = any_speculative && all_prefer_bypass;
                if (!tx.used_lookup) {
                    for (auto& choice : tx.lookup_choices) choice.used = false;
                }
            } else {
                bool all_matched = true;
                candidates.resize(members.size());
                for (std::size_t b = 0; b < members.size(); ++b) {
                    auto& s          = p.sequence(members[b]);
                    const auto depth = limits[b].granted_limit;
                    if (!depth) continue;
                    if (!s.lookup) s.lookup.emplace(p.shape.lookup_min_match, p.shape.max_context);
                    s.lookup->index.sync(s.ledger.view());
                    auto& candidate     = candidates[b];
                    candidate.count     = depth;
                    const auto proposed = std::span(candidate.tokens).first(depth);
                    if (!s.lookup->index.propose(proposed) ||
                        std::ranges::any_of(proposed, [&](TokenId id) {
                            return static_cast<std::uint32_t>(id) >=
                                   p.definition->resources().text.public_token_count;
                        })) {
                        all_matched = false;
                        break;
                    }
                }
                tx.used_lookup = all_matched;
                if (!all_matched)
                    for (auto& limit : limits)
                        limit.granted_limit = std::min(limit.granted_limit, kLookupNeuralDepth);
            }
        }
        for (std::size_t b = 0; b < adaptive.size(); ++b) adaptive[b].member = limits[b];
        const auto n     = static_cast<std::uint32_t>(members.size());
        const auto shape = p.plan.batches->decode(n, n);
        const auto path  = p.plan.decode_path;
        // The neural cost model includes the learned drafter. A history hit has no such cost.
        const auto policy = tx.used_lookup ? SpeculativeLengthPolicy::Fixed : p.shape.length_policy;
        tx.round = selection.select(policy, shape, path, p.plan.decode_routes.get(), p.cost_model,
                                    limits, adaptive, p.shape.max_context);
        if (!tx.round) return {};
        if (spec_active) {
            tx.could_speculate.reserve(limits.size());
            for (const auto& row : limits) tx.could_speculate.push_back(row.granted_limit > 0);
        }
        if (measure_cost && !tx.used_lookup)
            tx.cost_query = speculative::CostQuery::from_plan(options.speculative, *tx.round,
                                                              frontiers, p.shape.max_context);
        tx.record_online_cost = selection.record_online_cost;
        prepared              = true;
        const auto extents    = tx.round->verify_drafts();
        for (std::size_t b = 0; b < members.size(); ++b) growth[b].prepare(extents[b]);
        for (auto& row : growth) row.adopt();
        for (std::size_t b = 0; b < members.size(); ++b) {
            auto& s = p.sequence(members[b]);
            p.prepare_write(s, s.continuation.metadata.main_frontier + 1 + extents[b], tx.context);
            auto row        = p.work_row(s, 1);
            row.constrained = !constrained.empty() && constrained[b];
            tx.rows.push_back(std::move(row));
        }
        Work work;
        auto geometry =
            spec_active
                ? std::make_shared<const SpeculativeExecutionGeometry>(tx.round->geometry(path))
                : nullptr;
        std::vector<std::pair<SequenceHandle, std::uint32_t>> synced_shortlists;
        if (tx.round->route().mtp_steps || tx.round->route().head_columns) {
            tx.kind = Kind::Mtp;
            MtpWork mtp{tx.rows, {extents.begin(), extents.end()}, shape, std::move(geometry)};
            const auto collect_shortlist = [&] {
                constexpr TokenId kShortlistReuseDevice = -1;
                for (auto member : members) {
                    auto& s             = p.sequence(member);
                    const auto expected = s.continuation.metadata.main_frontier + 1;
                    const bool can_reuse =
                        s.shortlist_synced_generation != 0 &&
                        s.shortlist_synced_generation == s.binding_generation &&
                        s.shortlist_synced_lane == s.lane &&
                        s.shortlist_synced_frontier == expected;
                    if (can_reuse) {
                        mtp.shortlist_tails.push_back({kShortlistReuseDevice});
                    } else {
                        s.proposal_history.update(
                            s.ledger, p.definition->resources().text.public_token_count);
                        mtp.shortlist_tails.push_back(s.proposal_history.ids);
                        synced_shortlists.emplace_back(member, expected);
                    }
                }
            };
            if (options.dflash2()) {
                if (!tx.lookup_choices.empty() &&
                    std::ranges::any_of(tx.lookup_choices,
                                        [](const auto& c) { return c.drafts.count > 0; })) {
                    const auto k = p.shape.draft_tokens;
                    mtp.lookup_drafts.assign(members.size() * k, -1);
                    tx.row_lookup_lengths.assign(members.size(), 0);
                    for (std::size_t b = 0; b < members.size(); ++b) {
                        const auto hit = std::min(tx.lookup_choices[b].drafts.count, extents[b]);
                        tx.row_lookup_lengths[b] = hit;
                        std::copy_n(tx.lookup_choices[b].drafts.tokens.begin(), hit,
                                    mtp.lookup_drafts.begin() + b * k);
                    }
                    mtp.bypass_neural_proposal = tx.used_lookup;
                }
                if (p.shape.dflash2_shortlist && !mtp.bypass_neural_proposal) collect_shortlist();
            } else if (tx.used_lookup) {
                for (std::size_t b = 0; b < members.size(); ++b)
                    mtp.lookup_drafts.insert(mtp.lookup_drafts.end(), candidates[b].tokens.begin(),
                                             candidates[b].tokens.begin() + extents[b]);
            } else if (p.definition->weights().mtp->runtime_shortlist) {
                collect_shortlist();
            }
            work.operation = std::move(mtp);
        } else {
            ForwardWork ordinary{ForwardKind::Ordinary, SampleKind::NextToken, tx.rows};
            ordinary.shape       = shape;
            ordinary.speculative = std::move(geometry);
            work.operation       = std::move(ordinary);
        }
        p.compute = std::move(pending);
        submit(p, std::move(*reservation), std::move(work));
        for (const auto& [member, expected] : synced_shortlists) {
            auto& s                       = p.sequence(member);
            s.shortlist_synced_frontier   = expected;
            s.shortlist_synced_lane       = s.lane;
            s.shortlist_synced_generation = s.binding_generation;
        }
        return tx.ticket;
    } catch (const std::exception& error) {
        if (prepared) p.executor->fail(error.what());
        throw;
    }
}

std::optional<runtime::ExecutionTicket>
Session::start_control(std::span<const SequenceHandle> members, std::span<const TokenId> tokens,
                       std::uint32_t stride) {
    auto& p = *impl_;
    if (p.compute) return {};
    if (members.empty() || members.size() > p.shape.max_concurrency || !stride ||
        stride > p.definition->resources().text.control_tokens->size() ||
        tokens.size() != members.size() * stride)
        throw std::logic_error("invalid forced control window");
    const auto mark = p.next_membership_mark();
    for (std::size_t b = 0; b < members.size(); ++b) {
        auto& s = p.sequence(members[b]);
        if (s.membership_mark == mark) throw std::logic_error("duplicate control member");
        s.membership_mark = mark;
        if (s.phase != detail::Phase::Active || !s.permit ||
            s.permit->kind != ExecutionUnitKind::Control ||
            s.ledger.size() != s.continuation.metadata.main_frontier + 1 ||
            s.continuation.metadata.main_frontier + stride > s.permitted_frontier)
            throw std::logic_error("forced control row is not executable");
    }
    for (const auto id : tokens)
        if (id < 0 || std::uint32_t(id) >= p.definition->resources().text.public_token_count)
            throw std::invalid_argument("forced token is outside vocabulary");
    auto reservation = p.executor->try_reserve(runtime::FrameKind::Compute);
    if (!reservation) return {};
    p.compute = std::make_unique<detail::ComputeTransaction>(Kind::Control, p.directory);
    auto& tx  = *p.compute;
    tx.members.assign(members.begin(), members.end());
    try {
        for (std::size_t b = 0; b < members.size(); ++b) {
            auto& s = p.sequence(members[b]);
            p.prepare_write(s, s.continuation.metadata.main_frontier + stride, tx.context);
            auto row               = p.work_row(s, 1);
            const auto forced      = tokens.subspan(b * stride, stride);
            row.control_last_token = forced.back();
            row.ids.insert(row.ids.end(), forced.begin(), forced.end() - 1);
            row.rope_positions.clear();
            tx.rows.push_back(std::move(row));
        }
        submit(p, std::move(*reservation),
               {{}, ForwardWork{ForwardKind::Control, SampleKind::None, tx.rows, {}}});
        return tx.ticket;
    } catch (const std::exception& error) {
        p.executor->fail(error.what());
        throw;
    }
}

} // namespace ninfer::models::qwen4_exp
