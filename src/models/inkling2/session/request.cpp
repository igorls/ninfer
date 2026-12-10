#include "models/inkling2/session/internal.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ninfer::models::inkling2::detail {

bool RequestPlan::can_checkpoint(std::uint32_t frontier) const {
    if (!frontier) return false;
    return complete_input_frontier(prompt.prefix_view(),
                                   std::min<std::size_t>(frontier, prompt.token_ids.size()));
}

context::InputIdentityView RequestPlan::identity_view(context::TokenView tokens) const {
    return {.tokens = tokens, .media = media};
}

} // namespace ninfer::models::inkling2::detail

namespace ninfer::models::inkling2 {

const runtime::RequestPlanSummary& RequestBasePlan::summary() const noexcept {
    return plan_->summary;
}

const models::frontend::PreparedContextCache& RequestBasePlan::context_cache() const noexcept {
    return plan_->prompt.context_cache;
}

std::optional<PrefixKey> RequestBasePlan::prefix_key(std::uint32_t f) const {
    // Fork: a prefix beyond the first requested prompt readout is never reused.
    if (!plan_->reuse || !f || f > plan_->summary.prompt_tokens || f > plan_->maximum_reuse)
        return {};
    return plan_->query.key(f);
}

std::uint32_t RequestBasePlan::common_prefix_frontier(const RequestBasePlan& other) const {
    if (!plan_ || !other.plan_ || !plan_->reuse || !other.plan_->reuse) return 0;
    const auto limit = std::min({plan_->summary.prompt_tokens, other.plan_->summary.prompt_tokens,
                                 plan_->maximum_reuse, other.plan_->maximum_reuse});
    const auto matched = plan_->query.common_prefix_frontier(other.plan_->query, limit);
    const auto aligned = context::align_media_boundary(plan_->identity_view(), matched);
    return plan_->can_checkpoint(aligned) ? aligned : 0;
}

RequestBasePlan Session::plan_request(PreparedPrompt&& prompt,
                                      const runtime::ResolvedExecutionOptions& options) {
    auto& p           = *impl_;
    auto plan         = std::make_shared<detail::RequestPlan>();
    plan->prompt      = PreparedPromptAccess::take(std::move(prompt));
    const auto& input = plan->prompt;
    const auto count  = input.token_ids.size();
    if (!count || count > p.shape.max_context)
        throw std::invalid_argument("Inkling2 requires a nonempty prepared prompt within capacity");
    if (input.media_payloads.size() != input.identity.media.size())
        throw std::invalid_argument("prepared prompt media payload is incomplete");
    if (!input.identity.media.empty()) {
        if (!p.plan.vision_max_features || !p.plan.model.vision)
            throw std::invalid_argument("Inkling2 Vision was not prepared for this instance");
        plan->vision = vision::prepare_input(input, *p.plan.model.vision,
                                             p.plan.vision_max_features);
    }
    for (const auto id : input.token_ids)
        if (id < 0 || std::uint32_t(id) >= p.plan.model.public_tokens)
            throw std::invalid_argument("prompt token is outside the public vocabulary");
    if (const auto& r = input.identity.rewrite_checkpoint;
        r && (!r->recovery_frontier || r->recovery_frontier > r->frontier || r->frontier > count))
        throw std::invalid_argument("invalid input recovery point");

    plan->reuse    = options.allow_prefix_reuse && input.identity.reusable && p.shape.context_cache;
    plan->summary  = {static_cast<std::uint32_t>(count), options.requested_output_tokens,
                      std::min(options.requested_output_tokens,
                               p.shape.max_context - static_cast<std::uint32_t>(count) + 1U),
                      options.requested_output_tokens <= p.shape.max_context - count + 1
                          ? FinishReason::OutputLimit
                          : FinishReason::ContextCapacity,
                      plan->reuse};
    plan->sampling = options.sampling;
    if (!std::isfinite(plan->sampling.repetition_penalty) ||
        plan->sampling.repetition_penalty <= 0.0F)
        throw std::invalid_argument("repetition_penalty must be finite and positive");
    // Fork readouts. Reasoning features and prompt hidden rows have no Inkling2 route.
    if (options.reasoning_feature_position)
        throw std::invalid_argument("reasoning feature readout is not supported on Inkling2");
    if (options.capture_prompt_hidden_states || !options.hidden_states_layers.empty())
        throw std::invalid_argument("prompt hidden-state readout is not supported on Inkling2");
    plan->logprobs = options.logprobs;
    for (auto id : plan->logprobs.candidates)
        if (id < 0 || std::uint32_t(id) >= p.plan.model.public_tokens)
            throw std::invalid_argument("logprob candidate is outside vocabulary");
    if (plan->logprobs.candidates.size() > kMaximumLogprobCandidates ||
        plan->logprobs.top > kMaximumTopLogprobs ||
        plan->logprobs.prompt_positions.size() > kMaximumPromptReadouts)
        throw std::invalid_argument("token readout exceeds supported bounds");
    std::uint32_t previous = 0;
    bool first             = true;
    for (auto at : plan->logprobs.prompt_positions) {
        if (!plan->logprobs.enabled || plan->logprobs.top || at + 1ULL >= count ||
            (!first && at <= previous))
            throw std::invalid_argument("invalid prompt readout positions");
        first    = false;
        previous = at;
    }
    if (!plan->logprobs.prompt_positions.empty())
        plan->maximum_reuse = plan->logprobs.prompt_positions.front();
    plan->summary.publish_continuation &= options.allow_prefix_publication;
    plan->domain   = static_cast<std::uint32_t>(p.shape.kv_storage) |
                     (static_cast<std::uint32_t>(p.shape.swa_kv_storage) << 8U);
    for (const auto& media : input.identity.media)
        plan->media.push_back({&media.item, &media.preparation_digest});
    plan->query = context::PrefixQuery(p.prefixes, plan->domain, plan->identity_view());

    if (plan->reuse) {
        const auto add = [&](std::uint32_t f, runtime::CheckpointRole role,
                             SharedCandidateEvidence evidence = SharedCandidateEvidence::None) {
            if (!f || f > count) throw std::invalid_argument("invalid capture frontier");
            if (!plan->can_checkpoint(f)) return;
            auto found = std::find_if(plan->captures.begin(), plan->captures.end(),
                                      [&](const auto& c) { return c.frontier == f; });
            if (found == plan->captures.end()) {
                plan->captures.push_back(
                    {f, {role}, runtime::CheckpointOrigin::Semantic, evidence});
            } else {
                found->evidence |= evidence;
                if (std::find(found->roles.begin(), found->roles.end(), role) == found->roles.end())
                    found->roles.push_back(role);
            }
        };
        add(input.identity.rewrite_checkpoint ? input.identity.rewrite_checkpoint->recovery_frontier
                                              : static_cast<std::uint32_t>(count),
            runtime::CheckpointRole::InputReplay);
        for (const auto& o : input.context_cache.opportunities) {
            add(o.frontier,
                o.kind == PromptCacheMarkerKind::PrivateLongAnchor
                    ? runtime::CheckpointRole::LongAnchor
                    : runtime::CheckpointRole::SharedPrefix,
                o.evidence);
        }
        std::sort(plan->captures.begin(), plan->captures.end(),
                  [](const auto& a, const auto& b) { return a.frontier < b.frontier; });
    }
    return RequestBasePlan(std::move(plan));
}

} // namespace ninfer::models::inkling2
