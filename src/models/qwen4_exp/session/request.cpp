#include "models/qwen4_exp/session/internal.h"

#include <algorithm>

namespace ninfer::models::qwen4_exp::detail {

bool RequestPlan::can_checkpoint(std::uint32_t frontier) const {
    if (!frontier) return false;
    if (vision && !vision->can_checkpoint(frontier)) return false;
    return true;
}

context::InputIdentityView RequestPlan::identity_view(context::TokenView tokens) const {
    context::InputIdentityView out{.tokens = tokens, .media = media};
    out.types           = prompt.token_types;
    out.generated_delta = prompt.rope_delta;
    const auto count    = prompt.token_ids.size();
    for (std::size_t axis = 0; axis < 3; ++axis)
        out.positions[axis] =
            std::span<const std::int32_t>(prompt.positions).subspan(axis * count, count);
    return out;
}

std::shared_ptr<const qwen::VisionExecutionInput>
SessionImpl::plan_vision(const qwen::PreparedPromptData& prompt) const {
    if (!definition->options().vision || !definition->config().vision)
        throw std::invalid_argument("Vision is disabled for this Engine");
    return qwen::prepare_vision_input(prompt, *definition->config().vision,
                                      plan.vision_max_features);
}

} // namespace ninfer::models::qwen4_exp::detail

namespace ninfer::models::qwen4_exp {

const runtime::RequestPlanSummary& RequestBasePlan::summary() const noexcept {
    return plan_->summary;
}

const models::frontend::PreparedContextCache& RequestBasePlan::context_cache() const noexcept {
    return plan_->prompt.context_cache;
}

std::optional<PrefixKey> RequestBasePlan::prefix_key(std::uint32_t f) const {
    // Prefix-index branches can fall inside media even though checkpoints cannot.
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

RequestBasePlan Session::plan_request(qwen::PreparedPrompt&& prompt,
                                      const runtime::ResolvedExecutionOptions& options) {
    auto& p           = *impl_;
    auto plan         = std::make_shared<detail::RequestPlan>();
    plan->prompt      = qwen::PreparedPromptAccess::take(std::move(prompt));
    const auto& input = plan->prompt;
    const auto count  = input.token_ids.size();
    if (!count || count > p.shape.max_context || input.token_types.size() != count ||
        input.positions.size() != 3 * count)
        throw std::invalid_argument("Qwen4Exp requires a nonempty prepared prompt within capacity");
    if (input.media_payloads.size() != input.vision_items.size())
        throw std::invalid_argument("prepared prompt media payload is incomplete");
    if (input.has_media()) plan->vision = p.plan_vision(input);
    for (const auto id : input.token_ids)
        if (id < 0 || std::uint32_t(id) >= p.definition->resources().text.public_token_count)
            throw std::invalid_argument("prompt token is outside the public vocabulary");
    if (const auto& r = input.identity.rewrite_checkpoint;
        r && (!r->recovery_frontier || r->recovery_frontier > r->frontier || r->frontier > count))
        throw std::invalid_argument("invalid input recovery point");
    plan->reuse    = options.allow_prefix_reuse && input.identity.reusable && p.shape.context_cache;
    plan->summary  = {static_cast<std::uint32_t>(count), options.requested_output_tokens,
                      std::min(options.requested_output_tokens,
                               p.shape.max_context - static_cast<std::uint32_t>(count) + 1),
                     options.requested_output_tokens <= p.shape.max_context - count + 1
                          ? FinishReason::OutputLimit
                          : FinishReason::ContextCapacity,
                      plan->reuse};
    plan->sampling             = options.sampling;
    plan->logprobs             = options.logprobs;
    plan->allow_packed_prefill = options.allow_packed_prefill;
    plan->reasoning_feature_position = options.reasoning_feature_position;
    if (options.capture_prompt_hidden_states) {
        plan->hidden_tap_point = options.hidden_states_tap_point;
        plan->hidden_layers    = options.hidden_states_layers;
        if (plan->hidden_layers.empty() && plan->hidden_tap_point == HiddenStateTapPoint::PostLayer)
            plan->hidden_layers = {kHiddenStateTapFinalNorm};
        validate_prompt_hidden_layers(plan->hidden_layers, plan->hidden_tap_point);
    } else if (!options.hidden_states_layers.empty() ||
               options.hidden_states_tap_point != HiddenStateTapPoint::PostLayer) {
        throw std::invalid_argument(
            "hidden_states_layers and hidden_states_tap_point require capture_prompt_hidden_states");
    }
    for (auto id : plan->logprobs.candidates)
        if (id < 0 || std::uint32_t(id) >= p.definition->resources().text.public_token_count)
            throw std::invalid_argument("logprob candidate is outside vocabulary");
    if (plan->logprobs.candidates.size() > kMaximumLogprobCandidates ||
        plan->logprobs.top > kMaximumTopLogprobs ||
        plan->logprobs.prompt_positions.size() > kMaximumPromptReadouts)
        throw std::invalid_argument("token readout exceeds supported bounds");
    std::uint32_t previous = 0;
    bool first = true;
    for (auto at : plan->logprobs.prompt_positions) {
        if (!plan->logprobs.enabled || plan->logprobs.top || at + 1ULL >= count ||
            (!first && at <= previous))
            throw std::invalid_argument("invalid prompt readout positions");
        first = false;
        previous = at;
    }
    if (plan->reasoning_feature_position && *plan->reasoning_feature_position >= count)
        throw std::invalid_argument("reasoning feature position exceeds the prompt");
    if (!plan->logprobs.prompt_positions.empty())
        plan->maximum_reuse = plan->logprobs.prompt_positions.front();
    if (plan->reasoning_feature_position)
        plan->maximum_reuse = std::min(plan->maximum_reuse, *plan->reasoning_feature_position);
    // Every prompt token is read, so no prefix may be skipped.
    if (!plan->hidden_layers.empty()) plan->maximum_reuse = 0;
    plan->summary.publish_continuation &= options.allow_prefix_publication;
    plan->overlay_binding   = options.overlay_binding;
    plan->overlay_signature = options.overlay_signature;
    plan->overlay_lease     = options.overlay_lease;
    const std::uint32_t base_domain =
        (static_cast<std::uint32_t>(p.shape.kv_storage) << 16U) |
        (static_cast<std::uint32_t>(p.shape.linear_state_dtype) << 24U);
    if (plan->overlay_signature[0] == 0 && plan->overlay_signature[1] == 0) {
        plan->domain = base_domain;
    } else {
        std::lock_guard lock(p.overlay_domains_mutex);
        auto [it, inserted] = p.overlay_domains.emplace(plan->overlay_signature, 0U);
        if (inserted) {
            const std::uint32_t tag = p.next_overlay_domain++;
            if (tag == 0 || tag > 0xFFFFU) {
                p.overlay_domains.erase(it);
                throw std::runtime_error("overlay prefix-cache domain table exhausted");
            }
            it->second = base_domain | tag;
        }
        plan->domain = it->second;
    }
    for (const auto& item : input.vision_items) plan->media.push_back({&item});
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
                                              : count,
            runtime::CheckpointRole::InputReplay);
        for (const auto& o : input.context_cache.opportunities)
            add(o.frontier,
                o.kind == PromptCacheMarkerKind::PrivateLongAnchor
                    ? runtime::CheckpointRole::LongAnchor
                    : runtime::CheckpointRole::SharedPrefix,
                o.evidence);
        std::sort(plan->captures.begin(), plan->captures.end(),
                  [](const auto& a, const auto& b) { return a.frontier < b.frontier; });
    }
    return RequestBasePlan(std::move(plan));
}

} // namespace ninfer::models::qwen4_exp
