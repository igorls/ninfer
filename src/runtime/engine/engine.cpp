#include "ninfer/engine.h"

#include "core/device.h"
#include "core/nvtx.h"
#include "core/startup.h"
#include "runtime/contract/sampling.h"
#include "runtime/contract/request.h"
#include "runtime/engine/causal_score_core.h"
#include "runtime/engine/embedding_core.h"
#include "runtime/engine/engine_core.h"
#include "runtime/engine/startup.h"

#include <algorithm>
#include <functional>
#include <future>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

namespace ninfer {
namespace {

runtime::ResolvedRequestOptions resolve_request_options(const SamplingPreset& preset,
                                                        RequestOptions options) {
    if (options.execution.thinking.budget && *options.execution.thinking.budget == 0) {
        throw std::invalid_argument("thinking budget must be positive");
    }
    runtime::ResolvedRequestOptions resolved;
    resolved.execution.sampling =
        runtime::resolve_sampling(preset, options.execution.sampling);
    resolved.execution.requested_output_tokens  = options.execution.requested_output_tokens;
    resolved.execution.allow_prefix_reuse       = options.execution.allow_prefix_reuse;
    resolved.execution.allow_prefix_publication = options.execution.allow_prefix_publication;
    resolved.execution.allow_packed_prefill     = options.execution.allow_packed_prefill;
    resolved.execution.thinking                 = options.execution.thinking;
    TokenLogprobOptions& logprobs               = options.execution.logprobs;
    if (!logprobs.enabled && (logprobs.top != 0 || !logprobs.candidates.empty())) {
        throw std::invalid_argument("token logprob alternatives require logprobs to be enabled");
    }
    if (logprobs.top > kMaximumTopLogprobs) {
        throw std::invalid_argument("top logprobs exceeds the supported maximum of 20");
    }
    if (logprobs.candidates.size() > kMaximumLogprobCandidates) {
        throw std::invalid_argument("too many logprob candidate tokens");
    }
    if (!logprobs.prompt_positions.empty()) {
        if (logprobs.top != 0) {
            throw std::invalid_argument("prompt position logprobs do not report top alternatives");
        }
        if (logprobs.prompt_positions.size() > kMaximumPromptReadouts) {
            throw std::invalid_argument("too many prompt positions for logprobs");
        }
        for (std::size_t i = 1; i < logprobs.prompt_positions.size(); ++i) {
            if (logprobs.prompt_positions[i] <= logprobs.prompt_positions[i - 1]) {
                throw std::invalid_argument("prompt positions for logprobs must be ascending");
            }
        }
    }
    resolved.execution.logprobs = std::move(logprobs);
    resolved.stop               = std::move(options.stop);
    resolved.output             = options.output;
    resolved.constraint         = options.constraint;
    resolved.tool_choice        = std::move(options.tool_choice);
    return resolved;
}

std::string context_capacity_error(std::size_t prompt_tokens, std::uint32_t max_context) {
    return "prepared prompt has " + std::to_string(prompt_tokens) +
           " tokens, exceeding Engine max_context " + std::to_string(max_context);
}

// Engine cores over the resident architecture package. The alternative is chosen once at
// construction; public entry points visit it once.
template <class Core>
struct CoreKind {
    static constexpr bool generation = false;
    static constexpr bool scoring    = false;
};

template <class Instance>
struct CoreKind<std::unique_ptr<runtime::EngineCore<Instance>>> {
    static constexpr bool generation = true;
    static constexpr bool scoring    = false;
};

template <class Instance>
struct CoreKind<std::unique_ptr<runtime::CausalScoreCore<Instance>>> {
    static constexpr bool generation = false;
    static constexpr bool scoring    = true;
};

template <class Frontend>
constexpr bool kSupportsContinuationTokenAppend =
    requires(const Frontend& frontend,
             const std::remove_cvref_t<decltype(frontend.prepare_tokens({}))>& base,
             std::span<const TokenId> suffix, bool clear_cache) {
        frontend.append_continuation_tokens(base, suffix, clear_cache);
    };

} // namespace

class PreparedPrompt::Impl {
    struct Payload {
        virtual ~Payload() = default;
    };

    template <class Prompt>
    struct ModelPayload final : Payload {
        explicit ModelPayload(Prompt value) : value(std::move(value)) {}

        Prompt value;
    };
public:
    template <class Frontend, class Prompt>
    Impl(const Frontend& frontend, Prompt prompt)
        : summary(prompt.summary()), prepare(prompt.preparation_stats()),
          sampling(frontend.sampling_for(prompt)), domain(frontend.identity()),
          value(std::make_unique<ModelPayload<Prompt>>(std::move(prompt))) {}

    template <class Prompt>
    const Prompt& view() const {
        const auto* selected = dynamic_cast<const ModelPayload<Prompt>*>(value.get());
        if (!selected) throw std::logic_error("prepared prompt has a different model input type");
        return selected->value;
    }

    template <class Prompt>
    Prompt take() {
        auto* selected = dynamic_cast<ModelPayload<Prompt>*>(value.get());
        if (!selected) throw std::logic_error("prepared prompt has a different model input type");
        Prompt prompt = std::move(selected->value);
        value.reset();
        return prompt;
    }

    PromptSummary summary;
    PromptPreparationStats prepare;
    SamplingPreset sampling;
    std::shared_ptr<const void> domain;
private:
    std::unique_ptr<Payload> value;
};

PreparedPrompt::PreparedPrompt() noexcept                            = default;
PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats empty;
    return impl_ != nullptr ? impl_->prepare : empty;
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

class GenerationHandle::Impl {
public:
    class Concept {
    public:
        virtual ~Concept()                                                    = default;
        virtual void wait_for_admission(const CancellationView& cancellation) = 0;
        virtual GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) = 0;
    };

    template <class Submission>
    class Model final : public Concept {
    public:
        Model(std::shared_ptr<void> keep_alive, Submission submission)
            : keep_alive_(std::move(keep_alive)), submission_(std::move(submission)) {}

        void wait_for_admission(const CancellationView& cancellation) override {
            submission_.wait_for_admission(cancellation);
        }

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) override {
            return submission_.wait(sink, cancellation);
        }

    private:
        std::shared_ptr<void> keep_alive_;
        Submission submission_;
    };

    template <class Submission>
    Impl(std::shared_ptr<void> keep_alive, Submission submission,
         ResolvedSamplingParameters sampling)
        : request_id_(submission.request_id()),
          state_(std::make_unique<Model<Submission>>(std::move(keep_alive), std::move(submission))),
          sampling_(sampling) {}

    void wait_for_admission(const CancellationView& cancellation) {
        state_->wait_for_admission(cancellation);
    }

    GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
        return state_->wait(sink, cancellation);
    }

    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept {
        return sampling_;
    }

    [[nodiscard]] std::uint64_t request_id() const noexcept { return request_id_; }

private:
    std::uint64_t request_id_ = 0;
    std::unique_ptr<Concept> state_;
    ResolvedSamplingParameters sampling_;
};

GenerationHandle::GenerationHandle() noexcept                              = default;
GenerationHandle::~GenerationHandle()                                      = default;
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;

GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

GenerationHandle::operator bool() const noexcept { return impl_ != nullptr; }

std::uint64_t GenerationHandle::request_id() const noexcept {
    return impl_ ? impl_->request_id() : 0;
}

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty;
    return impl_ != nullptr ? impl_->resolved_sampling() : empty;
}

void GenerationHandle::wait_for_admission(const CancellationView& cancellation) {
    if (impl_ == nullptr) { throw std::logic_error("GenerationHandle is empty"); }
    impl_->wait_for_admission(cancellation);
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (impl_ == nullptr) { throw std::logic_error("GenerationHandle is empty"); }
    std::unique_ptr<Impl> impl = std::move(impl_);
    return impl->wait(sink, cancellation);
}

class Engine::Impl {
public:
#if NINFER_ENABLE_QWEN3_5
    using Qwen35         = runtime::InferenceInstance<models::qwen3_5::RuntimeTypes>;
    using GenerationCore = runtime::EngineCore<Qwen35>;
    using ScoringCore    = runtime::CausalScoreCore<Qwen35>;
#endif
    using MuseGlimmer = runtime::InferenceInstance<models::muse_glimmer::RuntimeTypes>;
#if NINFER_ENABLE_QWEN4_EXP
    using Qwen4 = runtime::InferenceInstance<models::qwen4_exp::RuntimeTypes>;
#endif
#if NINFER_ENABLE_INKLING2
    using Inkling = runtime::InferenceInstance<models::inkling2::RuntimeTypes>;
#endif
#if NINFER_ENABLE_GEMMA_EMBEDDING2
    using GemmaEmbed2 = runtime::EmbeddingInstance<models::gemma_embedding2::RuntimeTypes>;
#endif
    using Core = std::variant<std::monostate,
#if NINFER_ENABLE_QWEN3_5
                              std::unique_ptr<GenerationCore>, std::unique_ptr<ScoringCore>,
#endif
#if NINFER_ENABLE_INKLING2
                              std::unique_ptr<runtime::EngineCore<Inkling>>,
                              std::unique_ptr<runtime::CausalScoreCore<Inkling>>,
#endif
#if NINFER_ENABLE_QWEN4_EXP
                              std::unique_ptr<runtime::EngineCore<Qwen4>>,
                              std::unique_ptr<runtime::CausalScoreCore<Qwen4>>,
#endif
#if NINFER_ENABLE_GEMMA_EMBEDDING2
                              std::unique_ptr<runtime::EmbeddingCore<GemmaEmbed2>>,
#endif
                              std::unique_ptr<runtime::EngineCore<MuseGlimmer>>,
                              std::unique_ptr<runtime::CausalScoreCore<MuseGlimmer>>>;

    explicit Impl(EngineOptions engine_options)
        : options(runtime::normalize_engine_options(std::move(engine_options))) {
        nvtx::ScopedRange load_range(nvtx::Name::EngineLoad, nvtx::Category::Runtime);
        auto constructed = runtime::construct_model(options);
        active           = std::move(constructed.instance);
        startup.load     = std::move(constructed.load);
        std::visit(
            [&](const auto& instance) {
                using Instance = typename std::remove_cvref_t<decltype(instance)>::element_type;
                if constexpr (runtime::kIsEmbeddingInstance<Instance>) {
                    sampling_defaults = {};
                } else {
                    sampling_defaults = instance->frontend.sampling_defaults();
                }
                frontend_domain = instance->frontend.identity();
            },
            active);
        initialize_description();
        std::visit(
            [&](auto& instance) {
                using Instance = typename std::remove_cvref_t<decltype(instance)>::element_type;
                if constexpr (runtime::kIsEmbeddingInstance<Instance>) {
                    StartupPhaseScope phase(options.startup_observer, StartupPhase::EngineFinalize);
                    core = std::make_unique<runtime::EmbeddingCore<Instance>>(*instance, options);
                    phase.complete();
                } else if (options.purpose == EnginePurpose::CausalScoring) {
                    StartupPhaseScope phase(options.startup_observer, StartupPhase::EngineFinalize);
                    core = std::make_unique<runtime::CausalScoreCore<Instance>>(*instance);
                    phase.complete();
                } else {
                    auto generation = std::make_unique<runtime::EngineCore<Instance>>(
                        *instance, options, std::move(constructed.context_cost));
                    startup.speculative = generation->take_speculative_startup();
                    core                = std::move(generation);
                }
            },
            active);
    }

    ~Impl() noexcept { core.emplace<std::monostate>(); }

    EngineSnapshot measure(runtime::MeasurementCommand command) {
        auto result = std::visit(
            [&](auto& value) -> EngineSnapshot {
                using State = std::remove_cvref_t<decltype(value)>;
                if constexpr (std::is_same_v<State, std::monostate>)
                    throw std::logic_error("Engine core is unavailable");
                else
                    return value->measure(command);
            },
            core);
        result.media = std::visit(
            [](const auto& instance) { return instance->frontend.media_cache_summary(); }, active);
        return result;
    }

    std::shared_ptr<const void> frontend_domain;
    EngineOptions options;
    runtime::ActiveModel active;
    EngineDescription description;
    StartupReport startup;
    ModelSamplingDefaults sampling_defaults;
    Core core;

private:
    void initialize_description() {
        description.architecture    = startup.load.architecture;
        description.model_name      = startup.load.model_name;
        description.max_context     = options.max_context;
        description.native_context    = startup.load.native_context;
        description.position_capacity = startup.load.position_capacity;
        description.yarn_factor       = options.yarn_factor;
        description.max_concurrency = options.max_concurrency;
        description.prefill_chunk      = options.prefill_chunk;
        description.kv_cache           = options.kv_cache;
        description.swa_kv_cache       = options.swa_kv_cache;
        description.linear_state_dtype = options.linear_state_dtype;
        std::visit(
            [&](const auto& instance) {
                using Instance = typename std::remove_cvref_t<decltype(instance)>::element_type;
                if constexpr (runtime::kIsEmbeddingInstance<Instance>) {
                    description.embedding_dim   = instance->definition->info().embedding_dim;
                    description.supports_vision = instance->definition->info().supports_vision;
                    description.supports_audio  = instance->definition->info().supports_audio;
                    startup.ranks               = instance->rank_budgets;
                    description.ranks           = {instance->rank_descriptor};
                } else {
                    description.context_token_capacity_estimate =
                        runtime::estimate_context_token_capacity(instance->context_capacities);
                    const auto usage = instance->session->physical_usage();
                    for (const auto& pool : usage.pools)
                        description.context_pools.push_back(
                            {pool.rank, pool.domain, pool.capacity_bytes, pool.block_bytes});
                    startup.ranks = instance->rank_budgets;
                    for (const auto& pool : instance->session->kv_pools())
                        description.kv_pools.push_back({pool.id.index, std::string(pool.label), 0});
                    const auto ranks = instance->executor->rank_descriptions();
                    description.ranks.assign(ranks.begin(), ranks.end());
                    description.placements = instance->session->placement_descriptions();
                }
            },
            active);
    }
};

Engine::Engine(EngineOptions options) {
    StartupObserver startup_observer = options.startup_observer;
    StartupPhaseScope startup_phase(startup_observer, StartupPhase::EngineStartup);
    impl_ = std::make_shared<Impl>(std::move(options));
    startup_phase.complete();
}

Engine::~Engine()                            = default;
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime);
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    auto prepared = std::visit(
        [&](const auto& instance) -> std::unique_ptr<PreparedPrompt::Impl> {
            using Instance = typename std::remove_cvref_t<decltype(instance)>::element_type;
            if constexpr (runtime::kIsEmbeddingInstance<Instance>) {
                throw std::logic_error("prepare requires a Generation or CausalScoring Engine");
            } else {
                auto value = instance->frontend.prepare(std::move(input), control);
                return std::make_unique<PreparedPrompt::Impl>(instance->frontend, std::move(value));
            }
        },
        impl_->active);
    if (prepared->summary.prompt_tokens > impl_->options.max_context)
        throw std::logic_error("target Frontend admitted a prompt beyond Engine capacity");
    return PreparedPrompt(std::move(prepared));
}

PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_identity) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime,
                                    static_cast<std::uint64_t>(token_ids.size()));
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (token_ids.size() > impl_->options.max_context) {
        throw RequestError(
            RequestErrorKind::ContextLengthExceeded,
            runtime::context_length_error_message(token_ids.size(), impl_->options.max_context));
    }
    auto prepared = std::visit(
        [&](const auto& instance) -> std::unique_ptr<PreparedPrompt::Impl> {
            using Instance = typename std::remove_cvref_t<decltype(instance)>::element_type;
            if constexpr (runtime::kIsEmbeddingInstance<Instance>) {
                throw std::logic_error(
                    "prepare_tokens requires a Generation or CausalScoring Engine");
            } else {
                auto value =
                    instance->frontend.prepare_tokens(std::move(token_ids), allow_prefix_identity);
                return std::make_unique<PreparedPrompt::Impl>(instance->frontend, std::move(value));
            }
        },
        impl_->active);
    if (prepared->summary.prompt_tokens > impl_->options.max_context)
        throw std::logic_error("target Frontend admitted prompt tokens beyond capacity");
    return PreparedPrompt(std::move(prepared));
}

bool Engine::supports_continuation_token_append() const noexcept {
    if (impl_ == nullptr) { return false; }
    return std::visit(
        [](const auto& instance) noexcept -> bool {
            using Instance = typename std::remove_cvref_t<decltype(instance)>::element_type;
            if constexpr (runtime::kIsEmbeddingInstance<Instance>) {
                return false;
            } else {
                using Frontend = std::remove_cvref_t<decltype(instance->frontend)>;
                return kSupportsContinuationTokenAppend<Frontend>;
            }
        },
        impl_->active);
}

PreparedPrompt Engine::append_continuation_tokens(const PreparedPrompt& base,
                                                  std::span<const TokenId> suffix,
                                                  bool clear_cache_opportunities) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime,
                                    static_cast<std::uint64_t>(suffix.size()));
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (!base) { throw std::logic_error("PreparedPrompt is empty"); }
    if (base.impl_->domain != impl_->frontend_domain) {
        throw std::logic_error("PreparedPrompt belongs to a different Engine");
    }
    const std::size_t total_tokens =
        static_cast<std::size_t>(base.impl_->summary.prompt_tokens) + suffix.size();
    if (total_tokens > impl_->options.max_context) {
        throw RequestError(
            RequestErrorKind::ContextLengthExceeded,
            runtime::context_length_error_message(total_tokens, impl_->options.max_context));
    }
    auto prepared = std::visit(
        [&](const auto& instance) -> std::unique_ptr<PreparedPrompt::Impl> {
            using Instance = typename std::remove_cvref_t<decltype(instance)>::element_type;
            if constexpr (runtime::kIsEmbeddingInstance<Instance>) {
                throw std::logic_error(
                    "append_continuation_tokens requires a Generation or CausalScoring Engine");
            } else {
                using Frontend = std::remove_cvref_t<decltype(instance->frontend)>;
                using Prompt =
                    std::remove_cvref_t<decltype(instance->frontend.prepare_tokens({}))>;
                if constexpr (kSupportsContinuationTokenAppend<Frontend>) {
                    auto value = instance->frontend.append_continuation_tokens(
                        base.impl_->view<Prompt>(), suffix, clear_cache_opportunities);
                    return std::make_unique<PreparedPrompt::Impl>(instance->frontend,
                                                                  std::move(value));
                } else {
                    throw std::logic_error(
                        "target Frontend does not support continuation token append");
                }
            }
        },
        impl_->active);
    if (prepared->summary.prompt_tokens > impl_->options.max_context)
        throw std::logic_error("target Frontend admitted a prompt beyond Engine capacity");
    return PreparedPrompt(std::move(prepared));
}

std::vector<TokenId> Engine::tokenize_text(std::string_view text) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit([&](const auto& instance) { return instance->frontend.tokenize_text(text); },
                      impl_->active);
}

std::string Engine::token_bytes(TokenId token) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit([token](const auto& instance) { return instance->frontend.token_bytes(token); },
                      impl_->active);
}

std::vector<float> Engine::score_tokens(std::vector<TokenId> tokens, std::uint32_t first_target) {
    return score_tokens(std::move(tokens), first_target, CausalScoreReadout{}).target_logprobs;
}

CausalScores Engine::score_tokens(std::vector<TokenId> tokens, std::uint32_t first_target,
                                  const CausalScoreReadout& readout) {
    nvtx::ScopedRange score_range(nvtx::Name::Score, nvtx::Category::Scoring,
                                  static_cast<std::uint64_t>(tokens.size()));
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::CausalScoring) {
        throw std::logic_error("score_tokens requires a CausalScoring Engine");
    }
    if (tokens.size() < 2 || tokens.size() > impl_->options.max_context) {
        throw std::invalid_argument("score_tokens token count must be in [2,max_context]");
    }
    if (first_target == 0 || first_target >= tokens.size()) {
        throw std::invalid_argument("score_tokens first_target must be in [1,token_count-1]");
    }
    const std::size_t targets = tokens.size() - first_target;
    if (readout.reference_count > kMaximumCausalReferenceTokens ||
        readout.reference_tokens.size() != targets * readout.reference_count) {
        throw std::invalid_argument(
            "score_tokens readout needs reference_count<=kMaximumCausalReferenceTokens ids per "
            "scored target");
    }
    PreparedPrompt prompt = prepare_tokens(std::move(tokens), false);
    if (prompt.summary().prompt_tokens != targets + first_target) {
        throw std::logic_error("score_tokens preparation changed the token count");
    }
    CausalScores result = std::visit(
        [&](auto& core) -> CausalScores {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (CoreState::element_type::purpose == EnginePurpose::CausalScoring) {
                return core->score(
                    prompt.impl_->take<typename CoreState::element_type::PreparedPrompt>(),
                    first_target, readout);
            } else {
                throw std::logic_error("Engine scoring core is unavailable");
            }
        },
        impl_->core);
    const bool distributions = readout.reference_count != 0;
    if (result.target_logprobs.size() != targets ||
        result.reference_logprobs.size() != targets * readout.reference_count ||
        result.argmax_tokens.size() != (distributions ? targets : 0) ||
        result.argmax_logprobs.size() != result.argmax_tokens.size()) {
        throw std::logic_error("target Program returned an invalid causal score count");
    }
    if (readout.capture_hidden_rows
            ? (result.hidden_size == 0 ||
               result.hidden_rows.size() != targets * static_cast<std::size_t>(result.hidden_size))
            : (result.hidden_size != 0 || !result.hidden_rows.empty())) {
        throw std::logic_error("target Program returned an invalid hidden row readout");
    }
    return result;
}

EmbeddingResult Engine::embed(EmbeddingRequest request,
                              const CancellationView& cancellation) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::Embedding) {
        throw std::logic_error("embed requires an Embedding Engine");
    }
    return std::visit(
        [&](auto& core) -> EmbeddingResult {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (CoreState::element_type::purpose == EnginePurpose::Embedding) {
                return core->embed(std::move(request), cancellation);
            } else {
                throw std::logic_error("Engine embedding core is unavailable");
            }
        },
        impl_->core);
}

std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](const auto& instance) -> std::uint32_t {
            using Instance = typename std::remove_cvref_t<decltype(instance)>::element_type;
            if constexpr (runtime::kIsEmbeddingInstance<Instance>) {
                throw std::logic_error(
                    "count_tokens requires a Generation or CausalScoring Engine");
            } else {
                return instance->frontend.count_tokens(std::move(input), control);
            }
        },
        impl_->active);
}

ModelSamplingDefaults Engine::sampling_defaults() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->sampling_defaults;
}

const PromptCapabilities& Engine::prompt_capabilities() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit([](const auto& instance) -> const PromptCapabilities& {
        using Instance = typename std::remove_cvref_t<decltype(instance)>::element_type;
        if constexpr (runtime::kIsEmbeddingInstance<Instance>) {
            throw std::logic_error(
                "prompt_capabilities requires a Generation or CausalScoring Engine");
        } else {
            return instance->frontend.prompt_capabilities();
        }
    }, impl_->active);
}

const std::string& Engine::chat_template_source() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit([](const auto& instance) -> const std::string& {
        using Instance = typename std::remove_cvref_t<decltype(instance)>::element_type;
        if constexpr (runtime::kIsEmbeddingInstance<Instance>) {
            throw std::logic_error(
                "chat_template_source requires a Generation or CausalScoring Engine");
        } else {
            return instance->frontend.chat_template_source();
        }
    }, impl_->active);
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputConsumerMode consumer_mode,
                                GenerationObservationOptions observation,
                                std::chrono::steady_clock::time_point pending_deadline) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::Generation) {
        throw std::logic_error("submit requires a Generation Engine");
    }
    if (prompt.impl_ == nullptr) { throw std::invalid_argument("PreparedPrompt is empty"); }
    if (prompt.impl_->domain != impl_->frontend_domain)
        throw std::invalid_argument("PreparedPrompt belongs to a different Frontend");
    if (consumer_mode != OutputConsumerMode::Streaming &&
        (observation.live_timings || observation.prompt_progress)) {
        throw std::invalid_argument("live generation observations require a Streaming consumer");
    }

    const bool capture_features         = options.execution.capture_reasoning_features;
    const bool capture_prompt_hidden    = options.execution.capture_prompt_hidden_states;
    const auto hidden_states_layers     = options.execution.hidden_states_layers;
    const auto hidden_states_tap_point  = options.execution.hidden_states_tap_point;
    const auto requested_overlays       = options.execution.overlays;
    if (capture_features) {
        const PromptSummary& summary = prompt.impl_->summary;
        if (summary.has_media || !summary.reasoning_frontier || *summary.reasoning_frontier == 0 ||
            options.execution.requested_output_tokens == 0) {
            throw std::invalid_argument("reasoning features require a text new-assistant prompt "
                                        "and a positive output budget");
        }
        // The feature row must be computed by this request, and a training readout leaves the
        // context cache as it found it.
        options.execution.allow_prefix_reuse       = false;
        options.execution.allow_prefix_publication = false;
    }
    if (capture_prompt_hidden) {
        if (options.execution.requested_output_tokens == 0) {
            throw std::invalid_argument(
                "prompt hidden-state readout requires a positive output budget");
        }
        const std::uint32_t model_layers = std::visit(
            [](const auto& instance) -> std::uint32_t {
                using Instance = typename std::remove_cvref_t<decltype(instance)>::element_type;
                if constexpr (runtime::kIsEmbeddingInstance<Instance>) {
                    return 0U;
                } else if constexpr (requires { instance->session->prompt_hidden_layer_count(); }) {
                    return instance->session->prompt_hidden_layer_count();
                } else {
                    return 0U; // the model has no prompt hidden-row readout
                }
            },
            impl_->active);
        if (model_layers == 0) {
            throw std::invalid_argument(
                "prompt hidden-state readout is not supported by this model architecture");
        }
        if (hidden_states_layers.size() > kMaximumHiddenStateTapLayers) {
            throw std::invalid_argument(
                "hidden_states_layers exceeds kMaximumHiddenStateTapLayers");
        }
        if (hidden_states_tap_point != HiddenStateTapPoint::PostLayer) {
            if (hidden_states_layers.empty()) {
                throw std::invalid_argument(
                    "block-level hidden_states_tap_point requires explicit layer indices [0, " +
                    std::to_string(model_layers) + ")");
            }
            for (const std::int32_t layer : hidden_states_layers) {
                if (layer < 0 || static_cast<std::uint32_t>(layer) >= model_layers) {
                    throw std::invalid_argument(
                        "block-level hidden_states_tap_point entry " + std::to_string(layer) +
                        " must be in [0, " + std::to_string(model_layers) + ")");
                }
            }
        } else {
            for (const std::int32_t layer : hidden_states_layers) {
                const bool valid =
                    layer == kHiddenStateTapFinalNorm || layer == kHiddenStateTapEmbedding ||
                    (layer >= 0 && static_cast<std::uint32_t>(layer) < model_layers);
                if (!valid) {
                    throw std::invalid_argument(
                        "hidden_states_layers entry " + std::to_string(layer) +
                        " is outside the model layer range [0, " + std::to_string(model_layers) +
                        ")");
                }
            }
        }
        // A model whose taps differ in width states which ones one frame can carry.
        std::visit(
            [&](const auto& instance) {
                using Instance = typename std::remove_cvref_t<decltype(instance)>::element_type;
                if constexpr (runtime::kIsEmbeddingInstance<Instance>) {
                    throw std::logic_error("submit requires a Generation Engine");
                } else if constexpr (requires {
                                         instance->session->validate_prompt_hidden_layers(
                                             hidden_states_layers, hidden_states_tap_point);
                                     }) {
                    instance->session->validate_prompt_hidden_layers(hidden_states_layers,
                                                                     hidden_states_tap_point);
                } else {
                    if (hidden_states_tap_point != HiddenStateTapPoint::PostLayer) {
                        throw std::invalid_argument(
                            "hidden_states tap_point is not supported by this model architecture");
                    }
                    if constexpr (requires {
                                      instance->session->validate_prompt_hidden_layers(
                                          hidden_states_layers);
                                  }) {
                        instance->session->validate_prompt_hidden_layers(hidden_states_layers);
                    }
                }
            },
            impl_->active);
        options.execution.allow_prefix_reuse       = false;
        options.execution.allow_prefix_publication = false;
    } else if (!hidden_states_layers.empty() ||
               hidden_states_tap_point != HiddenStateTapPoint::PostLayer) {
        throw std::invalid_argument(
            "hidden_states_layers and hidden_states_tap_point require capture_prompt_hidden_states");
    }
    runtime::ResolvedRequestOptions resolved_options = resolve_request_options(
        prompt.impl_->sampling, std::move(options));
    if (capture_features) {
        resolved_options.execution.reasoning_feature_position =
            *prompt.impl_->summary.reasoning_frontier - 1U;
    }
    if (capture_prompt_hidden) {
        resolved_options.execution.capture_prompt_hidden_states = true;
        resolved_options.execution.hidden_states_layers         = hidden_states_layers;
        resolved_options.execution.hidden_states_tap_point      = hidden_states_tap_point;
    }
    if (!requested_overlays.empty()) {
        // Each model package has its own Executor<Types>::ResolvedOverlayBinding, so the
        // alternatives cannot return it through one std::visit result type.
        std::visit(
            [&](const auto& instance) {
                using Instance = typename std::remove_cvref_t<decltype(instance)>::element_type;
                if constexpr (runtime::kIsEmbeddingInstance<Instance>) {
                    throw OverlayError(OverlayErrorKind::Unsupported,
                                       "runtime overlays are not supported by embedding engines");
                } else {
                    auto resolved_ov = instance->executor->resolve_overlays(requested_overlays);
                    resolved_options.execution.overlay_binding   = resolved_ov.binding;
                    resolved_options.execution.overlay_signature = resolved_ov.signature;
                    resolved_options.execution.overlay_lease     = std::move(resolved_ov.lease);
                }
            },
            impl_->active);
    }
    const ResolvedSamplingParameters resolved_sampling = resolved_options.execution.sampling;

    const PromptSummary prompt_summary = prompt.impl_->summary;
    // Validated here, before the request reaches a Program: inside admission an invalid
    // argument is an executor failure.
    if (!resolved_options.execution.logprobs.prompt_positions.empty() &&
        static_cast<std::uint64_t>(resolved_options.execution.logprobs.prompt_positions.back()) +
                1U >=
            prompt_summary.prompt_tokens) {
        throw std::invalid_argument("prompt position logprobs exceed the prompt");
    }
    if (resolved_options.execution.capture_prompt_hidden_states) {
        const std::size_t layer_count =
            std::max<std::size_t>(1, resolved_options.execution.hidden_states_layers.size());
        constexpr std::size_t kMaxHiddenTokenLayers = 32768ULL * kMaximumHiddenStateTapLayers;
        if (static_cast<std::size_t>(prompt_summary.prompt_tokens) * layer_count >
            kMaxHiddenTokenLayers) {
            throw std::invalid_argument(
                "prompt_tokens * num_layers exceeds hidden_states payload cap");
        }
    }
    if (prompt_summary.prompt_tokens > impl_->options.max_context) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           runtime::context_length_error_message(prompt_summary.prompt_tokens,
                                                                 impl_->options.max_context));
    }
    if (!is_available())
        throw RequestError(RequestErrorKind::Unavailable, "inference engine is unavailable");
    const double prepare_seconds = prompt.impl_->prepare.seconds;
    if (resolved_options.execution.requested_output_tokens == 0) {
        struct ImmediateSubmission {
            GenerationResult result;
            OutputConsumerMode consumer_mode = OutputConsumerMode::Aggregate;

            [[nodiscard]] std::uint64_t request_id() const noexcept { return 0; }

            void wait_for_admission(const CancellationView& cancellation) {
                try {
                    if (cancellation.requested()) {
                        result.finish_reason = FinishReason::Cancelled;
                    }
                } catch (...) {
                    result.finish_reason = FinishReason::Cancelled;
                    throw;
                }
                if (result.finish_reason == FinishReason::Cancelled) {
                    throw RequestError(RequestErrorKind::Cancelled,
                                       "inference request cancelled before admission");
                }
            }

            GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
                const bool streaming = consumer_mode == OutputConsumerMode::Streaming;
                if (streaming != (sink != nullptr)) {
                    throw std::invalid_argument(
                        "GenerationHandle wait sink does not match its submitted consumer mode");
                }
                if (cancellation.requested()) { result.finish_reason = FinishReason::Cancelled; }
                return std::move(result);
            }
        } immediate{.consumer_mode = consumer_mode};

        immediate.result.prompt        = prompt_summary;
        immediate.result.finish_reason = FinishReason::OutputLimit;
        immediate.result.stats.thinking.configured_budget =
            resolved_options.execution.thinking.budget;
        immediate.result.stats.thinking.loop_guard_enabled =
            resolved_options.execution.thinking.loop_guard && prompt_summary.thinking_enabled;
        immediate.result.stats.timings.prepare_seconds = prepare_seconds;
        immediate.result.stats.timings.total_seconds   = prepare_seconds;
        prompt.impl_.reset();
        return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
            impl_, std::move(immediate), resolved_sampling));
    }

    return std::visit(
        [&](auto& core) -> GenerationHandle {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (CoreState::element_type::purpose != EnginePurpose::Generation) {
                throw std::logic_error("Engine generation core is unavailable");
            } else {
                auto submission = core->submit(
                    prompt.impl_->take<typename CoreState::element_type::PreparedPrompt>(),
                    prompt_summary, prepare_seconds, std::move(resolved_options), consumer_mode,
                    std::move(observation), pending_deadline);
                return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
                    impl_, std::move(submission), resolved_sampling));
            }
        },
        impl_->core);
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    const OutputConsumerMode consumer_mode =
        sink != nullptr ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate;
    return submit(std::move(prompt), std::move(options), consumer_mode, {})
        .wait(sink, cancellation);
}

const EngineOptions& Engine::options() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->options;
}

EnginePurpose Engine::purpose() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->options.purpose;
}

const EngineDescription& Engine::description() const {
    if (!impl_) throw std::logic_error("Engine is moved from");
    return impl_->description;
}

const StartupReport& Engine::startup_report() const {
    if (!impl_) throw std::logic_error("Engine is moved from");
    return impl_->startup;
}

EngineSnapshot Engine::snapshot(SnapshotOptions options) const {
    if (!impl_) throw std::logic_error("Engine is moved from");
    auto result = std::visit(
        [options](const auto& core) -> EngineSnapshot {
            using State = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<State, std::monostate>)
                throw std::logic_error("Engine core is unavailable");
            else
                return core->snapshot(options);
        },
        impl_->core);
    result.media =
        std::visit([](const auto& instance) { return instance->frontend.media_cache_summary(); },
                   impl_->active);
    return result;
}

std::optional<EngineSnapshot> Engine::try_snapshot(SnapshotOptions options) const {
    if (!impl_) throw std::logic_error("Engine is moved from");
    auto result = std::visit(
        [options](const auto& core) -> std::optional<EngineSnapshot> {
            using State = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<State, std::monostate>)
                throw std::logic_error("Engine core is unavailable");
            else
                return core->try_snapshot(options);
        }, impl_->core);
    if (result) result->media = std::visit(
        [](const auto& instance) { return instance->frontend.media_cache_summary(); }, impl_->active);
    return result;
}

void Engine::request_stop() noexcept {
    if (!impl_) return;
    std::visit(
        [](auto& core) {
            using State = std::remove_cvref_t<decltype(core)>;
            if constexpr (!std::is_same_v<State, std::monostate>) core->request_stop();
        },
        impl_->core);
}

bool Engine::is_available() const {
    if (impl_ == nullptr) { return false; }
    return std::visit(
        [](const auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                return false;
            } else {
                return core != nullptr && core->is_available();
            }
        },
        impl_->core);
}

Engine::QuiescenceReport Engine::run_at_quiescence(std::function<void()> work) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (work == nullptr) { throw std::invalid_argument("run_at_quiescence needs work to run"); }
    auto pending = std::visit(
        [&work](auto& core) -> std::future<runtime::QuiescenceOutcome> {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (requires { core->run_at_quiescence(std::move(work)); }) {
                return core->run_at_quiescence(std::move(work));
            } else {
                // Scoring cores do not expose the generation-admission fence.
                throw std::logic_error("this engine core does not schedule work to quiesce");
            }
        },
        impl_->core);
    // Blocking is the contract: the caller is changing residency and must not
    // proceed until the engine has actually stopped. get() rethrows whatever the
    // work threw, on this thread rather than the worker's.
    const runtime::QuiescenceOutcome outcome = pending.get();
    QuiescenceReport report;
    report.drain         = outcome.drain;
    report.work          = outcome.work;
    report.requests_held = outcome.requests_held;
    return report;
}

PlePatchResult Engine::patch_ple_rows(std::string_view overlay_id,
                                      std::span<const PleRowPatch> rows,
                                      bool invalidate_prefix_cache) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](auto& core) -> PlePatchResult {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (requires {
                                     core->patch_ple_rows(overlay_id, rows,
                                                          invalidate_prefix_cache);
                                 }) {
                return core->patch_ple_rows(overlay_id, rows, invalidate_prefix_cache);
            } else {
                throw PlePatchUnsupportedError(
                    "this engine core does not support runtime PLE row patching");
            }
        },
        impl_->core);
}

PlePatchResult Engine::revert_ple_rows(std::string_view overlay_id, bool invalidate_prefix_cache) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](auto& core) -> PlePatchResult {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (requires {
                                     core->revert_ple_rows(overlay_id, invalidate_prefix_cache);
                                 }) {
                return core->revert_ple_rows(overlay_id, invalidate_prefix_cache);
            } else {
                throw PlePatchUnsupportedError(
                    "this engine core does not support runtime PLE row patching");
            }
        },
        impl_->core);
}

OverlaySlotInfo Engine::load_overlay(std::string_view id, const std::string& path) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](auto& core) -> OverlaySlotInfo {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (requires { core->load_overlay(id, path); }) {
                return core->load_overlay(id, path);
            } else {
                throw OverlayError(OverlayErrorKind::Unsupported,
                                   "this engine core does not support runtime overlays");
            }
        },
        impl_->core);
}

void Engine::unload_overlay(std::string_view id) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    std::visit(
        [&](auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (requires { core->unload_overlay(id); }) {
                core->unload_overlay(id);
            } else {
                throw OverlayError(OverlayErrorKind::Unsupported,
                                   "this engine core does not support runtime overlays");
            }
        },
        impl_->core);
}

std::vector<OverlaySlotInfo> Engine::list_overlays() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& instance) -> std::vector<OverlaySlotInfo> {
            using Instance = typename std::remove_cvref_t<decltype(instance)>::element_type;
            if constexpr (runtime::kIsEmbeddingInstance<Instance>) {
                return {};
            } else {
                return instance->executor->list_overlays();
            }
        },
        impl_->active);
}

PleResidencyStatus Engine::ple_residency_status() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& instance) -> PleResidencyStatus {
            using Instance = typename std::remove_cvref_t<decltype(instance)>::element_type;
            if constexpr (runtime::kIsEmbeddingInstance<Instance>) {
                return PleResidencyStatus{
                    .supported = false,
                    .reason    = "embedding engine does not use dynamic PLE residency",
                };
            } else {
                return instance->executor->ple_residency_status();
            }
        },
        impl_->active);
}

PleResidencyTransition Engine::set_ple_residency(PlePlacement target) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](auto& core) -> PleResidencyTransition {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (requires { core->set_ple_residency(target); }) {
                return core->set_ple_residency(target);
            } else {
                throw std::invalid_argument(
                    "this engine core does not support live PLE residency transitions");
            }
        },
        impl_->core);
}

std::string Engine::artifact_id_hex() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& instance) -> std::string {
            using Instance = typename std::remove_cvref_t<decltype(instance)>::element_type;
            if constexpr (runtime::kIsEmbeddingInstance<Instance>) {
                return instance->artifact_id_hex();
            } else {
                return instance->executor->artifact_id_hex();
            }
        },
        impl_->active);
}

void Engine::reset_measurement_peaks() {
    if (!impl_) throw std::logic_error("Engine is moved from");
    (void)impl_->measure({runtime::MeasurementAction::Reset});
}

EngineSnapshot Engine::begin_measurement(MeasurementOptions options) {
    if (!impl_) throw std::logic_error("Engine is moved from");
    return impl_->measure({runtime::MeasurementAction::Begin, options.profile});
}

EngineSnapshot Engine::end_measurement() {
    if (!impl_) throw std::logic_error("Engine is moved from");
    return impl_->measure({runtime::MeasurementAction::End});
}

} // namespace ninfer
