#include "serve/typesafe_systemone.h"

#include "serve/branch_fanout.h"
#include "serve/http_server.h"
#include "serve/http_transport.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::serve {
namespace {

using Json = nlohmann::ordered_json;

// Four coordinates of up to four digit tokens, three ", " separators of two tokens, the bracket
// and the end of turn.
constexpr std::uint32_t kBoxGenerationTokens = 32;

// One Engine request. Every question has a first branch that reads the first answer token. A
// Choice with two-token labels adds one branch per label letter: the answer continues with that
// letter and the branch reads the digit, so log P(A7) = log P(A) + log P(7 | A). Labels are then
// normalised over the option set exactly like one-token labels. A branch keeps its prompt as
// content and lowers directly into GenerationRequest (with shared decoded image bytes) when it runs.
struct SystemOneBranch {
    enum class Member : std::uint8_t { Native, Letter, Framed };
    std::size_t question = 0;
    std::optional<std::size_t> letter;
    Member member = Member::Native;
    std::vector<std::size_t> options; // policy readouts: option index per candidate letter
    SystemOneMessages messages;
    std::vector<ninfer::TokenId> candidates;
    bool publish         = false;
    bool state_publisher = false; // runs in Wave 0 to publish this prompt family's state checkpoint
    bool family_root     = false; // first branch of its disjoint prompt family (Native/Letter/Framed)
    std::optional<GenerationOutcome> outcome;
};

struct SystemOneEscalationTask {
    std::size_t question = 0;
    SystemOneLetterPrompt rendered;
    std::vector<double> ordered;
    bool publish = false;
    std::optional<GenerationOutcome> outcome;
};

std::size_t letter_group_size(const SystemOneQuestion& question, std::size_t letter) {
    return std::min<std::size_t>(10, question.choice_options.size() - letter * 10);
}

ApiError internal_error(const char* what) {
    ApiError error;
    error.status  = 500;
    error.type    = "internal_error";
    error.message = what;
    return error;
}

ApiError client_disconnected_error() {
    ApiError error;
    error.status  = 499;
    error.type    = "request_cancelled";
    error.code    = "client_disconnected";
    error.message = "client disconnected";
    return error;
}

bool is_cancellation_api_error(const ApiError& error) noexcept {
    return error.status == 499 || error.code == "client_disconnected";
}

// A Content-Type value's media type, without parameters, in lower case.
std::string media_type_of(std::string_view value) {
    value = value.substr(0, value.find(';'));
    while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) { value.remove_prefix(1); }
    while (!value.empty() && (value.back() == ' ' || value.back() == '\t')) { value.remove_suffix(1); }
    std::string out(value);
    std::transform(out.begin(), out.end(), out.begin(), [](char c) {
        return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    });
    return out;
}

} // namespace

SystemOneHttpInput read_systemone_input(const httplib::Request& request) {
    SystemOneHttpInput input;
    input.transport.images_enabled =
        systemone_images_enabled(request.get_header_value(kSystemOneImagesHeader));
    input.transport.prompt_cache_key = request.get_header_value(kSystemOnePromptCacheKeyHeader);
    if (input.transport.prompt_cache_key.size() > 64U) {
        input.transport.prompt_cache_key.resize(64U);
    }
    if (!request.is_multipart_form_data()) {
        input.body = request.body;
        return input;
    }
    // TypeSafe's multipart form: the JSON body in a part named `request`, then one part per
    // uploaded image. A part without a filename arrives as a field, one with a filename as a file.
    std::optional<std::string_view> body;
    const auto part = [&](std::string_view name, std::string_view content_type,
                          std::string_view content) {
        if (name != "request") {
            input.transport.uploads.push_back(SystemOneUpload{
                .name = name, .content_type = content_type, .content = content});
            return;
        }
        if (body) { systemone_usage_error("A multipart request must have one request part."); }
        const std::string type = media_type_of(content_type);
        if (!type.empty() && type != "application/json") {
            systemone_usage_error("The multipart request part must be application/json.");
        }
        body = content;
    };
    for (const auto& [name, field] : request.form.fields) {
        const auto type = field.headers.find("Content-Type");
        part(name, type == field.headers.end() ? std::string_view() : std::string_view(type->second),
             field.content);
    }
    for (const auto& [name, file] : request.form.files) { part(name, file.content_type, file.content); }
    if (!body) {
        systemone_usage_error("A multipart request needs a request part with the JSON body.");
    }
    input.body = *body;
    return input;
}

void write_typesafe_failure(httplib::Response& response, const SystemOneError& error) {
    response.status = error.status();
    if (error.status() == 405) { response.set_header("Allow", "POST"); }
    response.set_content(error.body().dump(), "application/json");
}

void write_typesafe_error(httplib::Response& response, const ApiError& error) {
    write_typesafe_failure(response, systemone_error_from(error));
}

SystemOneExecution HttpServer::execute_systemone(const SystemOneRequest& request,
                                                 const httplib::Request& req,
                                                 const std::string& http_request_id,
                                                 std::string_view endpoint, bool read_only) {
    const auto request_started = std::chrono::steady_clock::now();
    const auto model           = acquire_model();
    std::vector<SystemOneBranch> branches;
    // Labels are printable ASCII characters, "Yes"/"No" and digits: each one native token.
    std::unordered_map<std::string, ninfer::TokenId> token_ids;
    const auto token_id = [&](const std::string& text) {
        auto found = token_ids.find(text);
        if (found == token_ids.end()) {
            const auto tokens = service_->tokenize_text(text);
            if (tokens.size() != 1) {
                throw std::runtime_error("System One label \"" + text + "\" is not one token");
            }
            found = token_ids.emplace(text, tokens.front()).first;
        }
        return found->second;
    };
    // Box reads every coordinate one digit token at a time, as Qwen's tokenizer writes numbers.
    // A tokenizer that merges digits (o200k, for example) leaves nothing to read, so such a
    // model refuses Box questions before any work runs.
    const bool has_box_questions = std::any_of(
        request.questions.begin(), request.questions.end(),
        [](const SystemOneQuestion& q) { return q.type == SystemOneQuestionType::Box; });
    if (has_box_questions) {
        constexpr std::string_view kProbe = "1000";
        const auto tokens                 = service_->tokenize_text(std::string(kProbe));
        bool per_digit                    = tokens.size() == kProbe.size();
        for (std::size_t i = 0; per_digit && i < kProbe.size(); ++i)
            per_digit = tokens[i] == token_id(std::string(1, kProbe[i]));
        if (!per_digit)
            systemone_usage_error("Box questions need a model that writes numbers one digit per "
                                  "token; this model does not");
    }

    const auto letter_ids = [&](const SystemOneLetterPrompt& prompt) {
        std::vector<ninfer::TokenId> ids;
        ids.reserve(prompt.letters.size());
        for (const std::string& letter : prompt.letters) { ids.push_back(token_id(letter)); }
        return ids;
    };

    // Several questions about one state: the first prefill in each prompt family publishes the
    // state and the rest read it, images included, so a state's images are encoded once per family.
    // A single text-only question without an explicit cache key does not publish, avoiding one-shot
    // cache churn on shared serving instances. A two-token Choice also publishes its question,
    // which each letter branch then extends by only the answer opener and one letter. A read-only
    // run publishes nothing.
    const SystemOneMessages base = build_systemone_messages(request);
    const bool state_publish_worthy =
        should_publish_systemone_state(request, read_only);
    const bool split_state_prefix =
        should_split_systemone_state_prefix(request, read_only);
    const bool explicit_cache_hint = !request.prompt_cache_key.empty();
    const std::string protocol(endpoint);
    const ninfer::product::SystemOnePolicy& policy = request.policy;

    std::size_t framed_count = 0;
    std::size_t letter_count = 0;
    bool any_policy_question = false;
    for (const SystemOneQuestion& question : request.questions) {
        if (question.type == SystemOneQuestionType::Box) { continue; }
        const std::size_t count = policy_option_count(question);
        if (policy.active() && !question.two_token_labels && count >= 1 &&
            count <= kMaximumPolicyOptions) {
            any_policy_question = true;
            if (policy.readout == ninfer::product::SystemOnePolicy::Readout::Averaged) {
                if (question.type == SystemOneQuestionType::Choice && count >= 2) {
                    ++letter_count;
                }
                ++framed_count;
            }
        }
    }
    bool state_unpublished  = state_publish_worthy;
    bool framed_unpublished = !read_only && (framed_count > 1 || state_publish_worthy);
    bool letter_unpublished =
        !read_only &&
        (letter_count > 1 || (policy.reasoning_budget != 0 && any_policy_question) ||
         state_publish_worthy);
    bool letter_state_published = false;
    bool saw_native_family      = false;
    bool saw_letter_family      = false;
    bool saw_framed_family      = false;

    std::vector<bool> policy_question(request.questions.size(), false);
    std::vector<std::size_t> box_questions;
    for (std::size_t q = 0; q < request.questions.size(); ++q) {
        const SystemOneQuestion& question = request.questions[q];
        if (question.type == SystemOneQuestionType::Box) {
            box_questions.push_back(q);
            continue;
        }
        const SystemOneContent prompt               = build_question_prompt(question);
        const std::vector<std::string> first_tokens = first_token_candidates(question);

        const bool state_here       = std::exchange(state_unpublished, false);
        const bool publish_question = !read_only && question.two_token_labels;
        SystemOneBranch first;
        first.question                         = q;
        first.messages                         = base;
        first.messages.back().cache_breakpoint = state_here && split_state_prefix;
        first.messages.push_back(SystemOneTurn{.role             = SystemOneTurn::Role::User,
                                               .content          = prompt,
                                               .cache_breakpoint = publish_question});
        first.candidates.reserve(first_tokens.size());
        for (const std::string& candidate : first_tokens) {
            first.candidates.push_back(token_id(candidate));
        }
        first.publish         = state_here || publish_question;
        first.state_publisher = state_here;
        first.family_root     = !std::exchange(saw_native_family, true);
        branches.push_back(std::move(first));

        const std::size_t count = policy_option_count(question);
        policy_question[q] = policy.active() && !question.two_token_labels && count >= 1 &&
                             count <= kMaximumPolicyOptions;
        if (policy_question[q] && policy.readout == ninfer::product::SystemOnePolicy::Readout::Averaged) {
            if (question.type == SystemOneQuestionType::Choice && count >= 2) {
                SystemOneBranch letter;
                letter.question               = q;
                letter.member                 = SystemOneBranch::Member::Letter;
                SystemOneLetterPrompt rotated = build_letter_prompt(request, question, 1, false);
                letter.options                = std::move(rotated.options);
                letter.candidates             = letter_ids(rotated);
                letter.messages               = std::move(rotated.messages);
                const bool publish_letter     = std::exchange(letter_unpublished, false);
                if (publish_letter && !split_state_prefix && letter_count <= 1 &&
                    !(policy.reasoning_budget != 0 && any_policy_question) &&
                    !letter.messages.empty()) {
                    letter.messages.back().prefix_breakpoint.reset();
                }
                letter.publish                = publish_letter;
                letter.state_publisher        = publish_letter;
                letter.family_root            = !std::exchange(saw_letter_family, true);
                if (publish_letter) { letter_state_published = true; }
                branches.push_back(std::move(letter));
            }
            SystemOneBranch framed;
            framed.question                = q;
            framed.member                  = SystemOneBranch::Member::Framed;
            SystemOneLetterPrompt rendered = build_letter_prompt(request, question, 0, true);
            framed.options                 = std::move(rendered.options);
            framed.candidates              = letter_ids(rendered);
            framed.messages                = std::move(rendered.messages);
            const bool publish_framed      = std::exchange(framed_unpublished, false);
            if (publish_framed && !split_state_prefix && framed_count <= 1 &&
                !framed.messages.empty()) {
                framed.messages.back().prefix_breakpoint.reset();
            }
            framed.publish                 = publish_framed;
            framed.state_publisher         = publish_framed;
            framed.family_root             = !std::exchange(saw_framed_family, true);
            branches.push_back(std::move(framed));
        }
        if (!question.two_token_labels) { continue; }

        // The pre-tokenizer must split a label into its letter and digit, or the answer
        // distribution would sit on a merged token no branch reads.
        for (const SystemOneChoiceOption& option : question.choice_options) {
            const std::vector<ninfer::TokenId> expected{token_id(option.label.substr(0, 1)),
                                                        token_id(option.label.substr(1))};
            if (service_->tokenize_text(option.label) != expected) {
                throw std::runtime_error("System One label \"" + option.label +
                                         "\" does not split into a letter and a digit");
            }
        }
        for (std::size_t letter = 0; letter < first_tokens.size(); ++letter) {
            SystemOneBranch branch;
            branch.question = q;
            branch.letter   = letter;
            branch.messages = base;
            branch.messages.push_back(
                SystemOneTurn{.role = SystemOneTurn::Role::User, .content = prompt});
            branch.messages.push_back(SystemOneTurn{.role    = SystemOneTurn::Role::Assistant,
                                                    .content = first_tokens[letter]});
            const std::size_t group_size = letter_group_size(question, letter);
            branch.candidates.reserve(group_size);
            for (std::size_t digit = 0; digit < group_size; ++digit) {
                branch.candidates.push_back(
                    token_id(std::string(1, static_cast<char>('0' + digit))));
            }
            branches.push_back(std::move(branch));
        }
    }

    std::shared_ptr<RequestLifetime> lifetime;
    SystemOneUsage usage;
    usage.policy  = policy.active();
    usage.readout = policy.readout == ninfer::product::SystemOnePolicy::Readout::Averaged ? "averaged" : "single";
    const std::string client_name     = client_label(req);
    const std::uint64_t parent_req_id = ++request_seq_;
    const RequestLogMetadata parent_metadata{.http_request_id        = http_request_id,
                                             .model                  = served_model_names_.id,
                                             .stream                 = false,
                                             .output_tokens_explicit = true};
    std::shared_ptr<RequestLifecycle> parent_lifecycle;
    bool parent_rejected = false;
    bool parent_settled  = false;
    SystemOneOutcomeAccumulator outcome_accumulator;
    std::atomic<bool> request_cancelled{false};
    std::mutex state_mutex;
    std::mutex disconnect_mutex;

    const auto is_transient_overload = [](const std::exception_ptr& error) {
        try {
            if (error) { std::rethrow_exception(error); }
        } catch (const ApiException& ex) {
            return ex.error().status == 429;
        } catch (...) {
            return false;
        }
        return false;
    };
    const auto is_client_cancelled = [&] {
        if (request_cancelled.load(std::memory_order_acquire)) { return true; }
        std::lock_guard lock(disconnect_mutex);
        if (client_disconnected(req)) {
            request_cancelled.store(true, std::memory_order_release);
            return true;
        }
        return false;
    };
    const auto cancelled_check = [&](const std::atomic<bool>* aborted) {
        return [&is_client_cancelled, aborted] {
            if (aborted != nullptr && aborted->load(std::memory_order_acquire)) { return true; }
            return is_client_cancelled();
        };
    };
    const auto finish_parent = [&](bool force_cancelled) {
        if (!parent_lifecycle || parent_settled) { return; }
        parent_settled = true;
        const double wall_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - request_started)
                .count();
        GenerationOutcome final_outcome;
        {
            std::lock_guard lock(state_mutex);
            final_outcome = outcome_accumulator.finalize(wall_seconds, force_cancelled);
        }
        parent_lifecycle->done(final_outcome);
    };
    const auto abort_cancelled = [&]() {
        request_cancelled.store(true, std::memory_order_release);
        finish_parent(true);
        throw ApiException(client_disconnected_error());
    };
    const auto record_parent_rejection_once = [&](const GenerationRequest& gen_req,
                                                  const ApiError& error, bool is_extra_worker) {
        // Extra workers in run_branch_wave Phase 1 only run after item 0 has already submitted and
        // is guaranteed to enter run_prepared, which creates parent_lifecycle and settles cleanly.
        if (is_extra_worker) { return; }
        std::lock_guard lock(state_mutex);
        if (!parent_lifecycle && !parent_rejected) {
            parent_rejected = true;
            record_request_rejected(make_request_rejection_log_context(
                parent_req_id, protocol, gen_req, parent_metadata, error, client_name));
        }
    };
    // Runs an already-submitted PreparedRequest and coalesces its metrics into the single parent
    // RequestLifecycle record (avoiding 2*N synchronous JSONL disk flushes per System One call).
    const auto run_prepared = [&](const GenerationRequest& gen_req, PreparedRequest&& prepared,
                                  const std::function<bool()>& is_cancelled, bool is_primary,
                                  const std::atomic<bool>* wave_aborted,
                                  bool is_independent_root = false) {
        {
            std::lock_guard lock(state_mutex);
            if (!parent_lifecycle && !parent_rejected) {
                parent_lifecycle = begin_request(make_request_log_context(
                    parent_req_id, protocol, gen_req, parent_metadata, prepared, client_name));
            }
            if (!lifetime) { lifetime = prepared.lifetime; }
            // The largest prompt's count, so a state's images shared by every branch count once.
            usage.vision_tokens = std::max(usage.vision_tokens, prepared.preparation.vision_tokens);
        }
        const double branch_start =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - request_started)
                .count();
        GenerationOutcome outcome = service_->run(prepared, nullptr, is_cancelled);
        const double branch_end =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - request_started)
                .count();
        if (outcome.finish_reason == ninfer::FinishReason::Cancelled &&
            (wave_aborted == nullptr || !wave_aborted->load(std::memory_order_acquire))) {
            request_cancelled.store(true, std::memory_order_release);
        }
        {
            std::lock_guard lock(state_mutex);
            outcome_accumulator.record(
                outcome, is_primary,
                SystemOneOutcomeAccumulator::BranchWindow{branch_start, branch_end},
                is_independent_root);
        }
        return outcome;
    };
    const auto prepare_prompt_with_control = [&](const GenerationRequest& gen_req,
                                                 const std::atomic<bool>* aborted) {
        try {
            return service_->prepare_prompt(gen_req, cancelled_check(aborted));
        } catch (const ApiException& exception) {
            record_parent_rejection_once(gen_req, exception.error(), false);
            throw;
        }
    };
    const auto submit_prompt_with_control = [&](const GenerationRequest& gen_req,
                                                ninfer::PreparedPrompt prompt, bool is_extra_worker,
                                                const std::atomic<bool>* aborted) {
        const auto is_cancelled = cancelled_check(aborted);
        try {
            return service_->submit_prepared_prompt(
                gen_req, std::move(prompt), GenerationConsumerMode::Aggregate,
                ninfer::GenerationObservationOptions{.constraint_timings = true,
                                                     .route_tag          = parent_req_id},
                is_cancelled);
        } catch (const ApiException& exception) {
            record_parent_rejection_once(gen_req, exception.error(), is_extra_worker);
            throw;
        }
    };
    const auto run_generation_with_control = [&](const GenerationRequest& gen_req,
                                                 bool is_extra_worker,
                                                 const std::atomic<bool>* aborted,
                                                 bool is_primary,
                                                 bool is_independent_root = false) {
        const auto is_cancelled = cancelled_check(aborted);
        PreparedRequest prepared;
        try {
            prepared = service_->prepare(
                gen_req, GenerationConsumerMode::Aggregate,
                ninfer::GenerationObservationOptions{.constraint_timings = true,
                                                     .route_tag          = parent_req_id},
                is_cancelled);
        } catch (const ApiException& exception) {
            record_parent_rejection_once(gen_req, exception.error(), is_extra_worker);
            throw;
        }
        return run_prepared(gen_req, std::move(prepared), is_cancelled, is_primary, aborted,
                            is_independent_root);
    };
    const auto run_prompt_with_control = [&](const GenerationRequest& gen_req,
                                             ninfer::PreparedPrompt prompt, bool is_extra_worker,
                                             const std::atomic<bool>* aborted, bool is_primary) {
        PreparedRequest prepared =
            submit_prompt_with_control(gen_req, std::move(prompt), is_extra_worker, aborted);
        return run_prepared(gen_req, std::move(prepared), cancelled_check(aborted), is_primary,
                            aborted);
    };

    struct PreparedBranchSlot {
        GenerationRequest gen_req;
        ninfer::PreparedPrompt prompt;
        std::optional<PreparedRequest> prepared;
    };

    std::vector<SystemOneAnswer> answers(request.questions.size());
    try {
        const auto build_branch_request = [&](const SystemOneBranch& branch) {
            SystemOneBranchOptions opts;
            opts.max_tokens           = 1;
            opts.logprobs             = true;
            opts.candidates           = branch.candidates;
            opts.publish              = branch.publish;
            opts.explicit_cache_hint  = explicit_cache_hint;
            opts.allow_packed_prefill = true;
            opts.enable_thinking      = false;
            if (branch.letter) {
                opts.continuation = ninfer::PromptContinuationMode::ContinueFinalAssistant;
            }
            return build_systemone_generation_request(branch.messages, request.images, opts);
        };
        if (!branches.empty()) {
            // Wave 0 publishes up to three disjoint prompt-family state prefixes (Native, Letter,
            // Framed) concurrently. Wave 1 runs all remaining primary/policy branches against those
            // checkpoints; Wave 2 runs two-token Choice digit branches against published questions.
            std::vector<std::size_t> publisher_wave;
            std::vector<std::size_t> primary_wave;
            std::vector<std::size_t> letter_wave;
            primary_wave.reserve(branches.size());
            for (std::size_t idx = 0; idx < branches.size(); ++idx) {
                if (branches[idx].state_publisher) {
                    publisher_wave.push_back(idx);
                } else if (branches[idx].letter) {
                    letter_wave.push_back(idx);
                } else {
                    primary_wave.push_back(idx);
                }
            }
            const auto run_branch_indices = [&](const std::vector<std::size_t>& indices) {
                if (indices.empty()) { return; }
                if (is_client_cancelled()) { abort_cancelled(); }
                if (indices.size() == 1) {
                    const std::size_t idx   = indices[0];
                    SystemOneBranch& branch = branches[idx];
                    branch.outcome          = run_generation_with_control(
                        build_branch_request(branch), false, nullptr, idx == 0,
                        branch.family_root && idx != 0);
                    return;
                }
                std::vector<PreparedBranchSlot> slots(indices.size());
                auto lease = service_->try_acquire_branch_fanout(indices.size() - 1);
                run_branch_wave(
                    indices.size(), lease.width(),
                    [&](std::size_t pos, const std::atomic<bool>& aborted) {
                        slots[pos].gen_req = build_branch_request(branches[indices[pos]]);
                        slots[pos].prompt =
                            prepare_prompt_with_control(slots[pos].gen_req, &aborted);
                    },
                    [&](std::size_t pos, bool is_extra, const std::atomic<bool>& aborted) {
                        slots[pos].prepared = submit_prompt_with_control(
                            slots[pos].gen_req, std::move(slots[pos].prompt), is_extra, &aborted);
                    },
                    [&](std::size_t pos, bool, const std::atomic<bool>& aborted) {
                        PreparedRequest prepared = std::move(*slots[pos].prepared);
                        slots[pos].prepared.reset();
                        const std::size_t idx = indices[pos];
                        branches[idx].outcome = run_prepared(
                            slots[pos].gen_req, std::move(prepared), cancelled_check(&aborted),
                            idx == 0, &aborted, branches[idx].family_root && idx != 0);
                    },
                    is_transient_overload);
            };
            run_branch_indices(publisher_wave);
            run_branch_indices(primary_wave);
            run_branch_indices(letter_wave);
            if (is_client_cancelled()) { abort_cancelled(); }
        }

        const auto read_branch_logprobs = [&](const SystemOneBranch& branch, std::size_t expected) {
            if (!branch.outcome) { abort_cancelled(); }
            std::optional<std::vector<double>> logprobs = extract_systemone_candidate_logprobs(
                *branch.outcome, expected, is_client_cancelled());
            if (!logprobs) { abort_cancelled(); }
            return std::move(*logprobs);
        };
        std::vector<std::vector<double>> first(request.questions.size());
        std::vector<std::vector<std::vector<double>>> digits(request.questions.size());
        std::vector<std::vector<std::vector<double>>> members(request.questions.size());
        for (std::size_t k = 0; k < branches.size(); ++k) {
            const SystemOneBranch& branch     = branches[k];
            const SystemOneQuestion& question = request.questions[branch.question];
            if (!branch.outcome || branch.outcome->finish_reason == ninfer::FinishReason::Cancelled) {
                abort_cancelled();
            }
            usage.input_tokens += systemone_billed_input_tokens(
                branch.outcome->prompt_tokens, branch.outcome->stats.reused_prompt_tokens, k == 0);
            if (branch.member != SystemOneBranch::Member::Native) {
                // A policy readout: letter j's probability belongs to option branch.options[j].
                const std::vector<double> probabilities = softmax_probabilities(
                    read_branch_logprobs(branch, branch.options.size()), request.temperature);
                std::vector<double> ordered(policy_option_count(question), 0.0);
                for (std::size_t j = 0; j < probabilities.size(); ++j) {
                    ordered[branch.options[j]] = probabilities[j];
                }
                members[branch.question].push_back(std::move(ordered));
            } else if (branch.letter) {
                digits[branch.question].push_back(
                    read_branch_logprobs(branch, letter_group_size(question, *branch.letter)));
            } else {
                first[branch.question] =
                    read_branch_logprobs(branch, first_token_candidates(question).size());
            }
        }

        std::vector<SystemOneEscalationTask> escalations;
        for (std::size_t q = 0; q < request.questions.size(); ++q) {
            const SystemOneQuestion& question = request.questions[q];
            if (question.type == SystemOneQuestionType::Box) { continue; }
            std::vector<double> label_logprobs;
            if (question.two_token_labels) {
                for (std::size_t i = 0; i < question.choice_options.size(); ++i) {
                    label_logprobs.push_back(first[q].at(i / 10) + digits[q].at(i / 10).at(i % 10));
                }
            } else {
                label_logprobs = std::move(first[q]);
            }
            std::vector<double> probabilities =
                softmax_probabilities(label_logprobs, request.temperature);
            if (!policy_question[q]) {
                if (question.type == SystemOneQuestionType::Noul) { probabilities.resize(1); }
                answers[q].probabilities = std::move(probabilities);
                continue;
            }
            // Policy order (no, yes for a Noul); averaged with the other readouts when present.
            std::vector<double> ordered = native_to_option_order(question, std::move(probabilities));
            if (!members[q].empty()) {
                members[q].push_back(std::move(ordered));
                ordered = average_distributions(members[q]);
            }
            if (policy.reasoning_budget != 0 &&
                normalized_entropy(ordered) > policy.escalate_entropy) {
                // Bounded thinking over the lettered prompt; its answer, when it is exactly one
                // declared letter, is mixed into the distribution. Any other outcome keeps it.
                escalations.push_back(SystemOneEscalationTask{
                    .question = q,
                    .rendered = build_letter_prompt(request, question, 0, false),
                    .ordered  = std::move(ordered),
                });
                continue;
            }
            if (question.type == SystemOneQuestionType::Noul) { ordered = {ordered.at(1)}; }
            answers[q].probabilities = std::move(ordered);
        }

        if (!escalations.empty()) {
            if (is_client_cancelled()) { abort_cancelled(); }
            const auto build_escalation_request = [&](const SystemOneEscalationTask& task) {
                SystemOneBranchOptions opts;
                opts.max_tokens           = policy.reasoning_budget + 256U;
                opts.logprobs             = false;
                opts.publish              = task.publish;
                opts.explicit_cache_hint  = explicit_cache_hint;
                opts.allow_packed_prefill = false;
                opts.enable_thinking      = true;
                opts.thinking_budget      = policy.reasoning_budget;
                return build_systemone_generation_request(task.rendered.messages, request.images,
                                                          opts);
            };
            std::size_t esc_start                = 0;
            const bool escalation_root_independent = !letter_state_published;
            // When no Letter branch already published "State:\n{state}\n\n" (e.g. Noul/Score
            // requests), publish it on the first escalation so sibling escalations hit cache.
            if (!letter_state_published && !read_only &&
                (escalations.size() > 1 || state_publish_worthy)) {
                escalations[0].publish = true;
                escalations[0].outcome = run_generation_with_control(
                    build_escalation_request(escalations[0]), false, nullptr, false, true);
                letter_state_published = true;
                esc_start              = 1;
                if (is_client_cancelled()) { abort_cancelled(); }
            }
            if (esc_start < escalations.size()) {
                const std::size_t count = escalations.size() - esc_start;
                if (count == 1) {
                    escalations[esc_start].outcome = run_generation_with_control(
                        build_escalation_request(escalations[esc_start]), false, nullptr, false,
                        escalation_root_independent && esc_start == 0);
                } else {
                    std::vector<PreparedBranchSlot> slots(count);
                    auto lease = service_->try_acquire_branch_fanout(count - 1);
                    run_branch_wave(
                        count, lease.width(),
                        [&](std::size_t pos, const std::atomic<bool>& aborted) {
                            slots[pos].gen_req =
                                build_escalation_request(escalations[esc_start + pos]);
                            slots[pos].prompt =
                                prepare_prompt_with_control(slots[pos].gen_req, &aborted);
                        },
                        [&](std::size_t pos, bool is_extra, const std::atomic<bool>& aborted) {
                            slots[pos].prepared =
                                submit_prompt_with_control(slots[pos].gen_req,
                                                           std::move(slots[pos].prompt), is_extra,
                                                           &aborted);
                        },
                        [&](std::size_t pos, bool, const std::atomic<bool>& aborted) {
                            PreparedRequest prepared = std::move(*slots[pos].prepared);
                            slots[pos].prepared.reset();
                            escalations[esc_start + pos].outcome =
                                run_prepared(slots[pos].gen_req, std::move(prepared),
                                             cancelled_check(&aborted), false, &aborted,
                                             escalation_root_independent && (esc_start + pos) == 0);
                        },
                        is_transient_overload);
                }
            }
            if (is_client_cancelled()) { abort_cancelled(); }
            for (SystemOneEscalationTask& task : escalations) {
                if (!task.outcome ||
                    task.outcome->finish_reason == ninfer::FinishReason::Cancelled) {
                    abort_cancelled();
                }
                const SystemOneQuestion& question = request.questions[task.question];
                const GenerationOutcome& outcome  = *task.outcome;
                usage.input_tokens += systemone_billed_input_tokens(
                    outcome.prompt_tokens, outcome.stats.reused_prompt_tokens, false);
                usage.reasoning_tokens +=
                    static_cast<std::uint32_t>(std::max(0, outcome.reasoning_tokens));
                if (outcome.finish_reason == ninfer::FinishReason::StopToken) {
                    if (const auto letter = parse_letter_answer(outcome.text, task.rendered.letters)) {
                        const std::size_t chosen = task.rendered.options.at(*letter);
                        const double weight      = policy.answer_weight;
                        for (std::size_t i = 0; i < task.ordered.size(); ++i) {
                            task.ordered[i] =
                                (1.0 - weight) * task.ordered[i] + (i == chosen ? weight : 0.0);
                        }
                        ++usage.escalated;
                    }
                }
                if (question.type == SystemOneQuestionType::Noul) {
                    task.ordered = {task.ordered.at(1)};
                }
                answers[task.question].probabilities = std::move(task.ordered);
            }
        }

        // Box: one greedy generation of the coordinates after the native JSON head, held to four
        // integers by the regex constraint. Candidate logprobs give the digit distribution at every
        // generated position, so the greedy path of every edge's digit tree is already read; only
        // nodes off that path cost a one-token continuation read.
        if (!box_questions.empty()) {
            const std::string head(kBoxAnswerHead);
            std::vector<ninfer::TokenId> digit_ids;
            digit_ids.reserve(10);
            std::unordered_map<ninfer::TokenId, int> digit_of;
            for (int digit = 0; digit < 10; ++digit) {
                const ninfer::TokenId id = token_id(std::string(1, static_cast<char>('0' + digit)));
                digit_ids.push_back(id);
                digit_of.emplace(id, digit);
            }
            // Verify once that `head` and ", " never merge across a BPE boundary with any digit so
            // Box tree nodes can clone `head_prompt` and append raw tokens with 100% token identity.
            bool can_append_box_tokens = service_->supports_continuation_token_append();
            std::vector<ninfer::TokenId> comma_space_tokens;
            if (can_append_box_tokens) {
                const auto head_tokens = service_->tokenize_text(head);
                comma_space_tokens     = service_->tokenize_text(", ");
                can_append_box_tokens  = !head_tokens.empty() && !comma_space_tokens.empty();
                for (int d = 0; can_append_box_tokens && d < 10; ++d) {
                    const char ch             = static_cast<char>('0' + d);
                    const ninfer::TokenId did = digit_ids[static_cast<std::size_t>(d)];
                    const auto head_d         = service_->tokenize_text(head + ch);
                    const auto comma_d        = service_->tokenize_text(std::string(", ") + ch);
                    const auto d_comma        = service_->tokenize_text(std::string(1, ch) + ", ");
                    can_append_box_tokens =
                        head_d.size() == head_tokens.size() + 1 &&
                        std::equal(head_tokens.begin(), head_tokens.end(), head_d.begin()) &&
                        head_d.back() == did &&
                        comma_d.size() == comma_space_tokens.size() + 1 &&
                        std::equal(comma_space_tokens.begin(), comma_space_tokens.end(),
                                   comma_d.begin()) &&
                        comma_d.back() == did &&
                        d_comma.size() == comma_space_tokens.size() + 1 &&
                        d_comma.front() == did &&
                        std::equal(comma_space_tokens.begin(), comma_space_tokens.end(),
                                   d_comma.begin() + 1);
                }
            }
            SystemOneBranchOptions tree_opts;
            tree_opts.max_tokens           = 1;
            tree_opts.logprobs             = true;
            tree_opts.candidates           = digit_ids;
            tree_opts.publish              = false;
            tree_opts.allow_packed_prefill = true;
            tree_opts.enable_thinking      = false;
            tree_opts.continuation         = ninfer::PromptContinuationMode::ContinueFinalAssistant;
            const GenerationRequest tree_req_template =
                build_systemone_generation_request({}, {}, tree_opts);

            bool billed_first      = !branches.empty();
            std::size_t reads_left = kMaximumBoxReads;
            for (const std::size_t q : box_questions) {
                if (is_client_cancelled()) { abort_cancelled(); }
                const SystemOneQuestion& question      = request.questions[q];
                const SystemOneContent question_prompt = build_question_prompt(question);
                SystemOneMessages messages             = base;
                messages.back().cache_breakpoint =
                    std::exchange(state_unpublished, false) && split_state_prefix;
                messages.push_back(
                    SystemOneTurn{.role = SystemOneTurn::Role::User, .content = question_prompt});
                SystemOneMessages generation = messages;
                // Checkpoint right after `kBoxAnswerHead` so both warm repeats and every
                // confidence tree read skip re-prefilling the JSON head.
                generation.push_back(SystemOneTurn{.role             = SystemOneTurn::Role::Assistant,
                                                   .content          = head,
                                                   .cache_breakpoint = !read_only});
                SystemOneBranchOptions gen_opts;
                gen_opts.max_tokens           = kBoxGenerationTokens;
                gen_opts.logprobs             = true;
                gen_opts.candidates           = digit_ids;
                gen_opts.publish              = !read_only;
                gen_opts.explicit_cache_hint  = explicit_cache_hint;
                gen_opts.allow_packed_prefill = false;
                gen_opts.enable_thinking      = false;
                gen_opts.continuation = ninfer::PromptContinuationMode::ContinueFinalAssistant;
                gen_opts.constraint   = ninfer::OutputConstraint::regex(box_output_regex());
                gen_opts.constraint_param = "structured_outputs.regex";
                const GenerationRequest gen_req =
                    build_systemone_generation_request(generation, request.images, gen_opts);

                const bool is_primary = !std::exchange(billed_first, true);
                ninfer::PreparedPrompt head_prompt;
                GenerationOutcome outcome;
                if (can_append_box_tokens) {
                    try {
                        head_prompt = service_->prepare_prompt(gen_req, cancelled_check(nullptr));
                    } catch (const ApiException& exception) {
                        record_parent_rejection_once(gen_req, exception.error(), false);
                        throw;
                    }
                    ninfer::PreparedPrompt greedy_prompt =
                        service_->append_continuation_tokens(head_prompt, {}, false);
                    outcome = run_prompt_with_control(gen_req, std::move(greedy_prompt), false,
                                                      nullptr, is_primary);
                } else {
                    outcome = run_generation_with_control(gen_req, false, nullptr, is_primary);
                }
                if (outcome.finish_reason == ninfer::FinishReason::Cancelled ||
                    is_client_cancelled()) {
                    abort_cancelled();
                }
                usage.input_tokens += systemone_billed_input_tokens(
                    outcome.prompt_tokens, outcome.stats.reused_prompt_tokens, is_primary);
                usage.output_tokens += std::max(0, outcome.completion_tokens);

                std::vector<std::optional<int>> generated;
                std::vector<SystemOneDigits> distributions;
                for (const TokenLogprobPosition& position : outcome.token_logprobs) {
                    const auto digit = digit_of.find(position.sampled.token_id);
                    generated.push_back(digit == digit_of.end() ? std::nullopt
                                                                : std::optional<int>(digit->second));
                    distributions.push_back(extract_systemone_box_digits(position));
                }
                const std::optional<SystemOneBoxPath> path = read_box_path(generated, distributions);
                if (!path) {
                    throw std::runtime_error(
                        "System One box generation did not produce four coordinates");
                }
                std::array<std::uint32_t, 4> xyxy{};
                for (std::size_t e = 0; e < xyxy.size(); ++e) {
                    xyxy[e] = static_cast<std::uint32_t>(std::stoul(path->edges[e]));
                }
                answers[q].box = box_from_coordinates(xyxy);

                std::array<std::vector<ninfer::TokenId>, 4> edge_suffix_tokens;
                if (can_append_box_tokens) {
                    for (std::size_t e = 1; e < edge_suffix_tokens.size(); ++e) {
                        edge_suffix_tokens[e] = edge_suffix_tokens[e - 1];
                        for (const char ch : path->edges[e - 1]) {
                            edge_suffix_tokens[e].push_back(
                                digit_ids[static_cast<std::size_t>(ch - '0')]);
                        }
                        edge_suffix_tokens[e].insert(edge_suffix_tokens[e].end(),
                                                     comma_space_tokens.begin(),
                                                     comma_space_tokens.end());
                    }
                }

                // A tree the call's read budget cannot finish gives no confidence rather than a
                // partial one. All four edges are independent once greedy coordinates are known;
                // execute their off-greedy nodes in deterministic cross-edge BFS waves across idle
                // Engine slots.
                SystemOneBoxConfidencePlanner planner(head, *path);
                while (true) {
                    if (is_client_cancelled()) { abort_cancelled(); }
                    const std::vector<SystemOneBoxRead> wave = planner.next_wave(reads_left);
                    if (wave.empty()) { break; }
                    std::vector<std::optional<GenerationOutcome>> wave_outcomes(wave.size());
                    std::vector<PreparedBranchSlot> slots(wave.size());
                    auto lease = service_->try_acquire_branch_fanout(wave.size() - 1);
                    run_branch_wave(
                        wave.size(), lease.width(),
                        [&](std::size_t idx, const std::atomic<bool>& aborted) {
                            if (can_append_box_tokens) {
                                std::vector<ninfer::TokenId> suffix =
                                    edge_suffix_tokens[wave[idx].edge];
                                suffix.reserve(suffix.size() + wave[idx].node.size());
                                for (const char ch : wave[idx].node) {
                                    suffix.push_back(digit_ids[static_cast<std::size_t>(ch - '0')]);
                                }
                                slots[idx].prompt =
                                    service_->append_continuation_tokens(head_prompt, suffix, true);
                                return;
                            }
                            SystemOneMessages read = base;
                            read.push_back(SystemOneTurn{.role    = SystemOneTurn::Role::User,
                                                         .content = question_prompt});
                            read.push_back(SystemOneTurn{.role    = SystemOneTurn::Role::Assistant,
                                                         .content = wave[idx].prefix + wave[idx].node});
                            slots[idx].gen_req =
                                build_systemone_generation_request(read, request.images, tree_opts);
                            slots[idx].prompt =
                                prepare_prompt_with_control(slots[idx].gen_req, &aborted);
                        },
                        [&](std::size_t idx, bool is_extra, const std::atomic<bool>& aborted) {
                            const GenerationRequest& req_ref =
                                can_append_box_tokens ? tree_req_template : slots[idx].gen_req;
                            slots[idx].prepared = submit_prompt_with_control(
                                req_ref, std::move(slots[idx].prompt), is_extra, &aborted);
                        },
                        [&](std::size_t idx, bool, const std::atomic<bool>& aborted) {
                            const GenerationRequest& req_ref =
                                can_append_box_tokens ? tree_req_template : slots[idx].gen_req;
                            PreparedRequest prepared = std::move(*slots[idx].prepared);
                            slots[idx].prepared.reset();
                            wave_outcomes[idx] =
                                run_prepared(req_ref, std::move(prepared),
                                             cancelled_check(&aborted), false, &aborted);
                        },
                        is_transient_overload);
                    if (is_client_cancelled()) { abort_cancelled(); }
                    std::vector<SystemOneDigits> wave_digits;
                    wave_digits.reserve(wave.size());
                    for (const std::optional<GenerationOutcome>& node_outcome : wave_outcomes) {
                        if (!node_outcome) { abort_cancelled(); }
                        const std::optional<SystemOneDigits> digits =
                            extract_systemone_box_read_digits(*node_outcome, is_client_cancelled());
                        if (!digits) { abort_cancelled(); }
                        usage.input_tokens += systemone_billed_input_tokens(
                            node_outcome->prompt_tokens, node_outcome->stats.reused_prompt_tokens,
                            false);
                        wave_digits.push_back(*digits);
                    }
                    planner.supply_wave(wave_digits);
                }
                if (const std::optional<double> confidence = planner.confidence()) {
                    answers[q].confidence = *confidence;
                }
            }
        }

        finish_parent(false);
    } catch (const ApiException& exception) {
        if (parent_lifecycle && !parent_settled) {
            std::size_t recorded_branches = 0;
            {
                std::lock_guard lock(state_mutex);
                recorded_branches = outcome_accumulator.branch_count();
            }
            if (is_cancellation_api_error(exception.error()) && recorded_branches > 0) {
                finish_parent(true);
            } else {
                parent_settled = true;
                parent_lifecycle->failure(make_generation_request_failure(exception.error()));
            }
        }
        throw;
    } catch (const std::exception& exception) {
        if (parent_lifecycle && !parent_settled) {
            parent_settled = true;
            parent_lifecycle->failure(
                make_internal_request_failure(RequestFailurePhase::Generation, exception.what()));
        }
        throw;
    }

    return SystemOneExecution{.answers  = std::move(answers),
                              .usage    = usage,
                              .lifetime = std::move(lifetime)};
}

void HttpServer::handle_systemone(const httplib::Request& req, httplib::Response& res) {
    SystemOneRequest request;
    try {
        const SystemOneHttpInput input = read_systemone_input(req);
        request = parse_systemone_request(parse_systemone_body(input.body),
                                          options_.systemone_policy, input.transport);
    } catch (const SystemOneError& error) {
        write_typesafe_failure(res, error);
        return;
    }

    SystemOneExecution execution;
    try {
        execution = execute_systemone(request, req, res.get_header_value("x-request-id"),
                                      "typesafe_systemone", false);
    } catch (const SystemOneError& error) {
        write_typesafe_failure(res, error);
        return;
    } catch (const ApiException& exception) {
        write_typesafe_error(res, exception.error());
        return;
    } catch (const std::exception& exception) {
        write_typesafe_error(res, internal_error(exception.what()));
        return;
    }

    const Json payload = make_systemone_response_json(
        request, systemone_executed_model(served_model_names_.id, request.temperature),
        execution.answers, execution.usage);
    if (execution.lifetime) {
        set_owned_json_content(res, payload.dump(), execution.lifetime);
    } else {
        res.set_content(payload.dump(), "application/json");
    }
}

} // namespace ninfer::serve
