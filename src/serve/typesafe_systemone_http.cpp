#include "serve/typesafe_systemone.h"

#include "serve/branch_fanout.h"
#include "serve/http_server.h"
#include "serve/http_transport.h"
#include "serve/openai_chat.h"
#include "serve/openai_common.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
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
// content and becomes a chat request only when it runs, so image data is copied for one branch
// at a time.
struct SystemOneBranch {
    enum class Member : std::uint8_t { Native, Letter, Framed };
    std::size_t question = 0;
    std::optional<std::size_t> letter;
    Member member = Member::Native;
    std::vector<std::size_t> options; // policy readouts: option index per candidate letter
    SystemOneMessages messages;
    Json candidates = Json::array();
    bool publish    = false;
    std::optional<GenerationOutcome> outcome;
};

std::size_t letter_group_size(const SystemOneQuestion& question, std::size_t letter) {
    return std::min<std::size_t>(10, question.choice_options.size() - letter * 10);
}

// Vocabulary-wide log-probabilities of the branch's candidates at its answer position.
std::vector<double> candidate_logprobs(const SystemOneBranch& branch, std::size_t expected) {
    const GenerationOutcome& outcome = *branch.outcome;
    if (outcome.token_logprobs.empty() ||
        outcome.token_logprobs.front().candidates.size() != expected) {
        throw std::runtime_error("System One branch returned no candidate distribution");
    }
    std::vector<double> logprobs;
    logprobs.reserve(expected);
    for (const auto& candidate : outcome.token_logprobs.front().candidates) {
        logprobs.push_back(static_cast<double>(
            std::isfinite(candidate.raw_logprob) ? candidate.raw_logprob : candidate.logprob));
    }
    return logprobs;
}

ApiError internal_error(const char* what) {
    ApiError error;
    error.status  = 500;
    error.type    = "internal_error";
    error.message = what;
    return error;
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
    const auto model = acquire_model();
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
    if (std::any_of(request.questions.begin(), request.questions.end(),
                    [](const SystemOneQuestion& q) { return q.type == SystemOneQuestionType::Box; })) {
        constexpr std::string_view kProbe = "1000";
        const auto tokens                 = service_->tokenize_text(std::string(kProbe));
        bool per_digit                    = tokens.size() == kProbe.size();
        for (std::size_t i = 0; per_digit && i < kProbe.size(); ++i)
            per_digit = tokens[i] == token_id(std::string(1, kProbe[i]));
        if (!per_digit)
            systemone_usage_error("Box questions need a model that writes numbers one digit per "
                                  "token; this model does not");
    }

    RequestLimits limits;
    limits.default_max_tokens = options_.launch.generation.max_tokens;
    const auto branch_request = [&](Json messages, Json candidates, bool publish) {
        OpenAIChatRequest chat = parse_chat_completion_request(
            Json{{"model", served_model_names_.id},
                 {"messages", std::move(messages)},
                 {"max_tokens", 1},
                 {"temperature", 0},
                 {"logprobs", true},
                 {"logprob_candidates", std::move(candidates)},
                 {"prompt_cache_read_only", !publish},
                 {"prompt_cache_options", Json{{"mode", publish ? "explicit" : "implicit"}}},
                 {"chat_template_kwargs", Json{{"enable_thinking", false}}}},
            limits);
        chat.generation.allow_packed_prefill = true;
        return chat;
    };
    const auto letter_ids = [&](const SystemOneLetterPrompt& prompt) {
        Json ids = Json::array();
        for (const std::string& letter : prompt.letters) { ids.push_back(token_id(letter)); }
        return ids;
    };

    // Several questions about one state: the first prefill publishes the state and the rest
    // read it, images included, so a state's images are encoded once. A single question publishes
    // the state when it carries images, an explicit cache hint, or a state of at least
    // kSystemOnePublishStateMinTokens tokens, avoiding cache churn on tiny one-shot text states.
    // A two-token Choice also publishes its question, which each letter branch then extends by
    // only the answer opener and one letter. A read-only run publishes neither.
    const SystemOneMessages base = build_systemone_messages(request);
    std::size_t state_tokens     = 0;
    if (!read_only && request.questions.size() == 1 && request.images.empty() &&
        request.prompt_cache_key.empty()) {
        const std::string state_text = request.state.text();
        if (state_text.size() >= kSystemOnePublishStateMinTokens) {
            state_tokens = service_->tokenize_text(state_text).size();
        }
    }
    // The first prompt to run publishes the state. Box questions run after the readout branches.
    bool state_unpublished = should_publish_systemone_state(request, state_tokens, read_only);
    const std::string protocol(endpoint);
    const ninfer::product::SystemOnePolicy& policy = request.policy;
    std::vector<bool> policy_question(request.questions.size(), false);
    std::vector<std::size_t> box_questions;
    for (std::size_t q = 0; q < request.questions.size(); ++q) {
        const SystemOneQuestion& question           = request.questions[q];
        if (question.type == SystemOneQuestionType::Box) {
            box_questions.push_back(q);
            continue;
        }
        const SystemOneContent prompt               = build_question_prompt(question);
        const std::vector<std::string> first_tokens = first_token_candidates(question);

        const bool state_here       = std::exchange(state_unpublished, false);
        const bool publish_question = !read_only && question.two_token_labels;
        SystemOneBranch first;
        first.question = q;
        first.messages = base;
        first.messages.back().cache_breakpoint = state_here;
        first.messages.push_back(SystemOneTurn{.role             = SystemOneTurn::Role::User,
                                               .content          = prompt,
                                               .cache_breakpoint = publish_question});
        for (const std::string& candidate : first_tokens) {
            first.candidates.push_back(token_id(candidate));
        }
        first.publish = state_here || publish_question;
        branches.push_back(std::move(first));

        const std::size_t count = policy_option_count(question);
        policy_question[q] = policy.active() && !question.two_token_labels && count >= 1 &&
                             count <= kMaximumPolicyOptions;
        if (policy_question[q] && policy.readout == ninfer::product::SystemOnePolicy::Readout::Averaged) {
            if (question.type == SystemOneQuestionType::Choice && count >= 2) {
                SystemOneBranch letter;
                letter.question = q;
                letter.member   = SystemOneBranch::Member::Letter;
                SystemOneLetterPrompt rotated = build_letter_prompt(request, question, 1, false);
                letter.options    = rotated.options;
                letter.candidates = letter_ids(rotated);
                letter.messages   = std::move(rotated.messages);
                branches.push_back(std::move(letter));
            }
            SystemOneBranch framed;
            framed.question = q;
            framed.member   = SystemOneBranch::Member::Framed;
            SystemOneLetterPrompt rendered = build_letter_prompt(request, question, 0, true);
            framed.options    = rendered.options;
            framed.candidates = letter_ids(rendered);
            framed.messages   = std::move(rendered.messages);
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
            for (std::size_t digit = 0; digit < letter_group_size(question, letter); ++digit) {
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
    const std::string client_name = client_label(req);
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
    const auto cancelled_check = [&](const std::atomic<bool>* aborted) {
        return [&req, &disconnect_mutex, aborted] {
            if (aborted != nullptr && aborted->load(std::memory_order_acquire)) { return true; }
            std::lock_guard lock(disconnect_mutex);
            return client_disconnected(req);
        };
    };
    // One Engine request through the shared product path: prepared, logged, run to completion.
    const auto run_chat_with_control = [&](const OpenAIChatRequest& chat, bool is_extra_worker,
                                           const std::atomic<bool>* aborted) {
        const std::uint64_t req_id = ++request_seq_;
        const RequestLogMetadata metadata{.http_request_id        = http_request_id,
                                          .model                  = chat.model,
                                          .stream                 = false,
                                          .output_tokens_explicit = true};
        const auto is_cancelled = cancelled_check(aborted);
        PreparedRequest prepared;
        try {
            prepared = service_->prepare(
                chat.generation, GenerationConsumerMode::Aggregate,
                ninfer::GenerationObservationOptions{.constraint_timings = true, .route_tag = req_id},
                is_cancelled);
        } catch (const ApiException& exception) {
            if (!is_extra_worker || exception.error().status != 429) {
                record_request_rejected(make_request_rejection_log_context(
                    req_id, protocol, chat.generation, metadata, exception.error(), client_name));
            }
            throw;
        }

        auto lifecycle = begin_request(make_request_log_context(
            req_id, protocol, chat.generation, metadata, prepared, client_name));
        GenerationOutcome outcome;
        try {
            outcome = service_->run(prepared, nullptr, is_cancelled);
            lifecycle->done(outcome);
        } catch (const ApiException& exception) {
            lifecycle->failure(make_generation_request_failure(exception.error()));
            throw;
        } catch (const std::exception& exception) {
            lifecycle->failure(
                make_internal_request_failure(RequestFailurePhase::Generation, exception.what()));
            throw;
        }

        {
            std::lock_guard lock(state_mutex);
            if (!lifetime) { lifetime = prepared.lifetime; }
            // The largest prompt's count, so a state's images shared by every branch count once.
            usage.vision_tokens = std::max(usage.vision_tokens, prepared.preparation.vision_tokens);
        }
        return outcome;
    };
    const auto run_chat = [&](const OpenAIChatRequest& chat) {
        return run_chat_with_control(chat, false, nullptr);
    };
    const auto execute_branch = [&](SystemOneBranch& branch, bool is_extra_worker,
                                    const std::atomic<bool>* aborted) {
        OpenAIChatRequest chat = branch_request(
            systemone_chat_messages(branch.messages, request.images), branch.candidates,
            branch.publish);
        if (branch.letter) {
            chat.generation.continuation = ninfer::PromptContinuationMode::ContinueFinalAssistant;
        }
        branch.outcome = run_chat_with_control(chat, is_extra_worker, aborted);
    };
    if (!branches.empty()) {
        std::size_t start = 0;
        // Publish the shared `base` state prefix first so every sibling branch hits the checkpoint
        // (including vision embeddings) instead of cold-prefilling `state` concurrently.
        if (branches[0].publish) {
            execute_branch(branches[0], false, nullptr);
            start = 1;
        }
        std::vector<std::size_t> primary_wave;
        std::vector<std::size_t> letter_wave;
        primary_wave.reserve(branches.size() - start);
        for (std::size_t idx = start; idx < branches.size(); ++idx) {
            if (branches[idx].letter) {
                letter_wave.push_back(idx);
            } else {
                primary_wave.push_back(idx);
            }
        }
        const auto run_branch_indices = [&](const std::vector<std::size_t>& indices) {
            if (indices.empty()) { return; }
            auto lease = service_->try_acquire_branch_fanout(indices.size() - 1);
            run_branch_wave(
                indices.size(), lease.width(),
                [&](std::size_t pos, bool is_extra, const std::atomic<bool>& aborted) {
                    execute_branch(branches[indices[pos]], is_extra, &aborted);
                },
                is_transient_overload);
        };
        run_branch_indices(primary_wave);
        run_branch_indices(letter_wave);
    }

    std::vector<SystemOneAnswer> answers(request.questions.size());
    std::vector<std::vector<double>> first(request.questions.size());
    std::vector<std::vector<std::vector<double>>> digits(request.questions.size());
    std::vector<std::vector<std::vector<double>>> members(request.questions.size());
    for (std::size_t k = 0; k < branches.size(); ++k) {
        const SystemOneBranch& branch     = branches[k];
        const SystemOneQuestion& question = request.questions[branch.question];
        usage.input_tokens += systemone_billed_input_tokens(
            branch.outcome->prompt_tokens, branch.outcome->stats.reused_prompt_tokens, k == 0);
        if (branch.member != SystemOneBranch::Member::Native) {
            // A policy readout: letter j's probability belongs to option branch.options[j].
            const std::vector<double> probabilities = softmax_probabilities(
                candidate_logprobs(branch, branch.options.size()), request.temperature);
            std::vector<double> ordered(policy_option_count(question), 0.0);
            for (std::size_t j = 0; j < probabilities.size(); ++j) {
                ordered[branch.options[j]] = probabilities[j];
            }
            members[branch.question].push_back(std::move(ordered));
        } else if (branch.letter) {
            digits[branch.question].push_back(
                candidate_logprobs(branch, letter_group_size(question, *branch.letter)));
        } else {
            first[branch.question] =
                candidate_logprobs(branch, first_token_candidates(question).size());
        }
    }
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
            SystemOneLetterPrompt rendered = build_letter_prompt(request, question, 0, false);
            OpenAIChatRequest thinking     = parse_chat_completion_request(
                Json{{"model", served_model_names_.id},
                         {"messages", systemone_chat_messages(rendered.messages, request.images)},
                         {"max_tokens", policy.reasoning_budget + 256U},
                         {"temperature", 0},
                         {"prompt_cache_read_only", true},
                         {"prompt_cache_options", Json{{"mode", "implicit"}}},
                         {"chat_template_kwargs", Json{{"enable_thinking", true}}},
                         {"thinking_budget_tokens", policy.reasoning_budget}},
                limits);
            const GenerationOutcome outcome = run_chat(thinking);
            usage.input_tokens += systemone_billed_input_tokens(
                outcome.prompt_tokens, outcome.stats.reused_prompt_tokens, false);
            usage.reasoning_tokens += static_cast<std::uint32_t>(std::max(0, outcome.reasoning_tokens));
            if (outcome.finish_reason == ninfer::FinishReason::StopToken) {
                if (const auto letter = parse_letter_answer(outcome.text, rendered.letters)) {
                    const std::size_t chosen = rendered.options.at(*letter);
                    const double weight      = policy.answer_weight;
                    for (std::size_t i = 0; i < ordered.size(); ++i) {
                        ordered[i] = (1.0 - weight) * ordered[i] + (i == chosen ? weight : 0.0);
                    }
                    ++usage.escalated;
                }
            }
        }
        if (question.type == SystemOneQuestionType::Noul) { ordered = {ordered.at(1)}; }
        answers[q].probabilities = std::move(ordered);
    }

    // Box: one greedy generation of the coordinates after the native JSON head, held to four
    // integers by the regex constraint. Candidate logprobs give the digit distribution at every
    // generated position, so the greedy path of every edge's digit tree is already read; only
    // nodes off that path cost a one-token continuation read.
    const std::string head(kBoxAnswerHead);
    Json digit_ids = Json::array();
    std::unordered_map<ninfer::TokenId, int> digit_of;
    for (int digit = 0; digit < 10; ++digit) {
        const ninfer::TokenId id = token_id(std::string(1, static_cast<char>('0' + digit)));
        digit_ids.push_back(id);
        digit_of.emplace(id, digit);
    }
    const auto digits_at = [](const TokenLogprobPosition& position) {
        if (position.candidates.size() != 10) {
            throw std::runtime_error("System One box read returned no digit distribution");
        }
        SystemOneDigits digits{};
        for (std::size_t d = 0; d < digits.size(); ++d) {
            const double raw = position.candidates[d].raw_logprob;
            digits[d]        = std::isfinite(raw) ? std::exp(raw) : 0.0;
        }
        return digits;
    };
    bool billed_first      = !branches.empty();
    std::size_t reads_left = kMaximumBoxReads;
    for (const std::size_t q : box_questions) {
        const SystemOneQuestion& question      = request.questions[q];
        const SystemOneContent question_prompt = build_question_prompt(question);
        SystemOneMessages messages             = base;
        messages.back().cache_breakpoint       = std::exchange(state_unpublished, false);
        messages.push_back(
            SystemOneTurn{.role = SystemOneTurn::Role::User, .content = question_prompt});
        SystemOneMessages generation = messages;
        // Checkpoint right after `kBoxAnswerHead` so both warm repeats and every confidence tree
        // read skip re-prefilling the JSON head.
        generation.push_back(SystemOneTurn{.role             = SystemOneTurn::Role::Assistant,
                                           .content          = head,
                                           .cache_breakpoint = !read_only});
        OpenAIChatRequest chat = parse_chat_completion_request(
            Json{{"model", served_model_names_.id},
                 {"messages", systemone_chat_messages(generation, request.images)},
                 {"max_tokens", kBoxGenerationTokens},
                 {"temperature", 0},
                 {"logprobs", true},
                 {"logprob_candidates", digit_ids},
                 {"structured_outputs", Json{{"regex", box_output_regex()}}},
                 {"prompt_cache_read_only", read_only},
                 {"prompt_cache_options", Json{{"mode", read_only ? "implicit" : "explicit"}}},
                 {"chat_template_kwargs", Json{{"enable_thinking", false}}}},
            limits);
        chat.generation.continuation = ninfer::PromptContinuationMode::ContinueFinalAssistant;
        const GenerationOutcome outcome = run_chat(chat);
        usage.input_tokens += systemone_billed_input_tokens(
            outcome.prompt_tokens, outcome.stats.reused_prompt_tokens,
            !std::exchange(billed_first, true));
        usage.output_tokens += std::max(0, outcome.completion_tokens);

        std::vector<std::optional<int>> generated;
        std::vector<SystemOneDigits> distributions;
        for (const TokenLogprobPosition& position : outcome.token_logprobs) {
            const auto digit = digit_of.find(position.sampled.token_id);
            generated.push_back(digit == digit_of.end() ? std::nullopt
                                                        : std::optional<int>(digit->second));
            distributions.push_back(digits_at(position));
        }
        const std::optional<SystemOneBoxPath> path = read_box_path(generated, distributions);
        if (!path) {
            throw std::runtime_error("System One box generation did not produce four coordinates");
        }
        std::array<std::uint32_t, 4> xyxy{};
        for (std::size_t e = 0; e < xyxy.size(); ++e) {
            xyxy[e] = static_cast<std::uint32_t>(std::stoul(path->edges[e]));
        }
        answers[q].box = box_from_coordinates(xyxy);

        // A tree the call's read budget cannot finish gives no confidence rather than a partial one.
        // All four edges are independent once greedy coordinates are known; execute their off-greedy
        // nodes in deterministic cross-edge BFS waves across idle Engine slots.
        SystemOneBoxConfidencePlanner planner(head, *path);
        while (true) {
            const std::vector<SystemOneBoxRead> wave = planner.next_wave(reads_left);
            if (wave.empty()) { break; }
            std::vector<std::optional<GenerationOutcome>> wave_outcomes(wave.size());
            auto lease = service_->try_acquire_branch_fanout(wave.size() - 1);
            run_branch_wave(
                wave.size(), lease.width(),
                [&](std::size_t idx, bool is_extra, const std::atomic<bool>& aborted) {
                    SystemOneMessages read = base;
                    read.push_back(SystemOneTurn{.role    = SystemOneTurn::Role::User,
                                                 .content = question_prompt});
                    read.push_back(SystemOneTurn{.role    = SystemOneTurn::Role::Assistant,
                                                 .content = wave[idx].prefix + wave[idx].node});
                    OpenAIChatRequest branch = branch_request(
                        systemone_chat_messages(read, request.images), digit_ids, false);
                    branch.generation.continuation =
                        ninfer::PromptContinuationMode::ContinueFinalAssistant;
                    wave_outcomes[idx] = run_chat_with_control(branch, is_extra, &aborted);
                },
                is_transient_overload);
            std::vector<SystemOneDigits> wave_digits;
            wave_digits.reserve(wave.size());
            for (const std::optional<GenerationOutcome>& node_outcome : wave_outcomes) {
                usage.input_tokens += systemone_billed_input_tokens(
                    node_outcome->prompt_tokens, node_outcome->stats.reused_prompt_tokens, false);
                if (node_outcome->token_logprobs.empty()) {
                    throw std::runtime_error("System One box read returned no distribution");
                }
                wave_digits.push_back(digits_at(node_outcome->token_logprobs.front()));
            }
            planner.supply_wave(wave_digits);
        }
        if (const std::optional<double> confidence = planner.confidence()) {
            answers[q].confidence = *confidence;
        }
    }
    return SystemOneExecution{.answers = std::move(answers),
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
