#include "ninfer/engine.h"
#include "context_budget.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// Qwen4Exp (Qwen3.8-Flash-Next) execution through the public Engine on the real artifact:
// option admission, CUDA Graph replay against eager execution, batched decode against
// one-request decode, prefix reuse including a Host round trip of the complete continuation
// state, catalog turnover, token logprobs, structured output, causal scoring, prefill-chunk
// invariance and prompt hidden states.
namespace {

const char* g_artifact = nullptr;

ninfer::EngineOptions base_options() {
    ninfer::EngineOptions options;
    options.artifact_path        = g_artifact;
    options.max_context          = 4096;

    options.prefill_chunk        = 1024;
    options.max_concurrency      = 1;
    options.max_pending_requests = 8;
    return options;
}

ninfer::RequestOptions greedy(std::uint32_t outputs, bool reuse = true) {
    ninfer::RequestOptions request;
    request.execution.requested_output_tokens = outputs;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = reuse;
    request.stop.include_model_defaults       = false;
    return request;
}

ninfer::ChatMessage message(ninfer::ChatRole role, std::string text) {
    ninfer::ChatMessage out;
    out.role = role;
    out.parts.push_back(ninfer::MessagePart{
        .kind = ninfer::MessagePartKind::Text, .text = std::move(text), .media = {}});
    return out;
}

ninfer::PromptInput user_prompt(std::string text, std::string session = {}) {
    ninfer::PromptInput input;
    input.messages.push_back(message(ninfer::ChatRole::User, std::move(text)));
    input.options.enable_thinking = false;
    if (!session.empty()) { input.context_cache.session_key = std::move(session); }
    return input;
}

ninfer::PromptInput continued(ninfer::PromptInput input, const ninfer::GenerationResult& reply,
                              std::string followup) {
    ninfer::ChatMessage assistant = message(ninfer::ChatRole::Assistant, reply.content);
    assistant.reasoning_content   = reply.reasoning;
    input.messages.push_back(std::move(assistant));
    input.messages.push_back(message(ninfer::ChatRole::User, std::move(followup)));
    return input;
}

const std::vector<std::string>& prompts() {
    static const std::vector<std::string> values{
        "Explain in two sentences why the sky is blue.",
        "Write a short Python function that returns the n-th Fibonacci number.",
        "List three prime numbers greater than one hundred and explain how you checked them.",
        "Translate to Portuguese: The library opens at nine and closes at five.",
        "What is the capital of Australia, and why is it not Sydney?",
        "Summarize the plot of Romeo and Juliet in one paragraph.",
        "Give two arguments for and against daylight saving time.",
        "Describe how a hash table resolves collisions.",
    };
    return values;
}

bool fail(const std::string& message) {
    std::cerr << "FAIL: " << message << '\n';
    return false;
}

// Engines are constructed one at a time: each holds the complete Device weights.
template <class Body>
bool with_engine(ninfer::EngineOptions options, Body&& body) {
    if (options.context_capacity.mode == ninfer::ContextCapacityMode::Automatic)
        ninfer::test::qwen4_exp::set_context_capacity(options, 2, options.max_concurrency);
    ninfer::Engine engine(std::move(options));
    if (std::getenv("NINFER_TEST_EXPECT_RESIDENT_EXPERTS")) {
        const auto memory = engine.snapshot().ranks.at(0).memory;
        if (memory.experts && memory.experts->host_weights_bytes)
            return fail("the resident run did not select resident GPU expert execution");
        std::cout << "Resident experts: offload_summary=" << memory.experts.has_value()
                  << " host_weights=" << (memory.experts ? memory.experts->host_weights_bytes : 0)
                  << " device_weights=" << memory.allocations.device_weights_bytes
                  << " device_budget=" << engine.startup_report().ranks.at(0).limit_bytes << std::endl;
    }
    if (std::getenv("NINFER_TEST_EXPECT_HOST_EXPERTS")) {
        const auto memory = engine.snapshot().ranks.at(0).memory;
        if (!memory.experts || !memory.experts->host_weights_bytes || !memory.experts->cpu_workers)
            return fail("the bounded run did not select Host expert execution");
        std::cout << "Host experts=" << memory.experts->host_weights_bytes
                  << " registered=" << memory.experts->registered_host_bytes
                  << " cache=" << memory.experts->cache_bytes
                  << " workers=" << memory.experts->cpu_workers
                  << " device_budget=" << engine.startup_report().ranks.at(0).limit_bytes << std::endl;
    }
    return body(engine);
}

bool rejects_backends_before_loading() {
    const auto rejected = [](ninfer::EngineOptions options, const char* expected) {
        const auto started = std::chrono::steady_clock::now();
        try {
            ninfer::Engine engine(std::move(options));
        } catch (const std::invalid_argument& error) {
            const double seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            const std::string text = error.what();
            if (text.find(expected) == std::string::npos) {
                return fail("unexpected rejection: " + text);
            }
            // The rejection precedes the 70 GiB weight upload.
            if (seconds > 30.0) { return fail("rejection came after the weight load"); }
            return true;
        }
        return fail(std::string("an Engine was constructed with ") + expected);
    };
    ninfer::EngineOptions mtp    = base_options();
    mtp.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
    mtp.speculative.draft_tokens = 99;
    return rejected(mtp, "MTP");
}

bool concurrency_clamp_matches_pool() {
    for (const bool graphs : {false, true}) {
        for (const bool clamp : {false, true}) {
            auto options = base_options();
            options.max_concurrency = 8;
            options.max_context = graphs ? 32768 : 32769;
            options.use_cuda_graph = graphs;
            options.clamp_concurrency_to_pool = clamp;
            options.context_cache.enabled = false;
            auto sizing = options;
            sizing.max_concurrency = 4;
            sizing.clamp_concurrency_to_pool = true;
            auto unclamped = options;
            unclamped.clamp_concurrency_to_pool = false;
            const auto capacity = std::max(
                ninfer::test::qwen4_exp::context_capacity_bytes(sizing),
                ninfer::test::qwen4_exp::context_capacity_plan(unclamped).minimum_capacity().device_bytes);
            options.context_capacity = ninfer::ContextCapacityPolicy::explicit_capacity(capacity);
            unsigned expected = 8;
            if (clamp) {
                for (expected = 8; expected > 1; --expected) {
                    sizing.max_concurrency = expected;
                    if (ninfer::test::qwen4_exp::context_capacity_bytes(sizing) <= capacity) break;
                }
                if (expected == 8) return fail("clamp fixture did not create complete-context pressure");
            }
            if (!with_engine(options, [&](ninfer::Engine& engine) {
                    if (engine.options().max_concurrency != expected ||
                        engine.startup_report().ranks.at(0).context_capacity_bytes != capacity) {
                        return fail("pool clamp changed the explicit Context byte budget or lane policy");
                    }
                    std::vector<ninfer::GenerationHandle> requests;
                    for (unsigned i = 0; i < 2; ++i) {
                        requests.push_back(engine.submit(
                            engine.prepare(user_prompt(prompts()[i])), greedy(8, false)));
                    }
                    for (auto& request : requests) {
                        if (request.wait().generated_token_ids.size() != 8)
                            return fail("generation after concurrency clamp missed its budget");
                    }
                    return true;
                })) return false;
        }
    }
    return true;
}

bool bounded_expert_execution() {
    std::vector<ninfer::GenerationResult> ordinary;
    for (const bool mtp : {false, true}) {
        std::vector<std::vector<ninfer::TokenId>> eager;
        for (const bool graphs : {false, true}) {
            auto options = base_options();
            options.use_cuda_graph = graphs;
            options.context_cache.enabled = false;
            if (mtp) {
                options.speculative.backend = ninfer::SpeculativeBackend::Mtp;
                options.speculative.draft_tokens = 3;
            }
            if (!with_engine(options, [&](ninfer::Engine& engine) {
                    for (unsigned row = 0; row < 2; ++row) {
                        auto ids = engine.tokenize_text(prompts()[row]);
                        if (row) {
                            const auto seed = ids;
                            while (ids.size() < 257) ids.insert(ids.end(), seed.begin(), seed.end());
                            ids.resize(257);
                        }
                        auto request = greedy(12, false);
                        request.execution.logprobs.enabled = !mtp && !graphs;
                        request.execution.logprobs.top = request.execution.logprobs.enabled ? 2 : 0;
                        const auto result = engine.generate(engine.prepare_tokens(ids), request);
                        if (result.generated_token_ids.size() != 12)
                            return fail("bounded expert generation missed its output budget");
                        if (mtp && result.stats.speculative.rounds == 0)
                            return fail("bounded expert generation did not execute MTP");
                        if (!graphs) eager.push_back(result.generated_token_ids);
                        else if (eager[row] != result.generated_token_ids)
                            return fail("bounded expert graph replay differs from eager execution");
                        if (!mtp && !graphs) ordinary.push_back(result);
                        if (mtp) {
                            const auto& reference = ordinary[row];
                            for (std::size_t i = 0; i < result.generated_token_ids.size(); ++i) {
                                if (result.generated_token_ids[i] == reference.generated_token_ids[i])
                                    continue;
                                const auto& top = reference.token_logprobs[i].top;
                                const auto gap = top[0].raw_logprob - top[1].raw_logprob;
                                std::cout << "bounded MTP graphs=" << graphs << " row=" << row
                                          << " first divergence=" << i << " gap=" << gap << '\n';
                                if (gap > 0.05F)
                                    return fail("bounded MTP changes a target decision away from a tie");
                                break;
                            }
                        }
                    }
                    return true;
                })) return false;
        }
    }
    return true;
}

// Greedy generation replays CUDA Graphs; the eager schedule is the same Op sequence, so the
// tokens are identical.
bool graph_matches_eager(std::vector<std::vector<ninfer::TokenId>>& graph_tokens) {
    const auto run = [&](bool graphs, std::vector<std::vector<ninfer::TokenId>>& out) {
        ninfer::EngineOptions options = base_options();
        options.use_cuda_graph        = graphs;
        options.context_cache.enabled = false;
        return with_engine(options, [&](ninfer::Engine& engine) {
            for (const std::string& text : prompts()) {
                const auto result = engine.generate(engine.prepare(user_prompt(text)), greedy(48));
                if (result.generated_token_ids.size() != 48) {
                    return fail("greedy request stopped early");
                }
                out.push_back(result.generated_token_ids);
            }
            std::cout << "sample: " << prompts().front() << " -> "
                      << engine.generate(engine.prepare(user_prompt(prompts().front())), greedy(48))
                             .content
                      << '\n';
            return true;
        });
    };
    std::vector<std::vector<ninfer::TokenId>> eager;
    if (!run(true, graph_tokens) || !run(false, eager)) { return false; }
    for (std::size_t i = 0; i < eager.size(); ++i) {
        if (eager[i] != graph_tokens[i]) {
            return fail("CUDA Graph decode differs from eager decode on prompt " +
                        std::to_string(i));
        }
    }
    return true;
}

// B rows decode through batched Op routes whose reductions differ from B=1, so a row may leave
// the B=1 trajectory only where B=1 itself was undecided: the first differing position must be a
// near tie of the B=1 distribution.
bool batched_matches_single() {
    constexpr float kNearTie = 0.05F;
    std::vector<std::vector<ninfer::TokenId>> single;
    std::vector<std::vector<ninfer::TokenLogprobs>> single_logprobs;
    {
        ninfer::EngineOptions options = base_options();
        options.context_cache.enabled = false;
        const bool ok                 = with_engine(options, [&](ninfer::Engine& engine) {
            for (const std::string& text : prompts()) {
                ninfer::RequestOptions request     = greedy(48);
                request.execution.logprobs.enabled = true;
                request.execution.logprobs.top     = 2;
                const auto result = engine.generate(engine.prepare(user_prompt(text)), request);
                single_logprobs.push_back(result.token_logprobs);
                single.push_back(result.generated_token_ids);
            }
            return true;
        });
        if (!ok) { return false; }
    }
    bool passed = true;
    for (const std::uint32_t concurrency : {2U, 4U, 8U}) {
        ninfer::EngineOptions options = base_options();
        options.max_concurrency       = concurrency;

        options.context_cache.enabled = false;
        const bool ok                 = with_engine(options, [&](ninfer::Engine& engine) {
            std::vector<ninfer::GenerationHandle> handles;
            for (std::uint32_t i = 0; i < concurrency; ++i) {
                handles.push_back(engine.submit(
                    engine.prepare(user_prompt(prompts()[i % prompts().size()])), greedy(48)));
            }
            for (std::uint32_t i = 0; i < concurrency; ++i) {
                const auto result  = handles[i].wait();
                const auto& tokens = result.generated_token_ids;
                if (tokens.size() != 48) {
                    return fail("batched request did not meet its token budget");
                }
                const auto& oracle  = single[i % prompts().size()];
                const auto& weights = single_logprobs[i % prompts().size()];
                const auto first    = std::mismatch(tokens.begin(), tokens.end(), oracle.begin());
                if (first.first == tokens.end()) { continue; }
                const std::size_t position = static_cast<std::size_t>(first.first - tokens.begin());
                const auto& top            = weights.at(position).top;
                const float gap = top.size() >= 2 ? top[0].raw_logprob - top[1].raw_logprob : 1e9F;
                std::cout << "B=" << concurrency << " row " << i << " leaves B=1 at " << position
                          << " (B=1 top-2 gap " << gap << ")\n";
                if (gap > kNearTie) {
                    passed = fail("batched decode diverged from B=1 away from a near tie");
                }
            }
            return true;
        });
        if (!ok) { return false; }
    }
    return passed;
}

// The complete continuation state (GDN, QSA forming blocks, PLE history, KV with indexer block
// keys) survives a Host demotion and restore byte for byte: a resume from Host produces exactly
// the tokens of the same resume from a Device-resident checkpoint.
bool host_round_trip_is_exact(bool mtp = false) {
    std::string long_text;
    for (int i = 0; i < 300; ++i) { long_text += "alpha beta gamma "; }
    const auto scenario = [&](ninfer::EngineOptions options, bool expect_host,
                              std::vector<ninfer::TokenId>& tokens) {
        return with_engine(options, [&](ninfer::Engine& engine) {
            const ninfer::RuntimeStats before  = engine.snapshot().runtime;
            const ninfer::PromptInput first    = user_prompt(long_text, "round-trip");
            const auto retained                = engine.generate(engine.prepare(first), greedy(12));
            const ninfer::PromptInput followup = continued(first, retained, "Continue briefly.");
            auto pressure_ids                  = engine.tokenize_text("delta epsilon theta ");
            const auto pressure_seed           = pressure_ids;
            while (pressure_ids.size() < 3300) {
                pressure_ids.insert(pressure_ids.end(), pressure_seed.begin(), pressure_seed.end());
            }
            pressure_ids.resize(3300);
            const auto pressure =
                engine.generate(engine.prepare_tokens(pressure_ids), greedy(4, false));
            const ninfer::RuntimeStats demoted = engine.snapshot().runtime;
            const auto restored = engine.generate(engine.prepare(followup), greedy(24));
            const ninfer::RuntimeStats after = engine.snapshot().runtime;
            if (pressure.generated_token_ids.size() != 4 || restored.stats.reused_prompt_tokens == 0) {
                return fail("the follow-up did not reuse its retained prefix");
            }
            const bool through_host =
                demoted.context_transfers.state[0].images > before.context_transfers.state[0].images &&
                after.context_transfers.state[1].images > demoted.context_transfers.state[1].images &&
                after.context_transfers.kv.at(0)[1].page_groups > demoted.context_transfers.kv.at(0)[1].page_groups &&
                (!mtp || after.context_transfers.kv.at(1)[1].page_groups > demoted.context_transfers.kv.at(1)[1].page_groups);
            std::cout << "restore expected_host=" << expect_host
                      << " d2h=" << demoted.context_transfers.state[0].images - before.context_transfers.state[0].images
                      << " h2d=" << after.context_transfers.state[1].images - demoted.context_transfers.state[1].images
                      << " kv_h2d=" << after.context_transfers.kv.at(0)[1].page_groups - demoted.context_transfers.kv.at(0)[1].page_groups
                      << std::endl;
            if (through_host != expect_host) {
                return fail(std::string("the resume ") + (expect_host ? "did not go" : "went") +
                            " through Host");
            }
            tokens = restored.generated_token_ids;
            return true;
        });
    };
    ninfer::EngineOptions host             = base_options();

    host.context_cache.host_capacity_bytes = 1ULL << 30U;
    if (mtp) {
        host.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
        host.speculative.draft_tokens = 3;
    }
    ninfer::EngineOptions device             = host;

    device.max_context                       = 8192;

    device.context_cache.host_capacity_bytes = 0;
    ninfer::test::qwen4_exp::set_context_capacity(host);
    ninfer::test::qwen4_exp::set_context_capacity(device, 4, 1);
    std::vector<ninfer::TokenId> through_host;
    std::vector<ninfer::TokenId> resident;
    if (!scenario(host, true, through_host) || !scenario(device, false, resident)) { return false; }
    if (through_host != resident) {
        return fail("a resume from Host differs from the same resume from Device");
    }
    return true;
}

// Endpoint, exact-hit and turn-closure reuse, and reuse that keeps working after the bounded
// private catalog has turned over many times.
bool reuse_survives_catalog_turnover() {
    ninfer::EngineOptions options             = base_options();

    options.context_cache.host_capacity_bytes = 0;
    return with_engine(options, [&](ninfer::Engine& engine) {
        // Exact-hit: the whole prompt is resident, so the first token comes from the stored
        // continuation hidden.
        const std::vector<ninfer::TokenId> prompt =
            engine.tokenize_text("The quick brown fox jumps over the lazy dog.");
        const auto base = engine.generate(engine.prepare_tokens(prompt), greedy(8));
        std::vector<ninfer::TokenId> frontier = prompt;
        frontier.insert(frontier.end(), base.generated_token_ids.begin(),
                        base.generated_token_ids.end() - 1);
        const auto exact = engine.generate(engine.prepare_tokens(frontier), greedy(2));
        if (exact.stats.reused_prompt_tokens != frontier.size() ||
            exact.generated_token_ids.front() != base.generated_token_ids.back()) {
            return fail("exact-hit reuse did not continue the retained trajectory");
        }
        for (int round = 0; round < 6; ++round) {
            const std::string session = "turnover-" + std::to_string(round);
            const ninfer::PromptInput first =
                user_prompt(prompts()[static_cast<std::size_t>(round) % prompts().size()], session);
            auto chat_request                        = greedy(32);
            chat_request.stop.include_model_defaults = true;
            const auto reply  = engine.generate(engine.prepare(first), chat_request);
            const auto second = engine.generate(
                engine.prepare(continued(first, reply, "And in one word?")), greedy(4));
            if (second.stats.reused_prompt_tokens == 0) {
                return fail("round " + std::to_string(round) +
                            " lost prefix reuse after the catalog turned over");
            }
        }
        return true;
    });
}

// A plain chat as Chat Completions sends it (thinking off, closed-turn reasoning dropped, the
// automatic marker on the last user part, no session key) resumes each turn from the previous
// turn's closure even once the context cache is full of unrelated conversations. The Engine's
// own system-prefix candidate must not take the budget of the request's turn checkpoint, and
// the request that sights that prefix for the second time publishes it for later questions.
bool conversation_chain_survives_a_full_cache() {
    ninfer::EngineOptions options             = base_options();
    options.max_context                       = 8192;

    options.context_cache.host_capacity_bytes = 1ULL << 30U;
    const auto chat                           = [](std::vector<ninfer::ChatMessage> messages) {
        ninfer::PromptInput input;
        input.messages                = std::move(messages);
        input.options.enable_thinking = false;
        input.context_cache.markers.push_back(ninfer::PromptCacheMarker{
                                      .after_message_count      = static_cast<std::uint32_t>(input.messages.size()),
                                      .kind                     = ninfer::PromptCacheMarkerKind::SharedStablePrefix,
                                      .evidence                 = ninfer::SharedCandidateEvidence::DefaultAutomatic,
                                      .location                 = ninfer::PromptCacheMarkerLocation::MessagePartBoundary,
                                      .after_message_part_count = 1,
        });
        return input;
    };
    return with_engine(options, [&](ninfer::Engine& engine) {
        auto reply_request                        = greedy(24);
        reply_request.stop.include_model_defaults = true;
        for (int i = 0; i < 24; ++i) {
            (void)engine.generate(
                engine.prepare(
                    chat({message(ninfer::ChatRole::User,
                                  "Filler " + std::to_string(i) + ": " +
                                      prompts()[static_cast<std::size_t>(i) % prompts().size()])})),
                greedy(4));
        }
        std::string system = "You answer questions about the following inventory log.\n";
        for (int i = 0; i < 120; ++i) {
            system += "Entry " + std::to_string(i) + ": shelf " + std::to_string(i % 17) +
                      " holds " + std::to_string((i * 37) % 500) + " boxes. ";
        }
        std::vector<ninfer::ChatMessage> history{
            message(ninfer::ChatRole::System, system),
            message(ninfer::ChatRole::User, "How many boxes does Entry 3 hold?")};
        std::uint32_t previous_prompt = 0;
        std::uint32_t first_prompt    = 0;
        for (const char* followup : {"And Entry 4?", "And Entry 5?", ""}) {
            const auto reply = engine.generate(engine.prepare(chat(history)), reply_request);
            if (first_prompt == 0) { first_prompt = reply.prompt.prompt_tokens; }
            if (previous_prompt != 0) {
                // The previous turn's closure precedes only its template closing tokens and the
                // new assistant header; the system prefix alone is far shallower.
                std::cout << "turn reused " << reply.stats.reused_prompt_tokens << " of the previous "
                          << previous_prompt << " prompt tokens\n";
                if (reply.stats.reused_prompt_tokens + 16U < previous_prompt) {
                    return fail("a turn did not resume from the previous turn's closure in a "
                                "full context cache");
                }
            }
            previous_prompt = reply.prompt.prompt_tokens;
            if (*followup == '\0') { break; }
            history.push_back(message(ninfer::ChatRole::Assistant, reply.content));
            history.push_back(message(ninfer::ChatRole::User, followup));
        }
        // The conversation's first turn was the system prefix's first sighting; turns resumed
        // past it. Another client's question sights it again and publishes it, so a third
        // question resumes from it instead of prefilling the whole system message.
        std::uint32_t system_reuse = 0;
        for (const char* question :
             {"How many boxes does Entry 7 hold?", "Which shelf holds Entry 9?"}) {
            system_reuse =
                engine
                    .generate(engine.prepare(chat({message(ninfer::ChatRole::System, system),
                                                   message(ninfer::ChatRole::User, question)})),
                              greedy(4))
                    .stats.reused_prompt_tokens;
        }
        std::cout << "a third question reused " << system_reuse << " of the first turn's "
                  << first_prompt << " prompt tokens\n";
        if (system_reuse + 48U < first_prompt) {
            return fail("a system prefix sighted by a second request was not published");
        }
        return true;
    });
}

class RouteCollector final : public ninfer::ExpertRouteObserver {
public:
    struct Record {
        ninfer::ExpertRouteKind kind;
        std::uint16_t first_layer;
        std::uint16_t layer_count;
        std::uint16_t top_k;
        std::vector<ninfer::ExpertRouteColumn> columns;
        std::vector<std::uint16_t> experts;
    };

    void expert_route_started(const ninfer::ExpertRouteGeometry& value) override {
        geometry = value;
    }

    void expert_route(const ninfer::ExpertRouteRecord& record) noexcept override {
        std::lock_guard lock(mutex);
        records.push_back(Record{record.kind,
                                 record.first_layer,
                                 record.layer_count,
                                 record.top_k,
                                 {record.columns.begin(), record.columns.end()},
                                 {record.experts.begin(), record.experts.end()}});
    }

    std::optional<ninfer::ExpertRouteGeometry> geometry;
    std::mutex mutex;
    std::vector<Record> records;
};

// The routed-expert trace reports every executed unit with the request's tag, consecutive
// positions and valid top-10 selections, and observing it does not change greedy output.
bool expert_route_trace(bool mtp) {
    ninfer::EngineOptions options = base_options();
    if (mtp) {
        options.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 3;
    }
    const auto input = [] { return user_prompt(prompts()[1]); };
    std::vector<ninfer::TokenId> reference;
    if (!with_engine(options, [&](ninfer::Engine& engine) {
            reference =
                engine.generate(engine.prepare(input()), greedy(48, false)).generated_token_ids;
            return true;
        })) {
        return false;
    }
    auto collector                = std::make_shared<RouteCollector>();
    options.expert_route_observer = collector;
    return with_engine(options, [&](ninfer::Engine& engine) {
        ninfer::GenerationObservationOptions observation;
        observation.route_tag = 4242;
        const auto result     = engine
                                .submit(engine.prepare(input()), greedy(48, false),
                                        ninfer::OutputConsumerMode::Aggregate, observation)
                                .wait();
        if (result.generated_token_ids != reference) {
            return fail("routed-expert observation changed the greedy output");
        }
        const auto& geometry = collector->geometry;
        if (!geometry || geometry->text_layers != 48 || geometry->experts != 512 ||
            geometry->top_k != 10 || geometry->mtp_layer.has_value() != mtp ||
            (mtp && *geometry->mtp_layer != 48)) {
            return fail("routed-expert geometry is not the Flash-Next text/MTP layout");
        }
        std::lock_guard lock(collector->mutex);
        std::uint32_t prefill_end = 0;
        std::uint32_t next_decode = result.prompt.prompt_tokens;
        std::size_t decodes = 0, proposals = 0, verifies = 0, verified_proposals = 0;
        std::vector<std::uint32_t> pending_proposals;
        for (const auto& record : collector->records) {
            if (record.top_k != 10 || record.columns.empty() ||
                record.experts.size() != record.columns.size() * record.layer_count * 10U) {
                return fail("routed-expert record has an inconsistent shape");
            }
            for (std::size_t c = 0; c < record.columns.size(); ++c) {
                if (record.columns[c].request_tag != 4242) {
                    return fail("routed-expert column lost its request tag");
                }
                for (std::uint32_t layer = 0; layer < record.layer_count; ++layer) {
                    const auto* ids = record.experts.data() + (c * record.layer_count + layer) * 10;
                    for (int r = 0; r < 10; ++r) {
                        if (ids[r] >= 512 || std::count(ids, ids + 10, ids[r]) != 1) {
                            return fail("routed-expert selection is not ten distinct experts");
                        }
                    }
                }
            }
            const bool text = record.first_layer == 0 && record.layer_count == 48;
            switch (record.kind) {
            case ninfer::ExpertRouteKind::Prefill:
                if (!text) { return fail("prefill record does not cover the text layers"); }
                for (const auto& column : record.columns) {
                    if (column.position != prefill_end++) {
                        return fail("prefill record positions are not consecutive");
                    }
                }
                break;
            case ninfer::ExpertRouteKind::Decode:
                if (!text || record.columns.size() != 1 ||
                    (!mtp && record.columns.front().position != next_decode++) ||
                    (mtp && (!pending_proposals.empty() || decodes != 0 ||
                             record.columns.front().position !=
                                 result.prompt.prompt_tokens + result.generated_token_ids.size() - 2))) {
                    return fail("decode record is not one column at the next position");
                }
                ++decodes;
                break;
            case ninfer::ExpertRouteKind::MtpProposal:
                if (!mtp || record.first_layer != 48 || record.layer_count != 1 ||
                    record.columns.size() != 1) {
                    return fail("MTP proposal record is not the MTP layer");
                }
                ++proposals;
                pending_proposals.push_back(record.columns.front().position);
                break;
            case ninfer::ExpertRouteKind::MtpVerify:
                if (!mtp || !text || record.columns.size() < 2 || record.columns.size() > 4 ||
                    pending_proposals.size() + 1 != record.columns.size()) {
                    return fail("MTP verify columns do not match the actual proposals");
                }
                for (std::size_t j = 0; j < record.columns.size(); ++j) {
                    if (record.columns[j].position != record.columns.front().position + j ||
                        (j < pending_proposals.size() &&
                         pending_proposals[j] + 1 != record.columns[j].position))
                        return fail("MTP proposal and verification positions are inconsistent");
                }
                verified_proposals += pending_proposals.size();
                pending_proposals.clear();
                ++verifies;
                break;
            }
        }
        std::cout << "route records: prefill columns " << prefill_end << ", decode " << decodes
                  << ", proposals " << proposals << ", verify " << verifies << '\n';
        if (prefill_end != result.prompt.prompt_tokens) {
            return fail("prefill records do not cover the prompt");
        }
        if (!mtp && decodes + 1 != result.generated_token_ids.size()) {
            return fail("decode records do not match the decoded tokens");
        }
        if (mtp && (proposals == 0 || verifies == 0 || proposals != verified_proposals ||
                    !pending_proposals.empty())) {
            return fail("MTP rounds did not report every executed proposal");
        }
        return true;
    });
}

// Ragged MTP rows execute through a fixed physical width. Observers must receive only
// logical input positions, including a shorter final verification, with each row's IDs.
bool mtp_ragged_route_trace() {
    auto options = base_options();
    options.max_concurrency = 2;

    options.context_cache.enabled = false;
    options.speculative.backend = ninfer::SpeculativeBackend::Mtp;
    options.speculative.draft_tokens = 3;
    auto collector = std::make_shared<RouteCollector>();
    options.expert_route_observer = collector;
    return with_engine(options, [&](ninfer::Engine& engine) {
        std::vector<ninfer::PreparedPrompt> prepared;
        for (unsigned row = 0; row < 2; ++row)
            prepared.push_back(engine.prepare(user_prompt(prompts()[row])));
        std::vector<ninfer::GenerationHandle> handles;
        for (unsigned row = 0; row < 2; ++row) {
            ninfer::GenerationObservationOptions observation;
            observation.route_tag = 700 + row;
            handles.push_back(engine.submit(std::move(prepared[row]), greedy(row ? 8 : 3, false),
                                            ninfer::OutputConsumerMode::Aggregate, observation));
        }
        std::vector<ninfer::GenerationResult> results;
        for (auto& handle : handles) results.push_back(handle.wait());
        std::size_t short_verifications = 0;
        std::lock_guard lock(collector->mutex);
        for (const auto& record : collector->records) {
            if (record.columns.empty() || record.top_k != 10 ||
                record.experts.size() != record.columns.size() * record.layer_count * 10U)
                return fail("ragged route trace has invalid geometry");
            for (std::size_t c = 0; c < record.columns.size(); ++c) {
                const auto& column = record.columns[c];
                if (column.request_tag < 700 || column.request_tag > 701)
                    return fail("ragged trace lost its row's tag");
                const auto& result = results[column.request_tag - 700];
                if (column.position > result.prompt.prompt_tokens +
                                          result.generated_token_ids.size() - 2)
                    return fail("ragged trace published a padded input position");
                for (std::uint32_t layer = 0; layer < record.layer_count; ++layer) {
                    const auto* ids = record.experts.data() + (c * record.layer_count + layer) * 10;
                    for (unsigned rank = 0; rank < 10; ++rank)
                        if (ids[rank] >= 512 || std::count(ids, ids + 10, ids[rank]) != 1)
                            return fail("ragged trace did not retain ten distinct expert IDs");
                }
                if (record.kind == ninfer::ExpertRouteKind::MtpVerify && column.request_tag == 700)
                    ++short_verifications;
            }
        }
        return short_verifications > 0 ? true : fail("short row never executed verification");
    });
}

bool logprobs_and_structured_output(bool mtp = false) {
    ninfer::EngineOptions options = base_options();
    if (mtp) {
        options.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 5;
    }
    return with_engine(options, [&](ninfer::Engine& engine) {
        ninfer::RequestOptions request     = greedy(16);
        request.execution.logprobs.enabled = true;
        request.execution.logprobs.top     = 5;
        const auto result = engine.generate(engine.prepare(user_prompt(prompts()[4])), request);
        if (result.token_logprobs.size() != result.generated_token_ids.size()) {
            return fail("token logprobs do not cover every generated token");
        }
        for (std::size_t i = 0; i < result.token_logprobs.size(); ++i) {
            const auto& entry = result.token_logprobs[i];
            if (entry.top.empty() || entry.top.front().token != result.generated_token_ids[i] ||
                !std::isfinite(entry.sampled.raw_logprob) || entry.sampled.raw_logprob > 0.0F) {
                return fail("a greedy token is not the most likely token of its readout");
            }
        }
        ninfer::RequestOptions device_readout     = greedy(16);
        device_readout.execution.logprobs.enabled = true;
        const auto device =
            engine.generate(engine.prepare(user_prompt(prompts()[4])), device_readout);
        for (std::size_t i = 0; i < device.token_logprobs.size(); ++i) {
            if (std::abs(device.token_logprobs[i].sampled.raw_logprob -
                         result.token_logprobs[i].sampled.raw_logprob) > 1e-3F) {
                return fail("device and host logprob readouts disagree");
            }
        }

        ninfer::RequestOptions structured      = greedy(96);
        structured.stop.include_model_defaults = true;
        structured.constraint = ninfer::OutputConstraint::json_schema(R"({"type":"object",
            "properties":{"city":{"type":"string"},"population":{"type":"integer"}},
            "required":["city","population"],"additionalProperties":false})");
        const auto json       = engine.generate(
            engine.prepare(user_prompt("Name a large city and its population as JSON.")),
            structured);
        try {
            const auto parsed = nlohmann::json::parse(json.content);
            if (!parsed.contains("city") || !parsed.at("population").is_number_integer()) {
                return fail("structured output does not follow its schema: " + json.content);
            }
        } catch (const std::exception&) {
            return fail("structured output is not JSON: " + json.content);
        }
        return true;
    });
}

// The scoring Program evaluates the same prefill schedule as generation's prompt readout; their
// target log probabilities agree within the mixer's decode/prefill route difference.
bool causal_score_matches_prompt_readout() {
    std::vector<ninfer::TokenId> tokens;
    std::vector<float> readout;
    {
        ninfer::EngineOptions options = base_options();
        const bool ok                 = with_engine(options, [&](ninfer::Engine& engine) {
            tokens = engine.tokenize_text(
                "In 1969 the Apollo 11 mission landed two astronauts on the Moon. They collected "
                                "samples, deployed experiments and returned safely to Earth four days later.");
            ninfer::RequestOptions request     = greedy(1, false);
            request.execution.logprobs.enabled = true;
            for (std::uint32_t p = 0; p + 1 < tokens.size(); ++p) {
                request.execution.logprobs.prompt_positions.push_back(p);
            }
            const auto result = engine.generate(engine.prepare_tokens(tokens), request);
            for (const auto& entry : result.prompt_logprobs) {
                readout.push_back(entry.sampled.raw_logprob);
            }
            return readout.size() + 1 == tokens.size();
        });
        if (!ok) { return fail("prompt readout did not cover the prompt"); }
    }
    ninfer::EngineOptions options = base_options();
    options.purpose               = ninfer::EnginePurpose::CausalScoring;
    return with_engine(options, [&](ninfer::Engine& engine) {
        const std::vector<float> scores = engine.score_tokens(tokens, 1);
        if (scores.size() != readout.size()) { return fail("causal scores have the wrong count"); }
        double worst = 0.0;
        for (std::size_t i = 0; i < scores.size(); ++i) {
            worst = std::max(worst, std::abs(static_cast<double>(scores[i]) - readout[i]));
        }
        std::cout << "causal score vs prompt readout: max |dlogprob| = " << worst << '\n';
        return worst <= 0.05 ? true : fail("causal scores differ from the prompt readout");
    });
}

// Changing only future tokens must not alter a fixed predictor prefix. Keep the total
// extent fixed so this checks causality, including QSA's sparse boundary, without changing
// the permitted activation-quantization route at a GEMM shape boundary.
bool causal_prefix_independence() {
    auto options          = base_options();
    options.purpose       = ninfer::EnginePurpose::CausalScoring;
    options.prefill_chunk = 4096;
    return with_engine(options, [&](ninfer::Engine& engine) {
        const auto vocabulary = engine.tokenize_text(
            "The telescope records distant galaxies. A library stores books and historical maps. ");
        double worst = 0.0;
        for (const auto [extent, prefix] :
             {std::pair{64U, 31U}, std::pair{1024U, 257U}, std::pair{2200U, 2053U}}) {
            std::vector<ninfer::TokenId> first(extent), second(extent);
            for (std::uint32_t i = 0; i < extent; ++i) {
                first[i]  = vocabulary[i % vocabulary.size()];
                second[i] = i < prefix ? first[i] : vocabulary[(i + 7) % vocabulary.size()];
            }
            const auto a = engine.score_tokens(first, 1);
            const auto b = engine.score_tokens(second, 1);
            if (a.size() != extent - 1 || b.size() != a.size()) {
                return fail("causal prefix score count is invalid");
            }
            for (std::uint32_t i = 0; i + 1 < prefix; ++i) {
                worst = std::max(worst, std::abs(static_cast<double>(a[i]) - b[i]));
            }
        }
        std::cout << "causal prefix independence: max |dlogprob| = " << worst << '\n';
        return worst <= 0.05 ? true : fail("future tokens alter the predictor prefix");
    });
}

// The prefill chunk is a scheduling choice: the same tokens must score bit-identically whether
// they are prefilled in one chunk or several, including past QSA's sparse boundary. Every chunk
// here, the final one included, stays above the small-chunk routes (the A16 MoE below 256
// tokens and the small-T projection tiles through 288), which a short final chunk may still take.
// The widths straddle the MoE policy boundaries of the supported geometries (513, 1024, 2048,
// 3584) and the former GDN control split boundaries (1025, 2049): those may select tiles,
// never a row's arithmetic. Chunks are multiples of 128; 640 leaves a 400-token final chunk.
bool prefill_chunk_invariance() {
    static const std::vector<std::string> sentences{
        "The telescope records distant galaxies across the southern sky.",
        "A library stores books, letters and historical maps of the harbor.",
        "Engineers measured the bridge after the winter storms had passed.",
        "The recipe calls for flour, two eggs and a pinch of salt.",
        "Migrating birds follow the coastline before crossing the strait."};
    std::vector<ninfer::TokenId> tokens;
    std::vector<float> reference;
    bool passed = true;
    for (const std::uint32_t chunk : {4096U, 2048U, 1536U, 1024U, 768U, 640U}) {
        auto options          = base_options();
        options.purpose       = ninfer::EnginePurpose::CausalScoring;
        options.prefill_chunk = chunk;
        passed =
            with_engine(
                options,
                [&](ninfer::Engine& engine) {
                    if (tokens.empty()) {
                        std::string text;
                        for (int i = 0; tokens.size() < 3600; ++i) {
                            text += "Entry " + std::to_string((i * 7919) % 10007) + ": " +
                                    sentences[static_cast<std::size_t>(i) % sentences.size()] + ' ';
                            if (i % 16 == 15) { tokens = engine.tokenize_text(text); }
                        }
                        tokens.resize(3600);
                    }
                    const auto scores = engine.score_tokens(tokens, 1);
                    if (scores.size() != tokens.size() - 1) {
                        return fail("chunked score count is invalid");
                    }
                    if (reference.empty()) {
                        reference.assign(scores.begin(), scores.end());
                        return true;
                    }
                    std::size_t differing = 0;
                    std::size_t first_difference = scores.size();
                    double worst          = 0.0;
                    for (std::size_t i = 0; i < scores.size(); ++i) {
                        if (scores[i] != reference[i]) {
                            if (first_difference == scores.size()) first_difference = i;
                            ++differing;
                            worst = std::max(
                                worst, std::abs(static_cast<double>(scores[i]) - reference[i]));
                        }
                    }
                    std::cout << "prefill chunk " << chunk << " vs 4096: " << differing << " of "
                              << scores.size() << " scores differ, max |dlogprob| = " << worst
                              << '\n';
                    if (first_difference != scores.size())
                        std::cout << "first differing target=" << first_difference + 1
                                  << " reference=" << reference[first_difference]
                                  << " actual=" << scores[first_difference] << '\n';
                    return differing == 0 ? true : fail("prefill chunking changes the scores");
                }) &&
            passed;
    }
    return passed;
}

bool causal_hidden_readout() {
    ninfer::EngineOptions options = base_options();
    options.purpose               = ninfer::EnginePurpose::CausalScoring;
    options.prefill_chunk         = 256;
    return with_engine(options, [&](ninfer::Engine& engine) {
        std::string text;
        for (int i = 0; i < 300; ++i) { text += "The sky is blue. "; }
        const auto tokens = engine.tokenize_text(text);
        ninfer::CausalScoreReadout capture;
        capture.capture_hidden_rows = true;
        const auto full             = engine.score_tokens(tokens, 1, capture);
        const auto plain            = engine.score_tokens(tokens, 1, {});
        if (!full.hidden_size ||
            full.hidden_rows.size() != (tokens.size() - 1) * full.hidden_size ||
            plain.hidden_size != 0 || !plain.hidden_rows.empty() ||
            full.target_logprobs != plain.target_logprobs) {
            return fail("hidden capture changes scoring or returns the wrong row geometry");
        }
        // Offset crosses both the score tile and a prefill chunk; captured rows must still
        // correspond to predictors of the requested targets, including the final partial tile.
        constexpr std::uint32_t first_target = 1030;
        if (tokens.size() <= first_target) { return fail("hidden-readout prompt is too short"); }
        const auto suffix = engine.score_tokens(tokens, first_target, capture);
        if (suffix.hidden_size != full.hidden_size ||
            suffix.hidden_rows.size() != (tokens.size() - first_target) * full.hidden_size ||
            !std::equal(suffix.hidden_rows.begin(), suffix.hidden_rows.end(),
                        full.hidden_rows.begin() + (first_target - 1) * full.hidden_size)) {
            return fail("hidden readout rows do not follow the scored-target offset");
        }
        return true;
    });
}

// Prompt hidden states are exact copies of prefill activations. A residual tap is the stream
// before block 0 or after a block; the final tap is the row the output head reads, which the
// causal-scoring route publishes on its own path. Two 640-token windows must return the rows
// of one 1,280-token window: both widths are ones prefill chunk invariance holds exact.
bool prompt_hidden_states() {
    static const std::vector<std::int32_t> taps{ninfer::kHiddenStateTapEmbedding, 0, 5, 11};
    std::vector<ninfer::TokenId> tokens;
    const auto capture = [&](ninfer::Engine& engine, std::vector<std::int32_t> layers) {
        ninfer::RequestOptions request                 = greedy(1, false);
        request.execution.capture_prompt_hidden_states = true;
        request.execution.hidden_states_layers         = std::move(layers);
        return engine.generate(engine.prepare_tokens(tokens), request);
    };
    const auto refused = [&](ninfer::Engine& engine, std::vector<std::int32_t> layers) {
        try {
            (void)capture(engine, std::move(layers));
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    const auto differing = [](const std::vector<std::uint16_t>& a,
                              const std::vector<std::uint16_t>& b) {
        std::size_t count = a.size() == b.size() ? 0 : std::max(a.size(), b.size());
        for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) count += a[i] != b[i];
        return count;
    };
    std::vector<std::uint16_t> final_rows, residual_rows;
    std::size_t hidden = 0, width = 0;
    auto options          = base_options();
    options.prefill_chunk = 640;
    if (!with_engine(options, [&](ninfer::Engine& engine) {
            std::string text;
            for (int i = 0; tokens.size() < 1280; ++i) {
                text += "Entry " + std::to_string((i * 7919) % 10007) +
                        ": the harbor ledger lists flour, two eggs and a pinch of salt. ";
                if (i % 16 == 15) { tokens = engine.tokenize_text(text); }
            }
            tokens.resize(1280);
            const auto plain    = engine.generate(engine.prepare_tokens(tokens), greedy(1, false));
            const auto final    = capture(engine, {ninfer::kHiddenStateTapFinalNorm});
            const auto residual = capture(engine, taps);
            const auto swapped  = capture(engine, {11, 0});
            const auto n        = tokens.size();
            hidden              = final.prompt_hidden_size;
            width               = residual.prompt_hidden_size;
            if (!hidden || final.prompt_hidden_rows.size() != n * hidden || width <= hidden ||
                width % hidden || residual.prompt_hidden_rows.size() != n * taps.size() * width ||
                swapped.prompt_hidden_size != width ||
                swapped.prompt_hidden_rows.size() != n * 2 * width) {
                return fail("prompt hidden rows have the wrong geometry");
            }
            if (final.prompt_token_ids != tokens || residual.prompt_token_ids != tokens ||
                residual.prompt_token_types != std::vector<std::uint8_t>(n, 0)) {
                return fail("prompt hidden rows do not carry the prompt's tokens");
            }
            if (final.generated_token_ids != plain.generated_token_ids ||
                residual.generated_token_ids != plain.generated_token_ids) {
                return fail("hidden capture changes the sampled token");
            }
            const auto row = [&](const ninfer::GenerationResult& result, std::size_t layers,
                                 std::size_t token, std::size_t slot) {
                return result.prompt_hidden_rows.begin() +
                       static_cast<std::ptrdiff_t>((token * layers + slot) * width);
            };
            const auto same = [&](auto a, auto b, std::size_t count) {
                return std::equal(a, a + static_cast<std::ptrdiff_t>(count), b);
            };
            std::map<ninfer::TokenId, std::size_t> first_position;
            for (std::size_t t = 0; t < n; ++t) {
                const auto embedding = row(residual, taps.size(), t, 0);
                for (std::size_t stream = 1; stream < width / hidden; ++stream) {
                    if (!same(embedding, embedding + static_cast<std::ptrdiff_t>(stream * hidden),
                              hidden)) {
                        return fail("the stream before block 0 is not the repeated embedding");
                    }
                }
                const auto [seen, inserted] = first_position.emplace(tokens[t], t);
                if (!inserted &&
                    !same(embedding, row(residual, taps.size(), seen->second, 0), width)) {
                    return fail("one token id has two embedding rows");
                }
                for (std::size_t a = 0; a < taps.size(); ++a) {
                    for (std::size_t b = a + 1; b < taps.size(); ++b) {
                        if (same(row(residual, taps.size(), t, a), row(residual, taps.size(), t, b),
                                 width)) {
                            return fail("two different taps returned one row");
                        }
                    }
                }
                if (!same(row(swapped, 2, t, 0), row(residual, taps.size(), t, 3), width) ||
                    !same(row(swapped, 2, t, 1), row(residual, taps.size(), t, 1), width)) {
                    return fail("hidden rows do not follow the requested layer order");
                }
            }
            for (const auto& [id, position] : first_position) {
                if (position && id != tokens[0] &&
                    same(row(residual, taps.size(), position, 0), row(residual, taps.size(), 0, 0),
                         width)) {
                    return fail("two token ids share one embedding row");
                }
            }
            if (!refused(engine, {0, ninfer::kHiddenStateTapFinalNorm}) ||
                !refused(engine, {1 << 20}) || !refused(engine, {0, 1, 2, 3, 4, 5, 6, 7, 8})) {
                return fail("an unsupported hidden-state layer list was accepted");
            }
            final_rows    = final.prompt_hidden_rows;
            residual_rows = residual.prompt_hidden_rows;
            std::cout << "prompt hidden states: tokens=" << n << " hidden=" << hidden
                      << " residual width=" << width << " distinct ids=" << first_position.size()
                      << '\n';
            return true;
        })) {
        return false;
    }
    options.prefill_chunk = 2048;
    if (!with_engine(options, [&](ninfer::Engine& engine) {
            const auto final    = differing(
                capture(engine, {ninfer::kHiddenStateTapFinalNorm}).prompt_hidden_rows, final_rows);
            const auto residual = differing(capture(engine, taps).prompt_hidden_rows, residual_rows);
            std::cout << "one 1280-token window vs two 640-token windows: " << final << " of "
                      << final_rows.size() << " final and " << residual << " of "
                      << residual_rows.size() << " residual words differ\n";
            return !final && !residual ? true
                                       : fail("hidden rows depend on the prefill window");
        })) {
        return false;
    }
    options.purpose       = ninfer::EnginePurpose::CausalScoring;
    options.prefill_chunk = 640;
    return with_engine(options, [&](ninfer::Engine& engine) {
        ninfer::CausalScoreReadout readout;
        readout.capture_hidden_rows = true;
        const auto scored           = engine.score_tokens(tokens, 1, readout);
        if (scored.hidden_size != hidden ||
            scored.hidden_rows.size() != (tokens.size() - 1) * hidden) {
            return fail("causal hidden rows have the wrong geometry");
        }
        final_rows.resize(scored.hidden_rows.size());
        const auto count = differing(scored.hidden_rows, final_rows);
        std::cout << "final tap vs causal-scoring hidden rows: " << count << " of "
                  << final_rows.size() << " words differ\n";
        return !count ? true : fail("the final tap is not the row the output head reads");
    });
}

ninfer::MessagePart image_part(bool blue) {
    constexpr int side       = 112;
    const std::string header = "P6\n112 112\n255\n";
    ninfer::MessagePart image;
    image.kind              = ninfer::MessagePartKind::Media;
    image.media.kind        = ninfer::MediaKind::Image;
    image.media.media_type  = "image/x-portable-pixmap";
    image.media.source_name = blue ? "blue.ppm" : "red.ppm";
    image.media.bytes.assign(header.begin(), header.end());
    for (int i = 0; i < side * side; ++i) {
        image.media.bytes.push_back(blue ? 0 : 255);
        image.media.bytes.push_back(0);
        image.media.bytes.push_back(blue ? 255 : 0);
    }
    return image;
}

std::string color_readout(std::string content) {
    std::transform(content.begin(), content.end(), content.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return content;
}

bool represents_color(const std::string& content, bool blue) {
    const auto normalized = color_readout(content);
    // A color name and its exact RGB hex code represent the same fixture pixel.
    return normalized.find(blue ? "blue" : "red") != std::string::npos ||
           normalized.find(blue ? "#0000ff" : "#ff0000") != std::string::npos;
}

// Resource snapshots are rate-limited and a fast fixture can finish before the first sample.
// A small ordinary request after the sampling interval publishes the state left by earlier work.
auto published_memory(ninfer::Engine& engine) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    (void)engine.generate(engine.prepare_tokens({198}), greedy(1, false));
    return engine.snapshot().ranks.at(0).memory;
}

bool video_color_sequence(ninfer::Engine& engine) {
    const auto path = std::filesystem::path(__FILE__).parent_path() / "fixtures/red-blue.mp4";
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { return fail("generated video fixture is unavailable"); }
    ninfer::MessagePart video;
    video.kind              = ninfer::MessagePartKind::Media;
    video.media.kind        = ninfer::MediaKind::Video;
    video.media.media_type  = "video/mp4";
    video.media.source_name = "red-blue.mp4";
    video.media.bytes.assign(std::istreambuf_iterator<char>(stream), {});
    auto input = user_prompt("Describe the two colors in this video in their order of appearance.");
    input.messages.front().parts.insert(input.messages.front().parts.begin(), std::move(video));
    auto request                        = greedy(64, false);
    request.stop.include_model_defaults = true;
    const auto result                   = engine.generate(engine.prepare(input), request);
    std::cout << "Vision video=" << result.content << std::endl;
    const auto content = color_readout(result.content);
    const auto red     = content.find("red");
    const auto blue    = content.find("blue");
    if (!result.prompt.has_media || red == std::string::npos || blue == std::string::npos ||
        red > blue) {
        return fail("video did not preserve the red-to-blue temporal sequence");
    }
    const auto memory = published_memory(engine);
    return memory.vision && memory.vision->output_active_bytes == 0 &&
           memory.workspace.required_peak_bytes <= memory.allocations.workspace_device_bytes;
}

// An image position's row before block 0 is the vision feature written there, so a red and a
// blue fixture share every text row and no image row. Block 0 is causal: rows ahead of the
// image cannot change with it.
bool vision_hidden_states() {
    auto options          = base_options();
    options.enable_vision = true;
    return with_engine(options, [&](ninfer::Engine& engine) {
        const auto capture = [&](bool blue) {
            auto input = user_prompt("Name the dominant color in this image.");
            input.messages.front().parts.insert(input.messages.front().parts.begin(),
                                                image_part(blue));
            auto request                                   = greedy(1, false);
            request.execution.capture_prompt_hidden_states = true;
            request.execution.hidden_states_layers = {ninfer::kHiddenStateTapEmbedding, 0};
            return engine.generate(engine.prepare(input), request);
        };
        const auto red = capture(false), blue = capture(true);
        const auto n     = red.prompt_token_ids.size();
        const auto width = static_cast<std::size_t>(red.prompt_hidden_size);
        const auto& types = red.prompt_token_types;
        const auto images = static_cast<std::size_t>(
            std::count_if(types.begin(), types.end(), [](std::uint8_t type) { return type != 0; }));
        if (!width || !images || images == n || types.size() != n ||
            red.prompt_hidden_rows.size() != n * 2 * width ||
            blue.prompt_hidden_rows.size() != red.prompt_hidden_rows.size() ||
            blue.prompt_token_ids != red.prompt_token_ids || blue.prompt_token_types != types) {
            return fail("image prompt hidden rows have the wrong geometry");
        }
        const auto same = [&](std::size_t token, std::size_t slot) {
            const auto offset = static_cast<std::ptrdiff_t>((token * 2 + slot) * width);
            return std::equal(red.prompt_hidden_rows.begin() + offset,
                              red.prompt_hidden_rows.begin() + offset +
                                  static_cast<std::ptrdiff_t>(width),
                              blue.prompt_hidden_rows.begin() + offset);
        };
        bool before_image = true;
        for (std::size_t t = 0; t < n; ++t) {
            const bool image = types[t] != 0;
            before_image     = before_image && !image;
            if (same(t, 0) == image) {
                return fail("rows before block 0 do not follow the image at image positions only");
            }
            if (before_image ? !same(t, 1) : image && same(t, 1)) {
                return fail("block 0 rows do not follow the image causally");
            }
        }
        std::cout << "vision hidden states: tokens=" << n << " image positions=" << images
                  << " width=" << width << '\n';
        return true;
    });
}

bool vision_generation_and_reuse() {
    auto options          = base_options();
    options.enable_vision = true;
    options.prefill_chunk = 128;
    return with_engine(options, [&](ninfer::Engine& engine) {
        engine.reset_measurement_peaks();
        const auto before = engine.snapshot().ranks.at(0).memory;
        if (!before.vision || before.vision->output_active_bytes != 0 ||
            before.vision->output_peak_bytes != 0) {
            return fail("Vision startup does not expose its bounded output window");
        }
        auto input = user_prompt("Name the dominant color in this image.", "flash-vision");
        input.messages.front().parts.insert(input.messages.front().parts.begin(),
                                            image_part(false));
        auto request                        = greedy(24);
        request.stop.include_model_defaults = true;
        const auto first                    = engine.generate(engine.prepare(input), request);
        if (!first.prompt.has_media || first.generated_token_ids.empty() || first.content.empty()) {
            return fail("Vision request did not complete through Engine");
        }
        auto followup = continued(input, first, "Name the color in the second image.");
        followup.messages.back().parts.insert(followup.messages.back().parts.begin(),
                                              image_part(true));
        const auto reused                    = engine.generate(engine.prepare(followup), request);
        request.execution.allow_prefix_reuse = false;
        const auto cold                      = engine.generate(engine.prepare(followup), request);
        std::cout << "Vision red=" << first.content << " blue=" << reused.content
                  << " reused=" << reused.stats.reused_prompt_tokens << '\n';
        if (!represents_color(first.content, false) ||
            !represents_color(reused.content, true) ||
            !represents_color(cold.content, true)) {
            return fail("Vision image colors differ from their represented input");
        }
        if (reused.stats.reused_prompt_tokens == 0 || !reused.prompt.has_media ||
            reused.generated_token_ids.empty() || cold.generated_token_ids.empty() ||
            reused.generated_token_ids.front() != cold.generated_token_ids.front()) {
            return fail("Vision append/reuse differs from cold execution at the first token");
        }
        const auto after = published_memory(engine);
        std::cout << "Vision memory active="
                  << (after.vision ? after.vision->output_active_bytes : 0)
                  << " peak=" << (after.vision ? after.vision->output_peak_bytes : 0)
                  << " capacity=" << (after.vision ? after.vision->output_capacity_bytes : 0)
                  << " required=" << after.workspace.required_peak_bytes
                  << " workspace=" << after.allocations.workspace_device_bytes
                  << " startup_workspace=" << before.allocations.workspace_device_bytes
                  << std::endl;
        if (!after.vision || after.vision->output_active_bytes != 0 ||
            after.vision->output_peak_bytes == 0 ||
            after.vision->output_peak_bytes >
                after.vision->output_capacity_bytes ||
            after.workspace.required_peak_bytes > after.allocations.workspace_device_bytes ||
            after.allocations.workspace_device_bytes != before.allocations.workspace_device_bytes) {
            return fail("Vision execution escaped its startup workspace or retained a Vision output window");
        }
        return video_color_sequence(engine);
    });
}

bool mtp_generation_and_reuse() {
    auto options                     = base_options();
    options.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
    options.speculative.draft_tokens = 3;
    options.use_cuda_graph           = false;
    options.enable_vision            = true;
    options.prefill_chunk            = 128;
    return with_engine(options, [&](ninfer::Engine& engine) {
        auto request                        = greedy(48);
        request.stop.include_model_defaults = true;
        auto input =
            user_prompt("Count from one to ten, separating the numbers with commas.", "flash-mtp");
        const auto first = engine.generate(engine.prepare(input), request);
        std::cout << "MTP result=" << first.content << " rounds=" << first.stats.speculative.rounds
                  << " drafted=" << first.stats.speculative.drafted_tokens
                  << " accepted=" << first.stats.speculative.accepted_tokens << std::endl;
        if (first.generated_token_ids.empty() || !first.stats.speculative.enabled ||
            first.stats.speculative.rounds == 0 || first.stats.speculative.accepted_tokens == 0) {
            return fail("MTP did not license any drafts through the Engine");
        }
        auto followup     = continued(input, first, "Now count backwards from ten to one.");
        const auto reused = engine.generate(engine.prepare(followup), request);
        request.execution.allow_prefix_reuse = false;
        const auto cold                      = engine.generate(engine.prepare(followup), request);
        if (reused.stats.reused_prompt_tokens == 0 || reused.generated_token_ids.empty() ||
            cold.generated_token_ids.empty() ||
            reused.generated_token_ids.front() != cold.generated_token_ids.front()) {
            return fail("MTP continuation differs from cold prefill at the first token");
        }
        auto visual = user_prompt("Name the dominant color in this image.");
        visual.messages.front().parts.insert(visual.messages.front().parts.begin(),
                                             image_part(false));
        const auto image = engine.generate(engine.prepare(visual), request);
        std::cout << "MTP Vision result=" << image.content << std::endl;
        if (!represents_color(image.content, false) ||
            !image.prompt.has_media) {
            return fail("MTP Vision execution failed its represented color input");
        }
        const auto memory = engine.snapshot().ranks.at(0).memory;
        return memory.workspace.required_peak_bytes <= memory.allocations.workspace_device_bytes &&
               video_color_sequence(engine);
    });
}

bool mtp_batch_target_parity() {
    auto options                  = base_options();
    options.max_context           = 512;
    options.max_concurrency       = 8;
    options.prefill_chunk         = 128;
    options.context_cache.enabled = false;
    std::vector<ninfer::GenerationResult> reference;
    bool ok = true;
    // Ordinary decode: each request alone is the oracle for the same request in a batch.
    // Keep only one resident model; each Engine is destroyed before the next is loaded.
    if (!with_engine(options, [&](ninfer::Engine& engine) {
            for (const auto& text : prompts()) {
                auto request                       = greedy(96, false);
                request.execution.logprobs.enabled = true;
                request.execution.logprobs.top     = 2;
                reference.push_back(engine.generate(engine.prepare(user_prompt(text)), request));
            }
            // The longer ordinary control checks batching independently of speculation.
            std::vector<ninfer::GenerationHandle> controls;
            for (const auto& text : prompts()) {
                controls.push_back(engine.submit(engine.prepare(user_prompt(text)),
                                                  greedy(96, false)));
            }
            for (std::size_t row = 0; row < controls.size(); ++row) {
                const auto result = controls[row].wait();
                for (std::size_t i = 0; i < result.generated_token_ids.size(); ++i) {
                    if (result.generated_token_ids[i] == reference[row].generated_token_ids[i])
                        continue;
                    const auto& top = reference[row].token_logprobs[i].top;
                    std::cout << "ordinary B=8 control row=" << row << " first divergence=" << i
                              << " reference gap=" << top[0].raw_logprob - top[1].raw_logprob
                              << " batched=" << result.generated_token_ids[i]
                              << " single=" << reference[row].generated_token_ids[i] << std::endl;
                    if (top[0].raw_logprob - top[1].raw_logprob > 0.05F)
                        ok = fail("ordinary batch changes a target decision away from a tie") && ok;
                    break;
                }
            }
            return true;
        }))
        return false;
    // Speculation: a round commits its accepted prefix through the closed-form replay fold, whose
    // state agrees with ordinary decode mathematically but not bit for bit, so speculative and
    // ordinary tokens may part (upstream's rule, accepted for the fork). Batching must still not
    // change the speculative result: each request alone is the oracle for the same request in a
    // batch, and the first token, sampled before any round commits, is the ordinary one.
    for (const auto drafts : {1U, 3U, 5U}) {
        options.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = drafts;
        ok                               = with_engine(
                 options,
                 [&](ninfer::Engine& engine) {
                     std::vector<ninfer::GenerationResult> alone;
                     for (const auto& text : prompts()) {
                         auto request                       = greedy(96, false);
                         request.execution.logprobs.enabled = true;
                         request.execution.logprobs.top     = 2;
                         alone.push_back(
                             engine.generate(engine.prepare(user_prompt(text)), request));
                     }
                     std::vector<ninfer::PreparedPrompt> prepared;
                     for (const auto& text : prompts())
                         prepared.push_back(engine.prepare(user_prompt(text)));
                     std::vector<ninfer::GenerationHandle> handles;
                     for (auto& prompt : prepared)
                         handles.push_back(engine.submit(std::move(prompt), greedy(96, false)));
                     bool matched = true;
                     for (std::size_t row = 0; row < handles.size(); ++row) {
                         const auto result = handles[row].wait();
                         if (result.stats.speculative.rounds == 0 ||
                             result.generated_token_ids.size() != 96 ||
                             alone[row].generated_token_ids.size() != 96 ||
                             alone[row].stats.speculative.rounds == 0) {
                             matched =
                                 fail("MTP batch target comparison did not execute speculation") &&
                                 matched;
                             continue;
                         }
                         if (result.generated_token_ids.front() !=
                             reference[row].generated_token_ids.front())
                             matched =
                                 fail("MTP changes the first token, which no round precedes") &&
                                 matched;
                         for (std::size_t i = 0; i < result.generated_token_ids.size(); ++i) {
                             if (result.generated_token_ids[i] == alone[row].generated_token_ids[i])
                                 continue;
                             const auto& top = alone[row].token_logprobs[i].top;
                             const auto gap  = top[0].raw_logprob - top[1].raw_logprob;
                             std::cout << "MTP K=" << drafts << " target row=" << row
                                       << " first divergence=" << i << " reference gap=" << gap
                                       << '\n';
                             if (gap > 0.05F)
                                 matched =
                                     fail("MTP batch changes a speculative decision away from "
                                                                                                      "a tie") &&
                                     matched;
                             break;
                         }
                     }
                     return matched;
                 }) &&
             ok;
    }
    return ok;
}

bool mtp_graphs_and_ragged_batches() {
    for (const auto drafts : {1U, 3U, 5U}) {
        std::vector<ninfer::TokenId> eager;
        for (const bool graphs : {false, true}) {
            auto options            = base_options();
            options.max_context     = 512;
            options.max_concurrency = graphs ? 8 : 1;

            options.prefill_chunk            = 128;
            options.context_cache.enabled    = false;
            options.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
            options.speculative.draft_tokens = drafts;
            options.use_cuda_graph           = graphs;
            const bool ok                    = with_engine(options, [&](ninfer::Engine& engine) {
                const auto input =
                    user_prompt("Count from one to twenty, separating the numbers with commas.");
                const auto result = engine.generate(engine.prepare(input), greedy(40, false));
                std::cout << "MTP K=" << drafts << " graphs=" << graphs
                          << " accepted=" << result.stats.speculative.accepted_tokens << std::endl;
                if (!graphs) {
                    eager = result.generated_token_ids;
                    return true;
                }
                if (result.generated_token_ids != eager) {
                    return fail("MTP CUDA Graph replay differs from eager execution");
                }
                for (const auto batch : {2U, 4U, 8U}) {
                    constexpr std::uint32_t budgets[]{1, 2, 5, 7, 16, 25, 33, 41};
                    std::vector<ninfer::GenerationHandle> handles;
                    for (std::uint32_t row = 0; row < batch; ++row) {
                        handles.push_back(
                            engine.submit(engine.prepare(input), greedy(budgets[row], false)));
                    }
                    for (std::uint32_t row = 0; row < batch; ++row) {
                        const auto r = handles[row].wait();
                        if (r.generated_token_ids.size() != budgets[row] ||
                            r.generated_token_ids.front() != eager.front()) {
                            return fail(
                                "MTP ragged batch failed its token budget or initial distribution");
                        }
                    }
                }
                // Keep eight distinct rows active long enough to exercise the complete B=8
                // verification window before ragged completion drains it.
                std::vector<ninfer::TokenId> first_tokens;
                for (const auto& text : prompts()) {
                    first_tokens.push_back(
                        engine.generate(engine.prepare(user_prompt(text)), greedy(1, false))
                            .generated_token_ids.front());
                }
                std::vector<ninfer::PreparedPrompt> prepared;
                for (const auto& text : prompts()) {
                    prepared.push_back(engine.prepare(user_prompt(text)));
                }
                std::vector<ninfer::GenerationHandle> concurrent;
                for (std::uint32_t row = 0; row < 8; ++row) {
                    concurrent.push_back(
                        engine.submit(std::move(prepared[row]), greedy(96 + row, false)));
                }
                for (std::uint32_t row = 0; row < 8; ++row) {
                    const auto r = concurrent[row].wait();
                    if (r.generated_token_ids.size() != 96 + row ||
                        r.generated_token_ids.front() != first_tokens[row] ||
                        r.stats.speculative.rounds == 0) {
                        return fail(
                            "heterogeneous MTP batch lost a row or its target distribution");
                    }
                }
                // Cross the context boundary with a physical W wider than the remaining budget.
                auto tokens     = engine.tokenize_text("alpha beta gamma delta ");
                const auto seed = tokens;
                while (tokens.size() < 509) {
                    tokens.insert(tokens.end(), seed.begin(), seed.end());
                }
                tokens.resize(509);
                const auto edge = engine.generate(engine.prepare_tokens(tokens), greedy(3, false));
                if (edge.generated_token_ids.size() != 3) {
                    return fail("MTP context-tail verification lost tokens");
                }
                return true;
            });
            if (!ok) { return false; }
        }
    }
    return true;
}

// Long prompts at concurrency with the context cache on, at serving scale: two code requests with
// long outputs and two 20K-token documents are submitted together twice. The second round's
// admissions are planned in one burst while earlier admissions of the burst may still hold
// unsettled StateImage Forks: every plan must seal or wait, and a deferred document must be
// admitted beside the running code requests rather than after them.
bool concurrent_long_prompts_with_reuse(bool mtp) {
    static const std::vector<std::string> sentences{
        "The harbor master logged every ship that crossed the breakwater before dawn.",
        "A survey team mapped the river delta after the spring floods receded.",
        "The orchestra rehearsed the second movement until the tempo settled.",
        "Archivists sorted the letters by sender, date and the port they came from.",
        "The observatory recorded a faint comet low on the western horizon."};
    auto options            = base_options();
    options.max_context     = 32768;
    options.max_concurrency = 4;

    options.prefill_chunk   = 8192;
    if (mtp) {
        options.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 3;
    }
    return with_engine(options, [&](ninfer::Engine& engine) {
        const auto document = [&](int seed) {
            std::string text = "Read the text and summarize it in five sentences.\n\n";
            for (int i = 0; i < 1200; ++i) {
                text += "Entry " + std::to_string((i * 7919 + seed * 104729) % 10007) + ": " +
                        sentences[static_cast<std::size_t>(i + seed) % sentences.size()] + ' ';
            }
            return text;
        };
        ninfer::PromptInput game;
        game.messages.push_back(message(
            ninfer::ChatRole::System,
            "You are a senior front-end engineer. Every reply is the complete, updated single-file "
            "HTML document, followed by at most three sentences on what changed."));
        game.messages.push_back(message(
            ninfer::ChatRole::User,
            "Write a single-file HTML5 canvas game where a pelican rides a bicycle along a road."));
        game.options.enable_thinking = false;
        const std::vector<std::pair<ninfer::PromptInput, std::uint32_t>> jobs{
            {game, 2000},
            {user_prompt("Write a complete Python implementation of a red-black tree with insert, "
                         "delete and an in-order iterator, with docstrings and tests."),
             2000},
            {user_prompt(document(1)), 400},
            {user_prompt(document(2)), 400},
        };
        std::vector<std::vector<ninfer::TokenId>> first_round;
        for (int round = 0; round < 2; ++round) {
            // Prepare first so the four requests arrive together, as concurrent clients do.
            std::vector<ninfer::PreparedPrompt> prepared;
            for (const auto& job : jobs) { prepared.push_back(engine.prepare(job.first)); }
            std::vector<ninfer::GenerationHandle> handles;
            for (std::size_t row = 0; row < jobs.size(); ++row) {
                // Model stops apply as for a served chat request; the documents end at EOS.
                auto request                        = greedy(jobs[row].second);
                request.stop.include_model_defaults = true;
                handles.push_back(engine.submit(std::move(prepared[row]), request));
            }
            std::uint32_t reused = 0;
            std::vector<ninfer::GenerationResult> results;
            for (std::size_t row = 0; row < handles.size(); ++row) {
                results.push_back(handles[row].wait());
                const auto& result        = results.back();
                const std::size_t outputs = result.generated_token_ids.size();
                if (outputs == 0 || outputs > jobs[row].second) {
                    return fail("a long concurrent request missed its token budget");
                }
                std::cout << "  row " << row << ": reused " << result.stats.reused_prompt_tokens << " of "
                          << result.prompt.prompt_tokens << " via path "
                          << static_cast<int>(result.stats.prefix_reuse_path) << ", " << outputs
                          << " outputs" << std::endl;
                reused += result.stats.reused_prompt_tokens != 0 ? 1U : 0U;
                if (round == 0) {
                    first_round.push_back(result.generated_token_ids);
                } else if (result.generated_token_ids.front() != first_round[row].front()) {
                    return fail("a repeated long request changed its first token");
                }
            }
            // The documents are admitted beside the running code requests, not after them.
            const double code_seconds =
                std::min(results[0].stats.timings.total_seconds, results[1].stats.timings.total_seconds);
            const double document_wait = std::max(results[2].stats.engine_timing.queue_wait_seconds,
                                                  results[3].stats.engine_timing.queue_wait_seconds);
            std::cout << (mtp ? "MTP " : "") << "long concurrent round " << round << ": " << reused
                      << " of " << handles.size() << " reused a prefix; documents "
                      << "waited " << document_wait << " s beside " << code_seconds
                      << " s code requests" << std::endl;
            if (round == 1 && reused == 0) {
                return fail("no repeated long request reused its retained prefix");
            }
            if (document_wait > 0.5 * code_seconds) {
                return fail("long documents waited for the running code requests to finish");
            }
        }
        return true;
    });
}

// MTP rounds of admitted lanes run while a later request's materialization is staged; the staged
// prompt ledger must reach the new sequence intact. Without a system prompt, no request captures
// a shared prefix.
bool mtp_staged_materialization_ledger() {
    auto options                     = base_options();
    options.max_context              = 8192;
    options.max_concurrency          = 4;

    options.prefill_chunk            = 2048;
    options.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
    options.speculative.draft_tokens = 3;
    static const std::vector<std::string> sentences{
        "The harbor master logged every ship that crossed the breakwater before dawn.",
        "A survey team mapped the river delta after the spring floods receded.",
        "The orchestra rehearsed the second movement until the tempo settled.",
        "Archivists sorted the letters by sender, date and the port they came from.",
        "The observatory recorded a faint comet low on the western horizon."};
    ninfer::test::qwen4_exp::set_context_capacity(options, 2, 2);
    return with_engine(options, [&](ninfer::Engine& engine) {
        const auto document = [&](int seed) {
            std::string text = "Read the text and summarize it in three sentences.\n\n";
            for (int i = 0; i < 360; ++i) {
                text += "Entry " + std::to_string((i * 7919 + seed * 104729) % 10007) + ": " +
                        sentences[static_cast<std::size_t>(i + seed) % sentences.size()] + ' ';
            }
            return text;
        };
        const std::vector<std::pair<std::string, std::uint32_t>> jobs{
            {document(1), 96},
            {document(2), 96},
            {"Write a Python module implementing a binary heap with push, pop and heapify, with "
             "docstrings and tests.",
             640},
            {"Write a single-file HTML page with a canvas animation of a bouncing ball and a speed "
             "slider.",
             640},
        };
        for (int round = 0; round < 2; ++round) {
            std::vector<ninfer::GenerationHandle> handles;
            for (const auto& [text, outputs] : jobs) {
                handles.push_back(
                    engine.submit(engine.prepare(user_prompt(text)), greedy(outputs)));
            }
            for (std::size_t row = 0; row < handles.size(); ++row) {
                if (handles[row].wait().generated_token_ids.size() != jobs[row].second) {
                    return fail("an MTP request beside a staged materialization missed its budget");
                }
            }
        }
        return true;
    });
}

// A conversation under a system prompt, then a new request repeating its first turn: the new
// request resumes from the system-prompt boundary and promotes it to a shared prefix before its
// first prefill chunk. The promotion rebinds the request's KV, and the MTP KV must stay mapped
// for the rest of the prompt.
bool mtp_shared_prefix_promotion() {
    auto options                     = base_options();
    options.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
    options.speculative.draft_tokens = 5;
    return with_engine(options, [&](ninfer::Engine& engine) {
        ninfer::PromptInput first;
        first.messages.push_back(message(
            ninfer::ChatRole::System,
            "You are a senior front-end engineer. Every reply is the complete, updated single-file "
            "HTML document, followed by at most three sentences on what changed."));
        first.messages.push_back(message(
            ninfer::ChatRole::User,
            "Write a single-file HTML5 canvas game where a pelican rides a bicycle along a road."));
        first.options.enable_thinking = false;
        const auto reply              = engine.generate(engine.prepare(first), greedy(64));
        const auto second             = engine.generate(
            engine.prepare(continued(first, reply, "Add obstacles and a score.")), greedy(64));
        const auto repeated = engine.generate(engine.prepare(first), greedy(64));
        std::cout << "MTP shared promotion: second reused " << second.stats.reused_prompt_tokens
                  << ", repeated first turn reused " << repeated.stats.reused_prompt_tokens << " of "
                  << repeated.prompt.prompt_tokens << std::endl;
        if (second.generated_token_ids.size() != 64 || repeated.generated_token_ids.size() != 64) {
            return fail("a request after the shared-prefix promotion missed its token budget");
        }
        if (repeated.stats.reused_prompt_tokens == 0) {
            return fail("the repeated first turn did not resume from the system prompt");
        }
        return repeated.generated_token_ids.front() == reply.generated_token_ids.front()
                   ? true
                   : fail("the repeated first turn changed its first token");
    });
}

bool mtp_long_fp8() {
    std::vector<ninfer::TokenId> eager;
    for (const bool graphs : {false, true}) {
        auto options                     = base_options();
        options.kv_cache                 = ninfer::KvCacheStorage::Fp8E4m3fnGroup128Ue8m0;
        options.context_cache.enabled    = false;
        options.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 5;
        options.use_cuda_graph           = graphs;
        const bool ok                    = with_engine(options, [&](ninfer::Engine& engine) {
            auto tokens     = engine.tokenize_text("alpha beta gamma delta epsilon ");
            const auto seed = tokens;
            while (tokens.size() < 2039) { tokens.insert(tokens.end(), seed.begin(), seed.end()); }
            tokens.resize(2039);
            // Cross QSA's identity/select topology boundary within a verification window.
            const auto result = engine.generate(engine.prepare_tokens(tokens), greedy(48, false));
            std::cout << "MTP FP8 long graphs=" << graphs
                      << " accepted=" << result.stats.speculative.accepted_tokens << std::endl;
            if (!graphs) {
                eager = result.generated_token_ids;
            } else if (eager != result.generated_token_ids) {
                return fail("long FP8 MTP graph replay differs from eager");
            }
            auto request                                  = greedy(48, false);
            request.execution.sampling.temperature        = 0.7F;
            request.execution.sampling.seed               = 7193;
            request.execution.sampling.presence_penalty   = 0.4F;
            request.execution.sampling.repetition_penalty = 1.1F;
            request.execution.logprobs.enabled            = true;
            request.execution.logprobs.top                = 0;
            const auto prompt   = user_prompt("Write a short tale about a fox and a clock.");
            const auto sampled  = engine.generate(engine.prepare(prompt), request);
            const auto repeated = engine.generate(engine.prepare(prompt), request);
            if (sampled.generated_token_ids != repeated.generated_token_ids ||
                sampled.token_logprobs.size() != 48 || sampled.stats.speculative.rounds == 0) {
                return fail(
                    "seeded MTP sampling with penalties did not reproduce its tokens/readout");
            }
            for (const auto& token : sampled.token_logprobs) {
                if (!std::isfinite(token.sampled.raw_logprob) || token.sampled.raw_logprob > 0) {
                    return fail("MTP sampled logprob is invalid");
                }
            }
            return true;
        });
        if (!ok) { return false; }
    }
    return true;
}

} // namespace

int main() {
    g_artifact = std::getenv("NINFER_TEST_ARTIFACT");
    if (g_artifact == nullptr || *g_artifact == '\0') {
        std::cout << "SKIP: NINFER_TEST_ARTIFACT is not set\n";
        return 77;
    }
    if (std::getenv("NINFER_TEST_EXPECT_RESIDENT_EXPERTS") &&
        std::getenv("NINFER_TEST_EXPECT_HOST_EXPERTS")) {
        fail("choose one expected expert placement");
        return 1;
    }
    try {
        std::vector<std::vector<ninfer::TokenId>> single;
        std::vector<std::pair<const char*, std::function<bool()>>> cases{
            {"rejects unavailable backends", rejects_backends_before_loading},
            {"concurrency clamp matches pool", concurrency_clamp_matches_pool},
            {"graph matches eager", [&] { return graph_matches_eager(single); }},
            {"batched matches single", batched_matches_single},
            {"host round trip", [] { return host_round_trip_is_exact(); }},
            {"mtp host round trip", [] { return host_round_trip_is_exact(true); }},
            {"reuse survives catalog turnover", reuse_survives_catalog_turnover},
            {"conversation chain survives a full cache", conversation_chain_survives_a_full_cache},
            {"expert route trace", [] { return expert_route_trace(false); }},
            {"mtp expert route trace", [] { return expert_route_trace(true); }},
            {"mtp ragged route trace", mtp_ragged_route_trace},
            {"logprobs and structured output", [] { return logprobs_and_structured_output(); }},
            {"mtp logprobs and structured output",
             [] { return logprobs_and_structured_output(true); }},
            {"causal score", causal_score_matches_prompt_readout},
            {"causal prefix independence", causal_prefix_independence},
            {"prefill chunk invariance", prefill_chunk_invariance},
            {"causal hidden readout", causal_hidden_readout},
            {"prompt hidden states", prompt_hidden_states},
            {"vision generation and reuse", vision_generation_and_reuse},
            {"vision hidden states", vision_hidden_states},
            {"mtp generation and reuse", mtp_generation_and_reuse},
            {"mtp graphs and ragged batches", mtp_graphs_and_ragged_batches},
            {"mtp batch target parity", mtp_batch_target_parity},
            {"mtp long fp8", mtp_long_fp8},
            {"long concurrent reuse", [] { return concurrent_long_prompts_with_reuse(false); }},
            {"mtp long concurrent reuse", [] { return concurrent_long_prompts_with_reuse(true); }},
            {"mtp shared prefix promotion", mtp_shared_prefix_promotion},
            {"mtp staged materialization ledger", mtp_staged_materialization_ledger},
        };
        if (std::getenv("NINFER_TEST_EXPECT_HOST_EXPERTS"))
            cases.emplace_back("bounded expert execution", bounded_expert_execution);
        bool passed         = true;
        const char* filter  = std::getenv("NINFER_TEST_CASE");
        std::size_t matched = 0;
        for (const auto& [name, body] : cases) {
            if (filter && std::string(name).find(filter) == std::string::npos) { continue; }
            ++matched;
            std::cout << "== " << name << std::endl;
            try {
                const bool result = body();
                std::cout << (result ? "PASS: " : "FAIL: ") << name << std::endl;
                passed = result && passed;
            } catch (const std::exception& error) {
                std::cerr << "FAIL: " << name << ": " << error.what() << std::endl;
                passed = false;
            }
        }
        if (matched == 0) {
            fail("no test case matched NINFER_TEST_CASE");
            return 1;
        }
        if (!passed) { return 1; }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
