#include "serve/typesafe_systemone.h"
#include "serve/branch_fanout.h"
#include "serve/http_server.h"
#include "serve/openai_chat.h"
#include "text/grammar.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cmath>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {

using Json = nlohmann::ordered_json;
using namespace ninfer::serve;

int check(bool condition, const std::string& label) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << label << '\n';
    return 1;
}

bool close_to(double a, double b, double eps = 1e-5) { return std::fabs(a - b) < eps; }

// An independent base64 encoder (RFC 4648 with padding) for expected data URIs.
std::string encode64(const std::string& bytes) {
    static const char* alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    unsigned value = 0;
    int bits       = 0;
    for (const unsigned char c : bytes) {
        value = (value << 8U) | c;
        bits += 8;
        while (bits >= 6) {
            bits -= 6;
            out += alphabet[(value >> static_cast<unsigned>(bits)) & 63U];
        }
    }
    if (bits > 0) { out += alphabet[(value << static_cast<unsigned>(6 - bits)) & 63U]; }
    while (out.size() % 4 != 0) { out += '='; }
    return out;
}

// The prompt text of content that must hold no image.
std::string text_of(const SystemOneContent& content) {
    return content.has_images() ? std::string("<has images>") : content.text();
}

} // namespace

int main() {
    int failures = 0;

    // 1. Mathematics: Softmax normalized probabilities
    {
        const auto empty_p = softmax_probabilities({});
        failures += check(empty_p.empty(), "softmax empty input");

        const auto single_p = softmax_probabilities({2.5});
        failures +=
            check(single_p.size() == 1 && close_to(single_p[0], 1.0), "softmax single candidate");

        const auto equal_p = softmax_probabilities({1.0, 1.0, 1.0});
        failures += check(equal_p.size() == 3 && close_to(equal_p[0], 1.0 / 3.0) &&
                              close_to(equal_p[1], 1.0 / 3.0) && close_to(equal_p[2], 1.0 / 3.0),
                          "softmax equal logprobs");

        // Extreme difference (numerical stability, no overflow/NaN)
        const auto extreme_p = softmax_probabilities({1000.0, -1000.0});
        failures += check(extreme_p.size() == 2 && close_to(extreme_p[0], 1.0) &&
                              close_to(extreme_p[1], 0.0),
                          "softmax extreme logprobs");

        // Sum to 1.0 check
        const auto multi_p = softmax_probabilities({-0.1, -1.2, -3.4, -0.5});
        double sum         = 0.0;
        for (double p : multi_p) { sum += p; }
        failures += check(close_to(sum, 1.0), "softmax probabilities sum to 1.0");

        // Independent formula on moderate represented inputs, evaluated in long double.
        const std::vector<double> oracle_lps{-2.0, -3.5, -6.0};
        for (const double temperature : {0.25, 1.0, 4.0}) {
            long double denominator = 0.0L;
            for (const double lp : oracle_lps) {
                denominator += std::exp(static_cast<long double>(lp) / temperature);
            }
            const auto actual = softmax_probabilities(oracle_lps, temperature);
            for (std::size_t i = 0; i < actual.size(); ++i) {
                const long double expected =
                    std::exp(static_cast<long double>(oracle_lps[i]) / temperature) / denominator;
                failures += check(close_to(actual[i], static_cast<double>(expected), 1e-12),
                                  "temperature softmax agrees with independent formula");
            }
        }
        // Reproduced by a real Qwen3.8 decision: scaling negative scores before applying the
        // old -9900 floor incorrectly turned a confident B into a uniform/A result.
        const auto cold = softmax_probabilities({-8.0, -0.2}, 1e-6);
        failures += check(cold[0] == 0.0 && cold[1] == 1.0,
                          "low temperature preserves the actual winner");
        const auto tiny = softmax_probabilities({-8.0, -0.2},
                                                std::numeric_limits<double>::denorm_min());
        failures += check(tiny[0] == 0.0 && tiny[1] == 1.0,
                          "smallest positive temperature remains well-defined");
        const auto shifted = softmax_probabilities({-10008.0, -10000.2}, 0.25);
        const auto unshifted = softmax_probabilities({-8.0, -0.2}, 0.25);
        failures += check(close_to(shifted[0], unshifted[0], 1e-12) &&
                              close_to(shifted[1], unshifted[1], 1e-12),
                          "finite scores remain valid below the old sentinel threshold");
        const double masked = -std::numeric_limits<double>::infinity();
        const auto mixed = softmax_probabilities({masked, -4.0, -2.0}, 10000.0);
        failures += check(mixed[0] == 0.0 && mixed[2] > mixed[1],
                          "unavailable candidates stay zero at high temperature");
        const auto unavailable = softmax_probabilities({masked, masked}, 0.1);
        failures += check(unavailable[0] == 0.5 && unavailable[1] == 0.5,
                          "all unavailable candidates retain uniform fallback");
    }

    // 2. Confidence. Choice: 1 - (1 - max) / (1 - 1/n). Score: 1 - E|level - mode| divided by the
    // same distance for a uniform distribution, floor(n^2/4)/n. Expected values are TypeSafe's
    // published documentation examples.
    {
        failures += check(close_to(calculate_choice_confidence({}), 0.0), "choice confidence empty");
        failures += check(close_to(calculate_choice_confidence({0.7}), 1.0), "choice single option");
        failures += check(close_to(calculate_choice_confidence({1.0 / 3, 1.0 / 3, 1.0 / 3}), 0.0),
                          "choice uniform is 0");
        failures += check(close_to(calculate_choice_confidence({0.61, 0.35, 0.04}), 0.415),
                          "choice doc example 0.61 of 3");
        failures += check(close_to(calculate_choice_confidence({0.34, 0.40, 0.02, 0.24}), 0.2),
                          "choice doc example 0.40 of 4");
        failures += check(close_to(calculate_choice_confidence({0.0, 0.74, 0.0, 0.0, 0.26}), 0.675),
                          "choice doc example 0.74 of 5");

        failures += check(close_to(calculate_score_confidence({0.0, 0.57, 0.43}), 0.355),
                          "score doc example 3 levels split");
        failures += check(close_to(calculate_score_confidence({0.0, 0.74, 0.26}), 0.61),
                          "score doc example 3 levels");
        failures += check(close_to(calculate_score_confidence({0.0, 0.0, 0.48, 0.52}), 0.52),
                          "score doc example 4 levels credits the adjacent level");
        failures += check(close_to(calculate_score_confidence({0.0, 0.14, 0.86, 0.0, 0.0}),
                                   1.0 - 0.14 / 1.2),
                          "score doc example 5 levels");
        failures += check(close_to(calculate_score_confidence({0.0, 0.0, 0.0, 1.0}), 1.0),
                          "score certain level");
        failures += check(close_to(calculate_score_confidence({0.25, 0.25, 0.25, 0.25}), 0.0),
                          "score uniform is 0");
        failures += check(close_to(calculate_score_confidence({1.0}), 1.0), "score single level");
        failures += check(close_to(calculate_score_confidence({0.5, 0.0, 0.0, 0.0, 0.5}), 0.0),
                          "score split between the ends clamps to 0");
        // Ties take the first level: 0.47/0.47/0.06 measures distance from level 0.
        failures += check(
            close_to(calculate_score_confidence({0.47, 0.47, 0.06, 0.0, 0.0, 0.0, 0.0, 0.0}),
                     1.0 - (0.47 + 2 * 0.06) / 2.0),
            "score tie measured from the first mode");

        failures += check(close_to(calculate_expected_score({0.0, 0.95, 0.05}), 1.05),
                          "expected score");
        failures += check(close_to(calculate_expected_score({0.25, 0.25, 0.25, 0.25}), 1.5),
                          "expected score uniform");
    }

    // 3. Labels
    {
        failures += check(choice_label_for_index(0, false) == "A" &&
                              choice_label_for_index(25, false) == "Z" &&
                              choice_label_for_index(26, false) == "a" &&
                              choice_label_for_index(52, false) == "0" &&
                              choice_label_for_index(61, false) == "9" &&
                              choice_label_for_index(62, false).empty(),
                          "single-token labels A-Z, a-z, 0-9");
        failures += check(choice_label_for_index(0, true) == "A0" &&
                              choice_label_for_index(9, true) == "A9" &&
                              choice_label_for_index(10, true) == "B0" &&
                              choice_label_for_index(254, true) == "Z4",
                          "two-token labels letter then digit");
        failures += check(systemone_billed_input_tokens(400, 0, true) == 400 &&
                              systemone_billed_input_tokens(420, 380, false) == 40 &&
                              systemone_billed_input_tokens(50, 80, false) == 0,
                          "state billed once, later branches bill fresh tokens");
        failures += check(systemone_executed_model("qwen3.8-27b", 1.0) == "qwen3.8-27b" &&
                              systemone_executed_model("qwen3.8-27b", 1.5) == "qwen3.8-27b-t1.5",
                          "answers report the executed model and its temperature");
    }

    const auto plus = [](Json body, const char* key, Json value) {
        body[key] = std::move(value);
        return body;
    };
    const auto request_with = [](Json questions) {
        return Json{{"model", "jev-latest"}, {"state", "Help! My payouts have been failing."},
                    {"questions", std::move(questions)}};
    };

    // 4. Prompts for the request shapes production clients send are fixed text: a change moves
    // every calibrated threshold.
    {
        const SystemOneRequest request = parse_systemone_request(request_with(Json{
            {"inicial", {{"type", "noul"},
                         {"instructions", "Is this the initial petition?"},
                         {"criteria", {{"true", "Petition"}, {"false", "Other document"}}}}},
            {"department", {{"type", "choice"},
                            {"instructions", "Which team?"},
                            {"criteria", {{"billing", "Payments"}, {"technical", nullptr}}}}},
            {"move", {{"type", "choice"},
                      {"instructions", "Pick"},
                      {"criteria", {{"A", "left"}, {"B", "right"}, {"C", nullptr}}}}},
            {"frustration", {{"type", "score"},
                             {"instructions", "How frustrated?"},
                             {"criteria", Json::array({"Calm", "Angry"})}}}}));
        failures += check(text_of(build_question_prompt(request.questions[0])) ==
                              "Question: Is this the initial petition?\n\nCriteria:\n"
                              "- Yes: Petition\n- No: Other document\n\n"
                              "Answer with only Yes or No:\n",
                          "noul prompt text unchanged");
        failures += check(text_of(build_question_prompt(request.questions[1])) ==
                              "Question: Which team?\n\nOptions:\n- A: [billing] Payments\n"
                              "- B: [technical]\n\n"
                              "Select the best option. Answer with only the option letter:\n",
                          "lettered choice prompt text unchanged");
        failures += check(text_of(build_question_prompt(request.questions[2])) ==
                              "Question: Pick\n\nOptions:\n- A: left\n- B: right\n- C\n\n"
                              "Select the best option. Answer with only the option letter:\n",
                          "verbatim single-character keys unchanged");
        failures += check(text_of(build_question_prompt(request.questions[3])) ==
                              "Question: How frustrated?\n\nRating levels:\n- 0: Calm\n"
                              "- 1: Angry\n\nSelect the rating level that best applies. "
                              "Answer with only the level number:\n",
                          "score prompt text unchanged");
        // The Chat messages a text-only request runs as: string contents, and an explicit
        // prefix boundary as a single text part.
        SystemOneMessages messages = build_systemone_messages(request);
        failures += check(systemone_chat_messages(messages, request.images) ==
                              Json::array({Json{{"role", "system"},
                                                {"content",
                                                 "You are an evaluation assistant. State to "
                                                 "evaluate:\nHelp! My payouts have been failing."}}}),
                          "text-only shared prefix is the system string");
        messages.back().cache_breakpoint = true;
        messages.push_back(SystemOneTurn{.content = build_question_prompt(request.questions[0])});
        const Json chat = systemone_chat_messages(messages, request.images);
        failures += check(
            chat[0]["content"] ==
                    Json::array({Json{{"type", "text"},
                                      {"text", "You are an evaluation assistant. State to "
                                               "evaluate:\nHelp! My payouts have been failing."},
                                      {"prompt_cache_breakpoint", Json{{"mode", "explicit"}}}}}) &&
                chat[1] == Json{{"role", "user"},
                                {"content", text_of(build_question_prompt(request.questions[0]))}},
            "text-only prefix boundary and question turn");
        failures += check(first_token_candidates(request.questions[0]) ==
                                  std::vector<std::string>{"Yes", "No"} &&
                              first_token_candidates(request.questions[1]) ==
                                  std::vector<std::string>{"A", "B"} &&
                              first_token_candidates(request.questions[3]) ==
                                  std::vector<std::string>{"0", "1"},
                          "first-token candidates");
    }

    // 5. Inputs Jev accepts that earlier builds rejected or rendered wrongly.
    {
        const SystemOneRequest request = parse_systemone_request(request_with(Json{
            {"nulls", {{"type", "noul"},
                       {"instructions", "Urgent?"},
                       {"criteria", {{"true", nullptr}, {"false", nullptr}}}}},
            {"criteria_only", {{"type", "noul"}, {"criteria", {{"true", "Time-sensitive"}}}}},
            {"bare_choice", {{"type", "choice"}, {"criteria", {{"x", nullptr}, {"y", nullptr}}}}},
            {"one_level", {{"type", "score"}, {"criteria", Json::array({"Only"})}}},
            {"structured_levels",
             {{"type", "score"},
              {"instructions", "Rate"},
              {"criteria", Json::array({"Calm", Json{{"level", "Upset"}}, Json::array({"a", "b"})})}}},
            {"extra_field", {{"type", "noul"}, {"instructions", "Q?"}, {"foo", 1}}}}));
        const std::string nulls = text_of(build_question_prompt(request.questions[0]));
        failures += check(nulls.find("null") == std::string::npos &&
                              nulls.find("Criteria") == std::string::npos,
                          "null noul criteria are undescribed");
        failures += check(text_of(build_question_prompt(request.questions[1]))
                              .starts_with("Question: Based on the criteria below"),
                          "criteria-only noul gets a default question");
        failures += check(text_of(build_question_prompt(request.questions[2]))
                              .starts_with("Question: Which option best fits the state?"),
                          "choice without instructions");
        failures += check(request.questions[3].score_levels.size() == 1,
                          "one-level score accepted");
        failures += check(request.questions[4].score_legend[1] == Json{{"level", "Upset"}} &&
                              request.questions[4].score_legend[2] == Json::array({"a", "b"}),
                          "structured levels kept for the legend");
    }

    // 6. Large choices: up to 62 options take one token each; 63 to 255 take a letter and a digit.
    {
        const auto options = [](std::size_t n) {
            Json criteria = Json::object();
            for (std::size_t i = 0; i < n; ++i) { criteria["o" + std::to_string(i)] = nullptr; }
            return criteria;
        };
        const auto question_for = [&](std::size_t n) {
            return parse_systemone_request(request_with(Json{
                {"d", {{"type", "choice"}, {"instructions", "Which?"}, {"criteria", options(n)}}}}))
                .questions[0];
        };
        const SystemOneQuestion q62 = question_for(62);
        failures += check(!q62.two_token_labels && q62.choice_options[61].label == "9",
                          "62 options stay single-token");
        const SystemOneQuestion q63 = question_for(63);
        failures += check(q63.two_token_labels && q63.choice_options[0].label == "A0" &&
                              q63.choice_options[62].label == "G2",
                          "63 options use letter-digit labels");
        failures += check(first_token_candidates(q63) ==
                              std::vector<std::string>{"A", "B", "C", "D", "E", "F", "G"},
                          "two-token first position reads the label letters");
        const std::string prompt = text_of(build_question_prompt(q63));
        failures += check(prompt.find("- A0: [o0]\n") != std::string::npos &&
                              prompt.find("only the option code") != std::string::npos,
                          "two-token prompt");
        const SystemOneQuestion q255 = question_for(255);
        failures += check(q255.choice_options[254].label == "Z4" &&
                              first_token_candidates(q255).size() == 26,
                          "255 options span A0 to Z4");
    }

    // 7. Rejections in TypeSafe's shapes and statuses.
    {
        const auto rejected = [&](const Json& body, int status, const std::string& label) {
            try {
                (void)parse_systemone_request(body);
            } catch (const SystemOneError& error) {
                if (error.status() == status) { return error.detail(); }
                std::cerr << "FAIL (status " << error.status() << "): " << label << '\n';
                ++failures;
                return Json();
            }
            std::cerr << "FAIL (accepted): " << label << '\n';
            ++failures;
            return Json();
        };
        const Json noul{{"type", "noul"}, {"instructions", "Urgent?"}};

        Json detail = rejected(Json{{"model", "jev-latest"}, {"questions", {{"n", noul}}}}, 422,
                               "missing state");
        failures += check(detail.is_array() && detail[0]["type"] == "missing" &&
                              detail[0]["loc"] == Json::array({"body", "state"}),
                          "missing state is a pydantic error list");
        detail = rejected(Json{{"model", "jev-latest"}, {"state", 5}, {"questions", {{"n", noul}}}},
                          422, "numeric state");
        failures += check(detail.size() == 3 && detail[0]["type"] == "string_type" &&
                              detail[0]["loc"] == Json::array({"body", "state", "str"}),
                          "content union reports each member");
        detail = rejected(Json{{"state", "s"}, {"questions", Json::object()}}, 422,
                          "missing model and empty questions");
        failures += check(detail.size() == 2 && detail[1]["type"] == "too_short",
                          "every schema violation is listed");
        detail = rejected(request_with(Json{{"n", {{"instructions", "Q?"}}}}), 422, "missing type");
        failures += check(detail[0]["type"] == "union_tag_not_found", "missing type tag");
        detail = rejected(request_with(Json{{"n", {{"type", "noul"}, {"instructions", 5}}}}), 422,
                          "numeric instructions");
        failures += check(detail[0]["loc"] ==
                              Json::array({"body", "questions", "n", "noul", "instructions", "str"}),
                          "question errors carry the type in their location");
        detail = rejected(request_with(Json{{"s", {{"type", "score"},
                                                   {"instructions", "Q?"},
                                                   {"criteria", Json::array({"a", nullptr})}}}}),
                          422, "null score level");
        failures += check(detail[0]["loc"] ==
                              Json::array({"body", "questions", "s", "score", "criteria", 1, "str"}),
                          "null score level");
        rejected(request_with(Json{{"s", {{"type", "score"}, {"criteria", Json::array()}}}}), 422,
                 "zero score levels");
        rejected(request_with(Json{{"n", {{"type", "noul"}, {"criteria", "yes"}}}}), 422,
                 "string noul criteria");
        rejected(request_with(Json{{"d", {{"type", "choice"}, {"criteria", Json::array()}}}}), 422,
                 "array choice criteria");

        failures += check(rejected(plus(request_with(Json{{"n", noul}}), "stream", true),
                                   400, "stream") == Json{{"error_type", "api_usage_error"},
                                                          {"message", "Invalid request."}},
                          "unknown top-level fields are a usage error");
        rejected(request_with(Json{{"n", {{"type", "binary"}, {"instructions", "Q?"}}}}), 400,
                 "unknown type");
        rejected(Json{{"model", ""}, {"state", "s"}, {"questions", {{"n", noul}}}}, 400,
                 "empty model");
        failures += check(rejected(request_with(Json{{"", noul}}), 400, "empty id") ==
                              "Question key cannot be empty.",
                          "empty question id");
        failures += check(rejected(request_with(Json{{"n", {{"type", "noul"}, {"instructions", ""}}}}),
                                   400, "noul without content") ==
                              "Noul question must have criteria or instructions: n",
                          "noul needs instructions or criteria");
        failures += check(rejected(request_with(Json{{"d", {{"type", "choice"},
                                                            {"criteria", Json::object()}}}}),
                                   400, "empty choice") ==
                              "Choice question must have at least one choice: d",
                          "empty choice criteria");
        Json criteria = Json::object();
        for (int i = 0; i < 256; ++i) { criteria["o" + std::to_string(i)] = nullptr; }
        failures += check(rejected(request_with(Json{{"d", {{"type", "choice"},
                                                            {"criteria", criteria}}}}),
                                   400, "256 options") ==
                              "Too many choices. Must have at most 255 choices.",
                          "choice option limit");
        Json levels = Json::array();
        for (int i = 0; i < 11; ++i) { levels.push_back("level"); }
        failures += check(rejected(request_with(Json{{"s", {{"type", "score"}, {"criteria", levels}}}}),
                                   400, "11 levels") ==
                              "Too many score levels. Must have at most 10 levels.",
                          "score level limit");
        for (const double invalid : {-0.5, std::numeric_limits<double>::infinity()}) {
            rejected(plus(request_with(Json{{"n", noul}}), "temperature", invalid), 400,
                     "invalid temperature");
        }
        rejected(Json{{"model", "qwen3.8-27b-tinf"}, {"state", "s"}, {"questions", {{"n", noul}}}},
                 400, "infinite temperature suffix");
        failures += check(close_to(parse_systemone_request(
                                       Json{{"model", "qwen3.8-27b-t1.5"}, {"state", "s"},
                                            {"questions", {{"n", noul}}}})
                                       .temperature,
                                   1.5) &&
                              close_to(parse_systemone_request(
                                           Json{{"model", "gpt-turbo"}, {"state", "s"},
                                                {"questions", {{"n", noul}}}})
                                           .temperature,
                                       1.0),
                          "only a numeric -t suffix sets the temperature");

        try {
            (void)parse_systemone_body("{not json");
            failures += check(false, "invalid JSON rejected");
        } catch (const SystemOneError& error) {
            failures += check(error.status() == 422 && error.detail()[0]["type"] == "json_invalid",
                              "invalid JSON is 422 json_invalid");
        }
        try {
            (void)parse_systemone_body("");
            failures += check(false, "empty body rejected");
        } catch (const SystemOneError& error) {
            failures += check(error.status() == 422 && error.detail()[0]["type"] == "missing",
                              "empty body is 422 missing");
        }
    }

    // 8. Answers in TypeSafe's shape.
    {
        const SystemOneRequest request = parse_systemone_request(request_with(Json{
            {"is_urgent", {{"type", "noul"}, {"instructions", "Urgent?"}}},
            {"department", {{"type", "choice"},
                            {"instructions", "Which team?"},
                            {"criteria", {{"billing", nullptr}, {"technical", nullptr}, {"sales", nullptr}}}}},
            {"frustration", {{"type", "score"},
                             {"instructions", "How frustrated?"},
                             {"criteria", Json::array({"Calm", Json{{"level", "Frustrated"}}, "Very angry"})}}}}));
        std::vector<SystemOneAnswer> answers(3);
        answers[0].probabilities = {0.95};
        answers[1].probabilities = {0.12, 0.88, 0.0};
        answers[2].probabilities = {0.0, 0.95, 0.05};
        const Json out = make_systemone_response_json(request, "qwen3.8-27b", answers,
                                                      SystemOneUsage{.input_tokens = 318});
        failures += check(out["model"] == "qwen3.8-27b" && out["usage"]["input_tokens"] == 318 &&
                              out["usage"]["output_tokens"] == 0 &&
                              !out["usage"].contains("vision_tokens"),
                          "model and usage");
        failures += check(out["answers"]["is_urgent"] == Json{{"type", "noul"}, {"noul", 0.95}},
                          "noul answer");
        const Json& choice = out["answers"]["department"];
        std::vector<std::string> keys;
        for (auto field = choice.begin(); field != choice.end(); ++field) { keys.push_back(field.key()); }
        failures += check(keys == std::vector<std::string>{"type", "choice", "confidence", "probabilities"},
                          "choice fields in Jev's order");
        failures += check(choice["choice"] == "technical" &&
                              close_to(choice["confidence"].get<double>(), 0.82) &&
                              close_to(choice["probabilities"]["technical"].get<double>(), 0.88),
                          "choice answer");
        const Json& score = out["answers"]["frustration"];
        failures += check(close_to(score["score"].get<double>(), 1.05) &&
                              close_to(score["confidence"].get<double>(), 0.925) &&
                              score["legend"]["1"] == Json{{"level", "Frustrated"}} &&
                              score["legend"]["2"] == "Very angry",
                          "score answer returns levels as sent");
        const Json with_vision = make_systemone_response_json(
            request, "qwen3.8-27b", answers, SystemOneUsage{.input_tokens = 1, .vision_tokens = 80});
        failures += check(with_vision["usage"]["vision_tokens"] == 80, "vision usage evidence");
    }

    // 9. Transport errors, auth and model discovery in TypeSafe's shape.
    {
        ApiError context;
        context.status  = 400;
        context.code    = "context_length_exceeded";
        context.message = "prompt exceeds the context";
        failures += check(systemone_error_from(context).detail() ==
                              Json{{"error_type", "max_tokens_exceeded"}},
                          "context overflow is max_tokens_exceeded");
        ApiError overloaded;
        overloaded.status  = 429;
        overloaded.message = "inference request queue is full";
        const SystemOneError busy = systemone_error_from(overloaded);
        failures += check(busy.status() == 429 && busy.detail()["error_type"] == "rate_limit_error",
                          "queue overflow keeps 429 for SDK retries");
        failures += check(systemone_missing_api_key().status() == 403 &&
                              systemone_invalid_api_key().status() == 401,
                          "missing key 403, wrong key 401");

        httplib::Response response;
        write_typesafe_failure(response, systemone_method_not_allowed());
        failures += check(response.status == 405 && response.get_header_value("Allow") == "POST" &&
                              Json::parse(response.body) == Json{{"detail", "Method Not Allowed"}},
                          "405 body");

        const Json models = systemone_model_entries("qwen3.8-27b", 1790430686);
        failures += check(models.size() == 3 && models[0]["name"] == "qwen3.8-27b" &&
                              models[1]["name"] == "jev-latest" &&
                              models[0]["release_date"] == "2026-09-26",
                          "TypeSafe model entries");
    }

    // 10. Image assets (Jev 1.14): references in state, instructions and criteria become images
    // on the chat media route.
    {
        using Part = SystemOneContent::Part;
        using Parts = std::vector<Part>;
        const std::string png   = std::string("\x89PNG\r\n\x1a\n", 8) + "pixels";
        const std::string png64 = encode64(png);
        const SystemOneTransport images_on{.images_enabled = true};
        const auto asset = [](const std::string& data) {
            return Json{{"type", "image"}, {"format", "png"}, {"data_base64", data}};
        };
        const auto image_request = [](Json state, Json questions, Json assets) {
            return Json{{"model", "jev-latest"},
                        {"state", std::move(state)},
                        {"questions", std::move(questions)},
                        {"assets", std::move(assets)}};
        };
        const Json move{{"move", {{"type", "choice"},
                                  {"instructions", "Which way?"},
                                  {"criteria", {{"A", "left"}, {"B", "right"}}}}}};
        const Json urgent{{"q", {{"type", "noul"}, {"instructions", "Urgent?"}}}};

        // A reference inside a string is replaced in place.
        SystemOneRequest request = parse_systemone_request(
            image_request("Camera: img-1 at dusk", move, Json{{"img-1", asset(png64)}}), {},
            images_on);
        failures += check(request.images.size() == 1 && request.images[0].reference == "img-1" &&
                              request.images[0].data_uri() == "data:image/png;base64," + png64,
                          "a base64 asset becomes a data URI");
        failures += check(request.state.parts() ==
                              Parts{{.text = "Camera: "}, {.image = 0}, {.text = " at dusk"}},
                          "a reference inside a string is replaced in place");

        // A state with images sits in a user turn after the system prompt, so it stays the shared
        // prefix; the boundary after it marks its last part.
        const SystemOneMessages shared = build_systemone_messages(request);
        failures += check(shared.size() == 2 && shared[0].role == SystemOneTurn::Role::System &&
                              shared[0].content.is_text("You are an evaluation assistant.") &&
                              shared[1].role == SystemOneTurn::Role::User &&
                              shared[1].content.parts() == Parts{{.text = "State to evaluate:\nCamera: "},
                                                                 {.image = 0},
                                                                 {.text = " at dusk"}},
                          "a state with images moves into a user turn");
        SystemOneMessages messages       = shared;
        messages.back().cache_breakpoint = true;
        messages.push_back(SystemOneTurn{.content = build_question_prompt(request.questions[0])});
        const Json wire = systemone_chat_messages(messages, request.images);
        failures += check(
            wire[1]["content"] ==
                Json::array({Json{{"type", "text"}, {"text", "State to evaluate:\nCamera: "}},
                             Json{{"type", "image_url"},
                                  {"image_url", Json{{"url", request.images[0].data_uri()}}}},
                             Json{{"type", "text"},
                                  {"text", " at dusk"},
                                  {"prompt_cache_breakpoint", Json{{"mode", "explicit"}}}}}) &&
                wire[2]["content"].is_string(),
            "image parts with the prefix boundary after the state");
        const auto chat = parse_chat_completion_request(
            Json{{"model", "qwen3.8-27b"}, {"messages", wire}}, RequestLimits{});
        failures += check(chat.generation.media_item_count() == 1 &&
                              chat.generation.messages[1].content[1].kind == ContentKind::Image &&
                              chat.generation.messages[1].content[1].source.kind ==
                                  ninfer::product::media_acquire::SourceKind::Data &&
                              chat.generation.messages[1].content[2].cache_boundary_after,
                          "System One images reach the Engine through the chat media route");

        // A string that is exactly a reference becomes the bare image; structured state keeps its
        // JSON layout and the quotes of other strings; object keys stay text.
        request = parse_systemone_request(
            image_request(Json{{"frames", Json::array({"f1", "f2"})},
                               {"note", "see f1 \"here\""},
                               {"f1", 3}},
                          move, Json{{"f1", asset(png64)}, {"f2", asset(png64)}}),
            {}, images_on);
        failures += check(request.state.parts() ==
                              Parts{{.text = "{\n  \"frames\": [\n    "},
                                    {.image = 0},
                                    {.text = ",\n    "},
                                    {.image = 1},
                                    {.text = "\n  ],\n  \"note\": \"see "},
                                    {.image = 0},
                                    {.text = " \\\"here\\\"\",\n  \"f1\": 3\n}"}},
                          "references in structured state");

        // Without a reference, structured content renders exactly as dump(2) even when the request
        // has assets, and instructions are read for references.
        const Json plain_state = Json::parse(
            R"({"a":[1,2.5,-0.0,1e100,true,false,null,{},[]],)"
            R"("b":{"c":"quote \" back \\ nl \n tab \t ü 日本","d":{"e":[]}},"":""})");
        request = parse_systemone_request(
            image_request(plain_state,
                          Json{{"q", {{"type", "noul"}, {"instructions", "Is f1 open?"}}}},
                          Json{{"f1", asset(png64)}}),
            {}, images_on);
        failures += check(request.state.is_text(plain_state.dump(2)),
                          "reference-free JSON renders exactly as dump(2)");
        failures += check(request.questions[0].instructions.parts() ==
                              Parts{{.text = "Is "}, {.image = 0}, {.text = " open?"}},
                          "references in instructions");

        // Criteria: Choice descriptions, Score levels and Noul criteria. Answers keep the
        // references as sent.
        request = parse_systemone_request(
            image_request(
                "Pick the matching face.",
                Json{{"face", {{"type", "choice"},
                               {"criteria", {{"happy", "smile"}, {"sad", "Frowning: frown"}}}}},
                     {"level", {{"type", "score"},
                                {"criteria", Json::array({"calm", Json{{"example", "angry"}}})}}},
                     {"open", {{"type", "noul"},
                               {"criteria", {{"true", "like door"}, {"false", "closed"}}}}}},
                Json{{"smile", asset(png64)}, {"frown", asset(png64)}, {"angry", asset(png64)},
                     {"door", asset(png64)}}),
            {}, images_on);
        const SystemOneQuestion& face = request.questions[0];
        failures += check(face.choice_options[0].description.parts() == Parts{{.image = 0}} &&
                              face.choice_options[1].description.parts() ==
                                  Parts{{.text = "Frowning: "}, {.image = 1}},
                          "references in Choice descriptions");
        failures += check(build_question_prompt(face).parts() ==
                              Parts{{.text = "Question: Which option best fits the state?\n\n"
                                             "Options:\n- A: [happy] "},
                                    {.image = 0},
                                    {.text = "\n- B: [sad] Frowning: "},
                                    {.image = 1},
                                    {.text = "\n\nSelect the best option. Answer with only the "
                                             "option letter:\n"}},
                          "a Choice prompt interleaves its images");
        failures += check(request.questions[1].score_levels[1].parts() ==
                              Parts{{.text = "{\n  \"example\": "}, {.image = 2}, {.text = "\n}"}} &&
                              request.questions[2].true_criteria.parts() ==
                                  Parts{{.text = "like "}, {.image = 3}},
                          "references in Score levels and Noul criteria");
        std::vector<SystemOneAnswer> answers(3);
        answers[0].probabilities = {0.5, 0.5};
        answers[1].probabilities = {0.5, 0.5};
        answers[2].probabilities = {0.5};
        failures += check(make_systemone_response_json(request, "m", answers, {})["answers"]["level"]
                                  ["legend"]["1"] == Json{{"example", "angry"}},
                          "the legend repeats references, not images");
        const SystemOneLetterPrompt lettered = build_letter_prompt(request, face, 0, false);
        failures += check(lettered.messages[1].content.has_images() &&
                              systemone_chat_messages(lettered.messages, request.images)[1]["content"]
                                  .is_array(),
                          "policy readouts carry the images too");

        // Leftmost first, the longest reference at a position, never overlapping.
        request = parse_systemone_request(
            image_request("a category; abc",
                          Json{{"q", {{"type", "noul"}, {"instructions", "cat or bc?"}}}},
                          Json{{"cat", asset(png64)}, {"category", asset(png64)},
                               {"ab", asset(png64)}, {"bc", asset(png64)}}),
            {}, images_on);
        failures += check(request.state.parts() == Parts{{.text = "a "},
                                                         {.image = 1},
                                                         {.text = "; "},
                                                         {.image = 2},
                                                         {.text = "c"}} &&
                              request.questions[0].instructions.parts() ==
                                  Parts{{.image = 0}, {.text = " or "}, {.image = 3}, {.text = "?"}},
                          "leftmost-longest, non-overlapping matches");

        // EXIF orientation is cleared, so the model sees the stored pixel grid; `part` wins over
        // `data_base64`, and the format comes from the bytes.
        std::string jpeg("\xFF\xD8", 2);
        // EXIF IFD0 with one little-endian SHORT Orientation entry, value 6 (rotate 90 degrees).
        for (const int byte : std::initializer_list<int>{
                 0xFF, 0xE1, 0x00, 0x22, 'E', 'x', 'i', 'f', 0, 0, 'I', 'I', 42, 0, 8, 0, 0, 0,
                 1,    0,    0x12, 0x01, 3,   0,   1,   0,   0, 0, 6,   0,   0,  0, 0, 0, 0, 0}) {
            jpeg.push_back(static_cast<char>(byte));
        }
        jpeg += std::string("\xFF\xD9", 2);
        std::string upright = jpeg;
        upright[2 + 28]     = 1;
        const SystemOneTransport door{
            .images_enabled = true,
            .uploads = {SystemOneUpload{.name = "door", .content_type = "image/jpeg", .content = jpeg}}};
        request = parse_systemone_request(
            image_request("door-ref", move,
                          Json{{"door-ref", {{"type", "image"}, {"part", "door"}, {"data_base64", "!!"}}}}),
            {}, door);
        failures += check(request.images[0].data_uri() == "data:image/jpeg;base64," + encode64(upright) &&
                              request.state.parts() == Parts{{.image = 0}},
                          "a multipart image, its EXIF orientation cleared");
        request = parse_systemone_request(
            image_request("r", urgent, Json{{"r", {{"format", "jpg"}, {"data_base64", encode64(jpeg)}}}}),
            {}, images_on);
        failures += check(request.images[0].data_uri() == "data:image/jpeg;base64," + encode64(upright),
                          "a base64 image, its EXIF orientation cleared");
        failures += check(parse_systemone_request(plus(request_with(urgent), "assets", nullptr))
                                  .images.empty() &&
                              parse_systemone_request(request_with(urgent), {}, images_on).images.empty(),
                          "null assets and an unused header are accepted");

        // Rejections: the header, references, assets, multipart parts and sizes.
        const auto refused = [&](const Json& body, const SystemOneTransport& transport, int status,
                                 const std::string& label) {
            try {
                (void)parse_systemone_request(body, {}, transport);
            } catch (const SystemOneError& error) {
                if (error.status() == status) { return error.detail(); }
                std::cerr << "FAIL (status " << error.status() << " " << error.detail().dump()
                          << "): " << label << '\n';
                ++failures;
                return Json();
            }
            std::cerr << "FAIL (accepted): " << label << '\n';
            ++failures;
            return Json();
        };
        const auto message_has = [](const Json& detail, const std::string& text) {
            return detail.is_object() && detail.value("error_type", "") == "api_usage_error" &&
                   detail.value("message", "").find(text) != std::string::npos;
        };
        const Json one{{"r", asset(png64)}};
        failures += check(message_has(refused(image_request("r", urgent, one), {}, 400, "no header"),
                                      "TypeSafe-Danger-Zone-Images: true"),
                          "assets need the images header");
        failures += check(message_has(refused(image_request("r", urgent,
                                                            Json{{"r", asset(png64)}, {"s", asset(png64)}}),
                                              images_on, 400, "unreferenced asset"),
                                      "not referenced"),
                          "every asset must be referenced");
        refused(image_request("x", urgent, Json{{"", asset(png64)}}), images_on, 400, "empty reference");
        refused(image_request("x", urgent, Json{{" \t", asset(png64)}}), images_on, 400,
                "whitespace reference");
        const std::string long_reference(kMaximumAssetReferenceBytes + 1, 'r');
        refused(image_request(long_reference, urgent, Json{{long_reference, asset(png64)}}), images_on,
                413, "reference over 1024 bytes");
        Json many = Json::object();
        std::string many_state;
        for (int i = 0; i < 65; ++i) {
            const std::string reference = std::string(1020, 'r') + std::to_string(1000 + i);
            many[reference]             = asset(png64);
            many_state += reference + " ";
        }
        refused(image_request(many_state, urgent, many), images_on, 413, "references over 65536 bytes");
        refused(image_request("r", urgent, Json{{"r", {{"type", "video"}, {"format", "png"}, {"data_base64", png64}}}}),
                images_on, 400, "asset type other than image");
        refused(image_request("r", urgent, Json{{"r", {{"format", "gif"}, {"data_base64", png64}}}}), images_on,
                400, "unsupported format");
        refused(image_request("r", urgent, Json{{"r", {{"data_base64", png64}}}}), images_on, 400,
                "base64 without a format");
        refused(image_request("r", urgent, Json{{"r", {{"format", "png"}}}}), images_on, 400,
                "neither data nor part");
        refused(image_request("r", urgent, Json{{"r", asset("data:image/png;base64," + png64)}}), images_on,
                400, "data URI prefix");
        for (const char* invalid : {"abc", "ab=c", "a*==", "YQ==YQ==", "YQ= ="}) {
            refused(image_request("r", urgent, Json{{"r", asset(invalid)}}), images_on, 400,
                    std::string("invalid base64 ") + invalid);
        }
        refused(image_request("r", urgent, Json{{"r", asset("")}}), images_on, 400, "empty image");
        refused(image_request("r", urgent,
                              Json{{"r", asset(std::string((kMaximumAssetImageBytes + 2) / 3 * 4 + 4, 'A'))}}),
                images_on, 413, "base64 longer than 16 MiB encodes");
        refused(image_request("r", urgent,
                              Json{{"r", asset(std::string((kMaximumAssetImageBytes + 2) / 3 * 4, 'A'))}}),
                images_on, 413, "decoded image over 16 MiB");

        // Each reference is one more copy in a prompt: distinct images, the expanded request and
        // the number of references are bounded before any copy is made.
        const std::string twelve_mib = encode64(std::string(12U << 20, 'p'));
        refused(image_request("a b c", urgent,
                              Json{{"a", asset(twelve_mib)}, {"b", asset(twelve_mib)}, {"c", asset(twelve_mib)}}),
                images_on, 413, "distinct images over 32 MiB");
        const std::string one_mib = encode64(std::string(1U << 20, 'p'));
        std::string repeated;
        for (int i = 0; i < 33; ++i) { repeated += "m "; }
        refused(image_request(repeated, urgent, Json{{"m", asset(one_mib)}}), images_on, 413,
                "expanded images over 32 MiB");
        std::string many_references;
        for (std::size_t i = 0; i <= kMaximumImageOccurrences; ++i) { many_references += "@ "; }
        refused(image_request(many_references, urgent, Json{{"@", asset(png64)}}), images_on, 413,
                "more than 1024 references");
        std::string allowed_references;
        for (std::size_t i = 0; i < kMaximumImageOccurrences; ++i) { allowed_references += "@ "; }
        failures += check(parse_systemone_request(image_request(allowed_references, urgent,
                                                                Json{{"@", asset(png64)}}),
                                                  {}, images_on)
                                  .state.parts()
                                  .size() == 2 * kMaximumImageOccurrences,
                          "1024 references are accepted");

        Json detail = refused(image_request("r", urgent, "x"), images_on, 422, "assets not an object");
        failures += check(detail[0]["type"] == "dict_type" &&
                              detail[0]["loc"] == Json::array({"body", "assets"}),
                          "assets must be an object");
        detail = refused(image_request("r", urgent, Json::object()), images_on, 422, "empty assets");
        failures += check(detail[0]["type"] == "too_short", "assets need one entry");
        detail = refused(image_request("r", urgent, Json{{"r", 5}}), images_on, 422, "asset not an object");
        failures += check(detail[0]["type"] == "model_attributes_type", "an asset must be an object");
        detail = refused(image_request("r", urgent, Json{{"r", {{"format", "png"}, {"data_base64", 5}}}}),
                         images_on, 422, "numeric data_base64");
        failures += check(detail[0]["loc"] == Json::array({"body", "assets", "r", "data_base64"}),
                          "asset fields must be strings");

        const auto uploads = [](std::vector<SystemOneUpload> parts) {
            return SystemOneTransport{.images_enabled = true, .uploads = std::move(parts)};
        };
        const Json door_asset{{"r", {{"part", "door"}}}};
        refused(image_request("r", urgent, door_asset), images_on, 400, "asset part not in the request");
        refused(image_request("r", urgent, Json{{"r", asset(png64)}}),
                uploads({{.name = "door", .content = jpeg}}), 400, "part no asset names");
        refused(image_request("r s", urgent, Json{{"r", {{"part", "door"}}}, {"s", {{"part", "door"}}}}),
                uploads({{.name = "door", .content = jpeg}}), 400, "two assets name one part");
        refused(image_request("r", urgent, door_asset),
                uploads({{.name = "door", .content = jpeg}, {.name = "door", .content = jpeg}}), 400,
                "duplicate part names");
        refused(image_request("r", urgent, door_asset),
                uploads({{.name = "door", .content_type = "text/plain", .content = jpeg}}), 400,
                "text part");
        for (const char* type : {"", "image/png", "IMAGE/JPEG", "image/jpg", "application/octet-stream",
                                 "image/jpeg; name=door.jpg"}) {
            failures += check(parse_systemone_request(image_request("r", urgent, door_asset), {},
                                                      uploads({{.name = "door", .content_type = type,
                                                                .content = jpeg}}))
                                      .images.size() == 1,
                              std::string("accepted part type ") + type);
        }
        const std::string oversized(kMaximumAssetImageBytes + 1, 'x');
        refused(image_request("r", urgent, door_asset), uploads({{.name = "door", .content = oversized}}),
                413, "part over 16 MiB");

        failures += check(systemone_images_enabled("true") && systemone_images_enabled(" true ") &&
                              !systemone_images_enabled("True") && !systemone_images_enabled("") &&
                              !systemone_images_enabled("1"),
                          "the images header value is exactly true");

        // multipart/form-data: the `request` part is the body; the other parts are uploads.
        const std::string json_text =
            image_request("door-ref", move, Json{{"door-ref", {{"type", "image"}, {"part", "door"}}}}).dump();
        httplib::Request http;
        http.set_header("Content-Type", "multipart/form-data; boundary=x");
        http.set_header(kSystemOneImagesHeader, "true");
        http.form.fields.emplace(
            "request", httplib::FormField{"request", json_text, httplib::Headers{{"Content-Type", "application/json"}}});
        http.form.files.emplace("door", httplib::FormData{"door", jpeg, "door.jpg", "image/jpeg", {}});
        const SystemOneHttpInput input = read_systemone_input(http);
        failures += check(input.body == json_text && input.transport.images_enabled &&
                              input.transport.uploads.size() == 1 &&
                              input.transport.uploads[0].name == "door" &&
                              input.transport.uploads[0].content_type == "image/jpeg" &&
                              parse_systemone_request(parse_systemone_body(input.body), {}, input.transport)
                                      .images[0]
                                      .data_uri() == "data:image/jpeg;base64," + encode64(upright),
                          "a multipart request reads its request part and file parts");
        const auto multipart_refused = [&](httplib::Request bad, const std::string& label) {
            try {
                (void)read_systemone_input(bad);
                failures += check(false, label);
            } catch (const SystemOneError& error) {
                failures += check(error.status() == 400 && error.detail()["error_type"] == "api_usage_error",
                                  label);
            }
        };
        httplib::Request missing;
        missing.set_header("Content-Type", "multipart/form-data; boundary=x");
        missing.form.files.emplace("door", httplib::FormData{"door", jpeg, "door.jpg", "image/jpeg", {}});
        multipart_refused(missing, "a multipart form needs a request part");
        httplib::Request text_request = missing;
        text_request.form.fields.emplace(
            "request", httplib::FormField{"request", json_text, httplib::Headers{{"Content-Type", "text/plain"}}});
        multipart_refused(text_request, "the request part must be JSON");
        httplib::Request twice = http;
        twice.form.files.emplace("request", httplib::FormData{"request", json_text, "r.json", "application/json", {}});
        multipart_refused(twice, "one request part");
        httplib::Request plain_http;
        plain_http.body = json_text;
        const SystemOneHttpInput plain_input = read_systemone_input(plain_http);
        failures += check(plain_input.body == json_text && !plain_input.transport.images_enabled &&
                              plain_input.transport.uploads.empty(),
                          "a JSON request's body is the request");
    }

    // 11. Box (Jev 1.14): request rules, the grounding prompt, edges, the output constraint, the
    // greedy path and the digit tree.
    {
        using Part  = SystemOneContent::Part;
        using Parts = std::vector<Part>;
        const std::string png = std::string("\x89PNG\r\n\x1a\n", 8) + "pixels";
        const Json assets{{"photo", {{"type", "image"}, {"format", "png"}, {"data_base64", encode64(png)}}}};
        const SystemOneTransport images_on{.images_enabled = true};
        const auto box_request = [&](Json state, Json questions) {
            return Json{{"model", "jev-latest"}, {"state", std::move(state)},
                        {"questions", std::move(questions)}, {"assets", assets}};
        };
        const Json find_mug{{"mug", {{"type", "box"}, {"instructions", "the red mug"}}},
                            {"present", {{"type", "noul"}, {"instructions", "Is there a red mug?"}}}};

        SystemOneRequest request = parse_systemone_request(box_request("photo", find_mug), {}, images_on);
        const SystemOneQuestion& mug = request.questions[0];
        failures += check(mug.type == SystemOneQuestionType::Box &&
                              policy_option_count(mug) == 0 &&
                              text_of(build_question_prompt(mug)) ==
                                  "Locate the object described as \"the red mug\" in this image, and "
                                  "output its bbox coordinates in JSON format.",
                          "a Box question asks for the native grounding JSON");
        failures += check(first_token_candidates(mug) ==
                              std::vector<std::string>{"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"},
                          "a Box reads digit candidates");
        request = parse_systemone_request(
            box_request("Kitchen counter.",
                        Json{{"b", {{"type", "box"}, {"instructions", "In photo, the mug"},
                                    {"criteria", {{"ignored", true}}}}}}),
            {}, images_on);
        failures += check(build_question_prompt(request.questions[0]).parts() ==
                              Parts{{.text = "Locate the object described as \"In "},
                                    {.image = 0},
                                    {.text = ", the mug\" in this image, and output its bbox "
                                             "coordinates in JSON format."}},
                          "an image in Box instructions sits in its prompt; criteria are ignored");
        request = parse_systemone_request(box_request("photo", Json{{"b", {{"type", "box"}}}}), {},
                                          images_on);
        failures += check(text_of(build_question_prompt(request.questions[0]))
                              .starts_with("Locate the object described as \"the main object\""),
                          "a Box without instructions locates the main object");

        const auto box_refused = [&](const Json& body, const SystemOneTransport& transport, int status,
                                     const std::string& label) {
            try {
                (void)parse_systemone_request(body, {}, transport);
                failures += check(false, label);
            } catch (const SystemOneError& error) {
                failures += check(error.status() == status, label);
            }
        };
        box_refused(Json{{"model", "jev-latest"}, {"state", "s"},
                         {"questions", {{"b", {{"type", "box"}, {"instructions", "the mug"}}}}}},
                    images_on, 400, "a Box needs an image");
        box_refused(Json{{"model", "jev-latest"}, {"state", "s"},
                         {"questions", {{"b", {{"type", "box"}, {"instructions", "the mug"}}}}}},
                    {}, 400, "a Box needs the images header");
        box_refused(box_request("photo", Json{{"b", {{"type", "box"}, {"instructions", 5}}}}), images_on, 422,
                    "Box instructions are content");
        Json boxes = Json::object();
        for (std::size_t i = 0; i < kMaximumBoxQuestions; ++i) {
            boxes["b" + std::to_string(i)] = Json{{"type", "box"}, {"instructions", "the mug"}};
        }
        failures += check(parse_systemone_request(box_request("photo", boxes), {}, images_on).questions.size() ==
                              kMaximumBoxQuestions,
                          "64 Box questions are accepted");
        boxes["one more"] = Json{{"type", "box"}, {"instructions", "the mug"}};
        box_refused(box_request("photo", boxes), images_on, 400, "at most 64 Box questions");

        // Edges: 0..1000 grid to fractions, swapped into order, clamped, never degenerate.
        const auto same = [](const SystemOneBox& box, double top, double bottom, double left, double right) {
            return close_to(box.top, top, 1e-12) && close_to(box.bottom, bottom, 1e-12) &&
                   close_to(box.left, left, 1e-12) && close_to(box.right, right, 1e-12);
        };
        failures += check(same(box_from_coordinates({100, 200, 300, 400}), 0.2, 0.4, 0.1, 0.3) &&
                              same(box_from_coordinates({300, 400, 100, 200}), 0.2, 0.4, 0.1, 0.3) &&
                              same(box_from_coordinates({0, 0, 1200, 1000}), 0.0, 1.0, 0.0, 1.0) &&
                              same(box_from_coordinates({500, 500, 500, 500}), 0.5, 0.501, 0.5, 0.501) &&
                              same(box_from_coordinates({1000, 7, 1000, 7}), 0.007, 0.008, 0.999, 1.0),
                          "box edges from coordinates");

        // The constraint, compiled the way the Engine compiles it: the head is the assistant's own
        // continuation, then exactly four integers 0..1000 and the bracket.
        {
            std::vector<std::string> vocabulary;
            for (int i = 0; i < 256; ++i) { vocabulary.emplace_back(1, static_cast<char>(i)); }
            vocabulary.emplace_back();
            ninfer::text::GrammarCompiler compiler(std::move(vocabulary), {256}, 16 * 1024 * 1024);
            const auto accepts = [&](std::string_view rest) {
                auto session = compiler.compile(ninfer::OutputConstraint::regex(box_output_regex()), {},
                                                kBoxAnswerHead);
                std::vector<std::uint32_t> words(session->mask_words());
                const auto allows = [&](unsigned token) {
                    return session->masks({}, words) == 0 && (words[token / 32] & (1U << (token % 32)));
                };
                for (const unsigned char token : rest) {
                    if (!allows(token)) { return false; }
                    session->accept(static_cast<std::int32_t>(token));
                    session->confirm();
                }
                return allows(256);
            };
            failures += check(accepts("123, 4, 1000, 0]") && accepts("0, 0, 999, 10]"),
                              "the box constraint accepts four coordinates");
            for (const char* rejected : {"1001, 0, 1, 1]", "012, 0, 1, 1]", "1,2, 3, 4]", "1, 2, 3, 4",
                                         "1, 2, 3]", "1, 2, 3, 4, 5]", "-1, 2, 3, 4]"}) {
                failures += check(!accepts(rejected), std::string("the box constraint rejects ") + rejected);
            }
        }

        // The greedy path: digits per edge and the distribution before each digit and after the last.
        {
            const std::vector<std::string> tokens{"1", "2", "3", ",", " ", "4", "5", ",", " ",
                                                  "6", ",", " ", "1", "0", "0", "0", "]", ""};
            std::vector<std::optional<int>> digits;
            std::vector<SystemOneDigits> distributions;
            for (std::size_t i = 0; i < tokens.size(); ++i) {
                const bool digit = tokens[i].size() == 1 && tokens[i][0] >= '0' && tokens[i][0] <= '9';
                digits.push_back(digit ? std::optional<int>(tokens[i][0] - '0') : std::nullopt);
                SystemOneDigits marker{};
                marker[0] = static_cast<double>(i) / 100.0; // identifies the position
                distributions.push_back(marker);
            }
            const auto path = read_box_path(digits, distributions);
            failures += check(path && path->edges == std::array<std::string, 4>{"123", "45", "6", "1000"},
                              "greedy coordinates");
            failures += check(path && path->path[0].size() == 4 && path->path[1].size() == 3 &&
                                  path->path[2].size() == 2 && path->path[3].size() == 5 &&
                                  close_to(path->path[0][3][0], 0.03) && close_to(path->path[1][0][0], 0.05) &&
                                  close_to(path->path[1][2][0], 0.07) && close_to(path->path[3][0][0], 0.12) &&
                                  close_to(path->path[3][4][0], 0.16),
                              "each edge's path distributions");
            digits.resize(15);
            distributions.resize(15);
            failures += check(!read_box_path(digits, distributions),
                              "a generation cut inside the last number has no box");
        }

        // The digit tree against an explicit value distribution: the oracle derives each node's
        // exact conditional digit probabilities from it, and an unpruned tree must recover it.
        const std::vector<std::pair<std::uint32_t, double>> truth{
            {0, 0.05}, {7, 0.1}, {70, 0.15}, {100, 0.1}, {1000, 0.2}, {345, 0.25}, {999, 0.15}};
        const auto conditional = [&](const std::string& node) {
            double below = 0.0;
            SystemOneDigits digits{};
            for (const auto& [value, mass] : truth) {
                const std::string text = std::to_string(value);
                if (!text.starts_with(node)) { continue; }
                below += mass;
                if (text.size() > node.size()) { digits[text[node.size()] - '0'] += mass; }
            }
            for (double& p : digits) { p /= below; }
            return digits;
        };
        SystemOneEdgeTree exact(0.0);
        while (const auto node = exact.next()) { exact.supply(*node, conditional(*node)); }
        std::vector<double> levels(1001, 0.0);
        for (const auto& [value, mass] : truth) { levels[value] = mass; }
        double recovered = 0.0;
        bool matches     = true;
        for (const auto& [value, mass] : exact.values()) {
            recovered += mass;
            matches = matches && close_to(mass, levels[value], 1e-12);
        }
        failures += check(matches && close_to(recovered, 1.0, 1e-12) &&
                              close_to(exact.confidence(), calculate_score_confidence(levels), 1e-12),
                          "an unpruned tree recovers the distribution and its Score confidence");
        SystemOneEdgeTree pruned(0.2);
        std::size_t reads = 0;
        while (const auto node = pruned.next()) {
            pruned.supply(*node, conditional(*node));
            ++reads;
        }
        double kept = 0.0;
        for (const auto& [value, mass] : pruned.values()) { kept += mass; }
        failures += check(reads == pruned.supplied() && reads < exact.supplied() && kept < 1.0 &&
                              kept >= 0.6,
                          "pruning reads fewer nodes and drops light branches");
        SystemOneEdgeTree certain;
        SystemOneDigits five{};
        five[5] = 1.0;
        certain.supply("", five);
        SystemOneDigits none{};
        certain.supply("5", none);
        failures += check(!certain.next() && close_to(certain.confidence(), 1.0) &&
                              certain.values().size() == 1 && certain.values()[0].first == 5,
                          "a certain edge has confidence 1");
        try {
            certain.supply("7", five);
            failures += check(false, "the tree rejects an unexpected node");
        } catch (const std::logic_error&) {}

        // The answer in TypeSafe's shape.
        request = parse_systemone_request(box_request("photo", find_mug), {}, images_on);
        std::vector<SystemOneAnswer> answers(2);
        answers[0].box        = SystemOneBox{.top = 0.2, .bottom = 0.6, .left = 0.1, .right = 0.35};
        answers[0].confidence = 0.8;
        answers[1].probabilities = {0.9};
        Json out = make_systemone_response_json(request, "qwen3.8-27b", answers,
                                                SystemOneUsage{.input_tokens = 900, .output_tokens = 21});
        std::vector<std::string> keys;
        for (auto field = out["answers"]["mug"].begin(); field != out["answers"]["mug"].end(); ++field) {
            keys.push_back(field.key());
        }
        std::vector<std::string> edges;
        for (auto field = out["answers"]["mug"]["box"].begin(); field != out["answers"]["mug"]["box"].end();
             ++field) {
            edges.push_back(field.key());
        }
        failures += check(keys == std::vector<std::string>{"type", "box", "confidence"} &&
                              edges == std::vector<std::string>{"top", "bottom", "left", "right"} &&
                              out["answers"]["mug"]["type"] == "box" &&
                              out["answers"]["mug"]["box"]["right"] == 0.35 &&
                              out["answers"]["mug"]["confidence"] == 0.8 &&
                              out["usage"]["output_tokens"] == 21,
                          "Box answer shape and generated tokens");
        answers[0].confidence.reset();
        out = make_systemone_response_json(request, "qwen3.8-27b", answers, {});
        failures += check(out["answers"]["mug"]["confidence"].is_null(), "an unread confidence is null");
    }

    // Decision policy: parsing, defaults, prompts, mathematics.
    {
        Json body{{"model", "jev-latest"},
                  {"state", "Customer: I was charged twice."},
                  {"questions", Json{{"dept", Json{{"type", "choice"},
                                                   {"instructions", "Which department?"},
                                                   {"criteria", Json{{"billing", "Charges and refunds"},
                                                                     {"shipping", "Delivery"},
                                                                     {"general", nullptr}}}}},
                                     {"urgent", Json{{"type", "noul"},
                                                     {"instructions", "Is it urgent?"},
                                                     {"criteria", Json{{"true", "Demands money back"},
                                                                       {"false", nullptr}}}}},
                                     {"mood", Json{{"type", "score"},
                                                   {"instructions", "How upset?"},
                                                   {"criteria", Json::array({"Calm", "Annoyed", "Hostile"})}}}}}};
        const SystemOneRequest plain = parse_systemone_request(body);
        failures += check(!plain.policy.active() &&
                              plain.policy.readout == ninfer::product::SystemOnePolicy::Readout::Single,
                          "no policy field keeps the single readout");
        ninfer::product::SystemOnePolicy defaults;
        defaults.readout          = ninfer::product::SystemOnePolicy::Readout::Averaged;
        defaults.reasoning_budget = 1024;
        const SystemOneRequest defaulted = parse_systemone_request(body, defaults);
        failures += check(defaulted.policy.readout == ninfer::product::SystemOnePolicy::Readout::Averaged &&
                              defaulted.policy.reasoning_budget == 1024,
                          "server defaults apply when policy is omitted");
        body["policy"] = Json{{"readout", "averaged"}, {"reasoning_budget", 512},
                              {"escalate_entropy", 0.5}, {"answer_weight", 0.8}};
        const SystemOneRequest explicit_policy = parse_systemone_request(body, defaults);
        failures += check(explicit_policy.policy.reasoning_budget == 512 &&
                              close_to(explicit_policy.policy.escalate_entropy, 0.5) &&
                              close_to(explicit_policy.policy.answer_weight, 0.8),
                          "explicit policy overrides the defaults");
        body["policy"] = Json{{"readout", "single"}};
        failures += check(parse_systemone_request(body, defaults).policy.readout ==
                              ninfer::product::SystemOnePolicy::Readout::Single,
                          "explicit single readout overrides an averaged default");
        for (const auto& invalid : std::vector<Json>{"averaged", Json{{"readout", "triple"}},
                                                     Json{{"reasoning_budget", -1}},
                                                     Json{{"escalate_entropy", 1.5}},
                                                     Json{{"answer_weight", "high"}},
                                                     Json{{"unknown", 1}}}) {
            body["policy"] = invalid;
            try {
                (void)parse_systemone_request(body);
                failures += check(false, "invalid policy rejected");
            } catch (const SystemOneError& error) {
                failures += check(error.status() == 400, "invalid policy is a usage error");
            }
        }
        body.erase("policy");
        const SystemOneRequest request = parse_systemone_request(body);
        const SystemOneQuestion& dept  = request.questions.at(0);
        const SystemOneQuestion& urgent = request.questions.at(1);
        const SystemOneQuestion& mood  = request.questions.at(2);
        failures += check(policy_option_count(dept) == 3 && policy_option_count(urgent) == 2 &&
                              policy_option_count(mood) == 3,
                          "policy option counts");

        const SystemOneLetterPrompt rotated = build_letter_prompt(request, dept, 1, false);
        failures += check(rotated.letters == std::vector<std::string>{"A", "B", "C"} &&
                              rotated.options == std::vector<std::size_t>{1, 2, 0},
                          "rotated letters name the next option");
        failures += check(rotated.messages.size() == 2 &&
                              rotated.messages[0].role == SystemOneTurn::Role::System &&
                              rotated.messages[0].content.is_text(
                                  "You are a decision engine. You read a state and answer one "
                                  "bounded question by choosing exactly one of the given options. "
                                  "Reply with the option letter only.") &&
                              rotated.messages[1].role == SystemOneTurn::Role::User &&
                              rotated.messages[1].content.is_text(
                                  "State:\nCustomer: I was charged twice.\n\nWhich department?"
                                  "\n\nOptions:\nA. shipping: Delivery\nB. general\n"
                                  "C. billing: Charges and refunds\n\n"
                                  "Answer with the letter of the best option."),
                          "lettered prompt renders the rotated option order");
        const SystemOneLetterPrompt framed = build_letter_prompt(request, urgent, 0, true);
        failures += check(framed.options == std::vector<std::size_t>{0, 1} &&
                              framed.messages[1].content.is_text(
                                  "Evidence:\nCustomer: I was charged twice.\n\nCriterion:\n"
                                  "Is it urgent?\n\nOptions:\nA. no: no\n"
                                  "B. yes: Demands money back\n\nSelected option token:"),
                          "framed prompt lists no then yes with criteria");
        const SystemOneLetterPrompt levels = build_letter_prompt(request, mood, 0, true);
        failures += check(text_of(levels.messages[1].content)
                                  .find("Options (levels ordered lowest to highest):\nA. 0: Calm\n") !=
                              std::string::npos,
                          "framed score prompt orders levels");
        failures += check(text_of(build_letter_prompt(request, mood, 0, false).messages[1].content)
                                  .find("How upset?\n\nLevels, lowest to highest:\nA. 0: Calm") !=
                              std::string::npos,
                          "lettered score prompt names the level scale");

        const std::vector<double> swapped = native_to_option_order(urgent, {0.8, 0.2});
        failures += check(close_to(swapped[0], 0.2) && close_to(swapped[1], 0.8),
                          "noul native order Yes, No becomes no, yes");
        failures += check(close_to(normalized_entropy({0.5, 0.5}), 1.0) &&
                              close_to(normalized_entropy({1.0, 0.0, 0.0}), 0.0) &&
                              close_to(normalized_entropy({1.0}), 0.0),
                          "normalized entropy");
        const std::vector<double> mean = average_distributions({{0.2, 0.8}, {0.6, 0.4}});
        failures += check(close_to(mean[0], 0.4) && close_to(mean[1], 0.6), "distribution average");
        const std::vector<std::string> letters{"A", "B", "C"};
        failures += check(parse_letter_answer(" B.\n", letters) == std::optional<std::size_t>{1} &&
                              parse_letter_answer("C)", letters) == std::optional<std::size_t>{2} &&
                              !parse_letter_answer("D", letters) &&
                              !parse_letter_answer("A B", letters) &&
                              !parse_letter_answer("", letters),
                          "letter answers parse strictly");
    }

    // 1Q state publish & mid-prompt prefix split gating (read_only, unkeyed 1Q text-only never
    // publishes, images, cache key, multi-Q).
    {
        const Json single_q = Json{
            {"state", "short state"},
            {"model", "jev-latest"},
            {"questions", Json{{"q1", Json{{"type", "noul"}, {"instructions", "Yes?"}}}}}};
        const SystemOneRequest req_1q = parse_systemone_request(single_q);
        failures += check(!should_publish_systemone_state(req_1q, false) &&
                              !should_publish_systemone_state(req_1q, true),
                          "1Q unkeyed text-only state never publishes");
        failures += check(!should_split_systemone_state_prefix(req_1q, false) &&
                              !should_split_systemone_state_prefix(req_1q, true),
                          "unkeyed text-only 1Q never sets mid-prompt state cache_breakpoint");

        httplib::Request keyed_http;
        keyed_http.body = single_q.dump();
        keyed_http.set_header(kSystemOnePromptCacheKeyHeader, "tenant-a:doc-42");
        const SystemOneHttpInput keyed_in = read_systemone_input(keyed_http);
        const SystemOneRequest keyed_req =
            parse_systemone_request(parse_systemone_body(keyed_in.body), {}, keyed_in.transport);
        failures += check(keyed_req.prompt_cache_key == "tenant-a:doc-42" &&
                              should_publish_systemone_state(keyed_req, false) &&
                              !should_publish_systemone_state(keyed_req, true) &&
                              should_split_systemone_state_prefix(keyed_req, false) &&
                              !should_split_systemone_state_prefix(keyed_req, true),
                          "1Q with X-Prompt-Cache-Key header publishes and splits unless read_only");

        const Json two_q = Json{
            {"state", "short"},
            {"model", "jev-latest"},
            {"questions", Json{{"q1", Json{{"type", "noul"}, {"instructions", "A?"}}},
                               {"q2", Json{{"type", "noul"}, {"instructions", "B?"}}}}}};
        const SystemOneRequest req_2q = parse_systemone_request(two_q);
        failures += check(should_publish_systemone_state(req_2q, false) &&
                              !should_publish_systemone_state(req_2q, true) &&
                              should_split_systemone_state_prefix(req_2q, false) &&
                              !should_split_systemone_state_prefix(req_2q, true),
                          "multi-Q always publishes and splits unless read_only");

        const std::string png_bytes(std::string("\x89PNG\r\n\x1a\n", 8) + std::string(4, '\0'));
        const SystemOneTransport images_on{.images_enabled = true};
        const SystemOneRequest req_img = parse_systemone_request(
            Json{{"state", "img-ref"},
                 {"model", "jev-latest"},
                 {"assets",
                  Json{{"img-ref", Json{{"format", "png"}, {"data_base64", encode64(png_bytes)}}}}},
                 {"questions", Json{{"q1", Json{{"type", "noul"}, {"instructions", "Cat?"}}}}}},
            {}, images_on);
        failures += check(should_publish_systemone_state(req_img, false) &&
                              !should_publish_systemone_state(req_img, true) &&
                              should_split_systemone_state_prefix(req_img, false) &&
                              !should_split_systemone_state_prefix(req_img, true),
                          "1Q with image publishes and splits unless read_only");
    }

    // Box cross-edge BFS wave planner: determinism, exact equivalence to serial 4-edge tree,
    // wave depth bound, and exact shared budget enforcement.
    {
        auto oracle = [](std::size_t edge, const std::string& node) -> SystemOneDigits {
            SystemOneDigits d{};
            if (edge == 0) {
                // Greedy "0" with off-greedy "1" -> "12"
                if (node.empty()) { d[0] = 0.70; d[1] = 0.25; d[2] = 0.005; }
                else if (node == "1") { d[2] = 0.60; d[3] = 0.10; }
                else if (node == "12") { d[0] = 0.20; }
                else if (node == "13") { d[5] = 0.10; }
            } else if (edge == 1) {
                // Greedy "100" expanding at depth 3 to "1000" + off-greedy "9" -> "99"
                if (node.empty()) { d[1] = 0.80; d[9] = 0.18; }
                else if (node == "1") { d[0] = 0.85; d[1] = 0.10; }
                else if (node == "10") { d[0] = 0.90; d[1] = 0.05; }
                else if (node == "100") { d[0] = 0.35; }
                else if (node == "9") { d[9] = 0.70; d[8] = 0.20; }
                else if (node == "99") { d[5] = 0.50; }
                else if (node == "11") { d[0] = 0.25; }
                else if (node == "98") { d[0] = 0.10; }
            } else if (edge == 2) {
                // Greedy "47" with sibling 1-digit and 2-digit branches
                if (node.empty()) { d[4] = 0.65; d[5] = 0.30; }
                else if (node == "4") { d[7] = 0.60; d[8] = 0.30; }
                else if (node == "47") { d[0] = 0.15; }
                else if (node == "48") { d[1] = 0.20; }
                else if (node == "5") { d[0] = 0.50; d[1] = 0.40; }
                else if (node == "50") { d[2] = 0.30; }
                else if (node == "51") { d[3] = 0.20; }
            } else {
                // Greedy "385" with off-greedy "37" and "4"
                if (node.empty()) { d[3] = 0.85; d[4] = 0.12; }
                else if (node == "3") { d[8] = 0.70; d[7] = 0.25; }
                else if (node == "38") { d[5] = 0.80; d[6] = 0.15; }
                else if (node == "37") { d[9] = 0.50; }
                else if (node == "4") { d[0] = 0.60; }
                else if (node == "40") { d[0] = 0.20; }
            }
            return d;
        };

        SystemOneBoxPath path;
        path.edges = {"0", "100", "47", "385"};
        for (std::size_t e = 0; e < 4; ++e) {
            for (std::size_t k = 0; k <= path.edges[e].size(); ++k) {
                path.path[e].push_back(oracle(e, path.edges[e].substr(0, k)));
            }
        }

        // Serial reference: per-edge SystemOneEdgeTree using next()/supply().
        double ref_conf          = 1.0;
        std::size_t ref_reads    = 0;
        for (std::size_t e = 0; e < 4; ++e) {
            SystemOneEdgeTree tree(kBoxTreePrune);
            while (const auto node = tree.next()) {
                const bool on_greedy =
                    node->size() <= path.edges[e].size() &&
                    path.edges[e].compare(0, node->size(), *node) == 0;
                if (!on_greedy) { ++ref_reads; }
                tree.supply(*node, oracle(e, *node));
            }
            ref_conf = std::min(ref_conf, tree.confidence());
        }

        // Batched cross-edge planner with exact budget.
        std::size_t reads_left = ref_reads;
        SystemOneBoxConfidencePlanner planner(kBoxAnswerHead, path, kBoxTreePrune);
        std::size_t waves         = 0;
        bool deterministic_order  = true;
        while (true) {
            const std::vector<SystemOneBoxRead> wave = planner.next_wave(reads_left);
            if (wave.empty()) { break; }
            ++waves;
            for (std::size_t i = 1; i < wave.size(); ++i) {
                if (wave[i].edge < wave[i - 1].edge) { deterministic_order = false; }
            }
            std::vector<SystemOneDigits> dists;
            dists.reserve(wave.size());
            for (const SystemOneBoxRead& r : wave) { dists.push_back(oracle(r.edge, r.node)); }
            planner.supply_wave(dists);
        }
        failures += check(deterministic_order && waves <= 3 && planner.done() &&
                              !planner.budget_exhausted() && reads_left == 0 &&
                              planner.confidence().has_value() &&
                              std::fabs(*planner.confidence() - ref_conf) < 1e-12,
                          "Box BFS wave planner matches serial tree exactly within <=3 waves");

        // Tight budget (ref_reads - 1) must zero reads_left and return nullopt confidence.
        std::size_t short_budget = ref_reads - 1;
        SystemOneBoxConfidencePlanner tight(kBoxAnswerHead, path, kBoxTreePrune);
        while (true) {
            const std::vector<SystemOneBoxRead> wave = tight.next_wave(short_budget);
            if (wave.empty()) { break; }
            std::vector<SystemOneDigits> dists;
            dists.reserve(wave.size());
            for (const SystemOneBoxRead& r : wave) { dists.push_back(oracle(r.edge, r.node)); }
            tight.supply_wave(dists);
        }
        failures += check(tight.budget_exhausted() && short_budget == 0 && !tight.confidence(),
                          "Box BFS planner returns nullopt and zeros budget when exhausted");

        // Normal 4-edge box without "100" completes in <= 2 waves.
        SystemOneBoxPath path2 = path;
        path2.edges[1]         = "250";
        path2.path[1]          = {oracle(3, ""), oracle(3, "3"), oracle(3, "38"), oracle(3, "385")};
        std::size_t b2         = kMaximumBoxReads;
        SystemOneBoxConfidencePlanner planner2(kBoxAnswerHead, path2, kBoxTreePrune);
        std::size_t waves2 = 0;
        while (true) {
            const auto wave = planner2.next_wave(b2);
            if (wave.empty()) { break; }
            ++waves2;
            std::vector<SystemOneDigits> dists;
            for (const auto& r : wave) {
                dists.push_back(oracle(r.edge == 1 ? 3 : r.edge, r.node));
            }
            planner2.supply_wave(dists);
        }
        failures += check(waves2 <= 2 && planner2.done() && planner2.confidence().has_value(),
                          "standard 4-edge Box finishes confidence tree in <=2 waves");
    }

    // Direct GenerationRequest lowering & zero-token-change Framed/Letter prefix breakpoints.
    {
        const std::string png_bytes(std::string("\x89PNG\r\n\x1a\n", 8) + std::string(8, '\x7f'));
        const SystemOneTransport images_on{.images_enabled = true};
        const Json body{
            {"state", "Before img-1"},
            {"model", "jev-latest"},
            {"assets",
             Json{{"img-1", Json{{"format", "png"}, {"data_base64", encode64(png_bytes)}}}}},
            {"questions",
             Json{{"q1", Json{{"type", "choice"},
                              {"instructions", "Pick one."},
                              {"criteria", Json{{"left", "Go left"}, {"right", "Go right"}}}}}}}};
        const SystemOneRequest req_mm = parse_systemone_request(body, {}, images_on);

        for (const bool framed : {false, true}) {
            const SystemOneLetterPrompt lp =
                build_letter_prompt(req_mm, req_mm.questions[0], framed ? 0 : 1, framed);
            SystemOneBranchOptions pub_opts;
            pub_opts.publish              = true;
            pub_opts.candidates           = {10, 11};
            pub_opts.allow_packed_prefill = true;
            const GenerationRequest gen_pub =
                build_systemone_generation_request(lp.messages, req_mm.images, pub_opts);

            SystemOneBranchOptions ro_opts = pub_opts;
            ro_opts.publish                = false;
            const GenerationRequest gen_ro =
                build_systemone_generation_request(lp.messages, req_mm.images, ro_opts);

            auto flatten_text = [](const ChatTurn& t) {
                std::string out;
                for (const ContentPart& p : t.content) {
                    if (p.kind == ContentKind::Text) { out += p.text; }
                }
                return out;
            };
            auto image_bytes = [](const ChatTurn& t) {
                std::vector<std::vector<std::uint8_t>> imgs;
                for (const ContentPart& p : t.content) {
                    if (p.kind == ContentKind::Image) { imgs.push_back(p.source.bytes); }
                }
                return imgs;
            };
            std::size_t bp_count = 0;
            std::string before_bp;
            for (const ContentPart& p : gen_pub.messages[1].content) {
                if (p.kind == ContentKind::Text) { before_bp += p.text; }
                if (p.cache_boundary_after) {
                    ++bp_count;
                    break;
                }
            }
            const std::string expected_prefix = framed ? "Evidence:\nBefore \n\n" : "State:\nBefore \n\n";
            const std::vector<std::uint8_t> expected_raw(png_bytes.begin(), png_bytes.end());
            failures += check(
                !gen_pub.prompt_cache_read_only && !gen_pub.allow_engine_automatic_shared_prefixes &&
                    gen_ro.prompt_cache_read_only && gen_ro.allow_engine_automatic_shared_prefixes &&
                    gen_pub.allow_packed_prefill && bp_count == 1 && before_bp == expected_prefix &&
                    flatten_text(gen_pub.messages[1]) == flatten_text(gen_ro.messages[1]) &&
                    image_bytes(gen_pub.messages[1]) ==
                        std::vector<std::vector<std::uint8_t>>{expected_raw} &&
                    image_bytes(gen_pub.messages[1]) == image_bytes(gen_ro.messages[1]) &&
                    gen_pub.messages[1].content[1].source.kind ==
                        ninfer::product::media_acquire::SourceKind::Bytes &&
                    gen_pub.messages[1].content[1].source.media_type == "image/png",
                framed ? "Framed multimodal breakpoint preserves exact bytes and uses SourceKind::Bytes"
                       : "Letter multimodal breakpoint preserves exact bytes and uses SourceKind::Bytes");
        }

        // Pure text-only Framed/Letter split preserves exact concatenated text with 1 boundary.
        const SystemOneRequest req_txt = parse_systemone_request(
            Json{{"state", "Plain text state."},
                 {"model", "jev-latest"},
                 {"questions",
                  Json{{"q1", Json{{"type", "noul"}, {"instructions", "Valid?"}}}}}});
        const SystemOneLetterPrompt framed_txt = build_letter_prompt(req_txt, req_txt.questions[0], 0, true);
        const GenerationRequest pub_txt = build_systemone_generation_request(
            framed_txt.messages, req_txt.images, SystemOneBranchOptions{.publish = true});
        const GenerationRequest ro_txt = build_systemone_generation_request(
            framed_txt.messages, req_txt.images, SystemOneBranchOptions{.publish = false});
        failures += check(pub_txt.messages[1].content.size() == 2 &&
                              pub_txt.messages[1].content[0].text == "Evidence:\nPlain text state.\n\n" &&
                              pub_txt.messages[1].content[0].cache_boundary_after.has_value() &&
                              pub_txt.messages[1].content[0].cache_boundary_after->evidence ==
                                  ninfer::SharedCandidateEvidence::ExplicitBoundary &&
                              !pub_txt.messages[1].content[1].cache_boundary_after.has_value() &&
                              ro_txt.messages[1].content.size() == 1 &&
                              pub_txt.messages[1].content[0].text + pub_txt.messages[1].content[1].text ==
                                  ro_txt.messages[1].content[0].text,
                          "text-only Framed breakpoint splits after state with zero byte change");

        // Unkeyed SystemOne multi-Q publication downgrades state cache boundary evidence from
        // ExplicitBoundary to RequestedAutomatic so one-shot bursts keep Wave-1/Wave-2 intra-request
        // reuse without claiming explicit eviction protection over shared chat checkpoints.
        const GenerationRequest unkeyed_framed = build_systemone_generation_request(
            framed_txt.messages, req_txt.images,
            SystemOneBranchOptions{.publish = true, .explicit_cache_hint = false});
        SystemOneMessages native_msgs = build_systemone_messages(req_txt);
        native_msgs.back().cache_breakpoint = true;
        native_msgs.push_back(SystemOneTurn{.role    = SystemOneTurn::Role::User,
                                            .content = build_question_prompt(req_txt.questions[0])});
        const GenerationRequest keyed_native = build_systemone_generation_request(
            native_msgs, req_txt.images,
            SystemOneBranchOptions{.publish = true, .explicit_cache_hint = true});
        const GenerationRequest unkeyed_native = build_systemone_generation_request(
            native_msgs, req_txt.images,
            SystemOneBranchOptions{.publish = true, .explicit_cache_hint = false});
        failures += check(
            unkeyed_framed.messages[1].content[0].cache_boundary_after.has_value() &&
                unkeyed_framed.messages[1].content[0].cache_boundary_after->evidence ==
                    ninfer::SharedCandidateEvidence::RequestedAutomatic &&
                keyed_native.messages[0].content.back().cache_boundary_after.has_value() &&
                keyed_native.messages[0].content.back().cache_boundary_after->evidence ==
                    ninfer::SharedCandidateEvidence::ExplicitBoundary &&
                unkeyed_native.messages[0].content.back().cache_boundary_after.has_value() &&
                unkeyed_native.messages[0].content.back().cache_boundary_after->evidence ==
                    ninfer::SharedCandidateEvidence::RequestedAutomatic,
            "explicit_cache_hint controls ExplicitBoundary vs RequestedAutomatic on System One state markers");
    }

    // Non-blocking BranchFanoutLimiter & ordered run_branch_wave: deadlock-freedom under 24
    // concurrent callers, saturated W=1 fallback, strict caller-thread ascending submission order
    // before concurrent wait, transient extra-worker 429 ordered wave continuation, and
    // deterministic lowest-index error propagation with clean cancellation drain.
    {
        BranchFanoutLimiter limiter(8, 24);
        failures += check(limiter.try_acquire_extra(7, 8).width() == 1 &&
                              limiter.try_acquire_extra(7, 24).width() == 1 &&
                              limiter.reserved_extra() == 0,
                          "saturated limiter falls back cleanly to W=1 serial");

        std::atomic<std::size_t> peak_extra{0};
        std::atomic<std::size_t> completed_items{0};
        std::atomic<bool> order_ok{true};
        std::vector<std::thread> callers;
        callers.reserve(24);
        auto never_429 = [](const std::exception_ptr&) { return false; };
        for (int c = 0; c < 24; ++c) {
            callers.emplace_back([&] {
                const auto caller_tid = std::this_thread::get_id();
                auto lease            = limiter.try_acquire_extra(7, 2);
                const std::size_t cur = limiter.reserved_extra();
                std::size_t prev      = peak_extra.load(std::memory_order_relaxed);
                while (cur > prev && !peak_extra.compare_exchange_weak(prev, cur)) {}
                std::vector<int> seen(10, 0);
                std::vector<std::size_t> submit_order;
                run_branch_wave(
                    seen.size(), lease.width(),
                    [&](std::size_t idx, bool, const std::atomic<bool>&) {
                        if (std::this_thread::get_id() != caller_tid) {
                            order_ok.store(false, std::memory_order_relaxed);
                        }
                        submit_order.push_back(idx);
                    },
                    [&](std::size_t idx, bool, const std::atomic<bool>&) {
                        seen[idx] += 1;
                        completed_items.fetch_add(1, std::memory_order_relaxed);
                    },
                    never_429);
                if (submit_order.size() != seen.size()) {
                    order_ok.store(false, std::memory_order_relaxed);
                } else {
                    for (std::size_t i = 0; i < seen.size(); ++i) {
                        if (submit_order[i] != i || seen[i] != 1) {
                            order_ok.store(false, std::memory_order_relaxed);
                        }
                    }
                }
            });
        }
        for (auto& t : callers) { t.join(); }
        failures += check(completed_items.load() == 240 && peak_extra.load() <= 7 &&
                              limiter.reserved_extra() == 0 && order_ok.load(),
                          "24-thread ordered fan-out stress completes deadlock-free in index order");

        // Prepare completes for the whole chunk before submit_one runs, and transient extra-worker
        // 429 drains already-submitted items before continuing in strict index order while
        // re-preparing only the index that threw 429 (not later already-prepared items).
        auto is_429 = [](const std::exception_ptr& err) {
            try {
                if (err) { std::rethrow_exception(err); }
            } catch (const ApiException& ex) { return ex.error().status == 429; } catch (...) {
                return false;
            }
            return false;
        };
        const auto caller_tid = std::this_thread::get_id();
        std::vector<int> prep_count(8, 0);
        std::vector<int> waited(8, 0);
        std::vector<std::size_t> submitted_seq;
        bool submit_on_caller = true;
        bool prep_before_sub  = true;
        run_branch_wave(
            8, 4,
            [&](std::size_t idx, const std::atomic<bool>&) { prep_count[idx] += 1; },
            [&](std::size_t idx, bool is_extra, const std::atomic<bool>&) {
                if (std::this_thread::get_id() != caller_tid) { submit_on_caller = false; }
                if (prep_count[idx] == 0) { prep_before_sub = false; }
                if (is_extra && (idx == 2 || idx == 5)) {
                    throw ApiException(ApiError{.status = 429, .message = "busy"});
                }
                submitted_seq.push_back(idx);
            },
            [&](std::size_t idx, bool, const std::atomic<bool>&) { waited[idx] += 1; },
            is_429);
        const std::vector<std::size_t> expected_seq{0, 1, 2, 3, 4, 5, 6, 7};
        bool all_waited_once = true;
        for (int v : waited) { all_waited_once = all_waited_once && v == 1; }
        failures += check(submit_on_caller && prep_before_sub && all_waited_once &&
                              submitted_seq == expected_seq && prep_count[2] == 2 &&
                              prep_count[3] == 1 && prep_count[5] == 2 && prep_count[6] == 1,
                          "ordered wave retries extra-worker 429 in order and preserves prepared peers");

        // Non-429 submit error cancels and drains already-submitted items without overwriting the
        // submit error.
        std::vector<int> drained(4, 0);
        std::atomic<bool> drained_with_abort{true};
        std::string submit_caught;
        try {
            run_branch_wave(
                4, 4,
                [&](std::size_t idx, bool, const std::atomic<bool>&) {
                    if (idx == 2) { throw std::runtime_error("submit-err-2"); }
                },
                [&](std::size_t idx, bool, const std::atomic<bool>& aborted) {
                    drained[idx] += 1;
                    if (!aborted.load(std::memory_order_acquire)) {
                        drained_with_abort.store(false, std::memory_order_relaxed);
                    }
                    throw std::runtime_error("cancelled-" + std::to_string(idx));
                },
                is_429);
        } catch (const std::runtime_error& ex) { submit_caught = ex.what(); }
        failures += check(submit_caught == "submit-err-2" && drained[0] == 1 && drained[1] == 1 &&
                              drained[2] == 0 && drained[3] == 0 && drained_with_abort.load(),
                          "submit error drains earlier submitted items with abort and rethrows root cause");

        // Deterministic lowest-index error propagation during concurrent wait.
        std::string caught;
        try {
            run_branch_wave(
                6, 4,
                [&](std::size_t, bool, const std::atomic<bool>&) {},
                [&](std::size_t idx, bool, const std::atomic<bool>&) {
                    if (idx == 1) { throw std::runtime_error("err-1"); }
                    if (idx == 3) { throw std::runtime_error("err-3"); }
                },
                is_429);
        } catch (const std::runtime_error& ex) { caught = ex.what(); }
        failures += check(caught == "err-1", "run_branch_wave propagates lowest-index wait error");
    }

    // Multi-branch parent_outcome telemetry accounting invariants and cancellation handling.
    {
        const auto make_branch_outcome = [](int prompt_tokens, std::uint32_t reused,
                                            std::uint32_t computed,
                                            ninfer::FinishReason reason =
                                                ninfer::FinishReason::OutputLimit,
                                            std::uint64_t engine_id = 1,
                                            std::optional<double> first_token = 0.01) {
            GenerationOutcome o;
            o.prompt_tokens                 = prompt_tokens;
            o.completion_tokens             = reason == ninfer::FinishReason::Cancelled ? 0 : 1;
            o.finish_reason                 = reason;
            o.service_prepare_seconds       = 0.002;
            o.stats.engine_request_id       = engine_id;
            o.stats.reused_prompt_tokens    = reused;
            o.stats.computed_prefill_tokens = computed;
            o.stats.prefix_reuse_path =
                reused > 0 ? ninfer::PrefixReusePath::Checkpoint : ninfer::PrefixReusePath::Root;
            o.stats.timings.first_token_seconds = first_token;
            o.stats.timings.prefill_seconds     = 0.005;
            o.stats.timings.decode_seconds      = 0.001;
            return o;
        };

        // 1) Warm shared state across 10 branches (BentoKit production pattern):
        //    branch 0 hits 2489 cached tokens + computes 7; 9 sibling branches hit 2489 + compute
        //    6..7 tokens each. Dedup prompt = 2553, hit = 2489 (<= prompt), computed = 64,
        //    reused + computed == prompt_tokens, path == Checkpoint.
        SystemOneOutcomeAccumulator warm;
        std::int64_t warm_billed = 0;
        const std::array<std::uint32_t, 10> warm_fresh{7, 7, 7, 7, 6, 6, 6, 6, 6, 6};
        for (std::size_t k = 0; k < warm_fresh.size(); ++k) {
            const auto o = make_branch_outcome(static_cast<int>(2489 + warm_fresh[k]), 2489,
                                               warm_fresh[k], ninfer::FinishReason::OutputLimit,
                                               100 + k, 0.010 + 0.001 * static_cast<double>(k));
            warm.record(o, k == 0);
            warm_billed +=
                systemone_billed_input_tokens(o.prompt_tokens, o.stats.reused_prompt_tokens, k == 0);
        }
        const GenerationOutcome warm_final = warm.finalize(0.08);
        failures += check(
            warm_billed == 2553 && warm_final.prompt_tokens == 2553 &&
                warm_final.stats.reused_prompt_tokens == 2489 &&
                warm_final.stats.computed_prefill_tokens == 64 &&
                warm_final.stats.reused_prompt_tokens <=
                    static_cast<std::uint32_t>(warm_final.prompt_tokens) &&
                warm_final.stats.reused_prompt_tokens + warm_final.stats.computed_prefill_tokens ==
                    static_cast<std::uint32_t>(warm_final.prompt_tokens) &&
                warm_final.stats.prefix_reuse_path == ninfer::PrefixReusePath::Checkpoint &&
                warm_final.completion_tokens == 10 && warm_final.stats.engine_request_id == 100,
            "warm multi-branch System One keeps hit <= prompt, hit + computed == prompt, and matches billed input_tokens");

        // 2) Cold shared state across 3 branches (BentoKit production pattern):
        //    branch 0 computes full 1210 tokens from root and publishes state; branches 1 & 2
        //    hit branch 0's intra-request state checkpoint (725 + 724) and compute 20 + 23.
        //    Dedup prompt = 1253, inter-request hit = 0, computed = 1253, path == Root.
        SystemOneOutcomeAccumulator cold;
        const auto cold0 = make_branch_outcome(1210, 0, 1210, ninfer::FinishReason::OutputLimit, 200);
        const auto cold1 = make_branch_outcome(745, 725, 20, ninfer::FinishReason::OutputLimit, 201);
        const auto cold2 = make_branch_outcome(747, 724, 23, ninfer::FinishReason::OutputLimit, 202);
        cold.record(cold0, true);
        cold.record(cold1, false);
        cold.record(cold2, false);
        const std::int64_t cold_billed =
            systemone_billed_input_tokens(cold0.prompt_tokens, cold0.stats.reused_prompt_tokens, true) +
            systemone_billed_input_tokens(cold1.prompt_tokens, cold1.stats.reused_prompt_tokens, false) +
            systemone_billed_input_tokens(cold2.prompt_tokens, cold2.stats.reused_prompt_tokens, false);
        const GenerationOutcome cold_final = cold.finalize(0.12);
        failures += check(
            cold_billed == 1253 && cold_final.prompt_tokens == 1253 &&
                cold_final.stats.reused_prompt_tokens == 0 &&
                cold_final.stats.computed_prefill_tokens == 1253 &&
                cold_final.stats.prefix_reuse_path == ninfer::PrefixReusePath::Root,
            "cold multi-branch System One reports 0 inter-request cache hits and root reuse path");

        // 3) Policy Averaged out-of-order Wave 0 completion: non-primary branches finish before
        //    primary; result must be deterministic and identical to in-order recording.
        const auto pol_native =
            make_branch_outcome(1050, 1000, 50, ninfer::FinishReason::OutputLimit, 300, 0.015);
        const auto pol_letter =
            make_branch_outcome(1040, 1000, 40, ninfer::FinishReason::OutputLimit, 301, 0.012);
        const auto pol_framed =
            make_branch_outcome(1060, 0, 1060, ninfer::FinishReason::OutputLimit, 302, 0.020);
        SystemOneOutcomeAccumulator in_order;
        in_order.record(pol_native, true);
        in_order.record(pol_letter, false);
        in_order.record(pol_framed, false);
        SystemOneOutcomeAccumulator out_of_order;
        out_of_order.record(pol_framed, false);
        out_of_order.record(pol_letter, false);
        out_of_order.record(pol_native, true);
        const GenerationOutcome pol_a = in_order.finalize(0.05);
        const GenerationOutcome pol_b = out_of_order.finalize(0.05);
        failures += check(
            pol_a.prompt_tokens == 2150 && pol_a.stats.reused_prompt_tokens == 1000 &&
                pol_a.stats.computed_prefill_tokens == 1150 &&
                pol_a.stats.prefix_reuse_path == ninfer::PrefixReusePath::Checkpoint &&
                pol_b.prompt_tokens == pol_a.prompt_tokens &&
                pol_b.stats.reused_prompt_tokens == pol_a.stats.reused_prompt_tokens &&
                pol_b.stats.computed_prefill_tokens == pol_a.stats.computed_prefill_tokens &&
                pol_b.stats.prefix_reuse_path == pol_a.stats.prefix_reuse_path &&
                pol_b.stats.engine_request_id == 300 &&
                pol_b.stats.timings.first_token_seconds == std::optional<double>(0.012),
            "out-of-order Wave 0 completion produces deterministic primary accounting and earliest TTFT");

        // 4) Mid-prefill cancellation: partial prefill must not fabricate cache hits, and any
        //    cancelled branch marks the coalesced outcome Cancelled.
        SystemOneOutcomeAccumulator partial_cancel;
        partial_cancel.record(
            make_branch_outcome(1000, 500, 120, ninfer::FinishReason::Cancelled, 400, std::nullopt),
            true);
        partial_cancel.record(
            make_branch_outcome(1000, 500, 0, ninfer::FinishReason::Cancelled, 401, std::nullopt),
            false);
        const GenerationOutcome partial_final = partial_cancel.finalize(0.03);
        failures += check(
            partial_cancel.any_cancelled() &&
                partial_final.finish_reason == ninfer::FinishReason::Cancelled &&
                partial_final.prompt_tokens == 1500 &&
                partial_final.stats.reused_prompt_tokens == 500 &&
                partial_final.stats.computed_prefill_tokens == 120 &&
                partial_final.stats.reused_prompt_tokens +
                        partial_final.stats.computed_prefill_tokens <=
                    static_cast<std::uint32_t>(partial_final.prompt_tokens) &&
                !partial_final.stats.timings.first_token_seconds.has_value(),
            "mid-prefill cancelled branches preserve actual work and stay <= prompt_tokens");

        // Later branch cancellation after primary succeeded still settles as Cancelled.
        SystemOneOutcomeAccumulator late_cancel;
        late_cancel.record(make_branch_outcome(1000, 900, 100, ninfer::FinishReason::OutputLimit, 410),
                           true);
        late_cancel.record(
            make_branch_outcome(1010, 900, 4, ninfer::FinishReason::Cancelled, 411, std::nullopt),
            false);
        const GenerationOutcome late_final = late_cancel.finalize(0.04);
        failures += check(late_final.finish_reason == ninfer::FinishReason::Cancelled &&
                              late_final.stats.reused_prompt_tokens == 900 &&
                              late_final.stats.computed_prefill_tokens == 104,
                          "late branch cancellation marks parent outcome Cancelled");

        // Wave 0 non-primary branch only (e.g. short Averaged+reasoning_budget Choice where
        // Letter publishes in Wave 0 and cancels before primary Native runs in Wave 1): preserves
        // the first recorded branch's cached prefix in both prompt_tokens and reused_prompt_tokens.
        SystemOneOutcomeAccumulator no_primary;
        no_primary.record(
            make_branch_outcome(1040, 1000, 40, ninfer::FinishReason::OutputLimit, 420, 0.01),
            false);
        const GenerationOutcome no_primary_single = no_primary.finalize(0.03, true);
        failures += check(
            no_primary_single.finish_reason == ninfer::FinishReason::Cancelled &&
                no_primary_single.prompt_tokens == 1040 &&
                no_primary_single.stats.reused_prompt_tokens == 1000 &&
                no_primary_single.stats.computed_prefill_tokens == 40 &&
                no_primary_single.stats.prefix_reuse_path == ninfer::PrefixReusePath::Checkpoint,
            "cancellation before primary branch preserves Wave 0 branch cached prefix");
        no_primary.record(
            make_branch_outcome(1060, 1000, 60, ninfer::FinishReason::Cancelled, 421, std::nullopt),
            false);
        const GenerationOutcome no_primary_multi = no_primary.finalize(0.04, true);
        failures += check(
            no_primary_multi.prompt_tokens == 1100 &&
                no_primary_multi.stats.reused_prompt_tokens == 1000 &&
                no_primary_multi.stats.computed_prefill_tokens == 100 &&
                no_primary_multi.stats.reused_prompt_tokens +
                        no_primary_multi.stats.computed_prefill_tokens ==
                    static_cast<std::uint32_t>(no_primary_multi.prompt_tokens) &&
                no_primary_multi.stats.prefix_reuse_path == ninfer::PrefixReusePath::Checkpoint,
            "multiple non-primary branches before primary still satisfy reused + computed == prompt");

        // 4b) Wall-clock merged prefill/decode/vision intervals: 4 overlapping concurrent Wave-1
        //     branches must not sum overlapping prefill durations (which previously under-reported
        //     System One prefill tok/s by ~4x), while disjoint multi-wave spans sum cleanly.
        {
            const auto make_timed_branch = [&](int prompt, std::uint32_t reused,
                                               std::uint32_t computed, double prefill_s,
                                               double queue_s, std::uint64_t units,
                                               double boundary_s, std::uint64_t d2h_bytes) {
                GenerationOutcome o = make_branch_outcome(prompt, reused, computed,
                                                          ninfer::FinishReason::OutputLimit, 500);
                o.stats.timings.prefill_seconds                      = prefill_s;
                o.stats.engine_timing.queue_wait_seconds             = queue_s;
                o.stats.engine_timing.prefill_units                  = units;
                o.stats.engine_timing.engine_boundary_exposed_seconds = boundary_s;
                o.stats.scheduling.device_to_host_bytes              = d2h_bytes;
                return o;
            };

            SystemOneOutcomeAccumulator concurrent_wave;
            for (int k = 0; k < 4; ++k) {
                const auto o = make_timed_branch(2000, 1500, 500, 0.040, 0.005, 1, 0.003 + k * 0.001,
                                                 1024);
                concurrent_wave.record(
                    o, k == 0, SystemOneOutcomeAccumulator::BranchWindow{0.010, 0.055}, false);
            }
            const GenerationOutcome cw_final = concurrent_wave.finalize(0.060);
            failures += check(
                near(cw_final.stats.timings.prefill_seconds, 0.040, 1e-6) &&
                    near(cw_final.stats.engine_timing.queue_wait_seconds, 0.005, 1e-6) &&
                    near(cw_final.stats.engine_timing.engine_boundary_exposed_seconds, 0.006, 1e-6) &&
                    cw_final.stats.engine_timing.prefill_units == 4 &&
                    cw_final.stats.scheduling.device_to_host_bytes == 4096 &&
                    concurrent_wave.intra_request_reused_tokens() == 4500 &&
                    concurrent_wave.raw_prompt_tokens() == 8000,
                "concurrent overlapping System One branches merge prefill wall-clock interval and aggregate engine timing");

            // Multi-wave (Wave 0 [0.000, 0.050] p=0.045 + Wave 1 [0.052, 0.070] x4 p=0.015):
            // merged prefill wall-clock must be 0.045 + 0.015 = 0.060, independent of record order.
            const auto w0 = make_timed_branch(1200, 0, 1200, 0.045, 0.002, 1, 0.004, 0);
            const auto w1 = make_timed_branch(1220, 1180, 40, 0.015, 0.001, 1, 0.002, 0);
            SystemOneOutcomeAccumulator mw_a, mw_b;
            mw_a.record(w0, true, SystemOneOutcomeAccumulator::BranchWindow{0.000, 0.050}, false);
            for (int k = 0; k < 4; ++k) {
                mw_a.record(w1, false, SystemOneOutcomeAccumulator::BranchWindow{0.052, 0.070},
                            false);
            }
            for (int k = 0; k < 4; ++k) {
                mw_b.record(w1, false, SystemOneOutcomeAccumulator::BranchWindow{0.052, 0.070},
                            false);
            }
            mw_b.record(w0, true, SystemOneOutcomeAccumulator::BranchWindow{0.000, 0.050}, false);
            const GenerationOutcome mwa_f = mw_a.finalize(0.075);
            const GenerationOutcome mwb_f = mw_b.finalize(0.075);
            failures += check(
                near(mwa_f.stats.timings.prefill_seconds, 0.060, 1e-6) &&
                    near(mwb_f.stats.timings.prefill_seconds, 0.060, 1e-6) &&
                    mw_a.intra_request_reused_tokens() == 4720 &&
                    mw_b.intra_request_reused_tokens() == 4720,
                "multi-wave System One sums disjoint wave intervals and merges within-wave overlap deterministically");

            // Disjoint Wave-0 prompt family (is_independent_root = true): Native primary misses cold
            // (0 reused), Framed independent root hits inter-request cache (1000 reused), and a
            // Wave-1 Native follower hits Wave-0's intra-request state (1000 reused).
            const auto nat_cold = make_timed_branch(1050, 0, 1050, 0.030, 0.0, 1, 0.0, 0);
            const auto frm_warm = make_timed_branch(1060, 1000, 60, 0.005, 0.0, 1, 0.0, 0);
            const auto nat_w1   = make_timed_branch(1020, 1000, 20, 0.004, 0.0, 1, 0.0, 0);
            SystemOneOutcomeAccumulator ind_a, ind_b;
            ind_a.record(nat_cold, true, SystemOneOutcomeAccumulator::BranchWindow{0.000, 0.032}, false);
            ind_a.record(frm_warm, false, SystemOneOutcomeAccumulator::BranchWindow{0.000, 0.010}, true);
            ind_a.record(nat_w1, false, SystemOneOutcomeAccumulator::BranchWindow{0.035, 0.042}, false);
            ind_b.record(frm_warm, false, SystemOneOutcomeAccumulator::BranchWindow{0.000, 0.010}, true);
            ind_b.record(nat_w1, false, SystemOneOutcomeAccumulator::BranchWindow{0.035, 0.042}, false);
            ind_b.record(nat_cold, true, SystemOneOutcomeAccumulator::BranchWindow{0.000, 0.032}, false);
            const GenerationOutcome ia = ind_a.finalize(0.045);
            const GenerationOutcome ib = ind_b.finalize(0.045);
            failures += check(
                ia.prompt_tokens == 2130 && ia.stats.reused_prompt_tokens == 1000 &&
                    ia.stats.computed_prefill_tokens == 1130 &&
                    ia.stats.reused_prompt_tokens + ia.stats.computed_prefill_tokens ==
                        static_cast<std::uint32_t>(ia.prompt_tokens) &&
                    ia.stats.prefix_reuse_path == ninfer::PrefixReusePath::Checkpoint &&
                    ind_a.intra_request_reused_tokens() == 1000 &&
                    ib.prompt_tokens == ia.prompt_tokens &&
                    ib.stats.reused_prompt_tokens == ia.stats.reused_prompt_tokens &&
                    ib.stats.computed_prefill_tokens == ia.stats.computed_prefill_tokens &&
                    near(ia.stats.timings.prefill_seconds, 0.034, 1e-6) &&
                    near(ib.stats.timings.prefill_seconds, 0.034, 1e-6),
                "disjoint Wave-0 independent root preserves inter-request cache hits and reused + computed == prompt");

            // Unkeyed 1Q Averaged (3 disjoint family roots running concurrently in primary_wave
            // with warm inter-request cache hits, plus unkeyed escalation root): each family
            // root's inter-request hit is preserved in reused_prompt_tokens (NOT misclassified
            // as intra-request reuse), keeping reused + computed == prompt_tokens.
            SystemOneOutcomeAccumulator averaged_1q;
            // Native root (primary): 1200 prompt, 1000 warm inter-request hit, 200 computed
            averaged_1q.record(make_timed_branch(1200, 1000, 200, 0.012, 0.0, 1, 0.0, 0), true,
                               SystemOneOutcomeAccumulator::BranchWindow{0.000, 0.015}, false);
            // Letter family root (independent): 1220 prompt, 1000 warm hit, 220 computed
            averaged_1q.record(make_timed_branch(1220, 1000, 220, 0.013, 0.0, 1, 0.0, 0), false,
                               SystemOneOutcomeAccumulator::BranchWindow{0.001, 0.016}, true);
            // Framed family root (independent): 1240 prompt, 1000 warm hit, 240 computed
            averaged_1q.record(make_timed_branch(1240, 1000, 240, 0.014, 0.0, 1, 0.0, 0), false,
                               SystemOneOutcomeAccumulator::BranchWindow{0.002, 0.018}, true);
            const GenerationOutcome avg_final = averaged_1q.finalize(0.020);
            failures += check(
                avg_final.prompt_tokens == 3660 &&
                    avg_final.stats.reused_prompt_tokens == 3000 &&
                    avg_final.stats.computed_prefill_tokens == 660 &&
                    averaged_1q.intra_request_reused_tokens() == 0 &&
                    avg_final.stats.reused_prompt_tokens +
                            avg_final.stats.computed_prefill_tokens ==
                        static_cast<std::uint32_t>(avg_final.prompt_tokens) &&
                    near(avg_final.stats.timings.prefill_seconds, 0.016, 1e-6),
                "unkeyed 1Q Averaged family roots preserve warm inter-request hits and merged prefill wall time");

            // Fallback without explicit windows still clamps summed prefill_seconds to wall time.
            SystemOneOutcomeAccumulator unwindowed;
            for (int k = 0; k < 4; ++k) {
                unwindowed.record(make_timed_branch(1000, 800, 200, 0.040, 0.0, 1, 0.0, 0), k == 0);
            }
            const GenerationOutcome uw_final = unwindowed.finalize(0.050);
            failures += check(uw_final.stats.timings.prefill_seconds <= 0.050 + 1e-9,
                              "unwindowed fallback clamps prefill_seconds to request wall time");
        }

        // 5) Candidate logprob extraction: cancelled branch settles cleanly (nullopt), while a
        //    non-cancelled branch missing its distribution still throws the genuine error.
        GenerationOutcome valid_branch;
        valid_branch.finish_reason = ninfer::FinishReason::OutputLimit;
        valid_branch.token_logprobs.push_back(TokenLogprobPosition{
            .candidates = {TokenLogprobEntry{.token_id = 1, .logprob = -0.2F, .raw_logprob = -0.3F},
                           TokenLogprobEntry{.token_id = 2, .logprob = -1.5F, .raw_logprob = -1.7F}}});
        const auto valid_lp = extract_systemone_candidate_logprobs(valid_branch, 2, false);
        failures += check(valid_lp.has_value() && valid_lp->size() == 2 &&
                              std::abs((*valid_lp)[0] - (-0.3)) < 1e-6 &&
                              std::abs((*valid_lp)[1] - (-1.7)) < 1e-6,
                          "valid branch extracts expected candidate logprobs");

        GenerationOutcome cancelled_branch;
        cancelled_branch.finish_reason = ninfer::FinishReason::Cancelled;
        failures += check(!extract_systemone_candidate_logprobs(cancelled_branch, 2, false).has_value(),
                          "cancelled branch with empty token_logprobs returns nullopt without throwing");

        GenerationOutcome empty_non_cancelled;
        empty_non_cancelled.finish_reason = ninfer::FinishReason::OutputLimit;
        failures += check(!extract_systemone_candidate_logprobs(empty_non_cancelled, 2, true).has_value(),
                          "client-cancelled missing distribution returns nullopt");
        std::string missing_branch_err;
        try {
            (void)extract_systemone_candidate_logprobs(empty_non_cancelled, 2, false);
        } catch (const std::runtime_error& ex) { missing_branch_err = ex.what(); }
        failures += check(missing_branch_err == "System One branch returned no candidate distribution",
                          "non-cancelled branch missing distribution preserves genuine internal error");

        std::string wrong_count_err;
        try {
            (void)extract_systemone_candidate_logprobs(valid_branch, 3, false);
        } catch (const std::runtime_error& ex) { wrong_count_err = ex.what(); }
        failures += check(wrong_count_err == "System One branch returned no candidate distribution",
                          "non-cancelled branch with wrong candidate count preserves genuine error");

        // 6) Box read digit extraction: cancelled read settles cleanly (nullopt), while
        //    non-cancelled missing/short reads preserve genuine errors.
        GenerationOutcome valid_box_read;
        valid_box_read.finish_reason = ninfer::FinishReason::OutputLimit;
        TokenLogprobPosition box_pos;
        for (int d = 0; d < 10; ++d) {
            box_pos.candidates.push_back(
                TokenLogprobEntry{.token_id = static_cast<ninfer::TokenId>(d),
                                  .raw_logprob = d == 4 ? 0.0F : -100.0F});
        }
        valid_box_read.token_logprobs.push_back(box_pos);
        const auto box_digits = extract_systemone_box_read_digits(valid_box_read, false);
        failures += check(box_digits.has_value() && std::abs((*box_digits)[4] - 1.0) < 1e-6,
                          "valid box read extracts 10-digit distribution");

        GenerationOutcome cancelled_box_read;
        cancelled_box_read.finish_reason = ninfer::FinishReason::Cancelled;
        failures += check(!extract_systemone_box_read_digits(cancelled_box_read, false).has_value(),
                          "cancelled box read returns nullopt without throwing");

        GenerationOutcome empty_box_read;
        empty_box_read.finish_reason = ninfer::FinishReason::OutputLimit;
        failures += check(!extract_systemone_box_read_digits(empty_box_read, true).has_value(),
                          "client-cancelled empty box read returns nullopt without throwing");
        std::string missing_box_err;
        try {
            (void)extract_systemone_box_read_digits(empty_box_read, false);
        } catch (const std::runtime_error& ex) { missing_box_err = ex.what(); }
        failures += check(missing_box_err == "System One box read returned no distribution",
                          "non-cancelled box read missing distribution preserves genuine error");

        GenerationOutcome short_box_read;
        short_box_read.finish_reason = ninfer::FinishReason::OutputLimit;
        short_box_read.token_logprobs.push_back(TokenLogprobPosition{
            .candidates = {TokenLogprobEntry{.token_id = 0, .raw_logprob = 0.0F}}});
        failures += check(!extract_systemone_box_read_digits(short_box_read, true).has_value(),
                          "client-cancelled short box read returns nullopt without throwing");
        std::string short_box_err;
        try {
            (void)extract_systemone_box_read_digits(short_box_read, false);
        } catch (const std::runtime_error& ex) { short_box_err = ex.what(); }
        failures += check(short_box_err == "System One box read returned no digit distribution",
                          "non-cancelled box read with short candidates preserves genuine error");
    }

    if (failures == 0) {
        std::cout << "PASS: all typesafe schema tests succeeded\n";
    } else {
        std::cerr << "FAIL: " << failures << " typesafe schema test checks failed\n";
    }

    return failures == 0 ? 0 : 1;
}
