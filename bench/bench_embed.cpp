// Head-to-head HTTP embedding benchmark matching NInfer (/v1/embeddings, /api/embed) and Ollama
// (/api/embed) baselines:
//   - Single-query latencies at ~22, ~79, ~308, ~1230 tokens
//   - Uniform batch throughput at batch sizes 8, 32, 64, 128 (~308 tok/doc)
//   - Ragged-64 batch (64 mixed-length documents spanning ~22..1230 tokens)
//   - 8-thread concurrent query load

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

enum class Protocol { OpenAI, Ollama };

struct BenchConfig {
    std::string host            = "127.0.0.1";
    int port                    = 8011;
    std::string base_path;
    Protocol protocol           = Protocol::OpenAI;
    std::string model           = "default";
    std::string api_key;
    std::string encoding_format = "float";
    std::optional<int> dimensions;
    int warmup                  = 3;
    int single_iters            = 20;
    int batch_iters             = 8;
    int concurrent_threads      = 8;
    int concurrent_iters        = 20;
    std::string json_out;
};

void print_usage(const char* argv0) {
    std::cout
        << "usage: " << argv0
        << " [--url http://127.0.0.1:8011] [--protocol openai|ollama] [--model NAME]\n"
           "       [--api-key KEY] [--dimensions N] [--encoding float|base64]\n"
           "       [--warmup N] [--iters N] [--batch-iters N] [--threads N] [--json FILE]\n";
}

void parse_url(std::string_view url, std::string& host, int& port, std::string& base_path) {
    std::string_view rest = url;
    if (rest.starts_with("http://")) {
        rest.remove_prefix(7);
    } else if (rest.starts_with("https://")) {
        throw std::invalid_argument("HTTPS is not supported by bench_embed; use http://");
    }
    const auto slash = rest.find('/');
    std::string_view authority = slash == std::string_view::npos ? rest : rest.substr(0, slash);
    base_path = slash == std::string_view::npos ? std::string{} : std::string(rest.substr(slash));
    while (!base_path.empty() && base_path.back() == '/') { base_path.pop_back(); }

    const auto colon = authority.rfind(':');
    if (colon == std::string_view::npos) {
        host = std::string(authority);
        port = 80;
    } else {
        host = std::string(authority.substr(0, colon));
        port = std::stoi(std::string(authority.substr(colon + 1)));
    }
    if (host.empty() || port <= 0 || port > 65535) {
        throw std::invalid_argument("invalid --url: " + std::string(url));
    }
}

BenchConfig parse_args(int argc, char** argv) {
    BenchConfig cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) { throw std::invalid_argument(std::string(flag) + " needs a value"); }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--url") {
            parse_url(need("--url"), cfg.host, cfg.port, cfg.base_path);
        } else if (arg == "--protocol") {
            const std::string p = need("--protocol");
            if (p == "openai") {
                cfg.protocol = Protocol::OpenAI;
            } else if (p == "ollama") {
                cfg.protocol = Protocol::Ollama;
            } else {
                throw std::invalid_argument("--protocol must be openai or ollama");
            }
        } else if (arg == "--model") {
            cfg.model = need("--model");
        } else if (arg == "--api-key") {
            cfg.api_key = need("--api-key");
        } else if (arg == "--dimensions") {
            cfg.dimensions = std::stoi(need("--dimensions"));
        } else if (arg == "--encoding") {
            cfg.encoding_format = need("--encoding");
        } else if (arg == "--warmup") {
            cfg.warmup = std::max(0, std::stoi(need("--warmup")));
        } else if (arg == "--iters") {
            cfg.single_iters = std::max(1, std::stoi(need("--iters")));
        } else if (arg == "--batch-iters") {
            cfg.batch_iters = std::max(1, std::stoi(need("--batch-iters")));
        } else if (arg == "--threads") {
            cfg.concurrent_threads = std::max(1, std::stoi(need("--threads")));
        } else if (arg == "--json") {
            cfg.json_out = need("--json");
        } else {
            throw std::invalid_argument("unknown argument: " + std::string(arg));
        }
    }
    return cfg;
}

// Deterministic synthetic document builder targeting approximately target_tokens under SentencePiece
// (~1.25 tokens per word including punctuation + BOS/EOS).
std::string make_document(std::size_t target_tokens, std::size_t variant) {
    static constexpr const char* kPhrases[] = {
        "GPU inference engines schedule packed attention tiles across streaming multiprocessors ",
        "with coalesced memory transactions and deterministic floating point accumulation. ",
        "Modern bidirectional encoders combine sliding window local context with periodic ",
        "full attention layers for semantic retrieval and vector search over large corpora. ",
        "Low latency serving pipelines batch concurrent requests dynamically without padding ",
        "overhead so single queries finish in sub millisecond time on Blackwell hardware. ",
    };
    const std::size_t kPhraseCount = sizeof(kPhrases) / sizeof(kPhrases[0]);
    std::string out = "search_document: [doc#" + std::to_string(variant) + "] ";
    const std::size_t target_chars = target_tokens > 4 ? (target_tokens - 4) * 4 : 16;
    std::size_t idx = variant % kPhraseCount;
    while (out.size() < target_chars) {
        out += kPhrases[idx % kPhraseCount];
        ++idx;
    }
    if (out.size() > target_chars + 16) {
        out.resize(target_chars);
        while (!out.empty() && out.back() != ' ') { out.pop_back(); }
        if (!out.empty() && out.back() == ' ') { out.pop_back(); }
    }
    return out;
}

struct CallResult {
    double latency_ms       = 0.0;
    std::uint64_t tokens    = 0;
    std::size_t vectors     = 0;
    std::size_t dimensions  = 0;
};

CallResult send_embed(httplib::Client& client, const BenchConfig& cfg,
                      const std::vector<std::string>& inputs) {
    nlohmann::json body;
    body["model"] = cfg.model;
    if (inputs.size() == 1) {
        body["input"] = inputs[0];
    } else {
        body["input"] = inputs;
    }
    if (cfg.dimensions) { body["dimensions"] = *cfg.dimensions; }
    std::string endpoint;
    if (cfg.protocol == Protocol::OpenAI) {
        endpoint = cfg.base_path + "/v1/embeddings";
        if (cfg.encoding_format != "float") { body["encoding_format"] = cfg.encoding_format; }
    } else {
        endpoint = cfg.base_path + "/api/embed";
    }

    httplib::Headers headers;
    if (!cfg.api_key.empty()) { headers.emplace("Authorization", "Bearer " + cfg.api_key); }

    const std::string payload = body.dump();
    const auto t0             = Clock::now();
    const auto res            = client.Post(endpoint, headers, payload, "application/json");
    const auto t1             = Clock::now();
    if (!res) {
        throw std::runtime_error("HTTP request failed: " + httplib::to_string(res.error()));
    }
    if (res->status != 200) {
        throw std::runtime_error("HTTP " + std::to_string(res->status) + ": " +
                                 res->body.substr(0, 256));
    }

    const auto parsed = nlohmann::json::parse(res->body);
    CallResult out;
    out.latency_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (cfg.protocol == Protocol::OpenAI) {
        out.tokens  = parsed.at("usage").at("prompt_tokens").get<std::uint64_t>();
        out.vectors = parsed.at("data").size();
        if (!parsed.at("data").empty() && parsed.at("data")[0].at("embedding").is_array()) {
            out.dimensions = parsed.at("data")[0].at("embedding").size();
        }
    } else {
        out.tokens  = parsed.value("prompt_eval_count", static_cast<std::uint64_t>(0));
        out.vectors = parsed.at("embeddings").size();
        if (!parsed.at("embeddings").empty()) {
            out.dimensions = parsed.at("embeddings")[0].size();
        }
    }
    if (out.vectors != inputs.size()) {
        throw std::runtime_error("vector count mismatch: expected " +
                                 std::to_string(inputs.size()) + ", got " +
                                 std::to_string(out.vectors));
    }
    return out;
}

double percentile(std::vector<double> values, double p) {
    if (values.empty()) { return 0.0; }
    std::sort(values.begin(), values.end());
    const double idx = p * static_cast<double>(values.size() - 1);
    const auto lo    = static_cast<std::size_t>(std::floor(idx));
    const auto hi    = static_cast<std::size_t>(std::ceil(idx));
    const double f   = idx - static_cast<double>(lo);
    return values[lo] * (1.0 - f) + values[hi] * f;
}

struct CaseReport {
    std::string name;
    std::size_t batch_size = 1;
    int threads            = 1;
    std::uint64_t tokens_per_call = 0;
    double min_ms          = 0.0;
    double p50_ms          = 0.0;
    double p95_ms          = 0.0;
    double mean_ms         = 0.0;
    double docs_per_s      = 0.0;
    double tok_per_s       = 0.0;
};

CaseReport run_serial_case(const BenchConfig& cfg, std::string name,
                           const std::vector<std::string>& inputs, int iters) {
    httplib::Client client(cfg.host, cfg.port);
    client.set_keep_alive(true);
    client.set_connection_timeout(10, 0);
    client.set_read_timeout(120, 0);

    for (int w = 0; w < cfg.warmup; ++w) { (void)send_embed(client, cfg, inputs); }

    std::vector<double> latencies;
    latencies.reserve(static_cast<std::size_t>(iters));
    std::uint64_t total_tokens = 0;
    const auto wall0           = Clock::now();
    for (int i = 0; i < iters; ++i) {
        const CallResult r = send_embed(client, cfg, inputs);
        latencies.push_back(r.latency_ms);
        total_tokens += r.tokens;
    }
    const double wall_s = std::chrono::duration<double>(Clock::now() - wall0).count();

    CaseReport rep;
    rep.name            = std::move(name);
    rep.batch_size      = inputs.size();
    rep.threads         = 1;
    rep.tokens_per_call = iters > 0 ? total_tokens / static_cast<std::uint64_t>(iters) : 0;
    rep.min_ms          = *std::min_element(latencies.begin(), latencies.end());
    rep.p50_ms          = percentile(latencies, 0.50);
    rep.p95_ms          = percentile(latencies, 0.95);
    rep.mean_ms = std::accumulate(latencies.begin(), latencies.end(), 0.0) / latencies.size();
    rep.docs_per_s = wall_s > 0.0 ? (static_cast<double>(inputs.size() * iters) / wall_s) : 0.0;
    rep.tok_per_s  = wall_s > 0.0 ? (static_cast<double>(total_tokens) / wall_s) : 0.0;
    return rep;
}

CaseReport run_concurrent_case(const BenchConfig& cfg, std::string name,
                               const std::vector<std::string>& inputs, int threads,
                               int iters_per_thread) {
    {
        httplib::Client warm(cfg.host, cfg.port);
        warm.set_connection_timeout(10, 0);
        warm.set_read_timeout(120, 0);
        for (int w = 0; w < cfg.warmup; ++w) { (void)send_embed(warm, cfg, inputs); }
    }

    std::mutex mu;
    std::vector<double> latencies;
    latencies.reserve(static_cast<std::size_t>(threads * iters_per_thread));
    std::atomic<std::uint64_t> total_tokens{0};
    std::string first_error;

    const auto wall0 = Clock::now();
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads));
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&, t] {
            try {
                httplib::Client client(cfg.host, cfg.port);
                client.set_keep_alive(true);
                client.set_connection_timeout(10, 0);
                client.set_read_timeout(120, 0);
                std::vector<double> local;
                local.reserve(static_cast<std::size_t>(iters_per_thread));
                std::uint64_t local_tokens = 0;
                for (int i = 0; i < iters_per_thread; ++i) {
                    const CallResult r = send_embed(client, cfg, inputs);
                    local.push_back(r.latency_ms);
                    local_tokens += r.tokens;
                }
                total_tokens.fetch_add(local_tokens, std::memory_order_relaxed);
                std::lock_guard lock(mu);
                latencies.insert(latencies.end(), local.begin(), local.end());
            } catch (const std::exception& ex) {
                std::lock_guard lock(mu);
                if (first_error.empty()) {
                    first_error = "thread " + std::to_string(t) + ": " + ex.what();
                }
            }
        });
    }
    for (auto& w : workers) { w.join(); }
    const double wall_s = std::chrono::duration<double>(Clock::now() - wall0).count();
    if (!first_error.empty()) { throw std::runtime_error(first_error); }

    const std::uint64_t calls = static_cast<std::uint64_t>(threads) * iters_per_thread;
    CaseReport rep;
    rep.name            = std::move(name);
    rep.batch_size      = inputs.size();
    rep.threads         = threads;
    rep.tokens_per_call = calls > 0 ? total_tokens.load() / calls : 0;
    rep.min_ms          = *std::min_element(latencies.begin(), latencies.end());
    rep.p50_ms          = percentile(latencies, 0.50);
    rep.p95_ms          = percentile(latencies, 0.95);
    rep.mean_ms = std::accumulate(latencies.begin(), latencies.end(), 0.0) / latencies.size();
    rep.docs_per_s = wall_s > 0.0 ? (static_cast<double>(inputs.size() * calls) / wall_s) : 0.0;
    rep.tok_per_s  = wall_s > 0.0 ? (static_cast<double>(total_tokens.load()) / wall_s) : 0.0;
    return rep;
}

void print_row(const CaseReport& r) {
    std::cout << std::left << std::setw(22) << r.name << std::right << std::setw(6) << r.batch_size
              << std::setw(5) << r.threads << std::setw(9) << r.tokens_per_call << std::fixed
              << std::setprecision(2) << std::setw(9) << r.min_ms << std::setw(9) << r.p50_ms
              << std::setw(9) << r.p95_ms << std::setw(10) << r.docs_per_s << std::setw(11)
              << r.tok_per_s << "\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        const BenchConfig cfg = parse_args(argc, argv);
        std::cout << "bench_embed | http://" << cfg.host << ":" << cfg.port << cfg.base_path
                  << (cfg.protocol == Protocol::OpenAI ? "/v1/embeddings" : "/api/embed")
                  << " | model=" << cfg.model << "\n";
        std::cout << std::left << std::setw(22) << "Case" << std::right << std::setw(6) << "Batch"
                  << std::setw(5) << "Thr" << std::setw(9) << "Tok/req" << std::setw(9) << "Min ms"
                  << std::setw(9) << "p50 ms" << std::setw(9) << "p95 ms" << std::setw(10)
                  << "Docs/s" << std::setw(11) << "Tok/s" << "\n";
        std::cout << std::string(90, '-') << "\n";

        std::vector<CaseReport> reports;

        // 1. Single-query latencies: ~22, ~79, ~308, ~1230 tokens
        for (const std::size_t len : {22U, 79U, 308U, 1230U}) {
            const std::vector<std::string> one{make_document(len, len)};
            reports.push_back(run_serial_case(cfg, "single_" + std::to_string(len) + "tok", one,
                                              cfg.single_iters));
            print_row(reports.back());
        }

        // 2. Uniform batches: 8, 32, 64, 128 x ~308 tokens
        for (const std::size_t b : {8U, 32U, 64U, 128U}) {
            std::vector<std::string> batch;
            batch.reserve(b);
            for (std::size_t i = 0; i < b; ++i) { batch.push_back(make_document(308, i)); }
            reports.push_back(
                run_serial_case(cfg, "batch_" + std::to_string(b) + "x308", batch, cfg.batch_iters));
            print_row(reports.back());
        }

        // 3. Ragged 64: mixed lengths across 22 / 79 / 308 / 1230 tokens
        {
            static constexpr std::size_t kLengths[4] = {22, 79, 308, 1230};
            std::vector<std::string> ragged;
            ragged.reserve(64);
            for (std::size_t i = 0; i < 64; ++i) {
                ragged.push_back(make_document(kLengths[i % 4], 1000 + i));
            }
            reports.push_back(run_serial_case(cfg, "ragged_64", ragged, cfg.batch_iters));
            print_row(reports.back());
        }

        // 4. 8-thread concurrency (single-query ~308 tok + batch-8 ~308 tok)
        {
            const std::vector<std::string> q308{make_document(308, 777)};
            reports.push_back(run_concurrent_case(
                cfg, "conc_" + std::to_string(cfg.concurrent_threads) + "t_1x308", q308,
                cfg.concurrent_threads, cfg.concurrent_iters));
            print_row(reports.back());

            std::vector<std::string> b8;
            for (std::size_t i = 0; i < 8; ++i) { b8.push_back(make_document(308, 2000 + i)); }
            reports.push_back(run_concurrent_case(
                cfg, "conc_" + std::to_string(cfg.concurrent_threads) + "t_8x308", b8,
                cfg.concurrent_threads, std::max(4, cfg.batch_iters)));
            print_row(reports.back());
        }

        if (!cfg.json_out.empty()) {
            nlohmann::json out = {
                {"host", cfg.host},
                {"port", cfg.port},
                {"protocol", cfg.protocol == Protocol::OpenAI ? "openai" : "ollama"},
                {"model", cfg.model},
                {"cases", nlohmann::json::array()},
            };
            for (const auto& r : reports) {
                out["cases"].push_back({{"name", r.name},
                                        {"batch_size", r.batch_size},
                                        {"threads", r.threads},
                                        {"tokens_per_call", r.tokens_per_call},
                                        {"min_ms", r.min_ms},
                                        {"p50_ms", r.p50_ms},
                                        {"p95_ms", r.p95_ms},
                                        {"mean_ms", r.mean_ms},
                                        {"docs_per_s", r.docs_per_s},
                                        {"tok_per_s", r.tok_per_s}});
            }
            std::ofstream f(cfg.json_out, std::ios::binary | std::ios::trunc);
            if (!f) { throw std::runtime_error("cannot write " + cfg.json_out); }
            f << out.dump(2) << "\n";
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "bench_embed: " << ex.what() << "\n";
        return 1;
    }
}
