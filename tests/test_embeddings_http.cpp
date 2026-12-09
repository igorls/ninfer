#include "product/config/options.h"
#include "serve/embedding_service.h"
#include "serve/ollama_embed.h"
#include "serve/openai_embeddings.h"

#include <nlohmann/json.hpp>

#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

int check(bool condition, const char* label) {
    if (!condition) {
        std::cerr << "FAIL: " << label << "\n";
        return 1;
    }
    return 0;
}

template <typename Fn>
ninfer::serve::ApiError expect_api_error(Fn&& fn, int& failures, const char* label) {
    try {
        fn();
    } catch (const ninfer::serve::ApiException& ex) {
        return ex.error();
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << label << " threw non-ApiException: " << ex.what() << "\n";
        ++failures;
        return {};
    }
    std::cerr << "FAIL: " << label << " did not throw\n";
    ++failures;
    return {};
}

std::vector<std::uint8_t> decode_base64(std::string_view input) {
    auto val = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::vector<std::uint8_t> out;
    if (input.size() % 4 != 0) return out;
    for (std::size_t i = 0; i < input.size(); i += 4) {
        const int a = val(input[i]);
        const int b = val(input[i + 1]);
        const int c = input[i + 2] == '=' ? 0 : val(input[i + 2]);
        const int d = input[i + 3] == '=' ? 0 : val(input[i + 3]);
        if (a < 0 || b < 0 || c < 0 || d < 0) return {};
        const std::uint32_t triple = (static_cast<std::uint32_t>(a) << 18U) |
                                     (static_cast<std::uint32_t>(b) << 12U) |
                                     (static_cast<std::uint32_t>(c) << 6U) |
                                     static_cast<std::uint32_t>(d);
        out.push_back(static_cast<std::uint8_t>((triple >> 16U) & 0xFFU));
        if (input[i + 2] != '=') {
            out.push_back(static_cast<std::uint8_t>((triple >> 8U) & 0xFFU));
        }
        if (input[i + 3] != '=') {
            out.push_back(static_cast<std::uint8_t>(triple & 0xFFU));
        }
    }
    return out;
}

std::vector<float> decode_f32_le_base64(std::string_view b64) {
    const auto bytes = decode_base64(b64);
    std::vector<float> out;
    if (bytes.size() % 4 != 0) return out;
    out.reserve(bytes.size() / 4);
    for (std::size_t i = 0; i < bytes.size(); i += 4) {
        const std::uint32_t bits = static_cast<std::uint32_t>(bytes[i]) |
                                   (static_cast<std::uint32_t>(bytes[i + 1]) << 8U) |
                                   (static_cast<std::uint32_t>(bytes[i + 2]) << 16U) |
                                   (static_cast<std::uint32_t>(bytes[i + 3]) << 24U);
        out.push_back(std::bit_cast<float>(bits));
    }
    return out;
}

void write_fake_v3_artifact(const std::filesystem::path& path, const nlohmann::json& directory) {
    const std::string dir_str = directory.dump();
    unsigned char header[32]{};
    static constexpr char kMagic[8] = {'N', 'I', 'N', 'F', 'E', 'R', '\0', '\3'};
    std::memcpy(header, kMagic, 8);
    const std::uint64_t len = dir_str.size();
    for (unsigned i = 0; i < 8; ++i) {
        header[8 + i] = static_cast<unsigned char>((len >> (8U * i)) & 0xFFU);
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    out.write(dir_str.data(), static_cast<std::streamsize>(dir_str.size()));
}

int test_max_batch_tokens_option() {
    int f = 0;
    {
        std::vector<std::string> args = {"ninfer-serve", "model.ninfer"};
        std::vector<char*> argv;
        for (auto& a : args) argv.push_back(a.data());
        const auto opts = ninfer::product::parse_serve_options(static_cast<int>(argv.size()), argv.data());
        f += check(opts.launch.engine.embedding.max_batch_tokens == 8192,
                   "--max-batch-tokens defaults to 8192");
    }
    {
        std::vector<std::string> args = {"ninfer-serve", "model.ninfer", "--max-batch-tokens", "4096"};
        std::vector<char*> argv;
        for (auto& a : args) argv.push_back(a.data());
        const auto opts = ninfer::product::parse_serve_options(static_cast<int>(argv.size()), argv.data());
        f += check(opts.launch.engine.embedding.max_batch_tokens == 4096,
                   "--max-batch-tokens parses explicit value");
        const auto view = ninfer::product::configuration_view(opts);
        bool found      = false;
        for (const auto& item : view.items) {
            if (item.key == "embedding.max_batch_tokens") {
                found = std::get<std::uint64_t>(item.value) == 4096;
            }
        }
        f += check(found, "configuration_view exports embedding.max_batch_tokens");
    }
    {
        std::vector<std::string> args = {"ninfer-serve", "model.ninfer", "--max-batch-tokens=0"};
        std::vector<char*> argv;
        for (auto& a : args) argv.push_back(a.data());
        bool threw = false;
        try {
            (void)ninfer::product::parse_serve_options(static_cast<int>(argv.size()), argv.data());
        } catch (const std::invalid_argument&) { threw = true; }
        f += check(threw, "--max-batch-tokens rejects 0");
    }
    return f;
}

int test_openai_embeddings_parsing() {
    using namespace ninfer::serve;
    const EmbeddingValidationLimits limits{.native_output_dim = 768};
    int f = 0;

    // 1. Single string input, defaults
    {
        const RequestJson body = {{"model", "embeddinggemma-2"}, {"input", "hello world"}};
        const auto req         = parse_openai_embedding_request(body, limits);
        f += check(req.model == "embeddinggemma-2", "openai model parsed");
        f += check(req.encoding_format == EmbeddingEncodingFormat::Float, "default encoding is float");
        f += check(!req.engine_request.truncate, "openai sets truncate=false (strict overflow)");
        f += check(req.engine_request.normalize, "openai sets normalize=true");
        f += check(!req.engine_request.dimensions.has_value(), "default dimensions unset");
        f += check(req.engine_request.inputs.size() == 1 &&
                       std::get<std::string>(req.engine_request.inputs[0]) == "hello world",
                   "single string input parsed");
    }

    // 2. Empty string is allowed as 1 text input (BOS+EOS)
    {
        const RequestJson body = {{"model", "m"}, {"input", ""}};
        const auto req         = parse_openai_embedding_request(body, limits);
        f += check(req.engine_request.inputs.size() == 1 &&
                       std::get<std::string>(req.engine_request.inputs[0]).empty(),
                   "empty string accepted as 1 text input");
    }

    // 3. Array of strings + Matryoshka dimensions + base64
    {
        const RequestJson body = {{"model", "m"},
                                  {"input", RequestJson::array({"first", "second"})},
                                  {"dimensions", 256},
                                  {"encoding_format", "base64"},
                                  {"user", "caller-1"}};
        const auto req         = parse_openai_embedding_request(body, limits);
        f += check(req.encoding_format == EmbeddingEncodingFormat::Base64, "base64 encoding parsed");
        f += check(req.engine_request.dimensions == 256U, "Matryoshka dimensions=256 parsed");
        f += check(req.engine_request.inputs.size() == 2 &&
                       std::get<std::string>(req.engine_request.inputs[1]) == "second",
                   "array<string> parsed in order");
    }

    // 4. Single token ID array: array<int>
    {
        const RequestJson body = {{"model", "m"}, {"input", RequestJson::array({2, 100, 200, 1})}};
        const auto req         = parse_openai_embedding_request(body, limits);
        f += check(req.engine_request.inputs.size() == 1, "array<int> yields 1 input");
        const auto& ids = std::get<std::vector<ninfer::TokenId>>(req.engine_request.inputs[0]);
        f += check(ids == std::vector<ninfer::TokenId>({2, 100, 200, 1}), "token IDs preserved");
    }

    // 5. Nested token ID arrays: array<array<int>>
    {
        const RequestJson body = {
            {"model", "m"},
            {"input", RequestJson::array({RequestJson::array({2, 10, 1}),
                                          RequestJson::array({2, 20, 30, 1})})}};
        const auto req         = parse_openai_embedding_request(body, limits);
        f += check(req.engine_request.inputs.size() == 2, "array<array<int>> yields 2 inputs");
        f += check(std::get<std::vector<ninfer::TokenId>>(req.engine_request.inputs[1]) ==
                       std::vector<ninfer::TokenId>({2, 20, 30, 1}),
                   "second token sequence preserved");
    }

    // 6. Validation errors -> HTTP 400
    {
        auto err = expect_api_error(
            [&] { (void)parse_openai_embedding_request(RequestJson{{"model", "m"}}, limits); }, f,
            "missing input");
        f += check(err.status == 400 && err.param == "input", "missing input -> 400 param=input");

        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{{"model", "m"}, {"input", RequestJson::array()}}, limits);
            },
            f, "empty input array");
        f += check(err.status == 400 && err.param == "input", "empty array -> 400");

        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{{"model", "m"},
                                {"input", RequestJson::array({RequestJson::array()})}},
                    limits);
            },
            f, "empty nested token array");
        f += check(err.status == 400, "empty nested token array -> 400");

        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{{"model", "m"}, {"input", RequestJson::array({"a", 42})}}, limits);
            },
            f, "mixed input array");
        f += check(err.status == 400 && err.param == "input", "mixed array -> 400");

        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{{"model", "m"}, {"input", RequestJson::array({-1, 5})}}, limits);
            },
            f, "negative token id");
        f += check(err.status == 400 && err.param == "input", "negative token id -> 400");

        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{{"model", "m"}, {"input", "ok"}, {"dimensions", 0}}, limits);
            },
            f, "dimensions=0");
        f += check(err.status == 400 && err.param == "dimensions", "dimensions=0 -> 400");

        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{{"model", "m"}, {"input", "ok"}, {"dimensions", 769}}, limits);
            },
            f, "dimensions=769");
        f += check(err.status == 400 && err.param == "dimensions", "dimensions>768 -> 400");

        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{{"model", "m"}, {"input", "ok"}, {"dimensions", 128.5}}, limits);
            },
            f, "non-integer dimensions");
        f += check(err.status == 400 && err.param == "dimensions", "float dimensions -> 400");

        err = expect_api_error(
            [&] {
                (void)parse_openai_embedding_request(
                    RequestJson{{"model", "m"}, {"input", "ok"}, {"encoding_format", "int8"}},
                    limits);
            },
            f, "invalid encoding_format");
        f += check(err.status == 400 && err.param == "encoding_format",
                   "invalid encoding_format -> 400");
    }

    return f;
}

int test_openai_embeddings_serialization_and_base64() {
    using namespace ninfer::serve;
    int f = 0;

    ninfer::EmbeddingResult res;
    res.dimensions   = 4;
    res.embeddings   = {1.0F, -0.5F, 0.25F, -0.0F, 0.125F, 2.5F, -3.75F, 42.0F};
    res.input_tokens = {5, 7};
    res.total_tokens = 12;

    // Float format
    {
        const std::string raw =
            make_openai_embedding_response("embeddinggemma-2", res, EmbeddingEncodingFormat::Float);
        const auto j = nlohmann::json::parse(raw);
        f += check(j.at("object") == "list", "openai object == list");
        f += check(j.at("model") == "embeddinggemma-2", "openai model echoed");
        f += check(j.at("usage").at("prompt_tokens") == 12 &&
                       j.at("usage").at("total_tokens") == 12,
                   "openai usage matches total_tokens");
        f += check(j.at("data").size() == 2, "openai data has 2 entries");
        f += check(j.at("data")[0].at("object") == "embedding" &&
                       j.at("data")[0].at("index") == 0 &&
                       j.at("data")[0].at("embedding").size() == 4,
                   "openai data[0] schema exact");
        f += check(std::fabs(j.at("data")[1].at("embedding")[3].get<double>() - 42.0) < 1e-6,
                   "openai data[1] values preserved");
    }

    // Base64 IEEE-754 LE FP32 format
    {
        const std::string raw = make_openai_embedding_response(
            "embeddinggemma-2", res, EmbeddingEncodingFormat::Base64);
        const auto j = nlohmann::json::parse(raw);
        f += check(j.at("data")[0].at("embedding").is_string(), "base64 embedding is string");
        const auto v0 = decode_f32_le_base64(j.at("data")[0].at("embedding").get<std::string>());
        const auto v1 = decode_f32_le_base64(j.at("data")[1].at("embedding").get<std::string>());
        f += check(v0.size() == 4 && v1.size() == 4, "base64 decoded lengths match dim=4");
        for (std::size_t i = 0; i < 4; ++i) {
            f += check(std::bit_cast<std::uint32_t>(v0[i]) ==
                           std::bit_cast<std::uint32_t>(res.embeddings[i]),
                       "base64 row 0 bit-exact IEEE-754 LE FP32");
            f += check(std::bit_cast<std::uint32_t>(v1[i]) ==
                           std::bit_cast<std::uint32_t>(res.embeddings[4 + i]),
                       "base64 row 1 bit-exact IEEE-754 LE FP32");
        }
        // Known vector check: 1.0f = 0x3F800000 -> LE bytes [0x00, 0x00, 0x80, 0x3F] -> "AACAPw=="
        const float one = 1.0F;
        f += check(encode_f32_le_base64(std::span<const float>(&one, 1)) == "AACAPw==",
                   "1.0f LE base64 matches RFC 4648 reference");
    }

    return f;
}

int test_ollama_embed_contract() {
    using namespace ninfer::serve;
    const EmbeddingValidationLimits limits{.native_output_dim = 768};
    int f = 0;

    // Default truncate = true
    {
        const RequestJson body = {{"model", "embeddinggemma-2"},
                                  {"input", "search_query: what is NInfer?"},
                                  {"keep_alive", "5m"}};
        const auto req         = parse_ollama_embed_request(body, limits);
        f += check(req.engine_request.truncate == true, "ollama defaults truncate=true");
        f += check(req.engine_request.inputs.size() == 1 &&
                       std::get<std::string>(req.engine_request.inputs[0]) ==
                           "search_query: what is NInfer?",
                   "ollama string input parsed");
    }

    // Explicit truncate=false, array<string>, dimensions=128
    {
        const RequestJson body = {{"model", "embeddinggemma-2"},
                                  {"input", RequestJson::array({"doc a", "doc b"})},
                                  {"truncate", false},
                                  {"dimensions", 128}};
        const auto req         = parse_ollama_embed_request(body, limits);
        f += check(req.engine_request.truncate == false, "ollama explicit truncate=false");
        f += check(req.engine_request.dimensions == 128U, "ollama dimensions=128 parsed");
        f += check(req.engine_request.inputs.size() == 2, "ollama array<string> parsed");
    }

    // Reject token IDs and invalid fields
    {
        auto err = expect_api_error(
            [&] {
                (void)parse_ollama_embed_request(
                    RequestJson{{"model", "m"}, {"input", RequestJson::array({1, 2, 3})}}, limits);
            },
            f, "ollama rejects int array");
        f += check(err.status == 400 && err.param == "input", "ollama rejects int array -> 400");

        err = expect_api_error(
            [&] {
                (void)parse_ollama_embed_request(
                    RequestJson{{"model", "m"}, {"input", "hi"}, {"truncate", "yes"}}, limits);
            },
            f, "ollama rejects non-bool truncate");
        f += check(err.status == 400 && err.param == "truncate", "non-bool truncate -> 400");

        const auto err_json = nlohmann::json::parse(make_ollama_error_body(err));
        f += check(err_json.is_object() && err_json.contains("error") &&
                       err_json.at("error").is_string() && err_json.size() == 1,
                   "ollama error body is {error: string}");
    }

    // Response schema (nanoseconds, load_duration=0, prompt_eval_count)
    {
        ninfer::EmbeddingResult res;
        res.dimensions   = 3;
        res.embeddings   = {0.1F, 0.2F, 0.3F, 0.4F, 0.5F, 0.6F};
        res.total_tokens = 19;
        const std::string raw =
            make_ollama_embed_response("embeddinggemma-2", res, 642'500ULL);
        const auto j = nlohmann::json::parse(raw);
        f += check(j.at("model") == "embeddinggemma-2", "ollama response model");
        f += check(j.at("embeddings").is_array() && j.at("embeddings").size() == 2 &&
                       j.at("embeddings")[0].size() == 3,
                   "ollama response embeddings shape [2, 3]");
        f += check(j.at("total_duration") == 642500, "ollama total_duration in nanoseconds");
        f += check(j.at("load_duration") == 0, "ollama load_duration == 0");
        f += check(j.at("prompt_eval_count") == 19, "ollama prompt_eval_count == total_tokens");
    }

    return f;
}

int test_detect_artifact_purpose() {
    namespace fs       = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "ninfer_embed_purpose_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    int f = 0;

    const fs::path embed_art = dir / "embed.ninfer";
    write_fake_v3_artifact(
        embed_art,
        {{"components",
          {{"text",
            {{"config",
              {{"architectures", {"GemmaEmbedding2"}},
               {"model_type", "gemma_embedding2"}}}}}}}});
    f += check(ninfer::serve::detect_artifact_purpose(embed_art) == ninfer::EnginePurpose::Embedding,
               "GemmaEmbedding2 v3 artifact detected as EnginePurpose::Embedding");

    const fs::path gen_art = dir / "gen.ninfer";
    write_fake_v3_artifact(
        gen_art,
        {{"components",
          {{"text", {{"config", {{"architectures", {"Qwen3_5ForCausalLM"}}}}}}}}});
    f += check(ninfer::serve::detect_artifact_purpose(gen_art) == ninfer::EnginePurpose::Generation,
               "Qwen3_5ForCausalLM v3 artifact detected as EnginePurpose::Generation");

    f += check(ninfer::serve::detect_artifact_purpose(dir / "missing.ninfer") ==
                   ninfer::EnginePurpose::Generation,
               "missing file falls back to Generation for Engine error handling");

    fs::remove_all(dir, ec);
    return f;
}

} // namespace

int main() {
    int failures = 0;
    failures += test_max_batch_tokens_option();
    failures += test_openai_embeddings_parsing();
    failures += test_openai_embeddings_serialization_and_base64();
    failures += test_ollama_embed_contract();
    failures += test_detect_artifact_purpose();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
