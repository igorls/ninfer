#include "models/gemma_embedding2/config.h"
#include "models/gemma_embedding2/frontend.h"
#include "models/gemma_embedding2/program.h"
#include "models/gemma_embedding2/spec.h"
#include "models/registry.h"
#include "runtime/engine/embedding_core.h"
#include "text/tokenizer.h"

#if !defined(NINFER_GEMMA_EMBEDDING2_HOST_ONLY)
#    include "ninfer/engine.h"
#endif

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace ninfer;
namespace ge2 = ninfer::models::gemma_embedding2;
using Json    = nlohmann::ordered_json;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error("test assertion failed: " + message); }
}

template <class Ex, class Fn>
void require_throws(Fn&& fn, const std::string& message) {
    try {
        fn();
    } catch (const Ex&) {
        return;
    } catch (const std::exception& other) {
        throw std::runtime_error("test assertion failed (" + message +
                                 "): unexpected exception: " + other.what());
    }
    throw std::runtime_error("test assertion failed: expected exception for " + message);
}

Json make_canonical_config_json() {
    namespace ck = ge2::spec::config_keys;
    Json layer_types = Json::array();
    for (std::uint32_t i = 0; i < ge2::spec::kNumHiddenLayers; ++i) {
        layer_types.push_back(ge2::spec::is_full_attention_layer(i)
                                  ? std::string(ck::kLayerTypeFull)
                                  : std::string(ck::kLayerTypeSliding));
    }
    Json j = Json::object();
    j[std::string(ck::kArchitectures)]           = Json::array({std::string(ge2::spec::kArchitecture)});
    j[std::string(ck::kModelType)]               = std::string(ge2::spec::kModelType);
    j[std::string(ck::kVocabSize)]               = ge2::spec::kVocabSize;
    j[std::string(ck::kHiddenSize)]              = ge2::spec::kHiddenSize;
    j[std::string(ck::kIntermediateSize)]        = ge2::spec::kIntermediateSize;
    j[std::string(ck::kNumHiddenLayers)]         = ge2::spec::kNumHiddenLayers;
    j[std::string(ck::kNumAttentionHeads)]       = ge2::spec::kNumAttentionHeads;
    j[std::string(ck::kSwaNumKeyValueHeads)]     = ge2::spec::kSwaNumKeyValueHeads;
    j[std::string(ck::kFullNumKeyValueHeads)]    = ge2::spec::kFullNumKeyValueHeads;
    j[std::string(ck::kSwaHeadDim)]              = ge2::spec::kSwaHeadDim;
    j[std::string(ck::kFullHeadDim)]             = ge2::spec::kFullHeadDim;
    j[std::string(ck::kSlidingWindowHalf)]       = ge2::spec::kSlidingWindowHalf;
    j[std::string(ck::kLayerTypes)]              = layer_types;
    j[std::string(ck::kRopeThetaLocal)]          = ge2::spec::kRopeThetaLocal;
    j[std::string(ck::kRopeThetaGlobal)]         = ge2::spec::kRopeThetaGlobal;
    j[std::string(ck::kAttentionScale)]          = ge2::spec::kAttentionScale;
    j[std::string(ck::kRmsNormEps)]              = ge2::spec::kRmsNormEps;
    j[std::string(ck::kHiddenSizePerLayerInput)] = ge2::spec::kHiddenSizePerLayerInput;
    j[std::string(ck::kOutputDim)]               = ge2::spec::kOutputDim;
    j[std::string(ck::kPooling)]                 = std::string(ck::kPoolingMean);
    j[std::string(ck::kL2Normalize)]             = true;
    j[std::string(ck::kTrainedContextLength)]    = ge2::spec::kTrainedContextLength;
    j[std::string(ck::kMaxPositionEmbeddings)]   = ge2::spec::kMaxPositionEmbeddings;
    j[std::string(ck::kPadTokenId)]              = ge2::spec::kPadTokenId;
    j[std::string(ck::kBosTokenId)]              = ge2::spec::kBosTokenId;
    j[std::string(ck::kEosTokenId)]              = ge2::spec::kEosTokenId;
    j[std::string(ck::kUnkTokenId)]              = ge2::spec::kUnkTokenId;
    j[std::string(ck::kAddBosToken)]             = ge2::spec::kAddBosToken;
    j[std::string(ck::kAddEosToken)]             = ge2::spec::kAddEosToken;
    return j;
}

// Self-contained byte-level BPE tokenizer with <pad>=0, <eos>=1, <bos>=2, <unk>=3, bytes 4..259.
std::shared_ptr<const text::Tokenizer> make_synthetic_tokenizer() {
    std::array<int, 256> byte_to_cp{};
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            byte_to_cp[b] = b;
        } else {
            byte_to_cp[b] = 256 + extra++;
        }
    }
    auto utf8_cp = [](int cp) {
        std::string s;
        if (cp < 0x80) {
            s.push_back(static_cast<char>(cp));
        } else {
            s.push_back(static_cast<char>(0xc0 | (cp >> 6)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
        }
        return s;
    };

    Json vocab = Json::object();
    for (int b = 0; b < 256; ++b) { vocab[utf8_cp(byte_to_cp[b])] = b + 4; }

    const std::array<std::pair<int, std::string>, 4> specials{{
        {0, "<pad>"},
        {1, "<eos>"},
        {2, "<bos>"},
        {3, "<unk>"},
    }};
    Json added         = Json::array();
    Json added_decoder = Json::object();
    for (const auto& [id, text_tok] : specials) {
        added.push_back({{"id", id},
                         {"content", text_tok},
                         {"single_word", false},
                         {"lstrip", false},
                         {"rstrip", false},
                         {"normalized", false},
                         {"special", true}});
        added_decoder[std::to_string(id)] = {
            {"content", text_tok}, {"single_word", false}, {"lstrip", false},
            {"rstrip", false},     {"normalized", false},  {"special", true}};
    }

    Json tok = {
        {"version", "1.0"},
        {"added_tokens", added},
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           Json::array({{{"type", "Split"},
                         {"pattern",
                          {{"Regex",
                            "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}},
                         {"behavior", "Isolated"},
                         {"invert", false}},
                        {{"type", "ByteLevel"},
                         {"add_prefix_space", false},
                         {"trim_offsets", false},
                         {"use_regex", false}}})}}},
        {"post_processor", nullptr},
        {"decoder",
         {{"type", "ByteLevel"},
          {"add_prefix_space", false},
          {"trim_offsets", false},
          {"use_regex", false}}},
        {"model",
         {{"type", "BPE"},
          {"vocab", vocab},
          {"merges", Json::array()}}},
    };

    const std::string tok_json = tok.dump();
    const std::string cfg_json =
        Json{{"added_tokens_decoder", added_decoder},
             {"bos_token", "<bos>"},
             {"eos_token", "<eos>"},
             {"pad_token", "<pad>"},
             {"unk_token", "<unk>"}}
            .dump();
    return std::make_shared<const text::Tokenizer>(text::TokenizerResources{tok_json, cfg_json});
}

void test_config_and_registry() {
    require(models::resolve_architecture("GemmaEmbedding2", "gemma_embedding2") ==
                models::Architecture::GemmaEmbedding2,
            "resolve_architecture GemmaEmbedding2");
    require(models::architecture_name(models::Architecture::GemmaEmbedding2) == "GemmaEmbedding2",
            "architecture_name GemmaEmbedding2");

    const auto canonical = make_canonical_config_json();
    const auto cfg       = ge2::parse_text_config(canonical);
    require(cfg.vocab_size == ge2::spec::kVocabSize, "vocab_size");
    require(cfg.hidden_size == 512, "hidden_size");
    require(cfg.intermediate_size == 2048, "intermediate_size");
    require(cfg.num_hidden_layers == 24, "num_hidden_layers");
    require(cfg.swa_layer_count == 20, "swa_layer_count");
    require(cfg.full_layer_count == 4, "full_layer_count");
    require(cfg.sliding_window_half == 512, "sliding_window_half");
    require(cfg.output_dim == 768, "output_dim");
    require(cfg.is_full_attention(5) && cfg.is_full_attention(11) && cfg.is_full_attention(17) &&
                cfg.is_full_attention(23),
            "full attention indices");
    require(!cfg.is_full_attention(0) && !cfg.is_full_attention(4), "swa indices");
    require(cfg.head_dim(0) == 256 && cfg.head_dim(5) == 512, "head_dim per layer");
    require(cfg.qkv_dim(0) == 2048 && cfg.qkv_dim(5) == 3072, "qkv_dim per layer");
    require(cfg.rope_theta(0) == 10000.0F && cfg.rope_theta(5) == 1000000.0F, "rope theta");

    // Reject invalid configs cleanly.
    {
        auto bad = canonical;
        bad["hidden_size"] = 768;
        require_throws<artifact::ArtifactError>([&] { (void)ge2::parse_text_config(bad); },
                                                "wrong hidden_size");
    }
    {
        auto bad = canonical;
        bad["pooling"] = "cls";
        require_throws<artifact::ArtifactError>([&] { (void)ge2::parse_text_config(bad); },
                                                "wrong pooling");
    }
    {
        auto bad = canonical;
        bad["layer_types"].push_back("sliding_attention");
        require_throws<artifact::ArtifactError>([&] { (void)ge2::parse_text_config(bad); },
                                                "wrong layer_types length");
    }
    {
        auto bad = canonical;
        bad["layer_types"][0] = "causal_attention";
        require_throws<artifact::ArtifactError>([&] { (void)ge2::parse_text_config(bad); },
                                                "invalid layer_types entry");
    }
    {
        auto bad = canonical;
        bad["trained_context_length"] = 300000;
        require_throws<artifact::ArtifactError>([&] { (void)ge2::parse_text_config(bad); },
                                                "trained_context > max_position");
    }
    {
        auto bad = canonical;
        bad["bos_token_id"] = ge2::spec::kVocabSize;
        require_throws<artifact::ArtifactError>([&] { (void)ge2::parse_text_config(bad); },
                                                "bos_token_id out of vocab");
    }
    {
        auto bad = canonical;
        bad.erase("sliding_window_half");
        require_throws<artifact::ArtifactError>([&] { (void)ge2::parse_text_config(bad); },
                                                "missing sliding_window_half");
    }
}

void test_graph_bucket_ladder() {
    const auto full = ge2::build_graph_buckets(8192);
    require(full == std::vector<std::int32_t>{32, 64, 128, 256, 512, 1024, 2048, 4096, 8192},
            "default 8192 ladder");
    require(ge2::select_graph_bucket(full, 1) == std::optional<std::size_t>{0}, "1 -> 32");
    require(ge2::select_graph_bucket(full, 32) == std::optional<std::size_t>{0}, "32 -> 32");
    require(ge2::select_graph_bucket(full, 33) == std::optional<std::size_t>{1}, "33 -> 64");
    require(ge2::select_graph_bucket(full, 8192) == std::optional<std::size_t>{8}, "8192 -> 8192");
    require(!ge2::select_graph_bucket(full, 8193).has_value(), "8193 -> eager fallback");
    require(!ge2::select_graph_bucket(full, 0).has_value(), "0 -> nullopt");

    const auto capped = ge2::build_graph_buckets(3000);
    require(capped == std::vector<std::int32_t>{32, 64, 128, 256, 512, 1024, 2048, 3000},
            "custom 3000 ladder");
    require(ge2::build_graph_buckets(16) == std::vector<std::int32_t>{16}, "small 16 ladder");
    require_throws<std::invalid_argument>([] { (void)ge2::build_graph_buckets(0); },
                                          "zero max_batch_tokens");
}

void test_frontend_wrapping_and_truncation() {
    auto tok       = make_synthetic_tokenizer();
    auto cfg       = ge2::parse_text_config(make_canonical_config_json());
    cfg.vocab_size = static_cast<std::uint32_t>(tok->vocab_size());

    const ge2::Frontend fe(tok, cfg, /*max_context=*/8);

    // Empty string wraps to [<bos>=2, <eos>=1].
    {
        const auto ids = fe.encode_input(std::string(""), /*truncate=*/false);
        require(ids == std::vector<TokenId>{2, 1}, "empty text wraps with bos+eos");
    }

    // "hello" has 5 byte tokens -> [2, h, e, l, l, o, 1] = 7 tokens (<= max_context 8).
    {
        const auto raw = fe.tokenize_text("hello");
        require(raw.size() == 5, "raw tokenize_text has 5 byte tokens");
        const auto wrapped = fe.encode_input(std::string("hello"), /*truncate=*/false);
        require(wrapped.size() == 7, "wrapped hello has 7 tokens");
        require(wrapped.front() == 2 && wrapped.back() == 1, "bos at start, eos at end");
        for (std::size_t i = 0; i < raw.size(); ++i) {
            require(wrapped[i + 1] == raw[i], "body tokens match raw encode");
        }
    }

    // "abcdefgh" has 8 body tokens -> 10 wrapped > max_context 8.
    {
        try {
            (void)fe.encode_input(std::string("abcdefgh"), /*truncate=*/false);
            require(false, "strict overflow should throw ContextLengthExceeded");
        } catch (const RequestError& err) {
            require(err.kind() == RequestErrorKind::ContextLengthExceeded,
                    "strict overflow error kind");
        }

        // Truncate must keep <bos>=2 at index 0, first 6 body tokens, and <eos>=1 at index 7!
        const auto truncated = fe.encode_input(std::string("abcdefgh"), /*truncate=*/true);
        const auto body6     = fe.tokenize_text("abcdef");
        require(truncated.size() == 8, "truncated text length == max_context");
        require(truncated.front() == 2, "truncated text retains <bos>");
        require(truncated.back() == 1, "truncated text retains <eos>");
        for (std::size_t i = 0; i < 6; ++i) {
            require(truncated[i + 1] == body6[i], "truncated body preserves prefix tokens");
        }
    }

    // Pre-tokenized inputs: passed as-is without injecting BOS/EOS.
    {
        const std::vector<TokenId> raw_ids{10, 20, 30};
        const auto out = fe.encode_input(raw_ids, /*truncate=*/false);
        require(out == raw_ids, "pre-tokenized IDs passed unchanged");

        require_throws<std::invalid_argument>(
            [&] { (void)fe.encode_input(std::vector<TokenId>{}, false); },
            "empty pre-tokenized rejected");
        require_throws<std::invalid_argument>(
            [&] { (void)fe.encode_input(std::vector<TokenId>{-1}, false); },
            "negative token id rejected");
        require_throws<std::invalid_argument>(
            [&] {
                (void)fe.encode_input(
                    std::vector<TokenId>{static_cast<TokenId>(cfg.vocab_size)}, false);
            },
            "out-of-vocab token id rejected");

        const std::vector<TokenId> long_ids{10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
        try {
            (void)fe.encode_input(long_ids, /*truncate=*/false);
            require(false, "strict token overflow should throw");
        } catch (const RequestError& err) {
            require(err.kind() == RequestErrorKind::ContextLengthExceeded,
                    "strict token overflow kind");
        }
        const auto trunc_ids = fe.encode_input(long_ids, /*truncate=*/true);
        require(trunc_ids == std::vector<TokenId>{10, 11, 12, 13, 14, 15, 16, 17},
                "pre-tokenized truncation keeps prefix");
    }

    // Request-level validation.
    {
        EmbeddingRequest empty_req{};
        require_throws<std::invalid_argument>([&] { (void)fe.prepare(empty_req); },
                                              "empty inputs rejected");

        EmbeddingRequest bad_dim_zero{.inputs = {std::string("a")}, .dimensions = 0};
        require_throws<std::invalid_argument>([&] { (void)fe.prepare(bad_dim_zero); },
                                              "dimensions=0 rejected");

        EmbeddingRequest bad_dim_big{.inputs = {std::string("a")}, .dimensions = 769};
        require_throws<std::invalid_argument>([&] { (void)fe.prepare(bad_dim_big); },
                                              "dimensions>768 rejected");

        EmbeddingRequest good{.inputs = {std::string("hi"), std::vector<TokenId>{5, 6, 7}},
                              .dimensions = 256,
                              .truncate   = false,
                              .normalize  = true};
        const auto prep = fe.prepare(good);
        require(prep.dimensions == 256, "resolved matryoshka dim");
        require(prep.sequences.size() == 2, "two sequences prepared");
        require(prep.input_tokens == std::vector<std::uint32_t>{4, 3}, "input token counts");
        require(prep.total_tokens == 7, "total token count");
    }
}

// Pure-CPU MockProgram & MockInstance for exercising EmbeddingCore coalescing/splitting/cancel.
struct RecordedBatch {
    std::uint32_t seqs   = 0;
    std::uint32_t tokens = 0;
};

class MockProgram {
public:
    void bind_to_current_thread() const noexcept {}
    void synchronize() const noexcept {}

    ge2::BatchExecutionStats
    execute_batch(std::span<const ge2::EmbeddingBatchSequence> sequences) {
        if (on_batch_start) { on_batch_start(sequences); }
        std::uint32_t total_toks = 0;
        for (const auto& seq : sequences) {
            total_toks += static_cast<std::uint32_t>(seq.tokens.size());
            // Deterministic signal from tokens: v[d] = (sum_tokens + d + 1).
            double tok_sum = 0.0;
            for (const TokenId id : seq.tokens) { tok_sum += static_cast<double>(id); }
            double norm_sq = 0.0;
            for (std::uint32_t d = 0; d < seq.output_dim; ++d) {
                const float raw    = static_cast<float>(tok_sum + static_cast<double>(d + 1U));
                seq.output_dest[d] = raw;
                norm_sq += static_cast<double>(raw) * static_cast<double>(raw);
            }
            if (seq.normalize) {
                const float inv = 1.0F / std::max(static_cast<float>(std::sqrt(norm_sq)),
                                                  ge2::spec::kL2NormEps);
                for (std::uint32_t d = 0; d < seq.output_dim; ++d) { seq.output_dest[d] *= inv; }
            }
        }
        {
            std::lock_guard lock(rec_mutex);
            recorded.push_back({static_cast<std::uint32_t>(sequences.size()), total_toks});
        }
        ++launches;
        return ge2::BatchExecutionStats{
            .used_cuda_graph = true,
            .bucket_cap      = static_cast<std::int32_t>(total_toks),
            .seqs            = static_cast<std::uint32_t>(sequences.size()),
            .tokens          = total_toks,
        };
    }

    std::size_t device_weight_bytes() const noexcept { return 542ULL << 20; }
    std::size_t workspace_device_bytes() const noexcept { return 314ULL << 20; }
    std::size_t peak_workspace_bytes() const noexcept { return peak_ws; }
    void reset_peak_workspace_bytes() noexcept { peak_ws = workspace_device_bytes(); }
    std::size_t io_pinned_bytes() const noexcept { return 2ULL << 20; }
    std::uint64_t graph_launches() const noexcept { return launches.load(); }
    std::uint64_t eager_launches() const noexcept { return 0; }

    std::function<void(std::span<const ge2::EmbeddingBatchSequence>)> on_batch_start;
    mutable std::mutex rec_mutex;
    std::vector<RecordedBatch> recorded;
    std::size_t peak_ws = 314ULL << 20;
    std::atomic<std::uint64_t> launches{0};
};

struct MockModelDef {};

struct MockTypes {
    using ModelDefinition = MockModelDef;
    using Frontend        = ge2::Frontend;
    using Program         = MockProgram;
};

float l2_norm(std::span<const float> v) {
    double s = 0.0;
    for (float x : v) { s += static_cast<double>(x) * static_cast<double>(x); }
    return static_cast<float>(std::sqrt(s));
}

void test_embedding_core_coalescing_splitting_and_cancel() {
    auto tok       = make_synthetic_tokenizer();
    auto cfg       = ge2::parse_text_config(make_canonical_config_json());
    cfg.vocab_size = static_cast<std::uint32_t>(tok->vocab_size());

    auto def  = std::make_shared<const MockModelDef>();
    auto prog = std::make_unique<MockProgram>();
    auto* mock_ptr = prog.get();

    RankDescriptor rank_desc{};
    rank_desc.hardware = "mock-cpu";
    runtime::EmbeddingInstance<MockTypes> instance(def, ge2::Frontend(tok, cfg, /*max_context=*/64),
                                                   std::move(prog), rank_desc, {});

    EngineOptions opts{};
    opts.purpose                    = EnginePurpose::Embedding;
    opts.max_context                = 64;
    opts.embedding.max_batch_tokens = 25;
    opts.embedding.max_batch_seqs   = 4;

    runtime::EmbeddingCore<runtime::EmbeddingInstance<MockTypes>> core(instance, opts);

    // 1. Zero-wait idle fast path (single sequence).
    {
        EmbeddingRequest req{.inputs = {std::vector<TokenId>{5, 6, 7}}, .normalize = true};
        const auto res = core.embed(std::move(req));
        require(res.dimensions == 768, "default dim 768");
        require(res.embeddings.size() == 768, "1 * 768 floats");
        require(res.input_tokens == std::vector<std::uint32_t>{3}, "input_tokens");
        require(res.total_tokens == 3, "total_tokens");
        require(res.batches == 1, "single batch");
        require(std::fabs(l2_norm(res.embeddings) - 1.0F) < 1e-5F, "unit L2 norm");
    }

    // 2. Multi-doc splitting by max_batch_tokens (10 seqs x 10 toks, cap 25 => 2 per batch => 5 batches).
    {
        mock_ptr->recorded.clear();
        EmbeddingRequest req{};
        for (int i = 0; i < 10; ++i) {
            std::vector<TokenId> seq(10, static_cast<TokenId>(10 + i));
            req.inputs.push_back(std::move(seq));
        }
        req.dimensions = 128;
        req.normalize  = false;
        const auto res = core.embed(std::move(req));
        require(res.batches == 5, "10x10 with cap 25 splits into 5 batches");
        require(res.embeddings.size() == 10U * 128U, "reassembled 10x128 floats");
        require(res.total_tokens == 100, "100 total tokens");
        // Verify exact ordering: sequence i has sum = 10*(10+i), v[0] = sum + 1.
        for (int i = 0; i < 10; ++i) {
            const float expected_v0 = static_cast<float>(10 * (10 + i) + 1);
            require(std::fabs(res.embeddings[static_cast<std::size_t>(i) * 128U] - expected_v0) <
                        1e-4F,
                    "split batch preserves exact sequence order");
        }
        for (const auto& b : mock_ptr->recorded) {
            require(b.tokens <= 25 && b.seqs <= 4, "each split batch obeys caps");
        }
    }

    // 3. Multi-doc splitting by max_batch_seqs (7 seqs x 2 toks, seq cap 4 => 4 + 3 = 2 batches).
    {
        mock_ptr->recorded.clear();
        EmbeddingRequest req{};
        for (int i = 0; i < 7; ++i) {
            req.inputs.push_back(std::vector<TokenId>{5, static_cast<TokenId>(6 + i)});
        }
        const auto res = core.embed(std::move(req));
        require(res.batches == 2, "7 seqs with seq cap 4 -> 2 batches");
        require(mock_ptr->recorded.size() == 2 && mock_ptr->recorded[0].seqs == 4 &&
                    mock_ptr->recorded[1].seqs == 3,
                "4 + 3 seq packing");
    }

    // 4. Oversized single doc (> max_batch_tokens=25, <= max_context=64) runs solo cleanly.
    {
        mock_ptr->recorded.clear();
        EmbeddingRequest req{};
        req.inputs.push_back(std::vector<TokenId>(10, 5));  // normal
        req.inputs.push_back(std::vector<TokenId>(40, 7));  // oversized (>25)
        req.inputs.push_back(std::vector<TokenId>(10, 9));  // normal
        req.dimensions = 64;
        req.normalize  = false;
        const auto res = core.embed(std::move(req));
        require(res.batches == 3, "normal + oversized solo + normal = 3 batches");
        require(mock_ptr->recorded.size() == 3 && mock_ptr->recorded[0].tokens == 10 &&
                    mock_ptr->recorded[1].seqs == 1 && mock_ptr->recorded[1].tokens == 40 &&
                    mock_ptr->recorded[2].tokens == 10,
                "oversized doc executes solo");
        require(std::fabs(res.embeddings[0] - 51.0F) < 1e-4F &&
                    std::fabs(res.embeddings[64] - 281.0F) < 1e-4F &&
                    std::fabs(res.embeddings[128] - 91.0F) < 1e-4F,
                "oversized batch outputs preserved in order");
    }

    // 5. Concurrent micro-batch coalescing + heterogeneous Matryoshka/normalize requests!
    {
        mock_ptr->recorded.clear();
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool in_first_batch = false;
        bool release_first  = false;
        std::atomic<int> call_num{0};

        mock_ptr->on_batch_start = [&](std::span<const ge2::EmbeddingBatchSequence>) {
            if (call_num.fetch_add(1) == 0) {
                std::unique_lock lk(gate_mu);
                in_first_batch = true;
                gate_cv.notify_all();
                gate_cv.wait(lk, [&] { return release_first; });
            }
        };

        // Launch blocker request so GPU worker is occupied while 4 concurrent callers arrive.
        std::thread blocker([&] {
            (void)core.embed(EmbeddingRequest{.inputs = {std::vector<TokenId>{5, 5}}});
        });
        {
            std::unique_lock lk(gate_mu);
            gate_cv.wait(lk, [&] { return in_first_batch; });
        }

        // Submit 4 concurrent callers with heterogeneous dimensions & normalize flags!
        std::array<EmbeddingResult, 4> results{};
        std::vector<std::thread> callers;
        const std::array<std::uint32_t, 4> dims{128, 256, 512, 768};
        const std::array<bool, 4> norms{true, false, true, true};
        for (int i = 0; i < 4; ++i) {
            callers.emplace_back([&, i] {
                EmbeddingRequest req{};
                req.inputs.push_back(std::vector<TokenId>{10, static_cast<TokenId>(20 + i)});
                req.dimensions = dims[static_cast<std::size_t>(i)];
                req.normalize  = norms[static_cast<std::size_t>(i)];
                results[static_cast<std::size_t>(i)] = core.embed(std::move(req));
            });
        }

        // Wait until all 4 callers have enqueued behind the active batch, then release!
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (core.snapshot().runtime.requests.submitted < 1 + 1 + 1 + 1 + 1 + 4 &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        // Give the threads a brief moment so all 4 have pushed into queue_.
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        {
            std::lock_guard lk(gate_mu);
            release_first = true;
        }
        gate_cv.notify_all();

        blocker.join();
        for (auto& t : callers) { t.join(); }
        mock_ptr->on_batch_start = nullptr;

        // Batch 0 was blocker (1 seq); batch 1 must have coalesced all 4 concurrent callers!
        require(mock_ptr->recorded.size() == 2 && mock_ptr->recorded[1].seqs == 4 &&
                    mock_ptr->recorded[1].tokens == 8,
                "4 concurrent callers coalesced into 1 ragged batch");
        for (int i = 0; i < 4; ++i) {
            const auto idx = static_cast<std::size_t>(i);
            require(results[idx].dimensions == dims[idx], "heterogeneous dim preserved");
            require(results[idx].embeddings.size() == dims[idx], "heterogeneous size preserved");
            if (norms[idx]) {
                require(std::fabs(l2_norm(results[idx].embeddings) - 1.0F) < 1e-5F,
                        "coalesced normalized output has unit norm");
            } else {
                const float expected_v0 = static_cast<float>(10 + (20 + i) + 1);
                require(std::fabs(results[idx].embeddings[0] - expected_v0) < 1e-4F,
                        "coalesced unnormalized output preserves raw magnitude");
            }
        }
    }

    // 6. Cancellation (pre-cancelled and mid-request between micro-batches).
    {
        CancellationView already_cancelled([] { return true; });
        try {
            (void)core.embed(EmbeddingRequest{.inputs = {std::vector<TokenId>{5, 6}}},
                             already_cancelled);
            require(false, "pre-cancelled request must throw");
        } catch (const RequestError& err) {
            require(err.kind() == RequestErrorKind::Cancelled, "pre-cancelled error kind");
        }

        // Mid-request cancellation: 6 batches needed, cancel after batch 1 starts!
        std::atomic<bool> cancel_flag{false};
        std::atomic<int> batch_count{0};
        mock_ptr->on_batch_start = [&](std::span<const ge2::EmbeddingBatchSequence>) {
            if (batch_count.fetch_add(1) == 0) {
                cancel_flag.store(true, std::memory_order_release);
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
            }
        };
        EmbeddingRequest big{};
        for (int i = 0; i < 12; ++i) { big.inputs.push_back(std::vector<TokenId>(10, 5)); }
        CancellationView mid_cancel([&] { return cancel_flag.load(std::memory_order_acquire); });
        try {
            (void)core.embed(std::move(big), mid_cancel);
            require(false, "mid-cancelled request must throw");
        } catch (const RequestError& err) {
            require(err.kind() == RequestErrorKind::Cancelled, "mid-cancelled error kind");
        }
        mock_ptr->on_batch_start = nullptr;
        require(batch_count.load() < 6, "mid-request cancellation stopped remaining batches");
    }

    // 7. Snapshot & measurement observations.
    {
        const auto snap = core.measure({runtime::MeasurementAction::Begin, false});
        require(snap.status == EngineStatus::Ready, "engine ready in snapshot");
        require(snap.ranks.size() == 1, "single rank snapshot");
        require(snap.ranks[0].memory.allocations.device_weights_bytes == (542ULL << 20),
                "device weight bytes reported");
        require(snap.ranks[0].memory.allocations.workspace_device_bytes == (314ULL << 20),
                "workspace bytes reported");
        require(snap.runtime.requests.completed >= 8, "completed request counter incremented");
        require(snap.runtime.prompt_tokens > 0, "prompt tokens counter incremented");
    }

    core.request_stop();
    require(!core.is_available(), "unavailable after request_stop");

    // 8. Fatal batch failure counts each unique failed request (including coalesced + queued).
    {
        auto fail_prog     = std::make_unique<MockProgram>();
        auto* fail_mock    = fail_prog.get();
        runtime::EmbeddingInstance<MockTypes> fail_instance(
            def, ge2::Frontend(tok, cfg, /*max_context=*/64), std::move(fail_prog), rank_desc, {});
        runtime::EmbeddingCore<runtime::EmbeddingInstance<MockTypes>> fail_core(fail_instance,
                                                                                opts);

        std::mutex fmu;
        std::condition_variable fcv;
        bool in_first  = false;
        bool go_first  = false;
        std::atomic<int> call_idx{0};
        fail_mock->on_batch_start = [&](std::span<const ge2::EmbeddingBatchSequence>) {
            const int n = call_idx.fetch_add(1);
            if (n == 0) {
                std::unique_lock lk(fmu);
                in_first = true;
                fcv.notify_all();
                fcv.wait(lk, [&] { return go_first; });
            } else {
                throw std::runtime_error("injected fatal gpu error");
            }
        };

        std::thread ok_caller([&] {
            (void)fail_core.embed(EmbeddingRequest{.inputs = {std::vector<TokenId>{5, 6}}});
        });
        {
            std::unique_lock lk(fmu);
            fcv.wait(lk, [&] { return in_first; });
        }

        std::atomic<int> caught{0};
        std::thread c1([&] {
            try {
                (void)fail_core.embed(EmbeddingRequest{
                    .inputs = {std::vector<TokenId>{5, 6}, std::vector<TokenId>{7, 8}}});
            } catch (const std::runtime_error&) { ++caught; }
        });
        std::thread c2([&] {
            try {
                (void)fail_core.embed(EmbeddingRequest{.inputs = {std::vector<TokenId>{9, 10}}});
            } catch (const std::runtime_error&) { ++caught; }
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        {
            std::lock_guard lk(fmu);
            go_first = true;
        }
        fcv.notify_all();
        ok_caller.join();
        c1.join();
        c2.join();

        require(caught.load() == 2, "both coalesced callers received fatal exception");
        const auto fail_snap = fail_core.snapshot();
        require(fail_snap.status == EngineStatus::Failed, "failed status published");
        require(fail_snap.runtime.requests.failed == 2,
                "stats_failed counts unique failed requests (2)");
    }
}

#if !defined(NINFER_GEMMA_EMBEDDING2_HOST_ONLY)
float cosine_similarity(std::span<const float> a, std::span<const float> b) {
    require(a.size() == b.size() && !a.empty(), "cosine_similarity size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

std::string read_env_var(const char* name) {
#if defined(_WIN32)
    char* raw        = nullptr;
    std::size_t size = 0;
    if (_dupenv_s(&raw, &size, name) != 0 || raw == nullptr) { return {}; }
    std::string out(raw);
    std::free(raw);
    return out;
#else
    const char* raw = std::getenv(name);
    return raw != nullptr ? std::string(raw) : std::string{};
#endif
}

int run_gpu_test() {
    const std::string env_path = read_env_var("NINFER_GEMMA_EMBEDDING2_ARTIFACT");
    if (env_path.empty() || !std::filesystem::exists(env_path)) {
        std::cout << "[SKIP] NINFER_GEMMA_EMBEDDING2_ARTIFACT not set or absent\n";
        return 77;
    }

    EngineOptions opts{};
    opts.artifact_path              = env_path;
    opts.purpose                    = EnginePurpose::Embedding;
    opts.max_context                = 8192;
    opts.embedding.max_batch_tokens = 8192;
    opts.embedding.max_batch_seqs   = 256;
    opts.use_cuda_graph             = true;

    Engine engine(std::move(opts));
    require(engine.purpose() == EnginePurpose::Embedding, "engine purpose Embedding");
    require(engine.description().embedding_dim == 768, "engine description embedding_dim == 768");

    const std::vector<std::string> texts{
        "hello",
        "task: search result | query: what is the capital of France?",
        "title: none | text: Paris is the capital and largest city of France.",
    };

    // Single-query baseline vs ragged batch-3 parity.
    std::vector<std::vector<float>> singles;
    for (const auto& t : texts) {
        const auto res = engine.embed(EmbeddingRequest{.inputs = {t}});
        require(res.dimensions == 768 && res.embeddings.size() == 768, "single dim 768");
        require(std::fabs(l2_norm(res.embeddings) - 1.0F) < 1e-4F, "single unit L2 norm");
        singles.push_back(res.embeddings);
    }

    EmbeddingRequest batch_req{};
    for (const auto& t : texts) { batch_req.inputs.push_back(t); }
    const auto batch_res = engine.embed(std::move(batch_req));
    require(batch_res.dimensions == 768 && batch_res.embeddings.size() == texts.size() * 768U,
            "batch-3 output shape");
    for (std::size_t i = 0; i < texts.size(); ++i) {
        const std::span<const float> row(batch_res.embeddings.data() + i * 768U, 768U);
        const float cos = cosine_similarity(singles[i], row);
        require(cos >= 0.9999F, "ragged batch-3 matches batch-1 (cos=" + std::to_string(cos) + ")");
    }

    // Matryoshka truncation check.
    for (const std::uint32_t dim : ge2::spec::kMatryoshkaDims) {
        const auto mres = engine.embed(
            EmbeddingRequest{.inputs = {texts[0]}, .dimensions = dim, .normalize = true});
        require(mres.dimensions == dim && mres.embeddings.size() == dim, "matryoshka dim");
        require(std::fabs(l2_norm(mres.embeddings) - 1.0F) < 1e-4F, "matryoshka unit norm");
    }

    const auto snap = engine.snapshot();
    require(snap.ranks.size() == 1 && snap.ranks[0].memory.allocations.device_weights_bytes > 0 &&
                snap.ranks[0].memory.allocations.workspace_device_bytes > 0,
            "snapshot reports GPU VRAM allocations");

    // Eager execution path (use_cuda_graph = false): exercises preallocated eager layout & parity.
    {
        EngineOptions eager_opts{};
        eager_opts.artifact_path              = env_path;
        eager_opts.purpose                    = EnginePurpose::Embedding;
        eager_opts.max_context                = 8192;
        eager_opts.embedding.max_batch_tokens = 8192;
        eager_opts.embedding.max_batch_seqs   = 256;
        eager_opts.use_cuda_graph             = false;

        Engine eager_engine(std::move(eager_opts));
        EmbeddingRequest eager_req{};
        for (const auto& t : texts) { eager_req.inputs.push_back(t); }
        const auto eager_res = eager_engine.embed(std::move(eager_req));
        require(eager_res.dimensions == 768 && eager_res.embeddings.size() == texts.size() * 768U,
                "eager batch-3 output shape");
        for (std::size_t i = 0; i < texts.size(); ++i) {
            const std::span<const float> row(eager_res.embeddings.data() + i * 768U, 768U);
            require(std::fabs(l2_norm(row) - 1.0F) < 1e-4F, "eager unit L2 norm");
            const float cos = cosine_similarity(singles[i], row);
            require(cos >= 0.9999F,
                    "eager matches graph batch-1 (cos=" + std::to_string(cos) + ")");
        }
    }

    std::cout << "[PASS] GemmaEmbedding2 GPU parity test passed\n";
    return 0;
}
#endif

} // namespace

int main(int argc, char** argv) {
    bool run_host = true;
    bool run_gpu  = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--host") {
            run_host = true;
            run_gpu  = false;
        } else if (arg == "--gpu") {
            run_host = false;
            run_gpu  = true;
        }
    }

    try {
        if (run_host) {
            test_config_and_registry();
            test_graph_bucket_ladder();
            test_frontend_wrapping_and_truncation();
            test_embedding_core_coalescing_splitting_and_cancel();
            std::cout << "[PASS] GemmaEmbedding2 host unit tests passed\n";
        }
        if (run_gpu) {
#if !defined(NINFER_GEMMA_EMBEDDING2_HOST_ONLY)
            return run_gpu_test();
#else
            std::cout << "[SKIP] built with NINFER_GEMMA_EMBEDDING2_HOST_ONLY\n";
            return 77;
#endif
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[FAIL] " << error.what() << "\n";
        return 1;
    }
}
