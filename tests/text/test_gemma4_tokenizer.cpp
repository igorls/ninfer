#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Json = nlohmann::json;
using ninfer::text::ByteSpan;
using ninfer::text::DecodeOptions;
using ninfer::text::EncodeOptions;
using ninfer::text::Tokenizer;
using ninfer::text::TokenizerResources;

constexpr std::string_view kMetaspace = "\xE2\x96\x81";

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

std::string make_synthetic_gemma4_tokenizer_json() {
    Json vocab = Json::object();
    vocab["<pad>"] = 0;
    vocab["<eos>"] = 1;
    vocab["<bos>"] = 2;
    vocab["<unk>"] = 3;
    vocab["<mask>"] = 4;
    vocab["<|image|>"] = 5;

    int next_id = 6;
    constexpr char kHex[] = "0123456789ABCDEF";
    for (int b = 0; b < 256; ++b) {
        std::string name = "<0x00>";
        name[3] = kHex[(b >> 4) & 0xF];
        name[4] = kHex[b & 0xF];
        vocab[name] = next_id++;
    }

    const std::vector<std::string> pieces = {
        std::string(kMetaspace),
        "h", "e", "l", "o", "w", "r", "d", ">", "<", "/", "a", "b", "0", "x",
        "he", "ll", "hel", "hell", "hello",
        std::string(kMetaspace) + "h",
        std::string(kMetaspace) + "hello",
        std::string(kMetaspace) + "w",
        std::string(kMetaspace) + "world",
        "wo", "wor", "worl", "world",
        std::string(kMetaspace) + "<",
        std::string(kMetaspace) + "</",
        std::string(">") + std::string(kMetaspace) + "</",
        "\n", "\n\n",
    };
    for (const auto& piece : pieces) {
        if (!vocab.contains(piece)) { vocab[piece] = next_id++; }
    }

    Json merges = Json::array({
        Json::array({"h", "e"}),
        Json::array({"he", "l"}),
        Json::array({"hel", "l"}),
        Json::array({"hell", "o"}),
        Json::array({std::string(kMetaspace), "hello"}),
        Json::array({"w", "o"}),
        Json::array({"wo", "r"}),
        Json::array({"wor", "l"}),
        Json::array({"worl", "d"}),
        Json::array({std::string(kMetaspace), "world"}),
        Json::array({std::string(kMetaspace), "<"}),
        Json::array({std::string(kMetaspace) + "<", "/"}),
        Json::array({">", std::string(kMetaspace) + "</"}),
        Json::array({"\n", "\n"}),
    });

    Json added = Json::array();
    for (const auto& [id, content] : std::vector<std::pair<int, std::string>>{
             {0, "<pad>"}, {1, "<eos>"}, {2, "<bos>"}, {3, "<unk>"}, {4, "<mask>"}, {5, "<|image|>"}}) {
        added.push_back(Json{
            {"id", id},
            {"content", content},
            {"single_word", false},
            {"lstrip", false},
            {"rstrip", false},
            {"normalized", false},
            {"special", true},
        });
    }

    Json root{
        {"version", "1.0"},
        {"truncation", nullptr},
        {"padding", nullptr},
        {"added_tokens", added},
        {"normalizer",
         Json{{"type", "Replace"}, {"pattern", Json{{"String", " "}}}, {"content", kMetaspace}}},
        {"pre_tokenizer",
         Json{{"type", "Split"},
              {"pattern", Json{{"String", " "}}},
              {"behavior", "MergedWithPrevious"},
              {"invert", false}}},
        {"post_processor",
         Json{{"type", "TemplateProcessing"},
              {"single",
               Json::array({Json{{"SpecialToken", Json{{"id", "<bos>"}, {"type_id", 0}}}},
                            Json{{"Sequence", Json{{"id", "A"}, {"type_id", 0}}}},
                            Json{{"SpecialToken", Json{{"id", "<eos>"}, {"type_id", 0}}}}})},
              {"pair", Json::array()},
              {"special_tokens",
               Json{{"<bos>", Json{{"id", "<bos>"}, {"ids", Json::array({2})}, {"tokens", Json::array({"<bos>"})}}},
                    {"<eos>", Json{{"id", "<eos>"}, {"ids", Json::array({1})}, {"tokens", Json::array({"<eos>"})}}}}}}},
        {"decoder",
         Json{{"type", "Sequence"},
              {"decoders",
               Json::array({Json{{"type", "Replace"},
                                 {"pattern", Json{{"String", kMetaspace}}},
                                 {"content", " "}},
                            Json{{"type", "ByteFallback"}},
                            Json{{"type", "Fuse"}}})}}},
        {"model",
         Json{{"type", "BPE"},
              {"dropout", nullptr},
              {"unk_token", "<unk>"},
              {"continuing_subword_prefix", nullptr},
              {"end_of_word_suffix", nullptr},
              {"fuse_unk", true},
              {"byte_fallback", true},
              {"ignore_merges", false},
              {"vocab", vocab},
              {"merges", merges}}},
    };
    return root.dump();
}

int test_synthetic_gemma4() {
    int fails = 0;
    const std::string tok_json = make_synthetic_gemma4_tokenizer_json();
    const std::string tok_cfg = R"({"bos_token":"<bos>","eos_token":"<eos>","pad_token":"<pad>","unk_token":"<unk>"})";
    const Tokenizer tok(TokenizerResources{tok_json, tok_cfg});

    // Post-processor special IDs parsed cleanly.
    fails += check(tok.post_prefix_token_ids().size() == 1 && tok.post_prefix_token_ids()[0] == 2,
                   "synthetic post_prefix_token_ids == {2}");
    fails += check(tok.post_suffix_token_ids().size() == 1 && tok.post_suffix_token_ids()[0] == 1,
                   "synthetic post_suffix_token_ids == {1}");
    fails += check(tok.is_special_token(0) && tok.is_special_token(1) && tok.is_special_token(2) &&
                       tok.is_special_token(3) && tok.is_special_token(5),
                   "synthetic special token flags");

    // No leading space prefix: "hello" != " hello".
    const auto id_hello = tok.encode("hello");
    const auto id_sp_hello = tok.encode(" hello");
    fails += check(id_hello.size() == 1, "synthetic 'hello' -> 1 token");
    fails += check(id_sp_hello.size() == 1, "synthetic ' hello' -> 1 token");
    fails += check(id_hello[0] != id_sp_hello[0], "synthetic no leading space prefix");
    fails += check(tok.decode(id_hello) == "hello", "synthetic decode 'hello'");
    fails += check(tok.decode(id_sp_hello) == " hello", "synthetic decode ' hello'");

    // Default encode omits BOS/EOS; add_special_tokens=true wraps [2] + ids + [1].
    const auto sp_hello = tok.encode("hello", EncodeOptions{.add_special_tokens = true});
    fails += check(sp_hello.size() == 3 && sp_hello[0] == 2 && sp_hello[1] == id_hello[0] &&
                       sp_hello[2] == 1,
                   "synthetic add_special_tokens wraps [2, id, 1]");
    fails += check(tok.decode(sp_hello, DecodeOptions{.skip_special_tokens = true}) == "hello",
                   "synthetic skip_special_tokens decode");
    const auto sp_empty = tok.encode("", EncodeOptions{.add_special_tokens = true});
    fails += check(sp_empty == std::vector<int>({2, 1}), "synthetic empty with special tokens -> [2, 1]");
    const auto sp_limited =
        tok.encode("hello world", EncodeOptions{.max_tokens = 2, .add_special_tokens = true});
    fails += check(sp_limited.size() == 2 && sp_limited[0] == 2 && sp_limited[1] == id_hello[0],
                   "synthetic add_special_tokens respects max_tokens");

    // Cross-metaspace merge "> </" works because Split(" ", MergedWithPrevious) runs after Replace.
    const auto cross = tok.encode("> </");
    fails += check(cross.size() == 1 && tok.decode(cross) == "> </",
                   "synthetic cross-metaspace merge '> </'");

    // Byte fallback on multi-byte out-of-vocab UTF-8 and NUL/CR; literal "<0x00>" is NOT byte 0.
    const std::string fallback_input("\xF4\x8F\xBF\xBF\r\0", 6); // U+10FFFF + \r + \0
    const auto fb_ids = tok.encode(fallback_input);
    fails += check(fb_ids == std::vector<int>({6 + 0xF4, 6 + 0x8F, 6 + 0xBF, 6 + 0xBF, 6 + 0x0D, 6 + 0x00}),
                   "synthetic byte_fallback exact IDs");
    fails += check(tok.decode(fb_ids) == fallback_input, "synthetic byte_fallback round-trip");

    const auto lit_hex = tok.encode("<0x00>");
    fails += check(lit_hex.size() == 6 && lit_hex[0] != 6,
                   "synthetic literal '<0x00>' does not emit raw byte token");

    // Added tokens inside ordinary text split cleanly and preserve surrounding spaces.
    const auto with_added = tok.encode("hello <|image|> world");
    fails += check(with_added.size() == 4 && with_added[0] == id_hello[0] && with_added[2] == 5 &&
                       tok.decode(with_added) == "hello <|image|> world",
                   "synthetic added token inside text");

    // encode_with_boundaries maps raw byte offsets across 1->3 byte space expansion.
    const std::string boundary_text = "hello world";
    const std::vector<std::size_t> markers = {0, 5, 6, 11};
    const auto bres = tok.encode_with_boundaries(boundary_text, markers);
    fails += check(bres.input_ids.size() == 2, "synthetic boundary encode length");
    fails += check(bres.boundaries[0].exact_frontier == std::optional<std::size_t>(0),
                   "boundary at 0");
    fails += check(bres.boundaries[1].exact_frontier == std::optional<std::size_t>(1),
                   "boundary at 5 (before space)");
    fails += check(!bres.boundaries[2].exact_frontier.has_value(),
                   "boundary at 6 (inside ' world' token) is not exact");
    fails += check(bres.boundaries[3].exact_frontier == std::optional<std::size_t>(2),
                   "boundary at 11 (end)");

    // Conflicting added_token overlapping model.vocab with different content must throw.
    Json bad = Json::parse(tok_json);
    bad["added_tokens"][0]["content"] = "<wrong_pad>";
    bool threw = false;
    try {
        (void)Tokenizer(TokenizerResources{bad.dump(), tok_cfg});
    } catch (const std::invalid_argument&) { threw = true; }
    fails += check(threw, "conflicting vocab/added_tokens overlap must throw");

    return fails;
}

std::uint64_t read_u64_le(const char* p) {
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<std::uint64_t>(static_cast<unsigned char>(p[i])) << (8 * i);
    }
    return v;
}

std::pair<std::string, std::string> read_tokenizer_from_v3_artifact(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot open artifact: " + path.string()); }
    char header[32]{};
    in.read(header, sizeof(header));
    if (!in || std::memcmp(header, "NINFER\0\x03", 8) != 0) {
        throw std::runtime_error("not a NInfer v3 artifact: " + path.string());
    }
    const std::uint64_t dir_bytes = read_u64_le(header + 8);
    std::string dir_str(static_cast<std::size_t>(dir_bytes), '\0');
    in.read(dir_str.data(), static_cast<std::streamsize>(dir_bytes));
    if (!in) { throw std::runtime_error("truncated v3 directory"); }

    const Json dir = Json::parse(dir_str);
    const std::uint64_t payload_start = 32 + dir_bytes;
    const auto& res_map = dir.at("components").at("text").at("resources");
    const std::string tok_id = res_map.at("tokenizer.json").get<std::string>();
    const std::string cfg_id = res_map.at("tokenizer_config.json").get<std::string>();

    std::string tok_json;
    std::string tok_cfg;
    for (const Json& obj : dir.at("objects")) {
        const std::string id = obj.at("id").get<std::string>();
        if (id != tok_id && id != cfg_id) { continue; }
        const std::uint64_t offset = obj.at("offset").get<std::uint64_t>();
        const std::uint64_t bytes = obj.at("bytes").get<std::uint64_t>();
        std::string buf(static_cast<std::size_t>(bytes), '\0');
        in.seekg(static_cast<std::streamoff>(payload_start + offset), std::ios::beg);
        in.read(buf.data(), static_cast<std::streamsize>(bytes));
        if (!in) { throw std::runtime_error("truncated resource object " + id); }
        if (id == tok_id) {
            tok_json = std::move(buf);
        } else {
            tok_cfg = std::move(buf);
        }
    }
    if (tok_json.empty() || tok_cfg.empty()) {
        throw std::runtime_error("missing tokenizer resource objects in v3 artifact");
    }
    return {std::move(tok_json), std::move(tok_cfg)};
}

int test_real_artifact(const std::filesystem::path& artifact_path) {
    int fails = 0;
    const auto [tok_json, tok_cfg] = read_tokenizer_from_v3_artifact(artifact_path);
    const Tokenizer tok(TokenizerResources{tok_json, tok_cfg});

    fails += check(tok.vocab_size() == 262144, "real vocab_size == 262144");
    fails += check(tok.has_exact_token_domain(262144), "real exact token domain 262144");
    fails += check(tok.post_prefix_token_ids().size() == 1 && tok.post_prefix_token_ids()[0] == 2,
                   "real BOS prefix == 2");
    fails += check(tok.post_suffix_token_ids().size() == 1 && tok.post_suffix_token_ids()[0] == 1,
                   "real EOS suffix == 1");

    // 4 canonical #508 oracle prompts (verified against HF tokenizers & live Ollama):
    const std::string s1 = "task: search result | query: What causes the northern lights?";
    const std::string s2 =
        "title: none | text: The northern lights (aurora borealis) are caused by charged particles "
        "from the sun colliding with Earth's upper atmosphere.";
    const std::string base_sent =
        "In 2026, Blackwell GPUs with high-bandwidth HBM3e memory enable ultra-low-latency "
        "bidirectional transformer embedding engines using fused FlashAttention and CUDA graphs. ";
    std::string s3 = "title: Blackwell | text: ";
    for (int i = 0; i < 45; ++i) { s3 += base_sent; }
    const std::string s4 = "hello";

    const std::vector<int> expected_s1 = {
        2, 8071, 236787, 3927, 1354, 1109, 7609, 236787, 2900, 9454, 506, 16962, 11544, 236881, 1,
    };
    const std::vector<int> expected_s2 = {
        2,     3250,  236787, 7293,   1109,  1816,  236787, 669,    16962, 11544,  568,
        3633,  3509,  31361,  17037,  236768, 659,   7321,   684,    11055, 10390,  699,
        506,   3768,  122099, 607,    10824, 236789, 236751, 7593,   11661, 236761, 1,
    };
    const std::vector<int> expected_s4 = {2, 23391, 1};

    const EncodeOptions with_sp{.add_special_tokens = true};

    const auto got_s1 = tok.encode(s1, with_sp);
    fails += check(got_s1 == expected_s1,
                   "s1 exact match (got len=" + std::to_string(got_s1.size()) + ", expected 15)");

    const auto got_s2 = tok.encode(s2, with_sp);
    fails += check(got_s2 == expected_s2,
                   "s2 exact match (got len=" + std::to_string(got_s2.size()) + ", expected 33)");

    const auto got_s3 = tok.encode(s3, with_sp);
    fails += check(got_s3.size() == 1629,
                   "s3 length == 1629 (got " + std::to_string(got_s3.size()) + ")");
    if (got_s3.size() == 1629) {
        const std::vector<int> first6(got_s3.begin(), got_s3.begin() + 6);
        const std::vector<int> last6(got_s3.end() - 6, got_s3.end());
        fails += check(first6 == std::vector<int>({2, 3250, 236787, 104091, 1109, 1816}),
                       "s3 first 6 IDs match oracle");
        fails += check(last6 == std::vector<int>({532, 182377, 21338, 236761, 236743, 1}),
                       "s3 last 6 IDs match oracle");
    }
    fails += check(tok.decode(got_s3, DecodeOptions{.skip_special_tokens = true}) == s3,
                   "s3 decode round-trip");

    const auto got_s4 = tok.encode(s4, with_sp);
    fails += check(got_s4 == expected_s4,
                   "s4 exact match (got len=" + std::to_string(got_s4.size()) + ", expected 3)");

    // Default encode(text) omits BOS/EOS.
    const auto raw_s4 = tok.encode(s4);
    fails += check(raw_s4 == std::vector<int>({23391}), "default encode('hello') == {23391}");

    // Edge cases matching HF tokenizers oracle:
    fails += check(tok.encode(" hello", with_sp) == std::vector<int>({2, 29104, 1}),
                   "' hello' == {2, 29104, 1}");
    fails += check(tok.encode("> </", with_sp) == std::vector<int>({2, 107068, 1}),
                   "'> </' == {2, 107068, 1}");
    fails += check(tok.encode("a   b\t\tc\n\nd\r\ne") ==
                       std::vector<int>({236746, 139, 236763, 255969, 236755, 108, 236753, 251, 107, 236744}),
                   "multi-whitespace + CR byte fallback exact IDs");
    constexpr char kRareBytes[] = "\xF4\x8F\xBF\xBF \xE2\x98\x83 \0 \x7F";
    const std::string rare(kRareBytes, sizeof(kRareBytes) - 1);
    const auto rare_ids = tok.encode(rare);
    fails += check(rare_ids == std::vector<int>({482, 381, 429, 429, 236743, 246690, 236743, 238, 236743, 251541}),
                   "rare_char byte_fallback exact IDs");
    fails += check(tok.decode(rare_ids) == rare, "rare_char decode round-trip");
    const std::string emoji =
        "\xF0\x9F\x91\xA8\xE2\x80\x8D\xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x91\xA7\xE2\x80\x8D\xF0\x9F\x91\xA6"
        "\xF0\x9F\x91\x8D\xF0\x9F\x8F\xBD \xF0\x9F\x9A\x80";
    const auto emoji_ids = tok.encode(emoji);
    fails += check(emoji_ids == std::vector<int>({243874, 237243, 243767, 237243, 244814, 237243,
                                                  244990, 240493, 242713, 236743, 242015}),
                   "emoji exact IDs");
    fails += check(tok.decode(emoji_ids) == emoji, "emoji decode round-trip");

    const auto sp_in_text = tok.encode("hello <bos> <|image|> world");
    fails += check(sp_in_text == std::vector<int>({23391, 236743, 2, 236743, 258880, 1902}),
                   "special tokens inside text exact IDs");

    std::cout << "real artifact oracle passed: s1=" << got_s1.size()
              << " s2=" << got_s2.size() << " s3=" << got_s3.size()
              << " s4=" << got_s4.size() << '\n';
    return fails;
}

} // namespace

int main(int argc, char** argv) {
    try {
        int fails = test_synthetic_gemma4();
        std::filesystem::path artifact_path;
        for (int i = 1; i < argc; ++i) {
            if (std::string_view(argv[i]) == "--artifact" && i + 1 < argc) {
                artifact_path = argv[++i];
            }
        }
        if (artifact_path.empty()) {
            if (const char* env = std::getenv("NINFER_GEMMA_EMBEDDING2_ARTIFACT")) {
                if (*env != '\0') { artifact_path = env; }
            }
        }
        if (!artifact_path.empty() && std::filesystem::is_regular_file(artifact_path)) {
            fails += test_real_artifact(artifact_path);
        }
        if (fails == 0) {
            std::cout << "test_gemma4_tokenizer: PASS\n";
            return 0;
        }
        return 1;
    } catch (const std::exception& ex) {
        std::cerr << "UNHANDLED EXCEPTION: " << ex.what() << '\n';
        return 1;
    }
}
