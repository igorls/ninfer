#include "text/tokenizer.h"

#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ninfer::text {
namespace {

using Json    = nlohmann::json;
namespace uni = ninfer::text::unicode_internal;

constexpr std::int64_t kMaxTokenId = 1'000'000;

constexpr std::string_view kQwenSplitPattern =
    R"qwen((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)qwen";

constexpr std::string_view kQwenLettersSplitPattern =
    R"qwen((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)qwen";

constexpr std::string_view kLetterDigit3Pattern =
    R"glm((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)glm";

constexpr std::string_view kO200kSplitPattern =
    R"o200k([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)o200k";

constexpr std::string_view kMetaspaceUtf8 = "\xE2\x96\x81"; // U+2581 LOWER ONE EIGHTH BLOCK

int parse_token_id(const Json& value, const char* field, std::string_view label);

struct ParsedPipeline {
    BpePipeline pipeline;
    std::optional<std::string> unk_token;
    std::vector<int> post_prefix_ids;
    std::vector<int> post_suffix_ids;
};

void parse_template_post_processor(const Json& post, std::vector<int>& prefix_ids,
                                   std::vector<int>& suffix_ids) {
    const auto fail = [](const char* field) {
        throw std::invalid_argument(std::string("tokenizer.json ") + field +
                                    " is not supported by the tokenizer");
    };
    if (!post.contains("single") || !post["single"].is_array() ||
        !post.contains("special_tokens") || !post["special_tokens"].is_object()) {
        fail("post_processor");
    }
    const Json& special_tokens = post["special_tokens"];
    bool seen_sequence         = false;
    for (const Json& entry : post["single"]) {
        if (!entry.is_object() || entry.size() != 1) { fail("post_processor.single"); }
        if (entry.contains("Sequence")) {
            if (seen_sequence || !entry["Sequence"].is_object() ||
                entry["Sequence"].value("id", std::string{}) != "A") {
                fail("post_processor.single.Sequence");
            }
            seen_sequence = true;
            continue;
        }
        if (entry.contains("SpecialToken") && entry["SpecialToken"].is_object()) {
            const std::string key = entry["SpecialToken"].value("id", std::string{});
            if (key.empty() || !special_tokens.contains(key) ||
                !special_tokens[key].is_object() || !special_tokens[key].contains("ids") ||
                !special_tokens[key]["ids"].is_array() || special_tokens[key]["ids"].empty()) {
                fail("post_processor.special_tokens");
            }
            auto& target = seen_sequence ? suffix_ids : prefix_ids;
            for (const Json& id_val : special_tokens[key]["ids"]) {
                target.push_back(parse_token_id(id_val, "post_processor.special_tokens.ids",
                                                "tokenizer.json"));
            }
            continue;
        }
        fail("post_processor.single");
    }
    if (!seen_sequence) { fail("post_processor.single"); }
}

ParsedPipeline parse_pipeline(const Json& root, const Json& model) {
    const auto require = [](bool valid, const char* field) {
        if (!valid) {
            throw std::invalid_argument(std::string("tokenizer.json ") + field +
                                        " is not supported by the tokenizer");
        }
    };
    const auto type = [](const Json& value, const char* name) {
        return value.is_object() && value.contains("type") && value["type"] == name;
    };
    const auto is_replace_string = [&](const Json& value, std::string_view from,
                                       std::string_view to) {
        return type(value, "Replace") && value.contains("pattern") &&
               value["pattern"].is_object() &&
               value["pattern"].value("String", std::string{}) == from &&
               value.value("content", std::string{}) == to;
    };

    ParsedPipeline parsed;
    BpePipeline& pipeline = parsed.pipeline;

    const bool is_gemma4_normalizer =
        root.contains("normalizer") &&
        is_replace_string(root["normalizer"], " ", kMetaspaceUtf8);

    if (is_gemma4_normalizer) {
        pipeline.replace_space_metaspace = true;
        pipeline.alphabet                = BpeAlphabet::UnicodeByteFallback;

        require(root.contains("pre_tokenizer"), "pre_tokenizer");
        const auto& pre = root["pre_tokenizer"];
        require(type(pre, "Split") && pre.contains("pattern") && pre["pattern"].is_object() &&
                    pre["pattern"].value("String", std::string{}) == " " &&
                    pre.value("behavior", std::string{}) == "MergedWithPrevious" &&
                    pre.value("invert", Json(false)) == false,
                "pre_tokenizer");
        pipeline.split = BpeSplit::SplitSpaceMergedWithPrevious;

        require(root.contains("decoder") && type(root["decoder"], "Sequence") &&
                    root["decoder"].contains("decoders") &&
                    root["decoder"]["decoders"].is_array() &&
                    root["decoder"]["decoders"].size() == 3,
                "decoder");
        const auto& dec = root["decoder"]["decoders"];
        require(is_replace_string(dec[0], kMetaspaceUtf8, " ") && type(dec[1], "ByteFallback") &&
                    type(dec[2], "Fuse"),
                "decoder");

        if (root.contains("post_processor") && !root["post_processor"].is_null()) {
            require(type(root["post_processor"], "TemplateProcessing"), "post_processor");
            parse_template_post_processor(root["post_processor"], parsed.post_prefix_ids,
                                          parsed.post_suffix_ids);
        }

        if (model.contains("dropout") && !model["dropout"].is_null()) {
            require(model["dropout"].is_number() && model["dropout"] == 0, "model.dropout");
        }
        for (const char* field : {"continuing_subword_prefix", "end_of_word_suffix"}) {
            require(!model.contains(field) || model[field].is_null() || model[field] == "", field);
        }
        require(!model.contains("ignore_merges") || model["ignore_merges"].is_boolean(),
                "model.ignore_merges");
        pipeline.ignore_merges = model.value("ignore_merges", false);
        require(!model.contains("byte_fallback") || model["byte_fallback"].is_boolean(),
                "model.byte_fallback");
        pipeline.byte_fallback = model.value("byte_fallback", false);
        require(pipeline.byte_fallback, "model.byte_fallback");
        require(!model.contains("fuse_unk") || model["fuse_unk"].is_boolean(), "model.fuse_unk");
        pipeline.fuse_unk = model.value("fuse_unk", false);
        if (model.contains("unk_token") && !model["unk_token"].is_null()) {
            require(model["unk_token"].is_string(), "model.unk_token");
            parsed.unk_token = model["unk_token"].get<std::string>();
        }
        return parsed;
    }

    if (root.contains("normalizer") && !root["normalizer"].is_null()) {
        require(type(root["normalizer"], "NFC"), "normalizer");
        pipeline.normalize_nfc = true;
    }
    require(root.contains("pre_tokenizer"), "pre_tokenizer");
    {
        const auto& pre = root["pre_tokenizer"];
        require(type(pre, "Sequence") && pre.contains("pretokenizers") &&
                    pre["pretokenizers"].is_array() && pre["pretokenizers"].size() == 2,
                "pre_tokenizer");
        const auto& split = pre["pretokenizers"][0];
        const auto& bytes = pre["pretokenizers"][1];
        require(type(split, "Split") && split.contains("pattern") && split["pattern"].is_object() &&
                    split.value("behavior", std::string{}) == "Isolated" &&
                    split.value("invert", Json(false)) == false,
                "pre_tokenizer.Split");
        const auto pattern = split["pattern"].value("Regex", std::string{});
        require(pattern == kQwenSplitPattern || pattern == kQwenLettersSplitPattern ||
                    pattern == kLetterDigit3Pattern || pattern == kO200kSplitPattern,
                "pre_tokenizer.Split.pattern");
        if (pattern == kQwenSplitPattern) {
            pipeline.split = BpeSplit::LetterMarkDigit1;
        } else if (pattern == kQwenLettersSplitPattern) {
            pipeline.split = BpeSplit::LetterDigit1;
        } else if (pattern == kLetterDigit3Pattern) {
            pipeline.split = BpeSplit::LetterDigit3;
        } else {
            pipeline.split = BpeSplit::O200k;
        }
        require(type(bytes, "ByteLevel") && bytes.value("add_prefix_space", Json(true)) == false &&
                    bytes.value("use_regex", Json(true)) == false,
                "pre_tokenizer.ByteLevel");
    }
    require(root.contains("decoder") && type(root["decoder"], "ByteLevel"), "decoder");
    if (root.contains("post_processor") && !root["post_processor"].is_null()) {
        require(type(root["post_processor"], "ByteLevel"), "post_processor");
    }
    if (model.contains("dropout") && !model["dropout"].is_null()) {
        require(model["dropout"].is_number() && model["dropout"] == 0, "model.dropout");
    }
    for (const char* field : {"continuing_subword_prefix", "end_of_word_suffix"}) {
        require(!model.contains(field) || model[field].is_null() || model[field] == "", field);
    }
    require(!model.contains("ignore_merges") || model["ignore_merges"].is_boolean(),
            "model.ignore_merges");
    pipeline.ignore_merges = model.value("ignore_merges", false);
    require(!model.contains("unk_token") || model["unk_token"].is_null(), "model.unk_token");
    require(model.value("byte_fallback", Json(false)) == false, "model.byte_fallback");
    return parsed;
}

struct VocabMetadata {
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_set<int> occupied_ids;
};

Json read_json_asset(std::string_view contents, std::string_view label) {
    try {
        return Json::parse(contents);
    } catch (const nlohmann::json::exception& ex) {
        throw std::invalid_argument("malformed " + std::string(label) + ": " + ex.what());
    }
}

const Json& require_object_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field)) {
        throw std::invalid_argument("missing field " + std::string(field) + " in " +
                                    std::string(label));
    }
    const Json& value = object.at(field);
    if (!value.is_object()) {
        throw std::invalid_argument("field " + std::string(field) + " must be object in " +
                                    std::string(label));
    }
    return value;
}

const Json& require_array_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field)) {
        throw std::invalid_argument("missing field " + std::string(field) + " in " +
                                    std::string(label));
    }
    const Json& value = object.at(field);
    if (!value.is_array()) {
        throw std::invalid_argument("field " + std::string(field) + " must be array in " +
                                    std::string(label));
    }
    return value;
}

int parse_token_id(const Json& value, const char* field, std::string_view label) {
    if (!value.is_number_integer()) {
        throw std::invalid_argument("field " + std::string(field) + " must be integer in " +
                                    std::string(label));
    }
    if (value.is_number_unsigned()) {
        const std::uint64_t id = value.get<std::uint64_t>();
        if (id > static_cast<std::uint64_t>(kMaxTokenId)) {
            throw std::invalid_argument("field " + std::string(field) + " id is out of range in " +
                                        std::string(label));
        }
        return static_cast<int>(id);
    }

    const std::int64_t id = value.get<std::int64_t>();
    if (id < 0) {
        throw std::invalid_argument("field " + std::string(field) + " has negative id in " +
                                    std::string(label));
    }
    if (id > kMaxTokenId) {
        throw std::invalid_argument("field " + std::string(field) + " id is out of range in " +
                                    std::string(label));
    }
    return static_cast<int>(id);
}

std::string require_string_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field) || !object.at(field).is_string()) {
        throw std::invalid_argument("field " + std::string(field) + " must be string in " +
                                    std::string(label));
    }
    return object.at(field).get<std::string>();
}

bool require_bool_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field) || !object.at(field).is_boolean()) {
        throw std::invalid_argument("field " + std::string(field) + " must be boolean in " +
                                    std::string(label));
    }
    return object.at(field).get<bool>();
}

VocabMetadata load_vocab(const Json& model, std::string_view label) {
    if (!model.contains("type") || !model.at("type").is_string() ||
        model.at("type").get<std::string>() != "BPE") {
        throw std::invalid_argument("field model.type must be BPE in " + std::string(label));
    }
    const Json& vocab = require_object_field(model, "vocab", label);
    if (vocab.empty()) {
        throw std::invalid_argument("field model.vocab must not be empty in " + std::string(label));
    }

    int max_id = -1;
    VocabMetadata metadata;
    for (const auto& item : vocab.items()) {
        const int id = parse_token_id(item.value(), "model.vocab", label);
        if (!metadata.occupied_ids.insert(id).second) {
            throw std::invalid_argument("field model.vocab has duplicate id in " +
                                        std::string(label));
        }
        max_id = std::max(max_id, id);
    }

    metadata.id_to_token.resize(static_cast<std::size_t>(max_id + 1));
    for (const auto& item : vocab.items()) {
        const int id = parse_token_id(item.value(), "model.vocab", label);
        metadata.id_to_token.at(static_cast<std::size_t>(id)) = item.key();
        metadata.token_to_id.emplace(item.key(), id);
    }
    return metadata;
}

AddedToken parse_added_token(const Json& item, std::string_view label) {
    if (!item.is_object()) {
        throw std::invalid_argument("field added_tokens item must be object in " +
                                    std::string(label));
    }
    AddedToken token;
    if (!item.contains("id")) {
        throw std::invalid_argument("missing field added_tokens.id in " + std::string(label));
    }
    token.id          = parse_token_id(item.at("id"), "added_tokens.id", label);
    token.content     = require_string_field(item, "content", label);
    token.single_word = require_bool_field(item, "single_word", label);
    token.lstrip      = require_bool_field(item, "lstrip", label);
    token.rstrip      = require_bool_field(item, "rstrip", label);
    token.normalized  = require_bool_field(item, "normalized", label);
    token.special     = require_bool_field(item, "special", label);
    return token;
}

AddedToken parse_added_token_decoder_entry(int id, const Json& item, std::string_view label) {
    if (!item.is_object()) {
        throw std::invalid_argument("field added_tokens_decoder item must be object in " +
                                    std::string(label));
    }
    AddedToken token;
    token.id          = id;
    token.content     = require_string_field(item, "content", label);
    token.single_word = require_bool_field(item, "single_word", label);
    token.lstrip      = require_bool_field(item, "lstrip", label);
    token.rstrip      = require_bool_field(item, "rstrip", label);
    token.normalized  = require_bool_field(item, "normalized", label);
    token.special     = require_bool_field(item, "special", label);
    return token;
}

void validate_supported_added_token(const AddedToken& token, std::string_view label) {
    if (token.content.empty()) {
        throw std::invalid_argument("added token content must not be empty in " +
                                    std::string(label));
    }
    if (token.single_word || token.lstrip || token.rstrip || token.normalized) {
        throw std::invalid_argument("Tokenizer only supports added tokens with single_word=false, "
                                    "lstrip=false, rstrip=false, and normalized=false in " +
                                    std::string(label));
    }
}

bool same_added_token(const AddedToken& lhs, const AddedToken& rhs) noexcept {
    return lhs.id == rhs.id && lhs.content == rhs.content && lhs.single_word == rhs.single_word &&
           lhs.lstrip == rhs.lstrip && lhs.rstrip == rhs.rstrip &&
           lhs.normalized == rhs.normalized && lhs.special == rhs.special;
}

int parse_added_token_decoder_id(std::string_view key, std::string_view label) {
    std::int64_t parsed     = -1;
    const auto [end, error] = std::from_chars(key.data(), key.data() + key.size(), parsed);
    if (error != std::errc{} || end != key.data() + key.size() || parsed < 0 ||
        parsed > kMaxTokenId || std::to_string(parsed) != key) {
        throw std::invalid_argument("added_tokens_decoder key must be a nonnegative token id in " +
                                    std::string(label));
    }
    return static_cast<int>(parsed);
}

std::vector<AddedToken>
load_added_tokens(const Json& root, std::string_view label, std::vector<std::string>& id_to_token,
                  const std::unordered_set<int>& occupied_vocab_ids,
                  const std::unordered_map<std::string, int>& occupied_vocab_tokens) {
    const Json& added = require_array_field(root, "added_tokens", label);
    std::vector<AddedToken> tokens;
    tokens.reserve(added.size());
    std::unordered_set<int> seen_added_ids;
    std::unordered_map<std::string, int> seen_added_contents;
    for (const Json& item : added) {
        AddedToken token = parse_added_token(item, label);
        validate_supported_added_token(token, label);
        const auto index = static_cast<std::size_t>(token.id);
        if (occupied_vocab_ids.contains(token.id)) {
            if (index >= id_to_token.size() || id_to_token.at(index) != token.content) {
                throw std::invalid_argument("field added_tokens overlaps existing id in " +
                                            std::string(label));
            }
        } else if (occupied_vocab_tokens.contains(token.content)) {
            throw std::invalid_argument("field added_tokens has duplicate content mapping in " +
                                        std::string(label));
        }
        if (!seen_added_ids.insert(token.id).second) {
            throw std::invalid_argument("field added_tokens has duplicate id in " +
                                        std::string(label));
        }
        if (!seen_added_contents.emplace(token.content, token.id).second) {
            throw std::invalid_argument("field added_tokens has duplicate content mapping in " +
                                        std::string(label));
        }
        if (index >= id_to_token.size()) { id_to_token.resize(index + 1); }
        id_to_token.at(static_cast<std::size_t>(token.id)) = token.content;
        tokens.push_back(std::move(token));
    }
    return tokens;
}

void merge_added_tokens_decoder(const Json& root, std::string_view label,
                                std::vector<std::string>& id_to_token,
                                const std::unordered_set<int>& occupied_vocab_ids,
                                const std::unordered_map<std::string, int>& occupied_vocab_tokens,
                                std::vector<AddedToken>& tokens) {
    if (!root.contains("added_tokens_decoder")) return;
    const Json& decoder = require_object_field(root, "added_tokens_decoder", label);
    std::unordered_map<int, std::size_t> token_by_id;
    std::unordered_map<std::string, int> token_by_content;
    std::unordered_set<int> decoder_ids;
    token_by_id.reserve(tokens.size() + decoder.size());
    token_by_content.reserve(tokens.size() + decoder.size());
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        token_by_id.emplace(tokens[index].id, index);
        token_by_content.emplace(tokens[index].content, tokens[index].id);
    }

    for (const auto& item : decoder.items()) {
        const int id = parse_added_token_decoder_id(item.key(), label);
        if (!decoder_ids.insert(id).second) {
            throw std::invalid_argument("added_tokens_decoder has duplicate id mapping in " +
                                        std::string(label));
        }
        AddedToken token = parse_added_token_decoder_entry(id, item.value(), label);
        validate_supported_added_token(token, label);

        const auto existing_id = token_by_id.find(id);
        if (existing_id != token_by_id.end()) {
            if (!same_added_token(tokens.at(existing_id->second), token)) {
                throw std::invalid_argument("conflicting added-token definition for id " +
                                            std::to_string(id) +
                                            " between tokenizer.json and tokenizer_config.json");
            }
            continue;
        }
        const auto index = static_cast<std::size_t>(id);
        const bool same_vocab_entry =
            occupied_vocab_ids.contains(id) && index < id_to_token.size() &&
            id_to_token[index] == token.content;
        if (occupied_vocab_ids.contains(id) && !same_vocab_entry) {
            throw std::invalid_argument("added_tokens_decoder overlaps vocabulary id " +
                                        std::to_string(id));
        }
        if (token_by_content.contains(token.content) ||
            (!same_vocab_entry && occupied_vocab_tokens.contains(token.content))) {
            throw std::invalid_argument("conflicting added-token content mapping for " +
                                        token.content);
        }

        if (index >= id_to_token.size()) { id_to_token.resize(index + 1); }
        if (!same_vocab_entry && !id_to_token[index].empty()) {
            throw std::invalid_argument("duplicate tokenizer mapping for id " + std::to_string(id));
        }
        id_to_token[index] = token.content;
        token_by_id.emplace(id, tokens.size());
        token_by_content.emplace(token.content, id);
        tokens.push_back(std::move(token));
    }
    std::sort(tokens.begin(), tokens.end(),
              [](const AddedToken& lhs, const AddedToken& rhs) { return lhs.id < rhs.id; });
}

std::uint64_t merge_pair_key(int left, int right) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) |
           static_cast<std::uint32_t>(right);
}

BpeMergeTable load_bpe_merge_rules(const Json& model, std::string_view label,
                                   const std::unordered_map<std::string, int>& token_to_id) {
    const Json& merges = require_array_field(model, "merges", label);
    BpeMergeTable rules;
    rules.reset(merges.size());
    // Rank order matters here and is not incidental: linear probing lets the first claimant keep
    // a slot, and a low rank is a merge the encoder performs often, so walking model.merges in
    // order hands the frequent rules their home slot. Filling the table out of an unordered
    // container instead is measurably slower.
    int rank = 0;
    for (const Json& item : merges) {
        std::string left;
        std::string right;
        if (item.is_array() && item.size() == 2 && item[0].is_string() && item[1].is_string()) {
            left  = item[0].get<std::string>();
            right = item[1].get<std::string>();
        } else if (item.is_string()) {
            const std::string pair  = item.get<std::string>();
            const std::size_t space = pair.find(' ');
            if (space == std::string::npos || space == 0 || space + 1 >= pair.size() ||
                pair.find(' ', space + 1) != std::string::npos) {
                throw std::invalid_argument("malformed model.merges entry in " +
                                            std::string(label));
            }
            left  = pair.substr(0, space);
            right = pair.substr(space + 1);
        } else {
            throw std::invalid_argument("field model.merges must contain symbol pairs in " +
                                        std::string(label));
        }
        const auto left_id   = token_to_id.find(left);
        const auto right_id  = token_to_id.find(right);
        const auto result_id = token_to_id.find(left + right);
        if (left_id == token_to_id.end() || right_id == token_to_id.end() ||
            result_id == token_to_id.end()) {
            throw std::invalid_argument("model.merges references a symbol outside model.vocab in " +
                                        std::string(label));
        }
        const bool inserted =
            rules.insert(merge_pair_key(left_id->second, right_id->second),
                         BpeMergeRule{.rank = rank++, .result = result_id->second});
        if (!inserted) { throw std::invalid_argument("duplicate merge pair in model.merges"); }
    }
    return rules;
}

std::unordered_map<std::uint32_t, char> build_byte_level_decoder() {
    std::unordered_map<std::uint32_t, char> decoder;
    std::uint32_t next = 256;
    for (int byte = 0; byte <= std::numeric_limits<unsigned char>::max(); ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                             (byte >= 174 && byte <= 255);
        const std::uint32_t codepoint = visible ? static_cast<std::uint32_t>(byte) : next++;
        decoder.emplace(codepoint, static_cast<char>(static_cast<unsigned char>(byte)));
    }
    return decoder;
}

std::string decode_byte_level_token(std::string_view token, int id) {
    static const std::unordered_map<std::uint32_t, char> byte_decoder = build_byte_level_decoder();
    std::string bytes;
    const std::vector<uni::CodepointSpan> codepoints =
        uni::utf8_codepoints(token, "Tokenizer::decode token id " + std::to_string(id));
    bytes.reserve(codepoints.size());
    for (const uni::CodepointSpan& codepoint : codepoints) {
        const auto byte = byte_decoder.find(static_cast<std::uint32_t>(codepoint.value));
        if (byte == byte_decoder.end()) {
            throw std::invalid_argument("Tokenizer::decode token id " + std::to_string(id) +
                                        " contains a character outside the byte-level alphabet");
        }
        bytes.push_back(byte->second);
    }
    return bytes;
}

std::array<std::string, 256> build_byte_level_encoder() {
    std::array<std::string, 256> encoder;
    std::uint32_t next = 256;
    for (int byte = 0; byte <= std::numeric_limits<unsigned char>::max(); ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                             (byte >= 174 && byte <= 255);
        const std::uint32_t codepoint = visible ? static_cast<std::uint32_t>(byte) : next++;
        encoder[static_cast<unsigned char>(byte)] =
            uni::codepoint_to_utf8(static_cast<std::int32_t>(codepoint));
    }
    return encoder;
}

std::optional<unsigned char> parse_byte_fallback_token(std::string_view token) noexcept {
    if (token.size() != 6 || token[0] != '<' || token[1] != '0' || token[2] != 'x' ||
        token[5] != '>') {
        return std::nullopt;
    }
    const auto hex_nibble = [](char ch) noexcept -> int {
        if (ch >= '0' && ch <= '9') return ch - '0';
        if (ch >= 'A' && ch <= 'F') return 10 + (ch - 'A');
        return -1;
    };
    const int hi = hex_nibble(token[3]);
    const int lo = hex_nibble(token[4]);
    if (hi < 0 || lo < 0) return std::nullopt;
    return static_cast<unsigned char>((hi << 4) | lo);
}

std::string decode_metaspace_byte_fallback_token(std::string_view token) {
    if (const auto byte = parse_byte_fallback_token(token)) {
        return std::string(1, static_cast<char>(*byte));
    }
    std::string out;
    out.reserve(token.size());
    std::size_t pos = 0;
    while (pos < token.size()) {
        if (pos + kMetaspaceUtf8.size() <= token.size() &&
            token.compare(pos, kMetaspaceUtf8.size(), kMetaspaceUtf8) == 0) {
            out.push_back(' ');
            pos += kMetaspaceUtf8.size();
        } else {
            out.push_back(token[pos++]);
        }
    }
    return out;
}

std::string replace_space_with_metaspace(std::string_view text) {
    std::size_t spaces = 0;
    for (const char ch : text) {
        if (ch == ' ') { ++spaces; }
    }
    std::string out;
    out.reserve(text.size() + spaces * (kMetaspaceUtf8.size() - 1));
    for (const char ch : text) {
        if (ch == ' ') {
            out.append(kMetaspaceUtf8);
        } else {
            out.push_back(ch);
        }
    }
    return out;
}

bool is_newline(std::int32_t codepoint) noexcept { return codepoint == '\r' || codepoint == '\n'; }

template <BpeSplit Split>
bool is_word_letter(std::int32_t codepoint) noexcept {
    return uni::is_letter(codepoint) ||
           (Split == BpeSplit::LetterMarkDigit1 && uni::is_mark(codepoint));
}

bool is_non_newline_non_letter_non_number(std::int32_t codepoint) noexcept {
    return !is_newline(codepoint) && !uni::is_letter(codepoint) && !uni::is_number(codepoint);
}

template <BpeSplit Split>
bool is_symbol(std::int32_t codepoint) noexcept {
    return !uni::is_whitespace(codepoint) && !is_word_letter<Split>(codepoint) &&
           !uni::is_number(codepoint);
}

bool ascii_ci_matches(std::string_view text, std::size_t offset, std::string_view suffix) {
    if (offset + suffix.size() > text.size()) { return false; }
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        const unsigned char lhs = static_cast<unsigned char>(text[offset + i]);
        const unsigned char rhs = static_cast<unsigned char>(suffix[i]);
        if (std::tolower(lhs) != std::tolower(rhs)) { return false; }
    }
    return true;
}

uni::CodepointSpan input_codepoint_at(std::string_view text, std::size_t offset) {
    return uni::utf8_codepoint_at(text, offset, "Tokenizer::encode input");
}

template <BpeSplit Split>
std::size_t word_end(std::string_view text, std::size_t begin) {
    const uni::CodepointSpan first = input_codepoint_at(text, begin);
    const std::size_t after_first  = begin + first.length;
    const std::int32_t cp          = first.value;

    if (cp == '\'') {
        // The regex's Unicode case-insensitive 's also matches LONG S (U+017F).
        if (text.substr(after_first).starts_with("\xC5\xBF")) return after_first + 2;
        constexpr std::string_view suffixes[] = {"s", "t", "re", "ve", "m", "ll", "d"};
        for (std::string_view suffix : suffixes) {
            if (ascii_ci_matches(text, after_first, suffix)) { return after_first + suffix.size(); }
        }
    }

    const bool has_next     = after_first < text.size();
    const std::int32_t next = has_next ? input_codepoint_at(text, after_first).value : 0;
    if (is_word_letter<Split>(cp) ||
        (is_non_newline_non_letter_non_number(cp) && has_next && is_word_letter<Split>(next))) {
        std::size_t end = is_word_letter<Split>(cp) ? begin : after_first;
        while (end < text.size()) {
            const uni::CodepointSpan value = input_codepoint_at(text, end);
            if (!is_word_letter<Split>(value.value)) { break; }
            end += value.length;
        }
        return end;
    }

    if (uni::is_number(cp)) {
        std::size_t end = after_first;
        if constexpr (Split == BpeSplit::LetterDigit3) {
            for (int count = 1; count < 3 && end < text.size(); ++count) {
                const auto value = input_codepoint_at(text, end);
                if (!uni::is_number(value.value)) break;
                end += value.length;
            }
        }
        return end;
    }

    if ((cp == ' ' && has_next && is_symbol<Split>(next)) || is_symbol<Split>(cp)) {
        std::size_t end = cp == ' ' ? after_first : begin;
        while (end < text.size()) {
            const uni::CodepointSpan value = input_codepoint_at(text, end);
            if (!is_symbol<Split>(value.value)) { break; }
            end += value.length;
        }
        while (end < text.size()) {
            const uni::CodepointSpan value = input_codepoint_at(text, end);
            if (!is_newline(value.value)) { break; }
            end += value.length;
        }
        return end;
    }

    if (uni::is_whitespace(cp)) {
        std::size_t end              = begin;
        std::size_t last_begin       = begin;
        std::size_t last_newline_end = std::string_view::npos;
        std::size_t count            = 0;
        while (end < text.size()) {
            const uni::CodepointSpan value = input_codepoint_at(text, end);
            if (!uni::is_whitespace(value.value)) { break; }
            last_begin = end;
            end += value.length;
            ++count;
            if (is_newline(value.value)) { last_newline_end = end; }
        }
        if (last_newline_end != std::string_view::npos) { return last_newline_end; }
        if (end == text.size()) { return end; }
        return count >= 2 ? last_begin : end;
    }

    return after_first;
}

bool is_o200k_upper_like(std::int32_t codepoint) noexcept {
    // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
    return (uni::is_letter(codepoint) && !uni::is_lowercase_letter(codepoint)) ||
           uni::is_mark(codepoint);
}

bool is_o200k_lower_like(std::int32_t codepoint) noexcept {
    // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
    return (uni::is_letter(codepoint) && !uni::is_uppercase_or_titlecase_letter(codepoint)) ||
           uni::is_mark(codepoint);
}

bool is_o200k_both(std::int32_t codepoint) noexcept {
    // [\p{Lm}\p{Lo}\p{M}]
    return is_o200k_upper_like(codepoint) && is_o200k_lower_like(codepoint);
}

std::size_t match_contraction_end(std::string_view text, std::size_t offset) {
    if (offset >= text.size() || text[offset] != '\'') { return offset; }
    const std::size_t after = offset + 1;
    // The regex's Unicode case-insensitive 's also matches LONG S (U+017F).
    if (text.substr(after).starts_with("\xC5\xBF")) return after + 2;
    constexpr std::string_view suffixes[] = {"s", "t", "re", "ve", "m", "ll", "d"};
    for (std::string_view suffix : suffixes) {
        if (ascii_ci_matches(text, after, suffix)) { return after + suffix.size(); }
    }
    return offset;
}

// Match [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+ starting at `start`.
// Returns 0 on failure; otherwise the byte offset after the greedy match.
std::size_t match_o200k_lower_word_body(std::string_view text, std::size_t start) {
    std::size_t end        = start;
    std::size_t last_b_end = 0;
    while (end < text.size()) {
        const auto cp = input_codepoint_at(text, end);
        if (!is_o200k_upper_like(cp.value)) { break; }
        end += cp.length;
        if (is_o200k_both(cp.value)) { last_b_end = end; }
    }
    if (end < text.size()) {
        const auto next = input_codepoint_at(text, end);
        if (uni::is_lowercase_letter(next.value)) {
            end += next.length;
            while (end < text.size()) {
                const auto cp = input_codepoint_at(text, end);
                if (!is_o200k_lower_like(cp.value)) { break; }
                end += cp.length;
            }
            return end;
        }
    }
    return last_b_end;
}

// Match [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]* starting at `start`.
// Returns 0 on failure; otherwise the byte offset after the greedy match.
std::size_t match_o200k_upper_word_body(std::string_view text, std::size_t start) {
    if (start >= text.size()) { return 0; }
    const auto first = input_codepoint_at(text, start);
    if (!is_o200k_upper_like(first.value)) { return 0; }
    std::size_t end = start + first.length;
    while (end < text.size()) {
        const auto cp = input_codepoint_at(text, end);
        if (!is_o200k_upper_like(cp.value)) { break; }
        end += cp.length;
    }
    while (end < text.size()) {
        const auto cp = input_codepoint_at(text, end);
        if (!is_o200k_lower_like(cp.value)) { break; }
        end += cp.length;
    }
    return end;
}

std::size_t word_end_o200k(std::string_view text, std::size_t begin) {
    const uni::CodepointSpan first = input_codepoint_at(text, begin);
    const std::size_t after_first  = begin + first.length;
    const std::int32_t cp          = first.value;
    const bool is_prefix           = is_non_newline_non_letter_non_number(cp);

    // Branch 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|...)?
    if (is_prefix) {
        if (const std::size_t body = match_o200k_lower_word_body(text, after_first)) {
            return match_contraction_end(text, body);
        }
    }
    if (const std::size_t body = match_o200k_lower_word_body(text, begin)) {
        return match_contraction_end(text, body);
    }

    // Branch 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|...)?
    if (is_prefix) {
        if (const std::size_t body = match_o200k_upper_word_body(text, after_first)) {
            return match_contraction_end(text, body);
        }
    }
    if (const std::size_t body = match_o200k_upper_word_body(text, begin)) {
        return match_contraction_end(text, body);
    }

    // Branch 3: \p{N}{1,3}
    if (uni::is_number(cp)) {
        std::size_t end = after_first;
        for (int count = 1; count < 3 && end < text.size(); ++count) {
            const auto value = input_codepoint_at(text, end);
            if (!uni::is_number(value.value)) break;
            end += value.length;
        }
        return end;
    }

    // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
    const auto is_sym   = [](std::int32_t c) noexcept {
        return !uni::is_whitespace(c) && !uni::is_letter(c) && !uni::is_number(c);
    };
    const bool has_next     = after_first < text.size();
    const std::int32_t next = has_next ? input_codepoint_at(text, after_first).value : 0;
    if ((cp == ' ' && has_next && is_sym(next)) || is_sym(cp)) {
        std::size_t end = cp == ' ' ? after_first : begin;
        while (end < text.size()) {
            const auto value = input_codepoint_at(text, end);
            if (!is_sym(value.value)) { break; }
            end += value.length;
        }
        while (end < text.size()) {
            const auto value = input_codepoint_at(text, end);
            if (!is_newline(value.value) && value.value != '/') { break; }
            end += value.length;
        }
        return end;
    }

    // Branches 5, 6, 7: \s*[\r\n]+|\s+(?!\S)|\s+
    if (uni::is_whitespace(cp)) {
        std::size_t end              = begin;
        std::size_t last_begin       = begin;
        std::size_t last_newline_end = std::string_view::npos;
        std::size_t count            = 0;
        while (end < text.size()) {
            const auto value = input_codepoint_at(text, end);
            if (!uni::is_whitespace(value.value)) { break; }
            last_begin = end;
            end += value.length;
            ++count;
            if (is_newline(value.value)) { last_newline_end = end; }
        }
        if (last_newline_end != std::string_view::npos) { return last_newline_end; }
        if (end == text.size()) { return end; }
        return count >= 2 ? last_begin : end;
    }

    return after_first;
}

std::size_t next_word_end(BpeSplit split, std::string_view text, std::size_t begin) {
    switch (split) {
    case BpeSplit::LetterMarkDigit1:
        return word_end<BpeSplit::LetterMarkDigit1>(text, begin);
    case BpeSplit::LetterDigit1:
        return word_end<BpeSplit::LetterDigit1>(text, begin);
    case BpeSplit::LetterDigit3:
        return word_end<BpeSplit::LetterDigit3>(text, begin);
    case BpeSplit::O200k:
        return word_end_o200k(text, begin);
    case BpeSplit::SplitSpaceMergedWithPrevious: {
        const std::size_t pos = text.find(' ', begin);
        return pos == std::string_view::npos ? text.size() : pos + 1;
    }
    }
    return begin + 1;
}
bool is_stop_token_id(std::span<const int> stop_token_ids, int id) {
    return std::find(stop_token_ids.begin(), stop_token_ids.end(), id) != stop_token_ids.end();
}

struct BpeNode {
    int symbol               = -1;
    int previous             = -1;
    int next                 = -1;
    std::size_t end          = 0;
    std::uint32_t generation = 0;
    bool live                = true;
};

struct BpeCandidate {
    int rank                       = 0;
    int left                       = -1;
    int right                      = -1;
    int result                     = -1;
    std::uint32_t left_generation  = 0;
    std::uint32_t right_generation = 0;
};

struct BpeWordEnd {
    std::size_t normalized_offset = 0;
    std::size_t token_frontier    = 0;
};

struct LaterBpeCandidate {
    bool operator()(const BpeCandidate& lhs, const BpeCandidate& rhs) const noexcept {
        if (lhs.rank != rhs.rank) { return lhs.rank > rhs.rank; }
        return lhs.left > rhs.left;
    }
};

// One encode call owns this scratch; words and ordinary-text segments reuse its capacity.
struct BpeScratch {
    std::vector<BpeNode> nodes;
    std::vector<BpeCandidate> candidates;
};

std::array<int, 256> load_byte_token_ids(const std::unordered_map<std::string, int>& token_to_id) {
    static const std::array<std::string, 256> byte_encoder = build_byte_level_encoder();
    std::array<int, 256> ids;
    ids.fill(-1);
    for (std::size_t byte = 0; byte < ids.size(); ++byte) {
        const auto token = token_to_id.find(byte_encoder[byte]);
        if (token != token_to_id.end()) { ids[byte] = token->second; }
    }
    return ids;
}

std::array<int, 256>
load_byte_fallback_token_ids(const std::unordered_map<std::string, int>& token_to_id) {
    std::array<int, 256> ids;
    ids.fill(-1);
    constexpr char kHex[] = "0123456789ABCDEF";
    std::string name      = "<0x00>";
    for (std::size_t byte = 0; byte < ids.size(); ++byte) {
        name[3]          = kHex[(byte >> 4U) & 0xFU];
        name[4]          = kHex[byte & 0xFU];
        const auto token = token_to_id.find(name);
        if (token != token_to_id.end()) { ids[byte] = token->second; }
    }
    return ids;
}

bool append_normalized_bpe_ids(std::vector<int>& ids, std::string_view normalized,
                               const BpePipeline& pipeline, const TokenBytesMap& whole_tokens,
                               const BpeMergeTable& merge_rules,
                               const std::array<int, 256>& byte_token_ids,
                               const std::array<int, 128>& ascii_token_ids,
                               const std::unordered_map<std::int32_t, int>& codepoint_token_ids,
                               std::size_t max_tokens, BpeScratch& scratch,
                               std::vector<std::size_t>* token_ends = nullptr,
                               std::vector<BpeWordEnd>* word_ends   = nullptr) {
    if (normalized.empty()) { return true; }
    if (ids.size() == max_tokens) { return false; }

    for (std::size_t begin = 0; begin < normalized.size();) {
        const std::size_t end = next_word_end(pipeline.split, normalized, begin);
        const std::string_view word(normalized.data() + begin, end - begin);
        if (pipeline.ignore_merges) {
            if (const auto found = whole_tokens.find(word); found != whole_tokens.end()) {
                ids.push_back(found->second);
                if (token_ends) token_ends->push_back(end);
                if (ids.size() == max_tokens) return false;
                if (word_ends) word_ends->push_back({end, ids.size()});
                begin = end;
                continue;
            }
        }
        auto& nodes = scratch.nodes;
        nodes.clear();
        nodes.reserve(word.size());
        if (pipeline.alphabet == BpeAlphabet::ByteLevel) {
            for (std::size_t index = 0; index < word.size(); ++index) {
                const unsigned char byte = static_cast<unsigned char>(word[index]);
                const int symbol         = byte_token_ids[byte];
                if (symbol < 0) {
                    throw std::invalid_argument(
                        "Tokenizer::encode produced byte symbol outside vocabulary");
                }
                nodes.push_back(
                    BpeNode{.symbol   = symbol,
                            .previous = index == 0 ? -1 : static_cast<int>(index - 1),
                            .next     = index + 1 == word.size() ? -1 : static_cast<int>(index + 1),
                            .end      = index + 1});
            }
        } else {
            bool prev_was_unk = false;
            const auto push_node = [&](int symbol, std::size_t node_end) {
                const int index = static_cast<int>(nodes.size());
                if (!nodes.empty()) { nodes.back().next = index; }
                nodes.push_back(BpeNode{.symbol   = symbol,
                                        .previous = index - 1,
                                        .next     = -1,
                                        .end      = node_end});
            };
            for (std::size_t offset = 0; offset < word.size();) {
                const uni::CodepointSpan span =
                    uni::utf8_codepoint_at(word, offset, "Tokenizer::encode input");
                int symbol = -1;
                if (span.value >= 0 && span.value < 128) {
                    symbol = ascii_token_ids[static_cast<std::size_t>(span.value)];
                } else if (const auto found = codepoint_token_ids.find(span.value);
                           found != codepoint_token_ids.end()) {
                    symbol = found->second;
                }
                if (symbol >= 0) {
                    push_node(symbol, offset + span.length);
                    prev_was_unk = false;
                } else if (pipeline.byte_fallback) {
                    for (std::size_t b = 0; b < span.length; ++b) {
                        const unsigned char byte = static_cast<unsigned char>(word[offset + b]);
                        const int byte_symbol    = byte_token_ids[byte];
                        if (byte_symbol < 0) {
                            throw std::invalid_argument(
                                "Tokenizer::encode missing byte-fallback token in vocabulary");
                        }
                        push_node(byte_symbol, offset + b + 1);
                    }
                    prev_was_unk = false;
                } else if (pipeline.unk_token_id >= 0) {
                    if (pipeline.fuse_unk && prev_was_unk && !nodes.empty()) {
                        nodes.back().end = offset + span.length;
                    } else {
                        push_node(pipeline.unk_token_id, offset + span.length);
                    }
                    prev_was_unk = true;
                } else {
                    throw std::invalid_argument(
                        "Tokenizer::encode encountered unknown codepoint without byte_fallback");
                }
                offset += span.length;
            }
        }

        auto& queue = scratch.candidates;
        queue.clear();
        const auto push_candidate = [&](int left, bool heap_ready) {
            if (left < 0 || !nodes[static_cast<std::size_t>(left)].live) { return; }
            const int right = nodes[static_cast<std::size_t>(left)].next;
            if (right < 0) { return; }
            const BpeMergeEntry* rule =
                merge_rules.find(merge_pair_key(nodes[static_cast<std::size_t>(left)].symbol,
                                                nodes[static_cast<std::size_t>(right)].symbol));
            if (rule == nullptr) { return; }
            queue.push_back(BpeCandidate{
                .rank             = rule->rank,
                .left             = left,
                .right            = right,
                .result           = rule->result,
                .left_generation  = nodes[static_cast<std::size_t>(left)].generation,
                .right_generation = nodes[static_cast<std::size_t>(right)].generation,
            });
            if (heap_ready) { std::push_heap(queue.begin(), queue.end(), LaterBpeCandidate{}); }
        };
        for (std::size_t index = 0; index + 1 < nodes.size(); ++index) {
            push_candidate(static_cast<int>(index), false);
        }
        std::make_heap(queue.begin(), queue.end(), LaterBpeCandidate{});
        while (!queue.empty()) {
            std::pop_heap(queue.begin(), queue.end(), LaterBpeCandidate{});
            const BpeCandidate candidate = queue.back();
            queue.pop_back();
            BpeNode& left  = nodes[static_cast<std::size_t>(candidate.left)];
            BpeNode& right = nodes[static_cast<std::size_t>(candidate.right)];
            if (!left.live || !right.live || left.next != candidate.right ||
                left.generation != candidate.left_generation ||
                right.generation != candidate.right_generation) {
                continue;
            }
            left.symbol = candidate.result;
            left.end    = right.end;
            ++left.generation;
            left.next  = right.next;
            right.live = false;
            ++right.generation;
            if (left.next >= 0) {
                nodes[static_cast<std::size_t>(left.next)].previous = candidate.left;
            }
            push_candidate(left.previous, true);
            push_candidate(candidate.left, true);
        }
        for (int node = nodes.empty() ? -1 : 0; node >= 0;
             node     = nodes[static_cast<std::size_t>(node)].next) {
            ids.push_back(nodes[static_cast<std::size_t>(node)].symbol);
            if (token_ends != nullptr) {
                token_ends->push_back(begin + nodes[static_cast<std::size_t>(node)].end);
            }
            if (ids.size() == max_tokens) { return false; }
        }
        if (word_ends != nullptr) {
            word_ends->push_back(
                BpeWordEnd{.normalized_offset = end, .token_frontier = ids.size()});
        }
        begin = end;
    }
    return true;
}

struct IndexedByteBoundary {
    std::size_t offset = 0;
    std::size_t index  = 0;
};

bool append_ordinary_text(BoundaryEncodedText& encoded, std::string_view text,
                          std::size_t text_offset, std::span<const IndexedByteBoundary> boundaries,
                          const BpePipeline& pipeline, const TokenBytesMap& whole_tokens,
                          const BpeMergeTable& merge_rules,
                          const std::array<int, 256>& byte_token_ids,
                          const std::array<int, 128>& ascii_token_ids,
                          const std::unordered_map<std::int32_t, int>& codepoint_token_ids,
                          std::size_t max_tokens, BpeScratch& scratch) {
    const std::size_t token_base = encoded.input_ids.size();
    if (text.empty()) {
        for (const IndexedByteBoundary boundary : boundaries) {
            encoded.boundaries[boundary.index] =
                TokenBoundaryResult{.exact_frontier = token_base, .stable_frontier = token_base};
        }
        return true;
    }

    std::string normalized_storage;
    std::string_view normalized = text;
    if (pipeline.normalize_nfc) {
        normalized_storage = uni::normalize_nfc(text);
        normalized         = normalized_storage;
    } else if (pipeline.replace_space_metaspace) {
        normalized_storage = replace_space_with_metaspace(text);
        normalized         = normalized_storage;
    }
    const bool has_internal_boundary =
        std::any_of(boundaries.begin(), boundaries.end(), [&](IndexedByteBoundary boundary) {
            const std::size_t local = boundary.offset - text_offset;
            return local != 0 && local != text.size();
        });
    std::vector<std::size_t> token_ends;
    std::vector<BpeWordEnd> word_ends;
    if (has_internal_boundary) { token_ends.reserve(normalized.size()); }
    if (!append_normalized_bpe_ids(encoded.input_ids, normalized, pipeline, whole_tokens,
                                   merge_rules, byte_token_ids, ascii_token_ids,
                                   codepoint_token_ids, max_tokens, scratch,
                                   has_internal_boundary ? &token_ends : nullptr,
                                   has_internal_boundary ? &word_ends : nullptr)) {
        return false;
    }
    const std::size_t token_end = encoded.input_ids.size();
    if (!has_internal_boundary) {
        for (const IndexedByteBoundary boundary : boundaries) {
            const std::size_t frontier = boundary.offset == text_offset ? token_base : token_end;
            encoded.boundaries[boundary.index] =
                TokenBoundaryResult{.exact_frontier = frontier, .stable_frontier = frontier};
        }
        return true;
    }

    std::vector<std::size_t> normalized_boundaries(boundaries.size());
    if (pipeline.replace_space_metaspace) {
        std::size_t raw_cursor = 0;
        std::size_t spaces     = 0;
        for (std::size_t i = 0; i < boundaries.size(); ++i) {
            const std::size_t local = boundaries[i].offset - text_offset;
            while (raw_cursor < local) {
                if (text[raw_cursor++] == ' ') { ++spaces; }
            }
            normalized_boundaries[i] = local + spaces * (kMetaspaceUtf8.size() - 1);
        }
    } else if (!pipeline.normalize_nfc) {
        for (std::size_t i = 0; i < boundaries.size(); ++i)
            normalized_boundaries[i] = boundaries[i].offset - text_offset;
    } else {
        std::string independently_normalized;
        independently_normalized.reserve(normalized.size());
        std::size_t raw_begin = 0;
        for (std::size_t request = 0; request < boundaries.size(); ++request) {
            const std::size_t raw_end = boundaries[request].offset - text_offset;
            if (raw_end != raw_begin) {
                independently_normalized +=
                    uni::normalize_nfc(text.substr(raw_begin, raw_end - raw_begin));
                raw_begin = raw_end;
            }
            normalized_boundaries[request] = independently_normalized.size();
        }
        if (raw_begin != text.size()) {
            independently_normalized += uni::normalize_nfc(text.substr(raw_begin));
        }

        if (independently_normalized != normalized) {
            // A requested marker splits a canonical-composition sequence. The full token stream
            // stays authoritative; conservatively retain only the preceding added-token/ordinary
            // boundary.
            for (const IndexedByteBoundary boundary : boundaries) {
                const std::size_t local = boundary.offset - text_offset;
                if (local == 0 || local == text.size()) {
                    const std::size_t frontier         = local == 0 ? token_base : token_end;
                    encoded.boundaries[boundary.index] = TokenBoundaryResult{
                        .exact_frontier = frontier, .stable_frontier = frontier};
                } else {
                    encoded.boundaries[boundary.index] = TokenBoundaryResult{
                        .exact_frontier = std::nullopt, .stable_frontier = token_base};
                }
            }
            return true;
        }
    }

    std::size_t token_cursor    = 0;
    std::size_t word_cursor     = 0;
    std::size_t stable_frontier = token_base;
    for (std::size_t request = 0; request < boundaries.size(); ++request) {
        const std::size_t normalized_boundary = normalized_boundaries[request];
        while (token_cursor < token_ends.size() &&
               token_ends[token_cursor] <= normalized_boundary) {
            ++token_cursor;
        }
        while (word_cursor < word_ends.size() &&
               word_ends[word_cursor].normalized_offset <= normalized_boundary) {
            stable_frontier = word_ends[word_cursor].token_frontier;
            ++word_cursor;
        }
        const bool exact =
            normalized_boundary == 0 ||
            (token_cursor != 0 && token_ends[token_cursor - 1] == normalized_boundary);
        const std::size_t frontier                    = token_base + token_cursor;
        encoded.boundaries[boundaries[request].index] = TokenBoundaryResult{
            .exact_frontier  = exact ? std::optional<std::size_t>(frontier) : std::nullopt,
            .stable_frontier = stable_frontier};
    }
    return true;
}

} // namespace

Tokenizer::Tokenizer(TokenizerResources resources) {
    if (resources.tokenizer_json.empty() || resources.tokenizer_config_json.empty()) {
        throw std::invalid_argument("embedded tokenizer resources are empty");
    }
    constexpr std::string_view tokenizer_label        = "tokenizer.json";
    constexpr std::string_view tokenizer_config_label = "tokenizer_config.json";
    const Json root = read_json_asset(resources.tokenizer_json, tokenizer_label);
    const Json tokenizer_config =
        read_json_asset(resources.tokenizer_config_json, tokenizer_config_label);
    if (!tokenizer_config.is_object())
        throw std::invalid_argument("tokenizer_config.json must contain a JSON object");
    const Json& model     = require_object_field(root, "model", tokenizer_label);
    ParsedPipeline parsed = parse_pipeline(root, model);
    pipeline_             = parsed.pipeline;
    post_prefix_ids_      = std::move(parsed.post_prefix_ids);
    post_suffix_ids_      = std::move(parsed.post_suffix_ids);

    VocabMetadata vocab_metadata = load_vocab(model, tokenizer_label);
    decoded_token_bytes_         = std::move(vocab_metadata.id_to_token);
    valid_token_ids_.resize(decoded_token_bytes_.size());
    for (const int id : vocab_metadata.occupied_ids) {
        valid_token_ids_.at(static_cast<std::size_t>(id)) = true;
    }
    added_tokens_ = load_added_tokens(root, tokenizer_label, decoded_token_bytes_,
                                      vocab_metadata.occupied_ids, vocab_metadata.token_to_id);
    merge_added_tokens_decoder(tokenizer_config, tokenizer_config_label, decoded_token_bytes_,
                               vocab_metadata.occupied_ids, vocab_metadata.token_to_id,
                               added_tokens_);
    for (std::size_t index = 0; index < added_tokens_.size(); ++index) {
        const std::string& content = added_tokens_[index].content;
        if (!content.empty()) {
            added_token_candidates_[static_cast<unsigned char>(content.front())].push_back(index);
        }
    }
    for (auto& candidates : added_token_candidates_)
        std::sort(candidates.begin(), candidates.end(), [&](std::size_t left, std::size_t right) {
            return added_tokens_[left].content.size() > added_tokens_[right].content.size();
        });
    if (valid_token_ids_.size() < decoded_token_bytes_.size()) {
        valid_token_ids_.resize(decoded_token_bytes_.size());
    }
    std::vector<bool> added_token_ids(decoded_token_bytes_.size());
    special_token_ids_.resize(decoded_token_bytes_.size());
    for (const AddedToken& token : added_tokens_) {
        const auto index             = static_cast<std::size_t>(token.id);
        valid_token_ids_.at(index)   = true;
        added_token_ids.at(index)    = true;
        special_token_ids_.at(index) = token.special;
    }
    if (parsed.unk_token.has_value()) {
        const auto found = vocab_metadata.token_to_id.find(*parsed.unk_token);
        if (found != vocab_metadata.token_to_id.end()) { pipeline_.unk_token_id = found->second; }
    }
    for (const int id : post_prefix_ids_) {
        if (!is_valid_token(id)) {
            throw std::invalid_argument("post_processor prefix token id outside vocabulary");
        }
    }
    for (const int id : post_suffix_ids_) {
        if (!is_valid_token(id)) {
            throw std::invalid_argument("post_processor suffix token id outside vocabulary");
        }
    }
    ascii_token_ids_.fill(-1);
    if (pipeline_.alphabet == BpeAlphabet::ByteLevel) {
        for (std::size_t index = 0; index < decoded_token_bytes_.size(); ++index) {
            if (valid_token_ids_[index] && !added_token_ids[index]) {
                decoded_token_bytes_[index] =
                    decode_byte_level_token(decoded_token_bytes_[index], static_cast<int>(index));
            }
        }
        byte_token_ids_ = load_byte_token_ids(vocab_metadata.token_to_id);
        if (pipeline_.ignore_merges) {
            whole_token_ids_.reserve(vocab_metadata.occupied_ids.size());
            for (const int id : vocab_metadata.occupied_ids)
                whole_token_ids_.emplace(decoded_token_bytes_[static_cast<std::size_t>(id)], id);
        }
    } else {
        codepoint_token_ids_.reserve(32768);
        for (const auto& [token, id] : vocab_metadata.token_to_id) {
            if (token.empty() || added_token_ids[static_cast<std::size_t>(id)]) { continue; }
            if (token.size() <= 4) {
                const uni::CodepointSpan first =
                    uni::utf8_codepoint_at(token, 0, "Tokenizer vocab");
                if (first.length == token.size()) {
                    if (first.value >= 0 && first.value < 128) {
                        ascii_token_ids_[static_cast<std::size_t>(first.value)] = id;
                    } else {
                        codepoint_token_ids_.emplace(first.value, id);
                    }
                }
            }
        }
        if (pipeline_.ignore_merges) {
            whole_token_ids_.reserve(vocab_metadata.occupied_ids.size());
            for (const int id : vocab_metadata.occupied_ids) {
                if (!added_token_ids[static_cast<std::size_t>(id)]) {
                    whole_token_ids_.emplace(decoded_token_bytes_[static_cast<std::size_t>(id)],
                                             id);
                }
            }
        }
        for (std::size_t index = 0; index < decoded_token_bytes_.size(); ++index) {
            if (valid_token_ids_[index] && !added_token_ids[index]) {
                decoded_token_bytes_[index] =
                    decode_metaspace_byte_fallback_token(decoded_token_bytes_[index]);
            }
        }
        byte_token_ids_ = load_byte_fallback_token_ids(vocab_metadata.token_to_id);
        for (std::size_t byte = 0; byte < byte_token_ids_.size(); ++byte) {
            if (byte_token_ids_[byte] < 0) {
                throw std::invalid_argument(
                    "tokenizer.json byte_fallback=true requires all 256 <0x00>..<0xFF> tokens");
            }
        }
    }
    bpe_merge_rules_ = load_bpe_merge_rules(model, tokenizer_label, vocab_metadata.token_to_id);
}

std::vector<int> Tokenizer::encode(std::string_view text, EncodeOptions options) const {
    BoundaryEncodedText encoded = encode_with_boundaries(text, {}, options);
    return std::move(encoded.input_ids);
}

BoundaryEncodedText Tokenizer::encode_with_boundaries(
    std::string_view text, std::span<const std::size_t> byte_boundaries, EncodeOptions options,
    std::span<const text::ByteSpan> literal_spans) const {
    std::size_t previous_end = 0;
    for (const auto span : literal_spans) {
        if (span.begin < previous_end || span.begin >= span.end || span.end > text.size())
            throw std::invalid_argument(
                "Tokenizer literal spans must be ordered disjoint input ranges");
        previous_end = span.end;
    }
    BoundaryEncodedText encoded;
    encoded.boundaries.resize(byte_boundaries.size());
    std::vector<IndexedByteBoundary> boundaries;
    boundaries.reserve(byte_boundaries.size());
    for (std::size_t index = 0; index < byte_boundaries.size(); ++index) {
        if (byte_boundaries[index] > text.size()) {
            throw std::out_of_range("Tokenizer byte boundary exceeds input text");
        }
        boundaries.push_back(IndexedByteBoundary{.offset = byte_boundaries[index], .index = index});
    }
    std::stable_sort(
        boundaries.begin(), boundaries.end(),
        [](IndexedByteBoundary lhs, IndexedByteBoundary rhs) { return lhs.offset < rhs.offset; });
    if (options.max_tokens == 0) { return encoded; }

    if (options.add_special_tokens) {
        for (const int id : post_prefix_ids_) {
            encoded.input_ids.push_back(id);
            if (encoded.input_ids.size() == options.max_tokens) { return encoded; }
        }
    }

    BpeScratch scratch;
    std::size_t boundary_cursor     = 0;
    const auto boundary_end_through = [&](std::size_t offset) {
        std::size_t end = boundary_cursor;
        while (end < boundaries.size() && boundaries[end].offset <= offset) { ++end; }
        return end;
    };
    const auto append_ordinary = [&](std::size_t begin, std::size_t end) {
        const std::size_t request_end = boundary_end_through(end);
        const bool complete =
            append_ordinary_text(encoded, text.substr(begin, end - begin), begin,
                                 std::span<const IndexedByteBoundary>(boundaries)
                                     .subspan(boundary_cursor, request_end - boundary_cursor),
                                 pipeline_, whole_token_ids_, bpe_merge_rules_, byte_token_ids_,
                                 ascii_token_ids_, codepoint_token_ids_, options.max_tokens,
                                 scratch);
        boundary_cursor = request_end;
        return complete;
    };

    const auto append_post_suffix = [&]() {
        if (!options.add_special_tokens) { return; }
        for (const int id : post_suffix_ids_) {
            if (encoded.input_ids.size() == options.max_tokens) { break; }
            encoded.input_ids.push_back(id);
        }
    };

    if (!options.parse_added_tokens) {
        if (append_ordinary(0, text.size())) { append_post_suffix(); }
        return encoded;
    }

    std::size_t ordinary_begin = 0;
    std::size_t pos            = 0;
    while (pos < text.size()) {
        const AddedToken* match_token = nullptr;
        const auto& candidates = added_token_candidates_[static_cast<unsigned char>(text[pos])];
        for (const std::size_t index : candidates) {
            const AddedToken& token = added_tokens_[index];
            if (token.content.size() <= text.size() - pos &&
                text.compare(pos, token.content.size(), token.content) == 0 &&
                !text::overlaps(literal_spans, pos, pos + token.content.size())) {
                match_token = &token;
                break;
            }
        }

        if (match_token == nullptr) {
            ++pos;
            continue;
        }

        if (!append_ordinary(ordinary_begin, pos)) { return encoded; }

        const std::size_t token_end       = pos + match_token->content.size();
        const std::size_t stable_frontier = encoded.input_ids.size();
        while (boundary_cursor < boundaries.size() &&
               boundaries[boundary_cursor].offset < token_end) {
            encoded.boundaries[boundaries[boundary_cursor].index] = TokenBoundaryResult{
                .exact_frontier = std::nullopt, .stable_frontier = stable_frontier};
            ++boundary_cursor;
        }
        encoded.input_ids.push_back(match_token->id);
        if (encoded.input_ids.size() == options.max_tokens) { return encoded; }
        while (boundary_cursor < boundaries.size() &&
               boundaries[boundary_cursor].offset == token_end) {
            encoded.boundaries[boundaries[boundary_cursor].index] =
                TokenBoundaryResult{.exact_frontier  = encoded.input_ids.size(),
                                    .stable_frontier = encoded.input_ids.size()};
            ++boundary_cursor;
        }
        pos            = token_end;
        ordinary_begin = pos;
    }
    if (append_ordinary(ordinary_begin, text.size())) { append_post_suffix(); }
    return encoded;
}

std::string Tokenizer::decode(std::span<const int> ids, DecodeOptions options) const {
    std::string text;
    const std::size_t terminal_stop_index =
        (!ids.empty() && is_stop_token_id(options.stop_token_ids, ids.back())) ? ids.size() - 1
                                                                               : ids.size();

    for (std::size_t i = 0; i < ids.size(); ++i) {
        const int id = ids[i];
        if (i == terminal_stop_index) { continue; }
        text += decode_token_bytes(id, options.skip_special_tokens);
    }
    (void)uni::utf8_codepoints(text, "Tokenizer::decode reconstructed output");
    return text;
}

DecodedTokenView Tokenizer::decoded_token(int id) const {
    if (id < 0) {
        throw std::invalid_argument("Tokenizer::decode received negative token id " +
                                    std::to_string(id));
    }
    const auto index = static_cast<std::size_t>(id);
    if (index >= decoded_token_bytes_.size() || index >= valid_token_ids_.size() ||
        !valid_token_ids_.at(index)) {
        throw std::out_of_range("Tokenizer::decode token id " + std::to_string(id) +
                                " is outside loaded vocabulary");
    }
    return DecodedTokenView{.bytes   = decoded_token_bytes_[index],
                            .special = special_token_ids_[index]};
}

std::string_view Tokenizer::decode_token_bytes(int id, bool skip_special_tokens) const {
    const DecodedTokenView token = decoded_token(id);
    return skip_special_tokens && token.special ? std::string_view{} : token.bytes;
}

bool Tokenizer::is_special_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < special_token_ids_.size() &&
           special_token_ids_[static_cast<std::size_t>(id)];
}

bool Tokenizer::is_valid_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < valid_token_ids_.size() &&
           valid_token_ids_[static_cast<std::size_t>(id)];
}

bool Tokenizer::has_exact_token_domain(std::size_t size) const noexcept {
    return valid_token_ids_.size() == size &&
           std::find(valid_token_ids_.begin(), valid_token_ids_.end(), false) ==
               valid_token_ids_.end();
}

} // namespace ninfer::text
