#include "serve/typesafe_systemone.h"

#include "media/decode/decode.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::serve {
namespace {

using Json = SystemOneJson;

Json with(Json loc, Json item) {
    loc.push_back(std::move(item));
    return loc;
}

// TypeSafe content: a string, an object or an array (JSONContent in its schema).
bool is_content(const Json& value) {
    return value.is_string() || value.is_object() || value.is_array();
}

std::string content_text(const Json& value) {
    if (value.is_null()) { return {}; }
    return value.is_string() ? value.get<std::string>() : value.dump(2);
}

const Json* member(const Json& object, const char* name) {
    const auto found = object.find(name);
    return found == object.end() || found->is_null() ? nullptr : &*found;
}

std::string base64_encode(std::span<const std::uint8_t> bytes) {
    static constexpr char alphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((bytes.size() + 2) / 3 * 4);
    std::size_t i = 0;
    for (; i + 3 <= bytes.size(); i += 3) {
        const std::uint32_t word = static_cast<std::uint32_t>(bytes[i]) << 16U |
                                   static_cast<std::uint32_t>(bytes[i + 1]) << 8U | bytes[i + 2];
        out += alphabet[word >> 18U & 63U];
        out += alphabet[word >> 12U & 63U];
        out += alphabet[word >> 6U & 63U];
        out += alphabet[word & 63U];
    }
    if (i < bytes.size()) {
        const bool two         = i + 1 < bytes.size();
        const std::uint32_t word = static_cast<std::uint32_t>(bytes[i]) << 16U |
                                   (two ? static_cast<std::uint32_t>(bytes[i + 1]) << 8U : 0U);
        out += alphabet[word >> 18U & 63U];
        out += alphabet[word >> 12U & 63U];
        out += two ? alphabet[word >> 6U & 63U] : '=';
        out += '=';
    }
    return out;
}

// Standard base64 with `=` padding and nothing else, as TypeSafe's `data_base64` requires.
std::optional<std::vector<std::uint8_t>> base64_decode(std::string_view text) {
    static constexpr std::array<std::int8_t, 256> table = [] {
        std::array<std::int8_t, 256> out{};
        out.fill(-1);
        for (int i = 0; i < 26; ++i) {
            out[static_cast<std::size_t>('A' + i)] = static_cast<std::int8_t>(i);
            out[static_cast<std::size_t>('a' + i)] = static_cast<std::int8_t>(26 + i);
        }
        for (int i = 0; i < 10; ++i) {
            out[static_cast<std::size_t>('0' + i)] = static_cast<std::int8_t>(52 + i);
        }
        out[static_cast<std::size_t>('+')] = 62;
        out[static_cast<std::size_t>('/')] = 63;
        return out;
    }();
    if (text.size() % 4 != 0) { return std::nullopt; }
    std::vector<std::uint8_t> out;
    out.reserve(text.size() / 4 * 3);
    for (std::size_t i = 0; i < text.size(); i += 4) {
        const bool last    = i + 4 == text.size();
        std::uint32_t word = 0;
        int padding        = 0;
        for (std::size_t k = 0; k < 4; ++k) {
            const auto c = static_cast<unsigned char>(text[i + k]);
            word <<= 6U;
            if (c == '=') {
                if (!last || k < 2) { return std::nullopt; }
                ++padding;
                continue;
            }
            if (padding != 0 || table[c] < 0) { return std::nullopt; }
            word |= static_cast<std::uint32_t>(table[c]);
        }
        out.push_back(static_cast<std::uint8_t>(word >> 16U));
        if (padding < 2) { out.push_back(static_cast<std::uint8_t>(word >> 8U)); }
        if (padding < 1) { out.push_back(static_cast<std::uint8_t>(word)); }
    }
    return out;
}

// A client-chosen string in an error message, cut to a readable length on a UTF-8 boundary.
std::string shown(std::string_view text) {
    constexpr std::size_t kShown = 64;
    if (text.size() <= kShown) { return std::string(text); }
    std::size_t end = kShown;
    while (end > 0 && (static_cast<unsigned char>(text[end]) & 0xC0U) == 0x80U) { --end; }
    return std::string(text.substr(0, end)) + "\xE2\x80\xA6"; // U+2026 HORIZONTAL ELLIPSIS
}

std::string lowercase_media_type(std::string_view value) {
    value = value.substr(0, value.find(';'));
    while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) { value.remove_prefix(1); }
    while (!value.empty() && (value.back() == ' ' || value.back() == '\t')) { value.remove_suffix(1); }
    std::string out(value);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') { c = static_cast<char>(c - 'A' + 'a'); }
    }
    return out;
}

bool is_blank(std::string_view text) {
    return std::all_of(text.begin(), text.end(), [](char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
    });
}

// The data URI's media type comes from the bytes when they are PNG or JPEG, else from `format`.
std::string image_media_type(std::span<const std::uint8_t> bytes, std::string_view format) {
    static constexpr std::array<std::uint8_t, 8> png{0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    if (bytes.size() >= png.size() && std::equal(png.begin(), png.end(), bytes.begin())) {
        return "image/png";
    }
    if (bytes.size() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF) {
        return "image/jpeg";
    }
    if (format == "png") { return "image/png"; }
    if (format == "jpg" || format == "jpeg") { return "image/jpeg"; }
    return "application/octet-stream";
}

// Each asset in request order. The rules follow docs.typesafe.ai/images; structural type errors
// were reported as 422 before this runs.
std::vector<SystemOneImage> parse_assets(const Json* assets, const SystemOneTransport& transport) {
    for (std::size_t i = 0; i < transport.uploads.size(); ++i) {
        const SystemOneUpload& upload = transport.uploads[i];
        if (upload.name.empty()) { systemone_usage_error("Multipart file parts must have a name."); }
        for (std::size_t j = 0; j < i; ++j) {
            if (transport.uploads[j].name == upload.name) {
                systemone_usage_error("Multipart part names must be unique: " + shown(upload.name));
            }
        }
        const std::string type = lowercase_media_type(upload.content_type);
        if (!type.empty() && type != "image/png" && type != "image/jpeg" && type != "image/jpg" &&
            type != "application/octet-stream") {
            systemone_usage_error("Multipart part " + shown(upload.name) +
                                  " must be image/png, image/jpeg or application/octet-stream.");
        }
    }

    std::vector<SystemOneImage> images;
    std::vector<bool> claimed(transport.uploads.size(), false);
    if (assets != nullptr) {
        if (!transport.images_enabled) {
            systemone_usage_error(std::string("Images are not turned on. Send the header ") +
                                  kSystemOneImagesHeader + ": true with requests that have assets.");
        }
        std::size_t reference_bytes = 0;
        std::size_t image_bytes     = 0;
        for (auto entry = assets->begin(); entry != assets->end(); ++entry) {
            const std::string& reference = entry.key();
            if (is_blank(reference)) {
                systemone_usage_error("Asset references cannot be empty or whitespace.");
            }
            if (reference.size() > kMaximumAssetReferenceBytes) {
                systemone_too_large("Asset reference " + shown(reference) +
                                    " is longer than 1024 bytes.");
            }
            reference_bytes += reference.size();
            if (reference_bytes > kMaximumAssetReferencesBytes) {
                systemone_too_large("Asset references are longer than 65536 bytes in total.");
            }
            const Json& asset = entry.value();
            const std::string name = shown(reference);
            if (const Json* type = member(asset, "type");
                type != nullptr && type->get_ref<const std::string&>() != "image") {
                systemone_usage_error("Asset " + name + " type must be \"image\".");
            }
            std::string format;
            if (const Json* value = member(asset, "format")) {
                format = value->get<std::string>();
                if (format != "png" && format != "jpg" && format != "jpeg") {
                    systemone_usage_error("Asset " + name + " format must be png, jpg or jpeg.");
                }
            }
            std::vector<std::uint8_t> bytes;
            if (const Json* part = member(asset, "part")) {
                const std::string& part_name = part->get_ref<const std::string&>();
                const auto upload = std::find_if(
                    transport.uploads.begin(), transport.uploads.end(),
                    [&](const SystemOneUpload& item) { return item.name == part_name; });
                if (upload == transport.uploads.end()) {
                    systemone_usage_error("Asset " + name + " names part " + shown(part_name) +
                                          ", which is not in the request.");
                }
                const auto index = static_cast<std::size_t>(upload - transport.uploads.begin());
                if (claimed[index]) {
                    systemone_usage_error("Two assets name the same part: " + shown(part_name));
                }
                claimed[index] = true;
                if (upload->content.size() > kMaximumAssetImageBytes) {
                    systemone_too_large("Asset " + name + " image is larger than 16 MiB.");
                }
                const auto* content =
                    reinterpret_cast<const std::uint8_t*>(upload->content.data());
                bytes.assign(content, content + upload->content.size());
            } else {
                const Json* data = member(asset, "data_base64");
                if (data == nullptr) {
                    systemone_usage_error("Asset " + name + " needs data_base64 or part.");
                }
                if (format.empty()) {
                    systemone_usage_error("Asset " + name + " needs a format with data_base64.");
                }
                const std::string& encoded = data->get_ref<const std::string&>();
                if (encoded.starts_with("data:")) {
                    systemone_usage_error("Asset " + name +
                                          " data_base64 must be plain base64 without a data: prefix.");
                }
                if (encoded.size() > (kMaximumAssetImageBytes + 2) / 3 * 4) {
                    systemone_too_large("Asset " + name + " image is larger than 16 MiB.");
                }
                std::optional<std::vector<std::uint8_t>> decoded = base64_decode(encoded);
                if (!decoded) {
                    systemone_usage_error("Asset " + name + " data_base64 is not valid base64.");
                }
                if (decoded->size() > kMaximumAssetImageBytes) {
                    systemone_too_large("Asset " + name + " image is larger than 16 MiB.");
                }
                bytes = std::move(*decoded);
            }
            if (bytes.empty()) { systemone_usage_error("Asset " + name + " image is empty."); }
            image_bytes += bytes.size();
            if (image_bytes > kMaximumImagesBytes) {
                systemone_too_large("The request's images are larger than 32 MiB together.");
            }
            (void)ninfer::media::decode::clear_exif_orientation(bytes);
            std::string media_type = image_media_type(bytes, format);
            const std::size_t size = bytes.size();
            auto shared_bytes      = std::make_shared<std::vector<std::uint8_t>>(std::move(bytes));
            images.push_back(SystemOneImage{
                .reference  = reference,
                .media_type = std::move(media_type),
                .raw_bytes  = std::move(shared_bytes),
                .bytes      = size,
            });
        }
    }
    for (std::size_t i = 0; i < transport.uploads.size(); ++i) {
        if (!claimed[i]) {
            systemone_usage_error("Multipart part " + shown(transport.uploads[i].name) +
                                  " is not named by any asset.");
        }
    }
    return images;
}

// Reads `state`, instructions and criteria into prompt content. Without assets a value's text is
// exactly the text Jev-compatible prompts always used. With assets, every reference found as
// plain text in a string is replaced by its image: leftmost first, the longest reference at a
// position, never overlapping. Object keys stay text. Objects and arrays render as 2-space
// indented JSON; a string that is exactly a reference becomes the bare image, and other strings
// keep their quotes around the text and images they hold.
//
// Every occurrence is one more copy of its image in a prompt, so occurrences are bounded as they
// are read: Jev's 32 MiB of images in the expanded request (`state` read once, every question's
// own references), and a count no prompt could use, before any branch copies an image.
class ContentReader {
public:
    explicit ContentReader(const std::vector<SystemOneImage>& images)
        : images_(images), used_(images.size(), false) {}

    SystemOneContent read(const Json& value) {
        if (images_.empty()) { return SystemOneContent(content_text(value)); }
        SystemOneContent out;
        if (value.is_string()) {
            read_string(value.get_ref<const std::string&>(), false, out);
        } else if (!value.is_null()) {
            read_json(value, 0, out);
        }
        return out;
    }

    // The first asset no string referenced, if any.
    [[nodiscard]] std::optional<std::size_t> unused() const {
        const auto found = std::find(used_.begin(), used_.end(), false);
        if (found == used_.end()) { return std::nullopt; }
        return static_cast<std::size_t>(found - used_.begin());
    }

private:
    static void escaped(std::string_view text, SystemOneContent& out) {
        const std::string quoted = Json(std::string(text)).dump();
        out.append_text(std::string_view(quoted).substr(1, quoted.size() - 2));
    }

    void read_string(std::string_view text, bool quoted, SystemOneContent& out) {
        std::vector<std::size_t> next(images_.size());
        for (std::size_t i = 0; i < images_.size(); ++i) { next[i] = text.find(images_[i].reference); }
        SystemOneContent pieces;
        std::size_t cursor = 0;
        bool matched       = false;
        while (true) {
            std::size_t best = std::string_view::npos;
            std::size_t best_image = 0;
            for (std::size_t i = 0; i < images_.size(); ++i) {
                if (next[i] != std::string_view::npos && next[i] < cursor) {
                    next[i] = text.find(images_[i].reference, cursor);
                }
                if (next[i] == std::string_view::npos) { continue; }
                if (best == std::string_view::npos || next[i] < best ||
                    (next[i] == best &&
                     images_[i].reference.size() > images_[best_image].reference.size())) {
                    best       = next[i];
                    best_image = i;
                }
            }
            if (best == std::string_view::npos) { break; }
            const std::string_view before = text.substr(cursor, best - cursor);
            if (quoted) {
                escaped(before, pieces);
            } else {
                pieces.append_text(before);
            }
            pieces.append_image(best_image);
            used_[best_image] = true;
            matched           = true;
            expanded_bytes_ += images_[best_image].bytes;
            if (++occurrences_ > kMaximumImageOccurrences) {
                systemone_too_large("The request references images more than " +
                                    std::to_string(kMaximumImageOccurrences) + " times.");
            }
            if (expanded_bytes_ > kMaximumExpandedImagesBytes) {
                systemone_too_large(
                    "The request's images are larger than 32 MiB with every reference expanded.");
            }
            cursor            = best + images_[best_image].reference.size();
        }
        const std::string_view rest = text.substr(cursor);
        if (!quoted) {
            pieces.append_text(rest);
            out += pieces;
            return;
        }
        if (pieces.parts().size() == 1 && rest.empty() && matched) {
            out += pieces; // the whole string is one reference
            return;
        }
        if (!matched) {
            out.append_text(Json(std::string(text)).dump());
            return;
        }
        escaped(rest, pieces);
        out.append_text("\"");
        out += pieces;
        out.append_text("\"");
    }

    // nlohmann's dump(2) layout, with strings read for references.
    void read_json(const Json& value, std::size_t indent, SystemOneContent& out) {
        if (value.is_string()) {
            read_string(value.get_ref<const std::string&>(), true, out);
            return;
        }
        if (!value.is_object() && !value.is_array()) {
            out.append_text(value.dump());
            return;
        }
        const bool object = value.is_object();
        if (value.empty()) {
            out.append_text(object ? "{}" : "[]");
            return;
        }
        const std::string inner(indent + 2, ' ');
        out.append_text(object ? "{\n" : "[\n");
        std::size_t index = 0;
        for (auto item = value.begin(); item != value.end(); ++item, ++index) {
            out.append_text(inner);
            if (object) {
                out.append_text(Json(item.key()).dump());
                out.append_text(": ");
            }
            read_json(*item, indent + 2, out);
            out.append_text(index + 1 < value.size() ? ",\n" : "\n");
        }
        out.append_text(std::string(indent, ' '));
        out.append_text(object ? "}" : "]");
    }

    const std::vector<SystemOneImage>& images_;
    std::vector<bool> used_;
    std::size_t occurrences_    = 0;
    std::size_t expanded_bytes_ = 0;
};

// Validation errors in pydantic's shape, collected over the whole body like FastAPI reports them.
class SchemaErrors {
public:
    void add(const char* type, Json loc, const char* msg, const Json& input, Json ctx = nullptr) {
        Json error{{"type", type}, {"loc", std::move(loc)}, {"msg", msg}, {"input", input}};
        if (!ctx.is_null()) { error["ctx"] = std::move(ctx); }
        errors_.push_back(std::move(error));
    }

    void missing(const Json& loc, const Json& input) {
        add("missing", loc, "Field required", input);
    }

    // A JSONContent union reports one failed member each: string, object, array.
    void content(const Json& loc, const Json& input) {
        add("string_type", with(loc, "str"), "Input should be a valid string", input);
        add("dict_type", with(loc, "dict[any,any]"), "Input should be a valid dictionary", input);
        add("list_type", with(loc, "list[any]"), "Input should be a valid list", input);
    }

    void too_short(const Json& loc, const char* kind, std::size_t actual, const Json& input) {
        const std::string msg = std::string(kind) + " should have at least 1 item after " +
                                "validation, not " + std::to_string(actual);
        Json error{{"type", "too_short"},
                   {"loc", loc},
                   {"msg", msg},
                   {"input", input},
                   {"ctx", Json{{"field_type", kind}, {"min_length", 1}, {"actual_length", actual}}}};
        errors_.push_back(std::move(error));
    }

    void raise_if_any() const {
        if (!errors_.empty()) { throw SystemOneError(422, errors_); }
    }

private:
    Json errors_ = Json::array();
};

void validate_optional_content(SchemaErrors& errors, const Json& object, const char* name,
                               const Json& loc) {
    const Json* value = member(object, name);
    if (value != nullptr && !is_content(*value)) { errors.content(with(loc, name), *value); }
}

// Schema checks for one question. Returns false for an unknown type tag, which Jev rejects as a
// usage error rather than a validation error.
bool validate_question_schema(SchemaErrors& errors, const std::string& id, const Json& question) {
    const Json loc = Json::array({"body", "questions", id});
    if (!question.is_object()) {
        errors.add("model_attributes_type", loc,
                   "Input should be a valid dictionary or object to extract fields from", question);
        return true;
    }
    const Json* type = member(question, "type");
    if (type == nullptr) {
        errors.add("union_tag_not_found", loc, "Unable to extract tag using discriminator 'type'",
                   question, Json{{"discriminator", "'type'"}});
        return true;
    }
    if (!type->is_string()) { return false; }
    const std::string& tag = type->get_ref<const std::string&>();
    if (tag != "noul" && tag != "choice" && tag != "score" && tag != "box") { return false; }

    const Json typed = with(loc, tag);
    validate_optional_content(errors, question, "instructions", typed);
    if (tag == "box") { return true; } // no criteria
    if (tag == "noul") {
        const Json* criteria = member(question, "criteria");
        if (criteria == nullptr) { return true; }
        if (!criteria->is_object()) {
            errors.add("model_attributes_type", with(typed, "criteria"),
                       "Input should be a valid dictionary or object to extract fields from",
                       *criteria);
            return true;
        }
        validate_optional_content(errors, *criteria, "true", with(typed, "criteria"));
        validate_optional_content(errors, *criteria, "false", with(typed, "criteria"));
        return true;
    }

    const Json criteria_loc = with(typed, "criteria");
    const auto found        = question.find("criteria");
    if (found == question.end()) {
        errors.missing(criteria_loc, question);
        return true;
    }
    const Json& criteria = *found;
    if (tag == "choice") {
        if (!criteria.is_object()) {
            errors.add("dict_type", criteria_loc, "Input should be a valid dictionary", criteria);
            return true;
        }
        for (auto option = criteria.begin(); option != criteria.end(); ++option) {
            if (!option->is_null() && !is_content(*option)) {
                errors.content(with(criteria_loc, option.key()), *option);
            }
        }
        return true;
    }
    if (!criteria.is_array()) {
        errors.add("list_type", criteria_loc, "Input should be a valid list", criteria);
        return true;
    }
    if (criteria.empty()) {
        errors.too_short(criteria_loc, "List", 0, criteria);
        return true;
    }
    for (std::size_t level = 0; level < criteria.size(); ++level) {
        if (!is_content(criteria[level])) { errors.content(with(criteria_loc, level), criteria[level]); }
    }
    return true;
}

// A `-t<T>` model-name suffix scales the candidate logits by 1/T when `temperature` is absent. Only
// a suffix that is entirely a number counts, so names such as "gpt-turbo" are left alone.
std::optional<double> temperature_suffix(const std::string& model) {
    const std::size_t position = model.rfind("-t");
    if (position == std::string::npos || position + 2 >= model.size()) { return std::nullopt; }
    const std::string text = model.substr(position + 2);
    std::size_t consumed   = 0;
    double value           = 0.0;
    try {
        value = std::stod(text, &consumed);
    } catch (const std::exception&) { return std::nullopt; }
    if (consumed != text.size()) { return std::nullopt; }
    return value;
}

bool single_printable_character(const std::string& key) {
    return key.size() == 1 && static_cast<unsigned char>(key[0]) > 32 &&
           static_cast<unsigned char>(key[0]) < 127;
}

SystemOneQuestion build_question(const std::string& id, const Json& value, ContentReader& reader) {
    SystemOneQuestion question;
    question.id           = id;
    const std::string tag = value.at("type").get<std::string>();
    if (const Json* instructions = member(value, "instructions")) {
        question.instructions = reader.read(*instructions);
    }

    if (tag == "noul") {
        question.type = SystemOneQuestionType::Noul;
        if (const Json* criteria = member(value, "criteria")) {
            if (const Json* yes = member(*criteria, "true")) {
                question.true_criteria = reader.read(*yes);
            }
            if (const Json* no = member(*criteria, "false")) {
                question.false_criteria = reader.read(*no);
            }
        }
        if (question.instructions.empty() && question.true_criteria.empty() &&
            question.false_criteria.empty()) {
            systemone_rule_error("Noul question must have criteria or instructions: " + id);
        }
        return question;
    }
    if (tag == "box") {
        question.type = SystemOneQuestionType::Box;
        return question;
    }

    const Json& criteria = value.at("criteria");
    if (tag == "choice") {
        question.type = SystemOneQuestionType::Choice;
        if (criteria.empty()) {
            systemone_rule_error("Choice question must have at least one choice: " + id);
        }
        if (criteria.size() > kMaximumSystemOneChoices) {
            systemone_rule_error("Too many choices. Must have at most 255 choices.");
        }
        bool verbatim = true;
        for (auto option = criteria.begin(); option != criteria.end(); ++option) {
            verbatim = verbatim && single_printable_character(option.key());
        }
        question.two_token_labels = !verbatim && criteria.size() > kSingleTokenChoiceLabels;
        std::size_t index         = 0;
        for (auto option = criteria.begin(); option != criteria.end(); ++option, ++index) {
            question.choice_options.push_back(SystemOneChoiceOption{
                .key         = option.key(),
                .description = reader.read(*option),
                .label = verbatim ? option.key()
                                  : choice_label_for_index(index, question.two_token_labels),
            });
        }
        return question;
    }

    question.type = SystemOneQuestionType::Score;
    if (criteria.size() > kMaximumScoreLevels) {
        systemone_rule_error("Too many score levels. Must have at most 10 levels.");
    }
    for (const Json& level : criteria) {
        question.score_levels.push_back(reader.read(level));
        question.score_legend.push_back(level);
    }
    return question;
}

// Schema checks for `assets`: an object of 1 or more objects whose fields are strings.
void validate_assets_schema(SchemaErrors& errors, const Json& assets, const Json& loc) {
    if (!assets.is_object()) {
        errors.add("dict_type", loc, "Input should be a valid dictionary", assets);
        return;
    }
    if (assets.empty()) {
        errors.too_short(loc, "Dictionary", 0, assets);
        return;
    }
    for (auto entry = assets.begin(); entry != assets.end(); ++entry) {
        const Json entry_loc = with(loc, entry.key());
        if (!entry->is_object()) {
            errors.add("model_attributes_type", entry_loc,
                       "Input should be a valid dictionary or object to extract fields from",
                       *entry);
            continue;
        }
        for (const char* field : {"type", "format", "data_base64", "part"}) {
            const Json* value = member(*entry, field);
            if (value != nullptr && !value->is_string()) {
                errors.add("string_type", with(entry_loc, field), "Input should be a valid string",
                           *value);
            }
        }
    }
}

std::string iso_date(std::int64_t unix_seconds) {
    const auto days = std::chrono::floor<std::chrono::days>(
        std::chrono::sys_seconds{std::chrono::seconds{unix_seconds}});
    const std::chrono::year_month_day date{days};
    char text[16];
    std::snprintf(text, sizeof(text), "%04d-%02u-%02u", static_cast<int>(date.year()),
                  static_cast<unsigned>(date.month()), static_cast<unsigned>(date.day()));
    return text;
}

} // namespace

SystemOneError::SystemOneError(int status, SystemOneJson detail)
    : status_(status), detail_(std::move(detail)), message_(detail_.dump()) {}

void systemone_rule_error(std::string message) { throw SystemOneError(400, std::move(message)); }

void systemone_usage_error(std::string message) {
    throw SystemOneError(400, Json{{"error_type", "api_usage_error"}, {"message", std::move(message)}});
}

void systemone_too_large(std::string message) {
    throw SystemOneError(413, Json{{"error_type", "api_usage_error"}, {"message", std::move(message)}});
}

bool systemone_images_enabled(std::string_view header_value) {
    while (!header_value.empty() && (header_value.front() == ' ' || header_value.front() == '\t')) {
        header_value.remove_prefix(1);
    }
    while (!header_value.empty() && (header_value.back() == ' ' || header_value.back() == '\t')) {
        header_value.remove_suffix(1);
    }
    return header_value == "true";
}

SystemOneContent::SystemOneContent(std::string text) {
    if (!text.empty()) { parts_.push_back(Part{.text = std::move(text)}); }
}

void SystemOneContent::append_text(std::string_view text) {
    if (text.empty()) { return; }
    if (!parts_.empty() && !parts_.back().image) {
        parts_.back().text += text;
        return;
    }
    parts_.push_back(Part{.text = std::string(text)});
}

void SystemOneContent::append_image(std::size_t image) { parts_.push_back(Part{.image = image}); }

SystemOneContent& SystemOneContent::operator+=(const SystemOneContent& other) {
    if (&other == this) {
        const SystemOneContent copy = other;
        return *this += copy;
    }
    for (const Part& part : other.parts_) {
        if (part.image) {
            append_image(*part.image);
        } else {
            append_text(part.text);
        }
    }
    return *this;
}

bool SystemOneContent::has_images() const noexcept {
    return std::any_of(parts_.begin(), parts_.end(), [](const Part& part) { return part.image.has_value(); });
}

std::string SystemOneContent::text() const {
    std::string out;
    for (const Part& part : parts_) {
        if (!part.image) { out += part.text; }
    }
    return out;
}

bool SystemOneContent::is_text(std::string_view text) const {
    if (parts_.empty()) { return text.empty(); }
    return parts_.size() == 1 && !parts_.front().image && parts_.front().text == text;
}

SystemOneError systemone_error_from(const ApiError& error) {
    if (error.code == "context_length_exceeded") {
        return SystemOneError(400, Json{{"error_type", "max_tokens_exceeded"}});
    }
    if (error.status == 401) { return systemone_invalid_api_key(); }
    const char* type = error.status == 429  ? "rate_limit_error"
                       : error.status >= 500 ? "api_error"
                                             : "api_usage_error";
    return SystemOneError(error.status, Json{{"error_type", type}, {"message", error.message}});
}

SystemOneError systemone_missing_api_key() {
    return SystemOneError(
        403, Json{{"error_type", "authentication_error"},
                  {"message", "Must supply an API key! Check your request and try again."}});
}

SystemOneError systemone_invalid_api_key() {
    return SystemOneError(401, Json{{"error_type", "authentication_error"},
                                    {"message", "Cannot authenticate with the server. Please check "
                                                "your API key and try again."}});
}

SystemOneError systemone_method_not_allowed() { return SystemOneError(405, "Method Not Allowed"); }

SystemOneJson parse_systemone_body(std::string_view text) {
    if (text.empty()) {
        throw SystemOneError(422, Json::array({Json{{"type", "missing"},
                                                    {"loc", Json::array({"body"})},
                                                    {"msg", "Field required"},
                                                    {"input", nullptr}}}));
    }
    try {
        return Json::parse(text);
    } catch (const Json::parse_error& error) {
        throw SystemOneError(
            422, Json::array({Json{{"type", "json_invalid"},
                                   {"loc", Json::array({"body", error.byte})},
                                   {"msg", "JSON decode error"},
                                   {"input", Json::object()},
                                   {"ctx", Json{{"error", error.what()}}}}}));
    }
}

SystemOneRequest parse_systemone_request(const SystemOneJson& body,
                                         const ninfer::product::SystemOnePolicy& defaults,
                                         const SystemOneTransport& transport) {
    SchemaErrors errors;
    const Json root = Json::array({"body"});
    if (!body.is_object()) {
        errors.add("model_attributes_type", root,
                   "Input should be a valid dictionary or object to extract fields from", body);
        errors.raise_if_any();
    }

    const Json* state = member(body, "state");
    if (state == nullptr) {
        errors.missing(with(root, "state"), body);
    } else if (!is_content(*state)) {
        errors.content(with(root, "state"), *state);
    }
    const Json* model = member(body, "model");
    if (model == nullptr) {
        errors.missing(with(root, "model"), body);
    } else if (!model->is_string()) {
        errors.add("string_type", with(root, "model"), "Input should be a valid string", *model);
    }
    bool known_types     = true;
    const Json* questions = member(body, "questions");
    if (questions == nullptr) {
        errors.missing(with(root, "questions"), body);
    } else if (!questions->is_object()) {
        errors.add("dict_type", with(root, "questions"), "Input should be a valid dictionary",
                   *questions);
    } else if (questions->empty()) {
        errors.too_short(with(root, "questions"), "Dictionary", 0, *questions);
    } else {
        for (auto entry = questions->begin(); entry != questions->end(); ++entry) {
            known_types = validate_question_schema(errors, entry.key(), *entry) && known_types;
        }
    }
    const Json* assets = member(body, "assets");
    if (assets != nullptr) { validate_assets_schema(errors, *assets, with(root, "assets")); }

    // Jev answers fields outside its schema, and question types it does not know, with a generic
    // usage error. `temperature` and `policy` are this server's extensions.
    bool known_fields = true;
    for (auto field = body.begin(); field != body.end(); ++field) {
        const std::string& key = field.key();
        known_fields = known_fields && (key == "state" || key == "model" || key == "questions" ||
                                        key == "assets" || key == "temperature" || key == "policy");
    }
    if (!known_fields || !known_types) { systemone_usage_error("Invalid request."); }
    errors.raise_if_any();

    const std::string& model_name = model->get_ref<const std::string&>();
    if (model_name.empty()) { systemone_usage_error("Unknown model: "); }

    SystemOneRequest request;
    request.images = parse_assets(assets, transport);
    ContentReader reader(request.images);
    request.state = reader.read(*state);

    if (const Json* temperature = member(body, "temperature")) {
        if (!temperature->is_number()) {
            systemone_usage_error("temperature must be a finite positive number");
        }
        request.temperature = temperature->get<double>();
    } else if (const std::optional<double> suffix = temperature_suffix(model_name)) {
        request.temperature = *suffix;
    }
    if (!std::isfinite(request.temperature) || request.temperature <= 0.0) {
        systemone_usage_error("temperature must be a finite positive number");
    }

    request.policy = defaults;
    if (const Json* policy = member(body, "policy")) {
        if (!policy->is_object()) { systemone_usage_error("policy must be an object"); }
        const auto unit = [](const Json& value, const char* name) {
            if (!value.is_number() || !std::isfinite(value.get<double>()) ||
                value.get<double>() < 0.0 || value.get<double>() > 1.0) {
                systemone_usage_error(std::string(name) + " must be a number in [0, 1]");
            }
            return value.get<double>();
        };
        for (auto field = policy->begin(); field != policy->end(); ++field) {
            const std::string& key = field.key();
            const Json& value      = field.value();
            if (key == "readout") {
                const std::string text = value.is_string() ? value.get<std::string>() : "";
                if (text == "single") {
                    request.policy.readout = ninfer::product::SystemOnePolicy::Readout::Single;
                } else if (text == "averaged") {
                    request.policy.readout = ninfer::product::SystemOnePolicy::Readout::Averaged;
                } else {
                    systemone_usage_error("policy.readout must be \"single\" or \"averaged\"");
                }
            } else if (key == "reasoning_budget") {
                if (!value.is_number_integer() || value.get<std::int64_t>() < 0 ||
                    value.get<std::int64_t>() > 1'000'000) {
                    systemone_usage_error("policy.reasoning_budget must be an integer in [0, 1000000]");
                }
                request.policy.reasoning_budget = value.get<std::uint32_t>();
            } else if (key == "escalate_entropy") {
                request.policy.escalate_entropy = unit(value, "policy.escalate_entropy");
            } else if (key == "answer_weight") {
                request.policy.answer_weight = unit(value, "policy.answer_weight");
            } else {
                systemone_usage_error("Invalid request.");
            }
        }
    }

    if (questions->size() > kMaximumSystemOneQuestions) {
        throw SystemOneError(400, Json{{"error_type", "max_tokens_exceeded"}});
    }
    for (auto entry = questions->begin(); entry != questions->end(); ++entry) {
        if (entry.key().empty()) { systemone_rule_error("Question key cannot be empty."); }
        request.questions.push_back(build_question(entry.key(), *entry, reader));
    }
    if (const std::optional<std::size_t> unused = reader.unused()) {
        systemone_usage_error("Asset " + shown(request.images[*unused].reference) +
                              " is not referenced in state, instructions or criteria.");
    }
    // A Box locates something in an image: TypeSafe gates it like images, and it needs one.
    std::size_t boxes = 0;
    for (const SystemOneQuestion& question : request.questions) {
        if (question.type != SystemOneQuestionType::Box) { continue; }
        if (++boxes > kMaximumBoxQuestions) {
            systemone_rule_error("Too many box questions. Must have at most 64 box questions.");
        }
        if (!transport.images_enabled) {
            systemone_usage_error(std::string("Box questions are not turned on. Send the header ") +
                                  kSystemOneImagesHeader + ": true with requests that have them.");
        }
        if (!request.state.has_images() && !question.instructions.has_images()) {
            systemone_usage_error("Box question needs an image in state or its instructions: " +
                                  shown(question.id));
        }
    }
    if (!transport.prompt_cache_key.empty()) {
        request.prompt_cache_key = transport.prompt_cache_key;
    }
    return request;
}

bool should_publish_systemone_state(const SystemOneRequest& request, bool read_only) noexcept {
    if (read_only) { return false; }
    return request.questions.size() > 1 || !request.images.empty() ||
           !request.prompt_cache_key.empty();
}

bool should_split_systemone_state_prefix(const SystemOneRequest& request,
                                         bool read_only) noexcept {
    if (read_only) { return false; }
    return request.questions.size() > 1 || !request.images.empty() ||
           !request.prompt_cache_key.empty();
}

namespace {

struct PolicyOption {
    std::string label;
    SystemOneContent description;
};

SystemOneContent described_or(const SystemOneContent& description, const std::string& fallback) {
    return description.empty() ? SystemOneContent(fallback) : description;
}

std::vector<PolicyOption> policy_options(const SystemOneQuestion& question) {
    std::vector<PolicyOption> options;
    switch (question.type) {
    case SystemOneQuestionType::Noul:
        options.push_back({"no", described_or(question.false_criteria, "no")});
        options.push_back({"yes", described_or(question.true_criteria, "yes")});
        break;
    case SystemOneQuestionType::Choice:
        for (const SystemOneChoiceOption& option : question.choice_options) {
            options.push_back({option.key, described_or(option.description, option.key)});
        }
        break;
    case SystemOneQuestionType::Score:
        for (std::size_t level = 0; level < question.score_levels.size(); ++level) {
            options.push_back({std::to_string(level), question.score_levels[level]});
        }
        break;
    case SystemOneQuestionType::Box:
        break;
    }
    return options;
}

// The question's instructions, or the default question its type asks without them.
SystemOneContent question_or_default(const SystemOneQuestion& question) {
    if (!question.instructions.empty()) { return question.instructions; }
    switch (question.type) {
    case SystemOneQuestionType::Noul:
        return "Based on the criteria below, is the answer Yes or No?";
    case SystemOneQuestionType::Choice:
        return "Which option best fits the state?";
    case SystemOneQuestionType::Score:
        return "Which rating level best fits the state?";
    case SystemOneQuestionType::Box:
        return "the main object";
    }
    return {};
}

double digit_mass(const SystemOneDigits& digits) {
    double mass = 0.0;
    for (const double p : digits) { mass += p; }
    return mass;
}

const char* role_name(SystemOneTurn::Role role) {
    switch (role) {
    case SystemOneTurn::Role::System:
        return "system";
    case SystemOneTurn::Role::User:
        return "user";
    case SystemOneTurn::Role::Assistant:
        return "assistant";
    }
    return "user";
}

Json chat_content(const SystemOneContent& content, const std::vector<SystemOneImage>& images,
                  bool breakpoint) {
    if (!content.has_images() && !breakpoint) { return content.text(); }
    Json parts = Json::array();
    for (const SystemOneContent::Part& part : content.parts()) {
        if (part.image) {
            parts.push_back(Json{{"type", "image_url"},
                                 {"image_url", Json{{"url", images.at(*part.image).data_uri()}}}});
        } else {
            parts.push_back(Json{{"type", "text"}, {"text", part.text}});
        }
    }
    if (parts.empty()) { parts.push_back(Json{{"type", "text"}, {"text", ""}}); }
    if (breakpoint) { parts.back()["prompt_cache_breakpoint"] = Json{{"mode", "explicit"}}; }
    return parts;
}

} // namespace

std::string SystemOneImage::data_uri() const {
    if (!raw_bytes) { return {}; }
    return "data:" + media_type + ";base64," + base64_encode(*raw_bytes);
}

Json systemone_chat_messages(const SystemOneMessages& messages,
                             const std::vector<SystemOneImage>& images) {
    Json out = Json::array();
    for (const SystemOneTurn& turn : messages) {
        out.push_back(Json{{"role", role_name(turn.role)},
                           {"content", chat_content(turn.content, images, turn.cache_breakpoint)}});
    }
    return out;
}

GenerationRequest build_systemone_generation_request(const SystemOneMessages& messages,
                                                     const std::vector<SystemOneImage>& images,
                                                     const SystemOneBranchOptions& options) {
    GenerationRequest req;
    req.max_tokens                             = options.max_tokens;
    req.sampling.temperature                   = 0.0;
    req.enable_thinking                        = options.enable_thinking;
    req.thinking_budget                        = options.thinking_budget;
    req.continuation                           = options.continuation;
    req.allow_packed_prefill                   = options.allow_packed_prefill;
    req.prompt_cache_read_only                 = !options.publish;
    req.allow_engine_automatic_shared_prefixes = !options.publish;
    req.logprobs                               = options.logprobs;
    if (options.logprobs) {
        req.logprob_candidates.reserve(options.candidates.size());
        for (const ninfer::TokenId id : options.candidates) {
            req.logprob_candidates.push_back(
                LogprobCandidate{.token_id = static_cast<std::int64_t>(id)});
        }
    }
    if (options.constraint) {
        req.constraint       = *options.constraint;
        req.constraint_param = options.constraint_param;
    }

    const CacheBoundary cache_boundary{
        .kind     = ninfer::PromptCacheMarkerKind::SharedStablePrefix,
        .evidence = options.explicit_cache_hint
                        ? ninfer::SharedCandidateEvidence::ExplicitBoundary
                        : ninfer::SharedCandidateEvidence::RequestedAutomatic};

    req.messages.reserve(messages.size());
    for (const SystemOneTurn& turn : messages) {
        ChatTurn chat_turn;
        switch (turn.role) {
        case SystemOneTurn::Role::System:
            chat_turn.role = ChatRole::System;
            break;
        case SystemOneTurn::Role::User:
            chat_turn.role = ChatRole::User;
            break;
        case SystemOneTurn::Role::Assistant:
            chat_turn.role = ChatRole::Assistant;
            break;
        }
        const auto& src_parts = turn.content.parts();
        chat_turn.content.reserve(src_parts.size() +
                                  (options.publish && turn.prefix_breakpoint ? 1U : 0U));
        for (std::size_t p = 0; p < src_parts.size(); ++p) {
            const SystemOneContent::Part& part = src_parts[p];
            const bool split_here =
                options.publish && turn.prefix_breakpoint && turn.prefix_breakpoint->part == p;
            if (part.image) {
                const SystemOneImage& img = images.at(*part.image);
                ContentPart cp;
                cp.kind              = ContentKind::Image;
                cp.type_raw          = "image_url";
                cp.source.kind       = ninfer::product::media_acquire::SourceKind::Bytes;
                cp.source.media_type = img.media_type;
                if (img.raw_bytes) { cp.source.bytes = *img.raw_bytes; }
                if (split_here) { cp.cache_boundary_after = cache_boundary; }
                chat_turn.content.push_back(std::move(cp));
            } else if (split_here && turn.prefix_breakpoint->text_bytes > 0 &&
                       turn.prefix_breakpoint->text_bytes < part.text.size()) {
                const std::size_t cut = turn.prefix_breakpoint->text_bytes;
                ContentPart prefix_part;
                prefix_part.kind                 = ContentKind::Text;
                prefix_part.type_raw             = "text";
                prefix_part.text                 = part.text.substr(0, cut);
                prefix_part.cache_boundary_after = cache_boundary;
                chat_turn.content.push_back(std::move(prefix_part));

                ContentPart suffix_part;
                suffix_part.kind     = ContentKind::Text;
                suffix_part.type_raw = "text";
                suffix_part.text     = part.text.substr(cut);
                chat_turn.content.push_back(std::move(suffix_part));
            } else {
                ContentPart cp;
                cp.kind     = ContentKind::Text;
                cp.type_raw = "text";
                cp.text     = part.text;
                if (split_here) { cp.cache_boundary_after = cache_boundary; }
                chat_turn.content.push_back(std::move(cp));
            }
        }
        if (chat_turn.content.empty()) {
            ContentPart empty;
            empty.kind     = ContentKind::Text;
            empty.type_raw = "text";
            chat_turn.content.push_back(std::move(empty));
        }
        if (options.publish && turn.cache_breakpoint) {
            chat_turn.content.back().cache_boundary_after = cache_boundary;
        }
        req.messages.push_back(std::move(chat_turn));
    }
    return req;
}

std::size_t policy_option_count(const SystemOneQuestion& question) {
    switch (question.type) {
    case SystemOneQuestionType::Noul:
        return 2;
    case SystemOneQuestionType::Choice:
        return question.choice_options.size();
    case SystemOneQuestionType::Score:
        return question.score_levels.size();
    case SystemOneQuestionType::Box:
        return 0;
    }
    return 0;
}

std::string box_output_regex() {
    // The head literally, then four integers 0..1000 without leading zeros and the bracket.
    const std::string number = "(0|[1-9][0-9]?[0-9]?|1000)";
    return std::string(R"(```json\n\[\n\t\{"bbox_2d": \[)") + number + ", " + number + ", " +
           number + ", " + number + R"(\])";
}

SystemOneBox box_from_coordinates(const std::array<std::uint32_t, 4>& xyxy) {
    const auto edges = [](std::uint32_t a, std::uint32_t b) {
        a = std::min(a, kBoxCoordinateScale);
        b = std::min(b, kBoxCoordinateScale);
        std::uint32_t low = std::min(a, b), high = std::max(a, b);
        if (low == high) {
            if (high < kBoxCoordinateScale) {
                ++high;
            } else {
                --low;
            }
        }
        const auto scale = static_cast<double>(kBoxCoordinateScale);
        return std::pair<double, double>{low / scale, high / scale};
    };
    const auto [left, right] = edges(xyxy[0], xyxy[2]);
    const auto [top, bottom] = edges(xyxy[1], xyxy[3]);
    return SystemOneBox{.top = top, .bottom = bottom, .left = left, .right = right};
}

std::optional<SystemOneBoxPath> read_box_path(const std::vector<std::optional<int>>& digits,
                                              const std::vector<SystemOneDigits>& distributions) {
    if (digits.size() != distributions.size()) { return std::nullopt; }
    SystemOneBoxPath path;
    std::size_t edge = 0;
    for (std::size_t i = 0; i < digits.size() && edge < path.edges.size(); ++i) {
        if (digits[i]) {
            if (*digits[i] < 0 || *digits[i] > 9) { return std::nullopt; }
            path.path[edge].push_back(distributions[i]);
            path.edges[edge] += static_cast<char>('0' + *digits[i]);
        } else if (!path.edges[edge].empty()) {
            path.path[edge].push_back(distributions[i]); // whether the number goes on
            ++edge;
        }
    }
    if (edge != path.edges.size()) { return std::nullopt; }
    return path;
}

SystemOneEdgeTree::SystemOneEdgeTree(double prune) : prune_(prune) { pending_.emplace_back("", 1.0); }

std::optional<std::string> SystemOneEdgeTree::next() const {
    if (front_ == pending_.size()) { return std::nullopt; }
    return pending_[front_].first;
}

void SystemOneEdgeTree::add_value(std::uint32_t value, double mass) {
    if (!(mass > 0.0)) { return; }
    for (auto& [known, total] : values_) {
        if (known == value) {
            total += mass;
            return;
        }
    }
    values_.emplace_back(value, mass);
}

void SystemOneEdgeTree::expand(const std::string& node, double mass, const SystemOneDigits& digits) {
    ++supplied_;
    SystemOneDigits p{};
    for (std::size_t d = 0; d < p.size(); ++d) {
        p[d] = std::isfinite(digits[d]) && digits[d] > 0.0 ? digits[d] : 0.0;
    }
    if (!node.empty()) {
        add_value(static_cast<std::uint32_t>(std::stoul(node)),
                  mass * std::max(0.0, 1.0 - digit_mass(p)));
    }
    if (node == "100") { // only 1000 lies beyond
        add_value(kBoxCoordinateScale, mass * p[0]);
        return;
    }
    for (std::size_t d = 0; d < p.size(); ++d) {
        const double child_mass = mass * p[d];
        if (!(child_mass > 0.0)) { continue; }
        const std::string child = node + static_cast<char>('0' + d);
        if (child == "0") { // no leading zeros
            add_value(0, child_mass);
        } else if (child.size() == 3 && child != "100") {
            add_value(static_cast<std::uint32_t>(std::stoul(child)), child_mass);
        } else if (child_mass >= prune_) {
            pending_.emplace_back(child, child_mass);
        }
    }
}

void SystemOneEdgeTree::supply(const std::string& node, const SystemOneDigits& digits) {
    if (!active_wave_.empty()) {
        throw std::logic_error("box tree cannot supply a single node during an active wave");
    }
    if (front_ == pending_.size() || pending_[front_].first != node) {
        throw std::logic_error("box tree supplied out of order");
    }
    const double mass = pending_[front_].second;
    ++front_;
    expand(node, mass, digits);
}

void SystemOneEdgeTree::seed_greedy_path(std::string_view greedy,
                                         std::span<const SystemOneDigits> greedy_path) {
    if (!active_wave_.empty()) {
        throw std::logic_error("box tree cannot seed greedy path during an active wave");
    }
    for (std::size_t k = 0; k <= greedy.size() && k < greedy_path.size(); ++k) {
        const std::string_view target = greedy.substr(0, k);
        std::size_t found             = pending_.size();
        for (std::size_t i = front_; i < pending_.size(); ++i) {
            if (pending_[i].first == target) {
                found = i;
                break;
            }
        }
        if (found == pending_.size()) { break; }
        const std::string node = std::move(pending_[found].first);
        const double mass      = pending_[found].second;
        pending_.erase(pending_.begin() + static_cast<std::ptrdiff_t>(found));
        expand(node, mass, greedy_path[k]);
    }
}

std::vector<std::string> SystemOneEdgeTree::take_wave() {
    if (!active_wave_.empty()) {
        throw std::logic_error("box tree already has an active wave");
    }
    std::vector<std::string> nodes;
    if (front_ >= pending_.size()) { return nodes; }
    const std::size_t count = pending_.size() - front_;
    active_wave_.reserve(count);
    nodes.reserve(count);
    for (std::size_t i = front_; i < pending_.size(); ++i) {
        nodes.push_back(pending_[i].first);
        active_wave_.push_back(std::move(pending_[i]));
    }
    pending_.clear();
    front_ = 0;
    return nodes;
}

void SystemOneEdgeTree::supply_wave(const std::vector<std::string>& nodes,
                                    std::span<const SystemOneDigits> distributions) {
    if (nodes.size() != active_wave_.size() || distributions.size() != active_wave_.size()) {
        throw std::logic_error("box tree wave size mismatch");
    }
    auto wave = std::move(active_wave_);
    active_wave_.clear();
    for (std::size_t i = 0; i < wave.size(); ++i) {
        if (wave[i].first != nodes[i]) {
            throw std::logic_error("box tree wave supplied out of order");
        }
        expand(wave[i].first, wave[i].second, distributions[i]);
    }
}

double SystemOneEdgeTree::confidence() const {
    double total = 0.0;
    std::uint32_t mode = 0;
    double best        = -1.0;
    for (const auto& [value, mass] : values_) {
        total += mass;
        if (mass > best || (mass == best && value < mode)) {
            best = mass;
            mode = value;
        }
    }
    if (!(total > 0.0)) { return 0.0; }
    double spread = 0.0;
    for (const auto& [value, mass] : values_) {
        spread += mass * (value > mode ? value - mode : mode - value);
    }
    constexpr std::uint64_t levels = kBoxCoordinateScale + 1;
    const double uniform = static_cast<double>((levels * levels) / 4) / static_cast<double>(levels);
    return std::clamp(1.0 - spread / total / uniform, 0.0, 1.0);
}

SystemOneBoxConfidencePlanner::SystemOneBoxConfidencePlanner(std::string_view head,
                                                             const SystemOneBoxPath& path,
                                                             double prune)
    : trees_{SystemOneEdgeTree(prune), SystemOneEdgeTree(prune), SystemOneEdgeTree(prune),
             SystemOneEdgeTree(prune)} {
    std::string prefix(head);
    for (std::size_t e = 0; e < trees_.size(); ++e) {
        prefixes_[e] = prefix;
        trees_[e].seed_greedy_path(path.edges[e], path.path[e]);
        prefix += path.edges[e] + ", ";
    }
}

std::vector<SystemOneBoxRead> SystemOneBoxConfidencePlanner::next_wave(std::size_t& reads_left) {
    if (active_total_ != 0) {
        throw std::logic_error("box confidence planner already has an active wave");
    }
    if (done_ || exhausted_) { return {}; }
    std::size_t total = 0;
    for (std::size_t e = 0; e < trees_.size(); ++e) {
        active_nodes_[e] = trees_[e].take_wave();
        total += active_nodes_[e].size();
    }
    if (total == 0) {
        done_ = true;
        return {};
    }
    if (total > reads_left) {
        for (auto& nodes : active_nodes_) { nodes.clear(); }
        reads_left = 0;
        exhausted_ = true;
        return {};
    }
    reads_left -= total;
    active_total_ = total;
    std::vector<SystemOneBoxRead> wave;
    wave.reserve(total);
    for (std::size_t e = 0; e < trees_.size(); ++e) {
        for (const std::string& node : active_nodes_[e]) {
            wave.push_back(SystemOneBoxRead{.edge = e, .prefix = prefixes_[e], .node = node});
        }
    }
    return wave;
}

void SystemOneBoxConfidencePlanner::supply_wave(std::span<const SystemOneDigits> distributions) {
    if (distributions.size() != active_total_) {
        throw std::logic_error("box confidence wave distribution count mismatch");
    }
    std::size_t offset = 0;
    for (std::size_t e = 0; e < trees_.size(); ++e) {
        const std::size_t n = active_nodes_[e].size();
        if (n > 0) {
            trees_[e].supply_wave(active_nodes_[e], distributions.subspan(offset, n));
            active_nodes_[e].clear();
            offset += n;
        }
    }
    active_total_ = 0;
}

std::optional<double> SystemOneBoxConfidencePlanner::confidence() const {
    if (!done_ || exhausted_) { return std::nullopt; }
    double result = 1.0;
    for (const SystemOneEdgeTree& tree : trees_) {
        result = std::min(result, tree.confidence());
    }
    return result;
}

SystemOneLetterPrompt build_letter_prompt(const SystemOneRequest& request,
                                          const SystemOneQuestion& question, std::size_t rotation,
                                          bool framed) {
    SystemOneLetterPrompt prompt;
    const std::vector<PolicyOption> options = policy_options(question);
    const std::size_t count                 = options.size();
    if (count == 0 || count > kMaximumPolicyOptions) { return prompt; }
    const bool score = question.type == SystemOneQuestionType::Score;
    SystemOneContent lines;
    for (std::size_t j = 0; j < count; ++j) {
        const std::size_t index   = (j + rotation) % count;
        const PolicyOption& option = options[index];
        const std::string letter(1, static_cast<char>('A' + j));
        prompt.letters.push_back(letter);
        prompt.options.push_back(index);
        if (!lines.empty()) { lines += "\n"; }
        lines += letter + ". " + option.label;
        if (framed || !option.description.is_text(option.label)) {
            lines += ": ";
            lines += option.description;
        }
    }
    std::string system;
    SystemOneContent user;
    const auto record_prefix_breakpoint = [](const SystemOneContent& prefix)
        -> std::optional<SystemOneTurn::PrefixBreakpoint> {
        if (prefix.parts().empty()) { return std::nullopt; }
        const std::size_t part = prefix.parts().size() - 1;
        const auto& last       = prefix.parts().back();
        return SystemOneTurn::PrefixBreakpoint{
            .part       = part,
            .text_bytes = last.image ? 0 : last.text.size(),
        };
    };
    std::optional<SystemOneTurn::PrefixBreakpoint> prefix_breakpoint;
    if (framed) {
        system = "Evaluate the evidence against the criterion. Reply with only the selected "
                 "option token.";
        user              = "Evidence:\n" + request.state + "\n\n";
        prefix_breakpoint = record_prefix_breakpoint(user);
        user += "Criterion:\n" + question_or_default(question) + "\n\nOptions" +
                (score ? std::string(" (levels ordered lowest to highest)") : std::string()) +
                ":\n" + lines + "\n\nSelected option token:";
    } else {
        system = "You are a decision engine. You read a state and answer one bounded question by "
                 "choosing exactly one of the given options. Reply with the option letter only.";
        user              = "State:\n" + request.state + "\n\n";
        prefix_breakpoint = record_prefix_breakpoint(user);
        user += question_or_default(question) +
                (score ? "\n\nLevels, lowest to highest:" : "\n\nOptions:") + "\n" + lines +
                "\n\nAnswer with the letter of the best option.";
    }
    prompt.messages = {SystemOneTurn{.role = SystemOneTurn::Role::System, .content = system},
                       SystemOneTurn{.role              = SystemOneTurn::Role::User,
                                     .content           = std::move(user),
                                     .prefix_breakpoint = prefix_breakpoint}};
    return prompt;
}

std::vector<double> native_to_option_order(const SystemOneQuestion& question,
                                           std::vector<double> probabilities) {
    if (question.type == SystemOneQuestionType::Noul && probabilities.size() == 2) {
        std::swap(probabilities[0], probabilities[1]); // Yes, No -> no, yes
    }
    return probabilities;
}

double normalized_entropy(const std::vector<double>& probabilities) {
    if (probabilities.size() < 2) { return 0.0; }
    double entropy = 0.0;
    for (const double p : probabilities) {
        if (p > 0.0) { entropy -= p * std::log(p); }
    }
    return entropy / std::log(static_cast<double>(probabilities.size()));
}

std::vector<double> average_distributions(const std::vector<std::vector<double>>& members) {
    if (members.empty()) { return {}; }
    std::vector<double> mean(members.front().size(), 0.0);
    for (const auto& member : members) {
        if (member.size() != mean.size()) {
            throw std::logic_error("policy readouts have different option counts");
        }
        for (std::size_t i = 0; i < mean.size(); ++i) { mean[i] += member[i]; }
    }
    for (double& value : mean) { value /= static_cast<double>(members.size()); }
    return mean;
}

std::optional<std::size_t> parse_letter_answer(std::string_view text,
                                               const std::vector<std::string>& letters) {
    const auto is_space = [](char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; };
    while (!text.empty() && is_space(text.front())) { text.remove_prefix(1); }
    while (!text.empty() && is_space(text.back())) { text.remove_suffix(1); }
    if (!text.empty() && (text.back() == '.' || text.back() == ')')) { text.remove_suffix(1); }
    if (text.size() != 1) { return std::nullopt; }
    for (std::size_t j = 0; j < letters.size(); ++j) {
        if (letters[j].size() == 1 && letters[j][0] == text[0]) { return j; }
    }
    return std::nullopt;
}

std::string systemone_executed_model(std::string_view served_model_id, double temperature) {
    std::string model(served_model_id);
    if (temperature != 1.0) {
        char text[32];
        std::snprintf(text, sizeof(text), "%g", temperature);
        model += "-t";
        model += text;
    }
    return model;
}

std::string choice_label_for_index(std::size_t index, bool two_token_labels) {
    if (two_token_labels) {
        if (index >= 260) { return {}; }
        return std::string{static_cast<char>('A' + index / 10), static_cast<char>('0' + index % 10)};
    }
    if (index < 26) { return std::string(1, static_cast<char>('A' + index)); }
    if (index < 52) { return std::string(1, static_cast<char>('a' + (index - 26))); }
    if (index < kSingleTokenChoiceLabels) {
        return std::string(1, static_cast<char>('0' + (index - 52)));
    }
    return {};
}

std::vector<std::string> first_token_candidates(const SystemOneQuestion& question) {
    std::vector<std::string> candidates;
    switch (question.type) {
    case SystemOneQuestionType::Noul:
        candidates = {"Yes", "No"};
        break;
    case SystemOneQuestionType::Choice:
        for (const SystemOneChoiceOption& option : question.choice_options) {
            std::string first = question.two_token_labels ? option.label.substr(0, 1) : option.label;
            if (candidates.empty() || candidates.back() != first) {
                candidates.push_back(std::move(first));
            }
        }
        break;
    case SystemOneQuestionType::Score:
        for (std::size_t level = 0; level < question.score_levels.size(); ++level) {
            candidates.push_back(std::to_string(level));
        }
        break;
    case SystemOneQuestionType::Box: // a generation reads the coordinate digits
        for (char digit = '0'; digit <= '9'; ++digit) { candidates.emplace_back(1, digit); }
        break;
    }
    return candidates;
}

SystemOneMessages build_systemone_messages(const SystemOneRequest& request) {
    if (!request.state.has_images()) {
        return {SystemOneTurn{
            .role    = SystemOneTurn::Role::System,
            .content = "You are an evaluation assistant. State to evaluate:\n" + request.state}};
    }
    return {SystemOneTurn{.role    = SystemOneTurn::Role::System,
                          .content = "You are an evaluation assistant."},
            SystemOneTurn{.role    = SystemOneTurn::Role::User,
                          .content = "State to evaluate:\n" + request.state}};
}

SystemOneContent build_question_prompt(const SystemOneQuestion& question) {
    SystemOneContent prompt;
    switch (question.type) {
    case SystemOneQuestionType::Box:
        // The grounding request Qwen-VL models answer in their native JSON.
        prompt += "Locate the object described as \"" + question_or_default(question) +
                  "\" in this image, and output its bbox coordinates in JSON format.";
        break;
    case SystemOneQuestionType::Noul: {
        prompt += "Question: " + question_or_default(question) + "\n";
        if (!question.true_criteria.empty() || !question.false_criteria.empty()) {
            prompt += "\nCriteria:\n";
            if (!question.true_criteria.empty()) {
                prompt += "- Yes: " + question.true_criteria + "\n";
            }
            if (!question.false_criteria.empty()) {
                prompt += "- No: " + question.false_criteria + "\n";
            }
        }
        prompt += "\nAnswer with only Yes or No:\n";
        break;
    }
    case SystemOneQuestionType::Choice: {
        prompt += "Question: " + question_or_default(question) + "\n\nOptions:\n";
        for (const SystemOneChoiceOption& option : question.choice_options) {
            prompt += "- " + option.label;
            if (option.key != option.label) {
                prompt += ": [" + option.key + "]";
                if (!option.description.empty()) { prompt += " " + option.description; }
            } else if (!option.description.empty()) {
                prompt += ": " + option.description;
            }
            prompt += "\n";
        }
        if (question.two_token_labels) {
            prompt += "\nSelect the best option. Answer with only the option code:\n";
        } else if (question.choice_options.size() <= 26) {
            prompt += "\nSelect the best option. Answer with only the option letter:\n";
        } else {
            prompt += "\nSelect the best option. Answer with only the option letter or digit:\n";
        }
        break;
    }
    case SystemOneQuestionType::Score: {
        prompt += "Question: " + question_or_default(question) + "\n\nRating levels:\n";
        for (std::size_t level = 0; level < question.score_levels.size(); ++level) {
            prompt += "- " + std::to_string(level) + ": " + question.score_levels[level] + "\n";
        }
        prompt +=
            "\nSelect the rating level that best applies. Answer with only the level number:\n";
        break;
    }
    }
    return prompt;
}

std::int64_t systemone_billed_input_tokens(int prompt_tokens, std::uint32_t cached_tokens,
                                           bool first) {
    if (prompt_tokens <= 0) { return 0; }
    if (first) { return prompt_tokens; }
    const auto cached = static_cast<int>(std::min<std::uint32_t>(
        cached_tokens, static_cast<std::uint32_t>(std::numeric_limits<int>::max())));
    const int fresh   = prompt_tokens - cached;
    return fresh > 0 ? fresh : 0;
}

std::vector<double> softmax_probabilities(const std::vector<double>& logprobs,
                                          double temperature) {
    if (logprobs.empty()) { return {}; }
    if (logprobs.size() == 1) { return {1.0}; }
    double max_lp = -std::numeric_limits<double>::infinity();
    for (const double lp : logprobs) {
        if (std::isfinite(lp)) { max_lp = std::max(max_lp, lp); }
    }
    std::vector<double> probabilities(logprobs.size(), 0.0);
    double sum = 0.0;
    for (std::size_t i = 0; i < logprobs.size(); ++i) {
        if (std::isfinite(logprobs[i])) {
            // Center before temperature scaling: finite scores must never be mistaken for a
            // masked-value sentinel at low temperatures, or overflow before subtraction.
            probabilities[i] = std::exp((logprobs[i] - max_lp) / temperature);
            sum += probabilities[i];
        }
    }
    if (sum > 0.0) {
        for (double& p : probabilities) { p /= sum; }
    } else {
        const double uniform = 1.0 / static_cast<double>(probabilities.size());
        std::fill(probabilities.begin(), probabilities.end(), uniform);
    }
    return probabilities;
}

double calculate_choice_confidence(const std::vector<double>& probabilities) {
    const std::size_t n = probabilities.size();
    if (n == 0) { return 0.0; }
    if (n == 1) { return 1.0; }
    // Expected 0/1 distance from the top option is 1 - max; for a uniform distribution 1 - 1/n.
    const double max_p = *std::max_element(probabilities.begin(), probabilities.end());
    const double conf  = (static_cast<double>(n) * max_p - 1.0) / (static_cast<double>(n) - 1.0);
    return std::clamp(conf, 0.0, 1.0);
}

double calculate_score_confidence(const std::vector<double>& probabilities) {
    const std::size_t n = probabilities.size();
    if (n == 0) { return 0.0; }
    if (n == 1) { return 1.0; }
    const auto mode = static_cast<std::size_t>(
        std::max_element(probabilities.begin(), probabilities.end()) - probabilities.begin());
    double spread = 0.0;
    for (std::size_t level = 0; level < n; ++level) {
        const double distance = level > mode ? static_cast<double>(level - mode)
                                             : static_cast<double>(mode - level);
        spread += probabilities[level] * distance;
    }
    // A uniform distribution's smallest mean distance to one level, floor(n^2 / 4) / n.
    const double uniform = static_cast<double>((n * n) / 4) / static_cast<double>(n);
    return std::clamp(1.0 - spread / uniform, 0.0, 1.0);
}

double calculate_expected_score(const std::vector<double>& probabilities) {
    double score = 0.0;
    for (std::size_t i = 0; i < probabilities.size(); ++i) {
        score += static_cast<double>(i) * probabilities[i];
    }
    return score;
}

nlohmann::ordered_json make_systemone_response_json(const SystemOneRequest& request,
                                                    const std::string& model,
                                                    const std::vector<SystemOneAnswer>& answers,
                                                    const SystemOneUsage& usage) {
    Json answer_map = Json::object();
    for (std::size_t q = 0; q < request.questions.size(); ++q) {
        const SystemOneQuestion& question = request.questions[q];
        const std::vector<double>& p      = answers.at(q).probabilities;
        switch (question.type) {
        case SystemOneQuestionType::Noul:
            answer_map[question.id] = Json{{"type", "noul"}, {"noul", p.empty() ? 0.0 : p[0]}};
            break;
        case SystemOneQuestionType::Choice: {
            const auto winner = static_cast<std::size_t>(std::max_element(p.begin(), p.end()) - p.begin());
            Json probabilities = Json::object();
            for (std::size_t i = 0; i < question.choice_options.size(); ++i) {
                probabilities[question.choice_options[i].key] = p.at(i);
            }
            answer_map[question.id] = Json{{"type", "choice"},
                                           {"choice", question.choice_options.at(winner).key},
                                           {"confidence", calculate_choice_confidence(p)},
                                           {"probabilities", std::move(probabilities)}};
            break;
        }
        case SystemOneQuestionType::Score: {
            Json legend        = Json::object();
            Json probabilities = Json::object();
            for (std::size_t level = 0; level < question.score_legend.size(); ++level) {
                legend[std::to_string(level)]        = question.score_legend[level];
                probabilities[std::to_string(level)] = p.at(level);
            }
            answer_map[question.id] = Json{{"type", "score"},
                                           {"score", calculate_expected_score(p)},
                                           {"confidence", calculate_score_confidence(p)},
                                           {"legend", std::move(legend)},
                                           {"probabilities", std::move(probabilities)}};
            break;
        }
        case SystemOneQuestionType::Box: {
            const SystemOneAnswer& answer = answers.at(q);
            answer_map[question.id] =
                Json{{"type", "box"},
                     {"box", Json{{"top", answer.box.top},
                                  {"bottom", answer.box.bottom},
                                  {"left", answer.box.left},
                                  {"right", answer.box.right}}},
                     {"confidence", answer.confidence ? Json(*answer.confidence) : Json(nullptr)}};
            break;
        }
        }
    }
    Json result{{"model", model},
                {"answers", std::move(answer_map)},
                {"usage", Json{{"input_tokens", usage.input_tokens},
                               {"output_tokens", usage.output_tokens}}}};
    if (usage.vision_tokens != 0) { result["usage"]["vision_tokens"] = usage.vision_tokens; }
    if (usage.policy) {
        result["usage"]["policy"] = Json{{"readout", usage.readout},
                                         {"escalated", usage.escalated},
                                         {"reasoning_tokens", usage.reasoning_tokens}};
    }
    return result;
}

nlohmann::ordered_json systemone_model_entries(std::string_view served_model_id,
                                               std::int64_t loaded_unix_seconds) {
    const std::string served(served_model_id);
    const std::string date = iso_date(loaded_unix_seconds);
    Json models            = Json::array();
    models.push_back(Json{{"name", served},
                          {"description", "System One decisions from " + served +
                                              "'s next-token probabilities"},
                          {"release_date", date}});
    for (const char* alias : {"jev-latest", "jev-preview"}) {
        models.push_back(Json{{"name", alias},
                              {"description", "TypeSafe alias; answered by " + served},
                              {"release_date", date}});
    }
    return models;
}

namespace {

double nonneg_finite(double value) noexcept {
    return (std::isfinite(value) && value > 0.0) ? value : 0.0;
}

double merge_interval_seconds(std::vector<std::pair<double, double>> intervals) {
    std::erase_if(intervals, [](const auto& span) {
        return !std::isfinite(span.first) || !std::isfinite(span.second) ||
               span.second <= span.first;
    });
    if (intervals.empty()) { return 0.0; }
    std::sort(intervals.begin(), intervals.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) { return a.first < b.first; }
        return a.second < b.second;
    });
    double total    = 0.0;
    double cur_low  = intervals.front().first;
    double cur_high = intervals.front().second;
    for (std::size_t i = 1; i < intervals.size(); ++i) {
        if (intervals[i].first <= cur_high) {
            cur_high = std::max(cur_high, intervals[i].second);
        } else {
            total += cur_high - cur_low;
            cur_low  = intervals[i].first;
            cur_high = intervals[i].second;
        }
    }
    total += cur_high - cur_low;
    return total;
}

} // namespace

void SystemOneOutcomeAccumulator::record(const GenerationOutcome& outcome, bool is_primary,
                                         std::optional<BranchWindow> window,
                                         bool is_independent_root) {
    const bool first_recorded = (branch_count_ == 0);
    const bool primary        = is_primary && !have_primary_;
    ++branch_count_;

    if (outcome.finish_reason == ninfer::FinishReason::Cancelled) { any_cancelled_ = true; }
    const auto prompt = static_cast<std::uint32_t>(std::max(0, outcome.prompt_tokens));
    const std::uint32_t clamped_reused = std::min(outcome.stats.reused_prompt_tokens, prompt);
    raw_prompt_tokens_ += prompt;
    if (first_recorded) {
        outcome_.finish_reason           = outcome.finish_reason;
        outcome_.stats.engine_request_id = outcome.stats.engine_request_id;
        outcome_.service_prepare_seconds = outcome.service_prepare_seconds;
        first_reused_tokens_             = clamped_reused;
        first_was_independent_root_      = !primary && is_independent_root;
    }
    if (primary) {
        have_primary_                    = true;
        outcome_.stats.engine_request_id = outcome.stats.engine_request_id;
        outcome_.service_prepare_seconds = outcome.service_prepare_seconds;
        if (!any_cancelled_) { outcome_.finish_reason = outcome.finish_reason; }
        primary_reused_tokens_ = clamped_reused;
    }
    if (any_cancelled_) { outcome_.finish_reason = ninfer::FinishReason::Cancelled; }

    if (outcome.stats.timings.first_token_seconds) {
        if (!outcome_.stats.timings.first_token_seconds ||
            *outcome.stats.timings.first_token_seconds <
                *outcome_.stats.timings.first_token_seconds) {
            outcome_.stats.timings.first_token_seconds = outcome.stats.timings.first_token_seconds;
        }
    }

    if (primary) {
        deduplicated_prompt_tokens_ += systemone_billed_input_tokens(
            outcome.prompt_tokens, outcome.stats.reused_prompt_tokens, true);
    } else if (is_independent_root) {
        independent_nonprimary_reused_tokens_ += clamped_reused;
        deduplicated_prompt_tokens_ += prompt;
    } else {
        intra_request_reused_tokens_ += clamped_reused;
        deduplicated_prompt_tokens_ += systemone_billed_input_tokens(
            outcome.prompt_tokens, outcome.stats.reused_prompt_tokens, false);
    }
    total_completion_tokens_ += std::max(0, outcome.completion_tokens);
    total_reasoning_tokens_ += std::max(0, outcome.reasoning_tokens);
    total_computed_prefill_ += outcome.stats.computed_prefill_tokens;
    outcome_.stats.timings.prepare_seconds = std::max(
        outcome_.stats.timings.prepare_seconds, nonneg_finite(outcome.stats.timings.prepare_seconds));

    const double prefill_s = nonneg_finite(outcome.stats.timings.prefill_seconds);
    const double decode_s  = nonneg_finite(outcome.stats.timings.decode_seconds);
    const double vision_s  = nonneg_finite(outcome.stats.timings.vision_seconds);
    sum_prefill_seconds_ += prefill_s;
    sum_decode_seconds_ += decode_s;
    sum_vision_seconds_ += vision_s;
    if (window.has_value()) {
        const double w_start = nonneg_finite(window->start_seconds);
        const double w_end   = std::max(w_start, nonneg_finite(window->end_seconds));
        const double span    = w_end - w_start;
        const double q_raw   = nonneg_finite(outcome.stats.engine_timing.queue_wait_seconds);
        if (prefill_s > 0.0) {
            if (span > 0.0) {
                const double dur = std::min(prefill_s, span);
                const double q   = std::min(q_raw, std::max(0.0, span - dur));
                prefill_intervals_.emplace_back(w_start + q, w_start + q + dur);
            } else {
                prefill_intervals_.emplace_back(w_start, w_start + prefill_s);
            }
        }
        if (vision_s > 0.0) {
            if (span > 0.0) {
                const double dur = std::min(vision_s, span);
                const double q   = std::min(q_raw, std::max(0.0, span - dur));
                vision_intervals_.emplace_back(w_start + q, w_start + q + dur);
            } else {
                vision_intervals_.emplace_back(w_start, w_start + vision_s);
            }
        }
        if (decode_s > 0.0) {
            if (span > 0.0) {
                const double dur = std::min(decode_s, span);
                decode_intervals_.emplace_back(w_end - dur, w_end);
            } else {
                decode_intervals_.emplace_back(w_start, w_start + decode_s);
            }
        }
    } else {
        all_have_windows_ = false;
    }

    auto& dst_eng       = outcome_.stats.engine_timing;
    const auto& src_eng = outcome.stats.engine_timing;
    dst_eng.queue_wait_seconds =
        std::max(dst_eng.queue_wait_seconds, nonneg_finite(src_eng.queue_wait_seconds));
    dst_eng.engine_boundary_exposed_seconds = std::max(
        dst_eng.engine_boundary_exposed_seconds, nonneg_finite(src_eng.engine_boundary_exposed_seconds));
    dst_eng.session_call_exposed_seconds = std::max(
        dst_eng.session_call_exposed_seconds, nonneg_finite(src_eng.session_call_exposed_seconds));
    dst_eng.executor_poll_exposed_seconds = std::max(
        dst_eng.executor_poll_exposed_seconds, nonneg_finite(src_eng.executor_poll_exposed_seconds));
    dst_eng.engine_commit_output_exposed_seconds =
        std::max(dst_eng.engine_commit_output_exposed_seconds,
                 nonneg_finite(src_eng.engine_commit_output_exposed_seconds));
    dst_eng.engine_maintenance_exposed_seconds =
        std::max(dst_eng.engine_maintenance_exposed_seconds,
                 nonneg_finite(src_eng.engine_maintenance_exposed_seconds));
    dst_eng.scheduler_yield_exposed_seconds = std::max(
        dst_eng.scheduler_yield_exposed_seconds, nonneg_finite(src_eng.scheduler_yield_exposed_seconds));
    dst_eng.executor_flush_exposed_seconds = std::max(
        dst_eng.executor_flush_exposed_seconds, nonneg_finite(src_eng.executor_flush_exposed_seconds));
    dst_eng.decode_host_exposed_seconds = std::max(
        dst_eng.decode_host_exposed_seconds, nonneg_finite(src_eng.decode_host_exposed_seconds));
    dst_eng.decode_scheduler_yield_exposed_seconds =
        std::max(dst_eng.decode_scheduler_yield_exposed_seconds,
                 nonneg_finite(src_eng.decode_scheduler_yield_exposed_seconds));
    dst_eng.prefill_units += src_eng.prefill_units;
    dst_eng.decode_rounds += src_eng.decode_rounds;
    dst_eng.control_units += src_eng.control_units;

    auto& dst_sched       = outcome_.stats.scheduling;
    const auto& src_sched = outcome.stats.scheduling;
    dst_sched.preemptions += src_sched.preemptions;
    dst_sched.snapshot_restores += src_sched.snapshot_restores;
    dst_sched.direct_restores += src_sched.direct_restores;
    dst_sched.replay_restores += src_sched.replay_restores;
    dst_sched.replayed_tokens += src_sched.replayed_tokens;
    dst_sched.paused_ns = std::max(dst_sched.paused_ns, src_sched.paused_ns);
    dst_sched.device_to_host_bytes += src_sched.device_to_host_bytes;
    dst_sched.host_to_device_bytes += src_sched.host_to_device_bytes;

    outcome_.stats.thinking.model_thinking_tokens += outcome.stats.thinking.model_thinking_tokens;
    outcome_.stats.thinking.injected_tokens += outcome.stats.thinking.injected_tokens;
    outcome_.stats.thinking.applied =
        outcome_.stats.thinking.applied || outcome.stats.thinking.applied;
}

GenerationOutcome SystemOneOutcomeAccumulator::finalize(double wall_seconds,
                                                        bool force_cancelled) const {
    GenerationOutcome final_outcome = outcome_;
    if (any_cancelled_ || force_cancelled) {
        final_outcome.finish_reason = ninfer::FinishReason::Cancelled;
    }

    std::int64_t total_prompt = deduplicated_prompt_tokens_;
    std::uint64_t reused_raw  = static_cast<std::uint64_t>(primary_reused_tokens_) +
                               independent_nonprimary_reused_tokens_;
    if (!have_primary_ && branch_count_ > 0 && !first_was_independent_root_) {
        total_prompt += static_cast<std::int64_t>(first_reused_tokens_);
        reused_raw = static_cast<std::uint64_t>(first_reused_tokens_) +
                     independent_nonprimary_reused_tokens_;
    }

    const std::int64_t prompt_clamped = std::clamp<std::int64_t>(
        total_prompt, 0, static_cast<std::int64_t>(std::numeric_limits<int>::max()));
    final_outcome.prompt_tokens = static_cast<int>(prompt_clamped);
    final_outcome.completion_tokens = static_cast<int>(std::clamp<std::int64_t>(
        total_completion_tokens_, 0, static_cast<std::int64_t>(std::numeric_limits<int>::max())));
    final_outcome.reasoning_tokens = static_cast<int>(std::clamp<std::int64_t>(
        total_reasoning_tokens_, 0, static_cast<std::int64_t>(std::numeric_limits<int>::max())));

    final_outcome.stats.computed_prefill_tokens = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        total_computed_prefill_,
        static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())));
    const std::uint32_t reused = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(reused_raw, static_cast<std::uint64_t>(prompt_clamped)));
    final_outcome.stats.reused_prompt_tokens = reused;
    final_outcome.stats.prefix_reuse_path =
        reused > 0 ? ninfer::PrefixReusePath::Checkpoint : ninfer::PrefixReusePath::Root;

    const double safe_wall =
        (std::isfinite(wall_seconds) && wall_seconds > 0.0) ? wall_seconds : 0.0;
    const double prepare_seconds =
        std::min(std::max(0.0, final_outcome.service_prepare_seconds), safe_wall);
    const double engine_wall = std::max(0.0, safe_wall - prepare_seconds);
    final_outcome.service_prepare_seconds      = prepare_seconds;
    final_outcome.stats.timings.total_seconds  = engine_wall;
    const auto resolve_phase_seconds = [&](const std::vector<std::pair<double, double>>& intervals,
                                           double sum_seconds) {
        if (all_have_windows_ && !intervals.empty()) {
            const double merged = merge_interval_seconds(intervals);
            return safe_wall > 0.0 ? std::min(merged, safe_wall) : merged;
        }
        if (safe_wall > 0.0) {
            const double cap = engine_wall > 0.0 ? engine_wall : safe_wall;
            return std::min(sum_seconds, cap);
        }
        return sum_seconds;
    };
    final_outcome.stats.timings.prefill_seconds =
        resolve_phase_seconds(prefill_intervals_, sum_prefill_seconds_);
    final_outcome.stats.timings.decode_seconds =
        resolve_phase_seconds(decode_intervals_, sum_decode_seconds_);
    final_outcome.stats.timings.vision_seconds =
        resolve_phase_seconds(vision_intervals_, sum_vision_seconds_);
    return final_outcome;
}

std::optional<std::vector<double>>
extract_systemone_candidate_logprobs(const GenerationOutcome& outcome, std::size_t expected,
                                     bool client_cancelled) {
    if (outcome.finish_reason == ninfer::FinishReason::Cancelled) { return std::nullopt; }
    if (outcome.token_logprobs.empty() ||
        outcome.token_logprobs.front().candidates.size() != expected) {
        if (client_cancelled) { return std::nullopt; }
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

SystemOneDigits extract_systemone_box_digits(const TokenLogprobPosition& position) {
    if (position.candidates.size() != 10) {
        throw std::runtime_error("System One box read returned no digit distribution");
    }
    SystemOneDigits digits{};
    for (std::size_t d = 0; d < digits.size(); ++d) {
        const double raw = position.candidates[d].raw_logprob;
        digits[d]        = std::isfinite(raw) ? std::exp(raw) : 0.0;
    }
    return digits;
}

std::optional<SystemOneDigits> extract_systemone_box_read_digits(const GenerationOutcome& outcome,
                                                                 bool client_cancelled) {
    if (outcome.finish_reason == ninfer::FinishReason::Cancelled) { return std::nullopt; }
    if (outcome.token_logprobs.empty()) {
        if (client_cancelled) { return std::nullopt; }
        throw std::runtime_error("System One box read returned no distribution");
    }
    if (outcome.token_logprobs.front().candidates.size() != 10) {
        if (client_cancelled) { return std::nullopt; }
        throw std::runtime_error("System One box read returned no digit distribution");
    }
    return extract_systemone_box_digits(outcome.token_logprobs.front());
}

} // namespace ninfer::serve
