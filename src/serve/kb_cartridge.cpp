#include "serve/kb_cartridge.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <unordered_set>
#include <utility>

namespace ninfer::serve {
namespace {

constexpr std::uint64_t kMaxKbCartridgeFileBytes = 128ULL << 20;
constexpr std::uint64_t kMaxOverlayHeaderBytes   = 16ULL << 20;
constexpr std::size_t kShortFollowupThreshold    = 80;

constexpr std::string_view kInjectHeader =
    "[Established Knowledge \xe2\x80\x94 answer directly using these facts without referencing "
    "this block or searching tools for them]\n";
constexpr std::string_view kInjectFooter = "\n[/Established Knowledge]";

std::uint64_t read_u64_le(const std::uint8_t* p) noexcept {
    std::uint64_t v = 0;
    for (unsigned i = 0; i < 8; ++i) v |= std::uint64_t(p[i]) << (8U * i);
    return v;
}

bool is_ascii_alnum(char c) noexcept {
    const unsigned char u = static_cast<unsigned char>(c);
    return (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') || (u >= '0' && u <= '9');
}

bool is_ascii_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

std::string to_ascii_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (const char c : s) out.push_back(ascii_lower(c));
    return out;
}

std::string trim_ascii_lower(std::string_view s) {
    std::size_t b = 0;
    std::size_t e = s.size();
    while (b < e && is_ascii_space(s[b])) ++b;
    while (e > b && is_ascii_space(s[e - 1])) --e;
    return to_ascii_lower(s.substr(b, e - b));
}

bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (ascii_lower(a[i]) != ascii_lower(b[i])) return false;
    }
    return true;
}

std::uint32_t count_words(std::string_view s) noexcept {
    std::uint32_t words = 0;
    bool in_word        = false;
    for (const char c : s) {
        if (is_ascii_space(c)) {
            in_word = false;
        } else if (!in_word) {
            in_word = true;
            ++words;
        }
    }
    return std::max<std::uint32_t>(1U, words);
}

void validate_kb_overlay_id(std::string_view id) {
    if (id.empty() || id.size() > 128U) {
        throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                   "overlay id must be 1 to 128 characters");
    }
    if (ascii_iequals(id, "stock") || ascii_iequals(id, "none")) {
        throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                   "overlay id '" + std::string(id) + "' is reserved");
    }
    for (const char c : id) {
        const unsigned char u = static_cast<unsigned char>(c);
        const bool ok         = (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') ||
                        (u >= '0' && u <= '9') || c == '-' || c == '_' || c == '.';
        if (!ok) {
            throw ninfer::OverlayError(
                ninfer::OverlayErrorKind::InvalidArgument,
                "overlay id may contain only ASCII letters, digits, '-', '_', and '.'");
        }
    }
}

// Self-contained FIPS 180-4 SHA-256 hex digest (keeps serve decoupled from models/).
std::string sha256_hex(std::span<const std::uint8_t> data) {
    static constexpr std::uint32_t kK[64] = {
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U,
        0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU,
        0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU,
        0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU, 0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
        0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU,
        0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
        0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U, 0x19a4c116U,
        0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
        0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U,
        0xc67178f2U};
    std::array<std::uint32_t, 8> h = {0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
                                      0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
    const auto rotr                = [](std::uint32_t x, unsigned n) noexcept {
        return (x >> n) | (x << (32U - n));
    };
    const auto compress = [&](const std::uint8_t* block) {
        std::uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (std::uint32_t(block[i * 4 + 0]) << 24U) |
                   (std::uint32_t(block[i * 4 + 1]) << 16U) |
                   (std::uint32_t(block[i * 4 + 2]) << 8U) | std::uint32_t(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i]                   = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        std::uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t S1    = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const std::uint32_t ch    = (e & f) ^ ((~e) & g);
            const std::uint32_t temp1 = hh + S1 + ch + kK[i] + w[i];
            const std::uint32_t S0    = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const std::uint32_t maj   = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = S0 + maj;
            hh                        = g;
            g                         = f;
            f                         = e;
            e                         = d + temp1;
            d                         = c;
            c                         = b;
            b                         = a;
            a                         = temp1 + temp2;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f;
        h[6] += g;
        h[7] += hh;
    };

    std::size_t off = 0;
    while (off + 64 <= data.size()) {
        compress(data.data() + off);
        off += 64;
    }
    std::uint8_t tail[128]{};
    const std::size_t rem = data.size() - off;
    if (rem > 0) std::memcpy(tail, data.data() + off, rem);
    tail[rem]                     = 0x80U;
    const std::size_t pad_blocks  = (rem + 1 + 8 <= 64) ? 1 : 2;
    const std::uint64_t bit_count = static_cast<std::uint64_t>(data.size()) * 8ULL;
    const std::size_t len_pos     = pad_blocks * 64 - 8;
    for (int i = 0; i < 8; ++i) {
        tail[len_pos + i] = static_cast<std::uint8_t>((bit_count >> (56 - 8 * i)) & 0xFFU);
    }
    compress(tail);
    if (pad_blocks == 2) compress(tail + 64);

    static constexpr char kHex[] = "0123456789abcdef";
    std::string hex;
    hex.reserve(64);
    for (const std::uint32_t word : h) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            hex.push_back(kHex[(word >> shift) & 0xFU]);
        }
    }
    return hex;
}

bool is_stopword(std::string_view token) noexcept {
    static const std::unordered_set<std::string_view> kStopwords = {
        "the",   "a",      "an",      "is",          "are",   "was",   "were",   "be",
        "been",  "being",  "what",    "who",         "where", "when",  "why",    "how",
        "which", "tell",   "me",      "about",       "does",  "do",    "did",    "use",
        "uses",  "used",   "for",     "in",          "on",    "of",    "to",     "and",
        "or",    "with",   "from",    "by",          "at",    "as",    "it",     "its",
        "this",  "that",   "these",   "those",       "can",   "could", "would",  "should",
        "you",   "your",   "my",      "we",          "our",   "please","explain","describe",
        "give",  "info",   "information", "know",    "have",  "has",   "had",    "not",
        "no",    "yes"};
    return kStopwords.contains(token);
}

bool has_word_boundary_match(std::string_view query_lower, std::string_view entity_lower) noexcept {
    if (entity_lower.size() < 2U || entity_lower.size() > query_lower.size()) return false;
    std::size_t start = 0;
    while (start + entity_lower.size() <= query_lower.size()) {
        const std::size_t pos = query_lower.find(entity_lower, start);
        if (pos == std::string_view::npos) return false;
        const std::size_t end = pos + entity_lower.size();
        const bool ok_before  = (pos == 0) || !is_ascii_alnum(query_lower[pos - 1]);
        const bool ok_after   = (end == query_lower.size()) || !is_ascii_alnum(query_lower[end]);
        if (ok_before && ok_after) return true;
        start = pos + 1;
    }
    return false;
}

std::string extract_turn_text(const ChatTurn& turn) {
    std::string out;
    for (const ContentPart& part : turn.content) {
        if (part.kind != ContentKind::Text || part.text.empty()) continue;
        if (!out.empty()) out.push_back('\n');
        out.append(part.text);
    }
    return out;
}

std::string truncate_utf8(std::string_view text, std::size_t max_bytes) {
    if (text.size() <= max_bytes) return std::string(text);
    std::size_t n = max_bytes;
    while (n > 0 && (static_cast<unsigned char>(text[n]) & 0xC0U) == 0x80U) --n;
    return std::string(text.substr(0, n));
}

} // namespace

std::optional<std::string> peek_overlay_kind_from_file(const std::string& path) {
    if (path.empty()) return std::nullopt;
    std::error_code ec;
    const std::filesystem::path fs_path(path);
    if (!std::filesystem::is_regular_file(fs_path, ec) || ec) return std::nullopt;
    const std::uint64_t file_size =
        static_cast<std::uint64_t>(std::filesystem::file_size(fs_path, ec));
    if (ec || file_size < 16ULL) return std::nullopt;
    std::ifstream in(fs_path, std::ios::binary);
    if (!in) return std::nullopt;
    std::uint8_t len_buf[8]{};
    in.read(reinterpret_cast<char*>(len_buf), 8);
    if (!in || in.gcount() != 8) return std::nullopt;
    const std::uint64_t header_len = read_u64_le(len_buf);
    if (header_len == 0 || header_len > kMaxOverlayHeaderBytes || 8ULL + header_len > file_size) {
        return std::nullopt;
    }
    std::string hdr_str(static_cast<std::size_t>(header_len), '\0');
    in.read(hdr_str.data(), static_cast<std::streamsize>(header_len));
    if (!in || static_cast<std::uint64_t>(in.gcount()) != header_len) return std::nullopt;
    try {
        const auto hdr = nlohmann::json::parse(hdr_str);
        if (!hdr.is_object() || !hdr.contains("__metadata__") ||
            !hdr.at("__metadata__").is_object()) {
            return std::nullopt;
        }
        const auto& meta = hdr.at("__metadata__");
        if (meta.contains("kind") && meta.at("kind").is_string()) {
            return meta.at("kind").get<std::string>();
        }
    } catch (...) {}
    return std::nullopt;
}

ParsedKbCartridge parse_kb_cartridge_file(const std::string& path) {
    if (path.empty()) {
        throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                   "overlay path must be non-empty");
    }
    std::error_code ec;
    const std::filesystem::path fs_path(path);
    if (!std::filesystem::exists(fs_path, ec) || ec) {
        throw ninfer::OverlayError(ninfer::OverlayErrorKind::NotFound,
                                   "overlay file not found: " + path);
    }
    if (!std::filesystem::is_regular_file(fs_path, ec) || ec) {
        throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                   "overlay path is not a regular file: " + path);
    }
    const std::uint64_t file_size =
        static_cast<std::uint64_t>(std::filesystem::file_size(fs_path, ec));
    if (ec || file_size < 16ULL || file_size > kMaxKbCartridgeFileBytes) {
        throw ninfer::OverlayError(
            ninfer::OverlayErrorKind::InvalidArgument,
            "kb_cartridge_v1 file size is invalid or exceeds 128 MiB limit: " + path);
    }

    std::vector<std::uint8_t> raw(static_cast<std::size_t>(file_size));
    {
        std::ifstream in(fs_path, std::ios::binary);
        if (!in) {
            throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                       "failed opening overlay file: " + path);
        }
        in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        if (!in || static_cast<std::size_t>(in.gcount()) != raw.size()) {
            throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                       "failed reading overlay file: " + path);
        }
    }

    const std::uint64_t header_len = read_u64_le(raw.data());
    if (header_len == 0 || header_len > kMaxOverlayHeaderBytes || 8ULL + header_len > file_size) {
        throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                   "invalid safetensors header length in kb_cartridge_v1 file");
    }

    nlohmann::json header;
    try {
        header = nlohmann::json::parse(raw.data() + 8, raw.data() + 8 + header_len);
    } catch (const std::exception& ex) {
        throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                   std::string("invalid safetensors JSON header: ") + ex.what());
    }
    if (!header.is_object() || !header.contains("__metadata__") ||
        !header.at("__metadata__").is_object()) {
        throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                   "overlay safetensors missing __metadata__ object");
    }

    const auto& meta    = header.at("__metadata__");
    const auto meta_str = [&](const char* key) -> std::string {
        if (!meta.contains(key) || !meta.at(key).is_string()) return {};
        return meta.at(key).get<std::string>();
    };

    const std::string format = meta_str("format");
    if (format != "ninfer_overlay_v1") {
        throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                   "unsupported overlay format '" + format +
                                       "', expected 'ninfer_overlay_v1'");
    }
    const std::string kind = meta_str("kind");
    if (kind != "kb_cartridge_v1") {
        throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                   "expected kind 'kb_cartridge_v1', got '" + kind + "'");
    }

    ParsedKbCartridge out;
    out.info.kind             = ninfer::OverlayKind::KbCartridgeV1;
    out.info.path             = path;
    out.info.file_bytes       = file_size;
    out.info.vram_bytes       = 0;
    out.info.layer_count      = 0;
    out.info.max_rank         = 0;
    out.info.sha256           = sha256_hex(raw);
    out.info.name             = meta_str("name");
    if (out.info.name.empty()) out.info.name = fs_path.stem().string();
    out.info.architecture     = meta_str("architecture");
    if (out.info.architecture.empty()) out.info.architecture = "any";
    out.info.base_model       = meta_str("base_model");
    out.info.base_artifact_id = meta_str("base_artifact_id");

    const std::string default_scale_str = meta_str("default_scale");
    if (!default_scale_str.empty()) {
        try {
            std::size_t pos   = 0;
            const float value = std::stof(default_scale_str, &pos);
            if (pos != default_scale_str.size() || !std::isfinite(value)) {
                throw std::invalid_argument("non-finite default_scale");
            }
            out.info.default_scale = value;
        } catch (const std::exception&) {
            throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                       "invalid default_scale metadata: '" + default_scale_str +
                                           "'");
        }
    }

    const std::string spec_str = meta_str("spec_json");
    if (!spec_str.empty()) {
        nlohmann::json spec;
        try {
            spec = nlohmann::json::parse(spec_str);
        } catch (const std::exception& ex) {
            throw ninfer::OverlayError(
                ninfer::OverlayErrorKind::InvalidArgument,
                std::string("invalid kb_cartridge_v1 spec_json metadata: ") + ex.what());
        }
        if (!spec.is_object()) {
            throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                       "kb_cartridge_v1 spec_json must be a JSON object");
        }
        if (spec.contains("version") && !spec.at("version").is_null()) {
            if (!spec.at("version").is_number_integer() || spec.at("version").get<int>() != 1) {
                throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                           "kb_cartridge_v1 spec_json.version must be 1");
            }
            out.spec.version = 1;
        }
        if (spec.contains("top_k") && !spec.at("top_k").is_null()) {
            if (!spec.at("top_k").is_number_integer()) {
                throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                           "kb_cartridge_v1 spec_json.top_k must be an integer");
            }
            const auto v   = spec.at("top_k").get<std::int64_t>();
            out.spec.top_k = static_cast<std::uint32_t>(std::clamp<std::int64_t>(v, 1, 16));
        }
        if (spec.contains("max_inject_chars") && !spec.at("max_inject_chars").is_null()) {
            if (!spec.at("max_inject_chars").is_number_integer()) {
                throw ninfer::OverlayError(
                    ninfer::OverlayErrorKind::InvalidArgument,
                    "kb_cartridge_v1 spec_json.max_inject_chars must be an integer");
            }
            const auto v = spec.at("max_inject_chars").get<std::int64_t>();
            out.spec.max_inject_chars =
                static_cast<std::size_t>(std::clamp<std::int64_t>(v, 256, 32768));
        }
        if (spec.contains("min_score") && !spec.at("min_score").is_null()) {
            if (!spec.at("min_score").is_number()) {
                throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                           "kb_cartridge_v1 spec_json.min_score must be a number");
            }
            const double v = spec.at("min_score").get<double>();
            if (!std::isfinite(v) || v < 0.0) {
                throw ninfer::OverlayError(
                    ninfer::OverlayErrorKind::InvalidArgument,
                    "kb_cartridge_v1 spec_json.min_score must be finite and >= 0");
            }
            out.spec.min_score = v;
        }
        if (spec.contains("min_term_hits") && !spec.at("min_term_hits").is_null()) {
            if (!spec.at("min_term_hits").is_number_integer() ||
                spec.at("min_term_hits").get<std::int64_t>() < 0) {
                throw ninfer::OverlayError(
                    ninfer::OverlayErrorKind::InvalidArgument,
                    "kb_cartridge_v1 spec_json.min_term_hits must be a non-negative integer");
            }
            out.spec.min_term_hits = static_cast<std::uint32_t>(
                std::min<std::int64_t>(spec.at("min_term_hits").get<std::int64_t>(), 1000));
        }
        if (spec.contains("always_inject_if_chars_le") &&
            !spec.at("always_inject_if_chars_le").is_null()) {
            if (!spec.at("always_inject_if_chars_le").is_number_integer() ||
                spec.at("always_inject_if_chars_le").get<std::int64_t>() < 0) {
                throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                           "kb_cartridge_v1 spec_json.always_inject_if_chars_le "
                                           "must be a non-negative integer");
            }
            out.spec.always_inject_if_chars_le = static_cast<std::size_t>(
                spec.at("always_inject_if_chars_le").get<std::int64_t>());
        }
    }

    if (!header.contains("kb.manifest_json") || !header.at("kb.manifest_json").is_object()) {
        throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                   "kb_cartridge_v1 overlay requires U8 tensor 'kb.manifest_json'");
    }
    const auto& entry = header.at("kb.manifest_json");
    if (!entry.contains("dtype") || !entry.at("dtype").is_string() ||
        entry.at("dtype").get<std::string>() != "U8" || !entry.contains("shape") ||
        !entry.at("shape").is_array() || entry.at("shape").size() != 1 ||
        !entry.contains("data_offsets") || !entry.at("data_offsets").is_array() ||
        entry.at("data_offsets").size() != 2) {
        throw ninfer::OverlayError(
            ninfer::OverlayErrorKind::InvalidArgument,
            "kb.manifest_json must have dtype U8, 1D shape [len], and valid data_offsets");
    }
    const std::uint64_t payload_size = file_size - (8ULL + header_len);
    const std::uint64_t shape_len    = entry.at("shape")[0].get<std::uint64_t>();
    const std::uint64_t begin        = entry.at("data_offsets")[0].get<std::uint64_t>();
    const std::uint64_t end          = entry.at("data_offsets")[1].get<std::uint64_t>();
    if (begin > end || end > payload_size || (end - begin) != shape_len || shape_len == 0) {
        throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                   "kb.manifest_json data_offsets out of bounds or empty");
    }

    const std::uint8_t* manifest_ptr = raw.data() + 8ULL + header_len + begin;
    nlohmann::json manifest;
    try {
        manifest = nlohmann::json::parse(manifest_ptr, manifest_ptr + shape_len);
    } catch (const std::exception& ex) {
        throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                   std::string("invalid kb.manifest_json UTF-8 JSON: ") +
                                       ex.what());
    }
    if (!manifest.is_object() || !manifest.contains("chunks") || !manifest.at("chunks").is_array() ||
        manifest.at("chunks").empty()) {
        throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                   "kb.manifest_json must contain a nonempty 'chunks' array");
    }

    if (manifest.contains("idf") && !manifest.at("idf").is_null()) {
        if (!manifest.at("idf").is_object()) {
            throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                       "kb.manifest_json 'idf' must be an object");
        }
        for (const auto& [k, v] : manifest.at("idf").items()) {
            if (!v.is_number()) {
                throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                           "kb.manifest_json idf value must be numeric");
            }
            const double val = v.get<double>();
            if (!std::isfinite(val)) {
                throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                           "kb.manifest_json idf value must be finite");
            }
            out.idf[to_ascii_lower(k)] = val;
        }
    }

    const auto& chunks_json = manifest.at("chunks");
    out.chunks.reserve(chunks_json.size());
    double sum_doc_len = 0.0;
    for (std::size_t idx = 0; idx < chunks_json.size(); ++idx) {
        const auto& c = chunks_json[idx];
        if (!c.is_object() || !c.contains("text") || !c.at("text").is_string()) {
            throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                       "kb.manifest_json chunk[" + std::to_string(idx) +
                                           "] must be an object with string 'text'");
        }
        KbChunk chunk;
        chunk.id = (c.contains("id") && c.at("id").is_number_unsigned())
                       ? c.at("id").get<std::uint32_t>()
                       : static_cast<std::uint32_t>(idx);
        if (c.contains("title") && c.at("title").is_string()) {
            chunk.title = c.at("title").get<std::string>();
        }
        if (c.contains("source") && c.at("source").is_string()) {
            chunk.source = c.at("source").get<std::string>();
        }
        chunk.text = c.at("text").get<std::string>();
        out.total_chars += chunk.text.size();

        if (c.contains("entities") && !c.at("entities").is_null()) {
            if (!c.at("entities").is_array()) {
                throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                           "kb.manifest_json chunk entities must be an array");
            }
            std::unordered_set<std::string> seen_ent;
            for (const auto& e : c.at("entities")) {
                if (!e.is_string()) continue;
                std::string norm = trim_ascii_lower(e.get<std::string>());
                if (norm.size() < 2U) continue;
                if (seen_ent.insert(norm).second) {
                    const std::uint32_t wc = count_words(norm);
                    chunk.entities.push_back({std::move(norm), wc});
                }
            }
        }

        double tf_sum = 0.0;
        if (c.contains("terms") && !c.at("terms").is_null()) {
            if (!c.at("terms").is_object()) {
                throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                           "kb.manifest_json chunk terms must be an object");
            }
            for (const auto& [term, tf_val] : c.at("terms").items()) {
                if (!tf_val.is_number()) continue;
                const double tf = tf_val.get<double>();
                if (!std::isfinite(tf) || tf <= 0.0) continue;
                std::string lower_term = to_ascii_lower(term);
                if (lower_term.empty()) continue;
                chunk.terms[std::move(lower_term)] += tf;
                tf_sum += tf;
            }
        }

        if (c.contains("doc_len") && c.at("doc_len").is_number()) {
            const double dl = c.at("doc_len").get<double>();
            chunk.doc_len   = (std::isfinite(dl) && dl > 0.0) ? dl : std::max(tf_sum, 1.0);
        } else {
            chunk.doc_len =
                tf_sum > 0.0 ? tf_sum : static_cast<double>(count_words(chunk.text));
        }
        sum_doc_len += chunk.doc_len;
        out.chunks.push_back(std::move(chunk));
    }

    if (manifest.contains("avg_doc_len") && manifest.at("avg_doc_len").is_number()) {
        const double adl = manifest.at("avg_doc_len").get<double>();
        out.avg_doc_len  = (std::isfinite(adl) && adl > 0.0)
                               ? adl
                               : std::max(1.0, sum_doc_len / static_cast<double>(out.chunks.size()));
    } else {
        out.avg_doc_len = std::max(1.0, sum_doc_len / static_cast<double>(out.chunks.size()));
    }

    out.info.row_count = static_cast<std::uint32_t>(out.chunks.size());
    return out;
}

std::vector<std::string> tokenize_kb_query(std::string_view query_lower) {
    std::vector<std::string> tokens;
    std::unordered_set<std::string> seen;
    const auto is_span_char = [](char c) noexcept {
        return is_ascii_alnum(c) || c == '-' || c == '_' || c == '.';
    };
    const auto is_edge_punct = [](char c) noexcept { return c == '-' || c == '_' || c == '.'; };

    std::size_t i = 0;
    while (i < query_lower.size()) {
        while (i < query_lower.size() && !is_span_char(query_lower[i])) ++i;
        std::size_t b = i;
        while (i < query_lower.size() && is_span_char(query_lower[i])) ++i;
        std::size_t e = i;
        while (b < e && is_edge_punct(query_lower[b])) ++b;
        while (e > b && is_edge_punct(query_lower[e - 1])) --e;
        if (b >= e) continue;
        std::string tok = to_ascii_lower(query_lower.substr(b, e - b));
        if (is_stopword(tok)) continue;
        if (seen.insert(tok).second) { tokens.push_back(std::move(tok)); }
    }
    return tokens;
}

KbCartridgeStats
retrieve_and_inject_kb_cartridges(std::vector<ChatTurn>& messages,
                                  std::span<const KbCartridgeBinding> bindings) {
    const auto t0 = std::chrono::steady_clock::now();
    KbCartridgeStats stats;

    // Locate the last user turn (and optional previous user turn for < 80-char follow-ups).
    std::size_t last_user_idx = messages.size();
    for (std::size_t i = messages.size(); i-- > 0;) {
        if (messages[i].role == ChatRole::User) {
            last_user_idx = i;
            break;
        }
    }
    if (last_user_idx == messages.size()) {
        stats.elapsed_us = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0)
                .count());
        return stats;
    }

    std::string query_text = extract_turn_text(messages[last_user_idx]);
    if (query_text.size() < kShortFollowupThreshold) {
        for (std::size_t i = last_user_idx; i-- > 0;) {
            if (messages[i].role == ChatRole::User) {
                const std::string prev_text = extract_turn_text(messages[i]);
                if (!prev_text.empty()) {
                    query_text = prev_text + "\n" + query_text;
                }
                break;
            }
        }
    }

    const std::string query_lower        = to_ascii_lower(query_text);
    const std::vector<std::string> qtoks = tokenize_kb_query(query_lower);

    struct Candidate {
        const KbChunk* chunk        = nullptr;
        double score                = 0.0;
        std::size_t cartridge_order = 0;
        std::uint32_t chunk_id      = 0;
    };
    std::vector<Candidate> candidates;
    std::uint32_t effective_top_k  = 0;
    std::size_t effective_max_char = 0;

    for (std::size_t b_idx = 0; b_idx < bindings.size(); ++b_idx) {
        const auto& b = bindings[b_idx];
        if (!b.cartridge || b.scale <= 0.0F) continue;
        const ParsedKbCartridge& cart = *b.cartridge;
        effective_top_k    = std::max(effective_top_k, cart.spec.top_k);
        effective_max_char = std::max(effective_max_char, cart.spec.max_inject_chars);

        const double avg_dl      = std::max(cart.avg_doc_len, 1.0);
        const bool always_inject = (cart.spec.always_inject_if_chars_le > 0 &&
                                    cart.total_chars <= cart.spec.always_inject_if_chars_le);

        for (const KbChunk& chunk : cart.chunks) {
            std::uint32_t entity_hits = 0;
            double entity_score       = 0.0;
            for (const KbEntity& ent : chunk.entities) {
                if (has_word_boundary_match(query_lower, ent.lower)) {
                    ++entity_hits;
                    entity_score += 10.0 * (1.0 + 0.25 * static_cast<double>(ent.word_count));
                }
            }

            std::uint32_t term_hits = 0;
            double bm25             = 0.0;
            if (!chunk.terms.empty() && !qtoks.empty()) {
                const double norm_term = 1.2 * (0.25 + 0.75 * (chunk.doc_len / avg_dl));
                for (const std::string& q : qtoks) {
                    const auto tf_it = chunk.terms.find(q);
                    if (tf_it == chunk.terms.end() || tf_it->second <= 0.0) continue;
                    const auto idf_it = cart.idf.find(q);
                    const double idf  = (idf_it != cart.idf.end()) ? idf_it->second : 1.5;
                    const double tf   = tf_it->second;
                    bm25 += idf * (tf * 2.2) / (tf + norm_term);
                    ++term_hits;
                }
            }

            const bool qualifies = (entity_hits >= 1U) ||
                                   (term_hits >= cart.spec.min_term_hits &&
                                    bm25 >= cart.spec.min_score) ||
                                   always_inject;
            if (!qualifies) continue;

            const double final_score = (entity_score + bm25) * static_cast<double>(b.scale);
            candidates.push_back({&chunk, final_score, b_idx, chunk.id});
        }
    }

    if (candidates.empty() || effective_top_k == 0) {
        stats.elapsed_us = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0)
                .count());
        return stats;
    }

    effective_top_k    = std::clamp<std::uint32_t>(effective_top_k, 1U, 16U);
    effective_max_char = std::clamp<std::size_t>(effective_max_char, 256U, 32768U);

    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const Candidate& a, const Candidate& b) {
                         if (a.score != b.score) return a.score > b.score;
                         if (a.cartridge_order != b.cartridge_order) {
                             return a.cartridge_order < b.cartridge_order;
                         }
                         return a.chunk_id < b.chunk_id;
                     });

    std::unordered_set<std::string_view> seen_texts;
    std::string body;
    std::uint32_t matched = 0;
    double top_score      = 0.0;

    for (const Candidate& cand : candidates) {
        if (matched >= effective_top_k) break;
        if (!seen_texts.insert(cand.chunk->text).second) continue;

        std::string section;
        if (!cand.chunk->title.empty()) {
            section.reserve(4 + cand.chunk->title.size() + 1 + cand.chunk->text.size());
            section.append("### ");
            section.append(cand.chunk->title);
            section.push_back('\n');
            section.append(cand.chunk->text);
        } else {
            section = cand.chunk->text;
        }

        const std::size_t sep = matched > 0 ? 2U : 0U;
        if (body.size() + sep + section.size() > effective_max_char) {
            if (matched == 0) {
                section = truncate_utf8(section, effective_max_char);
                if (section.empty()) continue;
            } else {
                continue;
            }
        }
        if (matched > 0) body.append("\n\n");
        body.append(section);
        if (matched == 0) top_score = cand.score;
        ++matched;
    }

    if (matched > 0) {
        std::string block;
        block.reserve(kInjectHeader.size() + body.size() + kInjectFooter.size());
        block.append(kInjectHeader);
        block.append(body);
        block.append(kInjectFooter);

        ChatTurn& user_turn = messages[last_user_idx];
        bool injected       = false;
        for (ContentPart& part : user_turn.content) {
            if (part.kind == ContentKind::Text) {
                if (part.text.empty()) {
                    part.text = block;
                } else {
                    part.text = block + "\n\n" + part.text;
                }
                injected = true;
                break;
            }
        }
        if (!injected) {
            ContentPart prefix_part;
            prefix_part.kind     = ContentKind::Text;
            prefix_part.type_raw = "text";
            prefix_part.text     = block;
            user_turn.content.insert(user_turn.content.begin(), std::move(prefix_part));
        }

        stats.matched_chunks = matched;
        stats.top_score      = top_score;
        stats.injected_chars = block.size();
    }

    stats.elapsed_us = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t0)
            .count());
    return stats;
}

ninfer::OverlaySlotInfo KbCartridgeStore::load(std::string_view id, const std::string& path) {
    validate_kb_overlay_id(id);
    {
        std::lock_guard lock(mutex_);
        if (entries_.contains(id)) {
            throw ninfer::OverlayError(ninfer::OverlayErrorKind::Conflict,
                                       "overlay id '" + std::string(id) + "' is already loaded");
        }
    }

    ParsedKbCartridge parsed = parse_kb_cartridge_file(path);
    parsed.info.id           = std::string(id);

    std::lock_guard lock(mutex_);
    if (entries_.contains(id)) {
        throw ninfer::OverlayError(ninfer::OverlayErrorKind::Conflict,
                                   "overlay id '" + std::string(id) + "' is already loaded");
    }
    std::int32_t slot = -1;
    for (std::size_t i = 0; i < used_slots_.size(); ++i) {
        if (!used_slots_[i]) {
            used_slots_[i] = true;
            slot           = static_cast<std::int32_t>(i);
            break;
        }
    }
    if (slot < 0) {
        slot = static_cast<std::int32_t>(used_slots_.size());
        used_slots_.push_back(true);
    }
    parsed.info.slot_index = slot;
    auto shared            = std::make_shared<const ParsedKbCartridge>(std::move(parsed));
    const auto info        = shared->info;
    entries_.emplace(info.id, std::move(shared));
    return info;
}

void KbCartridgeStore::unload(std::string_view id) {
    std::lock_guard lock(mutex_);
    const auto it = entries_.find(id);
    if (it == entries_.end()) {
        throw ninfer::OverlayError(ninfer::OverlayErrorKind::NotFound,
                                   "overlay id '" + std::string(id) + "' is not loaded");
    }
    const std::int32_t slot = it->second->info.slot_index;
    if (slot >= 0 && static_cast<std::size_t>(slot) < used_slots_.size()) {
        used_slots_[static_cast<std::size_t>(slot)] = false;
    }
    entries_.erase(it);
}

bool KbCartridgeStore::contains(std::string_view id) const {
    std::lock_guard lock(mutex_);
    return entries_.contains(id);
}

std::vector<ninfer::OverlaySlotInfo> KbCartridgeStore::list() const {
    std::lock_guard lock(mutex_);
    std::vector<ninfer::OverlaySlotInfo> out;
    out.reserve(entries_.size());
    for (const auto& [_, ptr] : entries_) { out.push_back(ptr->info); }
    return out;
}

void KbCartridgeStore::partition_bindings(
    std::span<const ninfer::OverlayRequestBinding> requested,
    std::vector<KbCartridgeBinding>& kb_out,
    std::vector<ninfer::OverlayRequestBinding>& gpu_out) const {
    kb_out.clear();
    gpu_out.clear();
    if (requested.empty()) return;

    std::lock_guard lock(mutex_);
    for (const auto& req : requested) {
        const auto it = entries_.find(req.id);
        if (it == entries_.end()) {
            gpu_out.push_back(req);
            continue;
        }
        const float scale = req.scale.value_or(it->second->info.default_scale);
        if (!std::isfinite(scale)) {
            throw ninfer::OverlayError(ninfer::OverlayErrorKind::InvalidArgument,
                                       "overlay '" + req.id + "' scale must be finite");
        }
        kb_out.push_back({it->second, scale});
    }
}

} // namespace ninfer::serve
