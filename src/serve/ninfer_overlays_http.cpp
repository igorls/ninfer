#include "serve/ninfer_overlays.h"

#include "serve/http_server.h"
#include "serve/openai_common.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ninfer::serve {
namespace {

constexpr std::size_t kMaxOverlayIdLength = 128;
constexpr std::size_t kMaxPatchOverlayId  = 256;
constexpr std::size_t kMaxPatchRows       = 65536;
constexpr std::size_t kPleNf4RowBytes     = 72;

[[noreturn]] void patch_ple_bad_request(std::string message, std::string param = {},
                                        std::string code = "invalid_ple_patch") {
    ApiError error;
    error.status  = 400;
    error.type    = "invalid_request_error";
    error.param   = std::move(param);
    error.code    = std::move(code);
    error.message = std::move(message);
    throw ApiException(std::move(error));
}

[[noreturn]] void overlay_bad_request(std::string message, std::string param = {},
                                      std::string code = "invalid_overlay") {
    ApiError error;
    error.status  = 400;
    error.type    = "invalid_request_error";
    error.param   = std::move(param);
    error.code    = std::move(code);
    error.message = std::move(message);
    throw ApiException(std::move(error));
}

bool ascii_iequals(std::string_view lhs, std::string_view rhs) noexcept {
    if (lhs.size() != rhs.size()) return false;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        char a = lhs[i];
        char b = rhs[i];
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
        if (a != b) return false;
    }
    return true;
}

bool is_ipv4_loopback(std::string_view text) noexcept {
    if (!text.starts_with("127.")) return false;
    int octets = 0;
    int value  = 0;
    int digits = 0;
    for (std::size_t i = 0; i <= text.size(); ++i) {
        if (i == text.size() || text[i] == '.') {
            if (digits == 0 || digits > 3 || value > 255) return false;
            ++octets;
            value  = 0;
            digits = 0;
            continue;
        }
        const char c = text[i];
        if (c < '0' || c > '9') return false;
        value = value * 10 + (c - '0');
        ++digits;
    }
    return octets == 4;
}

bool is_valid_overlay_id_chars(std::string_view id) noexcept {
    if (id.empty() || id.size() > kMaxOverlayIdLength) return false;
    for (const unsigned char c : id) {
        if (c <= 0x20U || c >= 0x7FU || c == ':' || c == '+' || c == '@' || c == '/' ||
            c == '\\' || c == '?') {
            return false;
        }
    }
    return true;
}

std::optional<std::vector<std::uint8_t>> decode_standard_base64(std::string_view text) {
    static constexpr std::array<std::int8_t, 256> kTable = [] {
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
    if (text.empty() || (text.size() % 4U) != 0U) { return std::nullopt; }
    std::vector<std::uint8_t> out;
    out.reserve((text.size() / 4U) * 3U);
    for (std::size_t i = 0; i < text.size(); i += 4) {
        const bool last    = (i + 4 == text.size());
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
            if (padding != 0 || kTable[c] < 0) { return std::nullopt; }
            word |= static_cast<std::uint32_t>(kTable[c]);
        }
        if ((padding == 1 && (word & 0xffU) != 0U) ||
            (padding == 2 && (word & 0xffffU) != 0U)) {
            return std::nullopt;
        }
        out.push_back(static_cast<std::uint8_t>(word >> 16U));
        if (padding < 2) { out.push_back(static_cast<std::uint8_t>(word >> 8U)); }
        if (padding < 1) { out.push_back(static_cast<std::uint8_t>(word)); }
    }
    return out;
}

bool parse_u64_json(const nlohmann::json& value, std::uint64_t& out) {
    if (value.is_number_unsigned()) {
        out = value.get<std::uint64_t>();
        return true;
    }
    if (value.is_number_integer()) {
        const auto v = value.get<std::int64_t>();
        if (v < 0) return false;
        out = static_cast<std::uint64_t>(v);
        return true;
    }
    return false;
}

float parse_finite_scale_text(std::string_view text, std::string_view param) {
    if (text.empty()) {
        overlay_bad_request("overlay scale after '@' must not be empty", std::string(param));
    }
    const std::string copy(text);
    char* end        = nullptr;
    const double val = std::strtod(copy.c_str(), &end);
    if (end != copy.c_str() + copy.size() || !std::isfinite(val) ||
        std::abs(val) > static_cast<double>(std::numeric_limits<float>::max())) {
        overlay_bad_request("overlay scale '" + copy + "' must be a finite number",
                            std::string(param));
    }
    return static_cast<float>(val);
}

nlohmann::json overlay_slot_to_json(const ninfer::OverlaySlotInfo& info) {
    nlohmann::json obj{
        {"id", info.id},
        {"kind", std::string(ninfer::overlay_kind_name(info.kind))},
        {"slot", info.slot_index},
        {"path", info.path},
        {"sha256", info.sha256},
        {"base_artifact_id", info.base_artifact_id},
        {"default_scale", info.default_scale},
        {"file_bytes", info.file_bytes},
        {"vram_bytes", info.vram_bytes},
        {"layer_count", info.layer_count},
        {"max_rank", info.max_rank},
        {"row_count", info.row_count},
        {"has_row_norm_scales", info.has_row_norm_scales},
        {"has_routed_expert_mask", info.has_routed_expert_mask},
        {"active_requests", info.active_requests},
    };
    if (info.kind == ninfer::OverlayKind::KbCartridgeV1) { obj["chunk_count"] = info.row_count; }
    return obj;
}

nlohmann::json default_overlays_to_json(const std::vector<ninfer::OverlayRequestBinding>& list) {
    nlohmann::json out = nlohmann::json::array();
    for (const auto& item : list) {
        nlohmann::json obj = {{"id", item.id}};
        if (item.scale.has_value()) {
            obj["scale"] = *item.scale;
        } else {
            obj["scale"] = nullptr;
        }
        out.push_back(std::move(obj));
    }
    return out;
}

bool reject_non_loopback_admin(const httplib::Request& req, httplib::Response& res,
                               std::string_view endpoint) {
    if (is_loopback_remote_addr(req.remote_addr)) return false;
    ApiError error;
    error.status  = 403;
    error.type    = "invalid_request_error";
    error.code    = "loopback_only";
    error.message = std::string(endpoint) + " is restricted to loopback clients";
    write_openai_error(res, error);
    return true;
}

} // namespace

bool is_loopback_remote_addr(std::string_view addr) noexcept {
    if (addr.size() >= 2 && addr.front() == '[' && addr.back() == ']') {
        addr.remove_prefix(1);
        addr.remove_suffix(1);
    }
    if (addr.empty()) return false;
    if (ascii_iequals(addr, "localhost") || addr == "::1" || addr == "0:0:0:0:0:0:0:1") {
        return true;
    }
    if (is_ipv4_loopback(addr)) { return true; }
    if (addr.size() > 7 && ascii_iequals(addr.substr(0, 7), "::ffff:")) {
        return is_ipv4_loopback(addr.substr(7));
    }
    return false;
}

ApiError overlay_error_to_api_error(const ninfer::OverlayError& exception) {
    ApiError error;
    error.message = exception.what();
    error.param   = "ninfer_overlays";
    switch (exception.kind()) {
    case ninfer::OverlayErrorKind::InvalidArgument:
        error.status = 400;
        error.type   = "invalid_request_error";
        error.code   = "invalid_overlay";
        break;
    case ninfer::OverlayErrorKind::NotFound:
        error.status = 404;
        error.type   = "invalid_request_error";
        error.code   = "overlay_not_found";
        break;
    case ninfer::OverlayErrorKind::Conflict:
        error.status = 409;
        error.type   = "conflict";
        error.code   = "overlay_conflict";
        break;
    case ninfer::OverlayErrorKind::Unsupported:
        error.status = 501;
        error.type   = "not_implemented_error";
        error.code   = "overlay_unsupported";
        break;
    }
    return error;
}

std::string derive_overlay_id_from_path(std::string_view path) {
    std::string stem = std::filesystem::path(path).filename().string();
    const auto strip_suffix = [&](std::string_view suffix) {
        if (stem.size() > suffix.size() &&
            stem.compare(stem.size() - suffix.size(), suffix.size(), suffix) == 0) {
            stem.resize(stem.size() - suffix.size());
        }
    };
    strip_suffix(".ninfer-overlay");
    strip_suffix(".subspace");
    strip_suffix(".ple-engram");
    strip_suffix(".lora");
    strip_suffix(".kb-cartridge");
    strip_suffix(".kb");
    std::string sanitized;
    sanitized.reserve(stem.size());
    for (const unsigned char c : stem) {
        if (c <= 0x20U || c >= 0x7FU || c == ':' || c == '+' || c == '@' || c == '/' ||
            c == '\\' || c == '?') {
            sanitized.push_back('-');
        } else {
            sanitized.push_back(static_cast<char>(c));
        }
    }
    if (sanitized.empty()) sanitized = "overlay";
    if (sanitized.size() > kMaxOverlayIdLength) sanitized.resize(kMaxOverlayIdLength);
    return sanitized;
}

std::vector<ninfer::OverlayRequestBinding> parse_overlay_spec(std::string_view spec) {
    std::vector<ninfer::OverlayRequestBinding> out;
    if (spec.empty() || ascii_iequals(spec, "stock")) { return out; }

    std::unordered_set<std::string> seen;
    std::size_t pos = 0;
    while (pos <= spec.size()) {
        const std::size_t next = spec.find('+', pos);
        const std::string_view token =
            next == std::string_view::npos ? spec.substr(pos) : spec.substr(pos, next - pos);
        if (token.empty()) {
            overlay_bad_request("empty overlay token in model overlay specification", "model");
        }
        if (ascii_iequals(token, "stock")) {
            overlay_bad_request("'stock' cannot be combined with other overlays", "model");
        }
        std::string_view id_part = token;
        std::optional<float> scale;
        const std::size_t at = token.find('@');
        if (at != std::string_view::npos) {
            if (token.find('@', at + 1) != std::string_view::npos) {
                overlay_bad_request("duplicate '@' in overlay token '" + std::string(token) + "'",
                                    "model");
            }
            id_part = token.substr(0, at);
            scale   = parse_finite_scale_text(token.substr(at + 1), "model");
        }
        if (!is_valid_overlay_id_chars(id_part)) {
            overlay_bad_request("invalid overlay id '" + std::string(id_part) + "'", "model");
        }
        std::string id_str(id_part);
        if (!seen.insert(id_str).second) {
            overlay_bad_request("duplicate overlay id '" + id_str + "'", "model");
        }
        out.push_back({std::move(id_str), scale});
        if (next == std::string_view::npos) break;
        pos = next + 1;
    }
    return out;
}

std::optional<std::vector<ninfer::OverlayRequestBinding>>
parse_ninfer_overlays_json(const RequestJson& body) {
    if (!body.contains("ninfer_overlays") || body.at("ninfer_overlays").is_null()) {
        return std::nullopt;
    }
    const RequestJson& field = body.at("ninfer_overlays");
    if (!field.is_array()) {
        overlay_bad_request("ninfer_overlays must be an array", "ninfer_overlays");
    }
    std::vector<ninfer::OverlayRequestBinding> out;
    out.reserve(field.size());
    std::unordered_set<std::string> seen;
    for (std::size_t i = 0; i < field.size(); ++i) {
        const auto& item        = field[i];
        const std::string param = "ninfer_overlays[" + std::to_string(i) + "]";
        if (item.is_string()) {
            auto parsed = parse_overlay_spec(item.get_ref<const std::string&>());
            if (parsed.size() != 1) {
                overlay_bad_request("string entry in ninfer_overlays must name a single overlay",
                                    param);
            }
            if (!seen.insert(parsed[0].id).second) {
                overlay_bad_request("duplicate overlay id '" + parsed[0].id + "'", param);
            }
            out.push_back(std::move(parsed[0]));
            continue;
        }
        if (!item.is_object()) {
            overlay_bad_request("each ninfer_overlays entry must be an object or string", param);
        }
        if (!item.contains("id") || !item.at("id").is_string()) {
            overlay_bad_request("ninfer_overlays entry requires string 'id'", param + ".id");
        }
        const std::string& id = item.at("id").get_ref<const std::string&>();
        if (!is_valid_overlay_id_chars(id)) {
            overlay_bad_request("invalid overlay id '" + id + "'", param + ".id");
        }
        if (!seen.insert(id).second) {
            overlay_bad_request("duplicate overlay id '" + id + "'", param + ".id");
        }
        std::optional<float> scale;
        if (item.contains("scale") && !item.at("scale").is_null()) {
            if (!item.at("scale").is_number()) {
                overlay_bad_request("ninfer_overlays entry 'scale' must be a number",
                                    param + ".scale");
            }
            const double val = item.at("scale").get<double>();
            if (!std::isfinite(val) ||
                std::abs(val) > static_cast<double>(std::numeric_limits<float>::max())) {
                overlay_bad_request("ninfer_overlays entry 'scale' must be finite",
                                    param + ".scale");
            }
            scale = static_cast<float>(val);
        }
        out.push_back({id, scale});
    }
    return out;
}

ResolvedModelAndOverlays resolve_model_and_overlays(
    std::string_view requested, const ServedModelNames& names,
    const std::optional<std::vector<ninfer::OverlayRequestBinding>>& json_overlays) {
    if (requested.empty()) { return {names.id, json_overlays}; }
    if (names.accepts(requested)) { return {names.id, json_overlays}; }

    std::optional<std::string_view> suffix;
    const std::size_t colon = requested.find(':');
    if (colon != std::string_view::npos && names.accepts(requested.substr(0, colon))) {
        suffix = requested.substr(colon + 1);
    } else {
        const std::size_t plus = requested.find('+');
        if (plus != std::string_view::npos && names.accepts(requested.substr(0, plus))) {
            suffix = requested.substr(plus + 1);
        }
    }

    if (!suffix.has_value()) {
        ApiError error;
        error.status  = 404;
        error.type    = "invalid_request_error";
        error.param   = "model";
        error.code    = "model_not_found";
        error.message = "model '" + std::string(requested) + "' not found";
        throw ApiException(std::move(error));
    }

    if (json_overlays.has_value()) {
        overlay_bad_request(
            "cannot specify overlays in both 'model' suffix and 'ninfer_overlays' field",
            "ninfer_overlays", "conflicting_overlays");
    }
    if (suffix->empty()) {
        overlay_bad_request("empty overlay suffix in model '" + std::string(requested) + "'",
                            "model");
    }
    return {names.id, parse_overlay_spec(*suffix)};
}

std::vector<std::string>
overlay_model_alias_ids(std::string_view base_model_id,
                        const std::vector<ninfer::OverlaySlotInfo>& loaded_overlays,
                        bool has_default_overlays) {
    std::vector<std::string> ids;
    ids.reserve(loaded_overlays.size() + (has_default_overlays ? 1U : 0U));
    if (has_default_overlays) { ids.push_back(std::string(base_model_id) + ":stock"); }
    for (const auto& info : loaded_overlays) {
        ids.push_back(std::string(base_model_id) + ":" + info.id);
    }
    return ids;
}

PatchPleRequest parse_patch_ple_request(std::string_view body) {
    nlohmann::json parsed;
    try {
        parsed = nlohmann::json::parse(body);
    } catch (const std::exception& ex) {
        patch_ple_bad_request(std::string("invalid JSON body: ") + ex.what(), "", "invalid_json");
    }
    if (!parsed.is_object()) {
        patch_ple_bad_request("request body must be a JSON object");
    }

    PatchPleRequest out;
    if (!parsed.contains("action") || !parsed.at("action").is_string()) {
        patch_ple_bad_request("action must be \"apply\" or \"revert\"", "action");
    }
    const auto& action = parsed.at("action").get_ref<const std::string&>();
    if (action == "apply") {
        out.action = PatchPleRequest::Action::Apply;
    } else if (action == "revert") {
        out.action = PatchPleRequest::Action::Revert;
    } else {
        patch_ple_bad_request("action must be \"apply\" or \"revert\"", "action");
    }

    if (!parsed.contains("overlay_id") || !parsed.at("overlay_id").is_string()) {
        patch_ple_bad_request("overlay_id must be a non-empty string", "overlay_id");
    }
    out.overlay_id = parsed.at("overlay_id").get<std::string>();
    if (out.overlay_id.empty() || out.overlay_id.size() > kMaxPatchOverlayId) {
        patch_ple_bad_request("overlay_id must be 1 to 256 bytes", "overlay_id");
    }

    if (parsed.contains("invalidate_prefix_cache")) {
        if (!parsed.at("invalidate_prefix_cache").is_boolean()) {
            patch_ple_bad_request("invalidate_prefix_cache must be a boolean",
                                  "invalidate_prefix_cache");
        }
        out.invalidate_prefix_cache = parsed.at("invalidate_prefix_cache").get<bool>();
    }

    if (out.action == PatchPleRequest::Action::Revert) {
        if (parsed.contains("rows") && !parsed.at("rows").is_null() &&
            !parsed.at("rows").is_array()) {
            patch_ple_bad_request("rows must be an array", "rows");
        }
        return out;
    }

    if (!parsed.contains("rows") || !parsed.at("rows").is_array()) {
        patch_ple_bad_request("rows must be an array for action \"apply\"", "rows");
    }
    const auto& rows = parsed.at("rows");
    if (rows.size() > kMaxPatchRows) {
        patch_ple_bad_request("rows exceeds maximum batch size of 65536", "rows");
    }
    out.rows.reserve(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& item        = rows[i];
        const std::string param = "rows[" + std::to_string(i) + "]";
        if (!item.is_object()) {
            patch_ple_bad_request("each row entry must be a JSON object", param);
        }
        if (!item.contains("global_row")) {
            patch_ple_bad_request("row entry requires global_row", param + ".global_row");
        }
        std::uint64_t global_row = 0;
        if (!parse_u64_json(item.at("global_row"), global_row) ||
            global_row > std::numeric_limits<std::uint32_t>::max()) {
            patch_ple_bad_request("global_row must be a non-negative 32-bit integer",
                                  param + ".global_row");
        }
        if (!item.contains("nf4_b64") || !item.at("nf4_b64").is_string()) {
            patch_ple_bad_request("row entry requires base64 string nf4_b64", param + ".nf4_b64");
        }
        const auto decoded =
            decode_standard_base64(item.at("nf4_b64").get_ref<const std::string&>());
        if (!decoded) {
            patch_ple_bad_request("nf4_b64 is not valid standard base64", param + ".nf4_b64");
        }
        if (decoded->size() != kPleNf4RowBytes) {
            patch_ple_bad_request("nf4_b64 must decode to exactly 72 bytes, got " +
                                      std::to_string(decoded->size()),
                                  param + ".nf4_b64");
        }
        ninfer::PleRowPatch patch;
        patch.global_row = global_row;
        std::memcpy(patch.nf4_bytes.data(), decoded->data(), kPleNf4RowBytes);
        out.rows.push_back(patch);
    }
    return out;
}

std::vector<ninfer::OverlaySlotInfo> HttpServer::list_all_overlays() const {
    std::vector<ninfer::OverlaySlotInfo> out;
    if (const auto resident = residency_->peek()) { out = service_->list_overlays(); }
    auto kb = kb_cartridges_.list();
    out.insert(out.end(), std::make_move_iterator(kb.begin()), std::make_move_iterator(kb.end()));
    return out;
}

void HttpServer::apply_request_overlays(
    GenerationRequest& request,
    const std::optional<std::vector<ninfer::OverlayRequestBinding>>& explicit_overlays) const {
    std::vector<ninfer::OverlayRequestBinding> requested;
    if (explicit_overlays.has_value()) {
        requested                 = *explicit_overlays;
        request.overlays_explicit = true;
    } else {
        std::lock_guard lock(overlays_mutex_);
        requested                 = default_overlays_;
        request.overlays_explicit = false;
    }
    request.logged_overlays = requested;
    request.overlays.clear();
    request.kb_cartridge_overlays.clear();
    request.kb_cartridge.reset();
    if (requested.empty()) return;

    std::vector<KbCartridgeBinding> kb_resolved;
    try {
        kb_cartridges_.partition_bindings(requested, kb_resolved, request.overlays);
    } catch (const ninfer::OverlayError& ex) {
        throw ApiException(overlay_error_to_api_error(ex));
    }
    if (!kb_resolved.empty()) {
        request.kb_cartridge_overlays.reserve(kb_resolved.size());
        for (const auto& kb : kb_resolved) {
            request.kb_cartridge_overlays.push_back({kb.cartridge->info.id, kb.scale});
        }
    }
}

void HttpServer::apply_kb_cartridges(GenerationRequest& request) const {
    if (request.kb_cartridge_overlays.empty()) return;
    std::vector<KbCartridgeBinding> kb_bindings;
    std::vector<ninfer::OverlayRequestBinding> missing;
    try {
        kb_cartridges_.partition_bindings(request.kb_cartridge_overlays, kb_bindings, missing);
    } catch (const ninfer::OverlayError& ex) {
        throw ApiException(overlay_error_to_api_error(ex));
    }
    if (!missing.empty()) {
        ApiError error;
        error.status  = 404;
        error.type    = "invalid_request_error";
        error.param   = "ninfer_overlays";
        error.code    = "overlay_not_found";
        error.message = "requested overlay '" + missing.front().id + "' is not loaded";
        throw ApiException(std::move(error));
    }
    request.kb_cartridge = retrieve_and_inject_kb_cartridges(request.messages, kb_bindings);
}

void HttpServer::mount_configured_overlays(GenerationService& service, LoadCause cause) {
    std::vector<std::pair<std::string, std::string>> to_mount;
    std::vector<ninfer::OverlayRequestBinding> default_to_apply;
    {
        std::lock_guard lock(overlays_mutex_);
        if (cause == LoadCause::Startup) {
            mounted_overlay_specs_.clear();
            for (const std::string& spec : options_.overlays) {
                std::string id;
                std::string path;
                const std::size_t eq = spec.find('=');
                if (eq != std::string::npos && eq > 0 &&
                    !(eq == 1 && spec.size() >= 3 && spec[1] == ':' &&
                      (spec[2] == '\\' || spec[2] == '/'))) {
                    id   = spec.substr(0, eq);
                    path = spec.substr(eq + 1);
                } else {
                    path = spec;
                    id   = derive_overlay_id_from_path(path);
                }
                to_mount.emplace_back(std::move(id), std::move(path));
            }
            if (!options_.overlay_dir.empty()) {
                std::error_code ec;
                if (std::filesystem::is_directory(options_.overlay_dir, ec)) {
                    std::vector<std::filesystem::path> files;
                    for (const auto& entry :
                         std::filesystem::directory_iterator(options_.overlay_dir, ec)) {
                        if (!entry.is_regular_file(ec)) continue;
                        if (entry.path().extension() == ".ninfer-overlay") {
                            files.push_back(entry.path());
                        }
                    }
                    std::sort(files.begin(), files.end());
                    for (const auto& file : files) {
                        const std::string path_str = file.string();
                        const std::string id       = derive_overlay_id_from_path(path_str);
                        const bool already = std::any_of(
                            to_mount.begin(), to_mount.end(),
                            [&](const auto& pair) { return pair.first == id; });
                        if (!already) to_mount.emplace_back(id, path_str);
                    }
                }
            }
            if (!options_.default_overlay.empty()) {
                default_to_apply = parse_overlay_spec(options_.default_overlay);
            }
        } else {
            to_mount         = mounted_overlay_specs_;
            default_to_apply = default_overlays_;
        }
    }

    std::vector<std::pair<std::string, std::string>> mounted_ok;
    for (const auto& [id, path] : to_mount) {
        try {
            const auto kind = peek_overlay_kind_from_file(path);
            if (kind && *kind == "kb_cartridge_v1") {
                if (!kb_cartridges_.contains(id)) { (void)kb_cartridges_.load(id, path); }
            } else {
                (void)service.load_overlay(id, path);
            }
            mounted_ok.emplace_back(id, path);
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "ninfer-serve: warning: failed to auto-mount overlay '%s' (%s): %s\n",
                         id.c_str(), path.c_str(), ex.what());
        }
    }

    std::lock_guard lock(overlays_mutex_);
    mounted_overlay_specs_ = std::move(mounted_ok);
    if (cause == LoadCause::Startup) {
        default_overlays_.clear();
        for (const auto& binding : default_to_apply) {
            const bool loaded = std::any_of(
                mounted_overlay_specs_.begin(), mounted_overlay_specs_.end(),
                [&](const auto& pair) { return pair.first == binding.id; });
            if (loaded) {
                default_overlays_.push_back(binding);
            } else {
                std::fprintf(stderr,
                             "ninfer-serve: warning: ignoring default overlay '%s' (not mounted)\n",
                             binding.id.c_str());
            }
        }
    }
}

void HttpServer::handle_patch_ple(const httplib::Request& req, httplib::Response& res) {
    if (reject_non_loopback_admin(req, res, "POST /v1/overlays/patch-ple")) return;

    const PatchPleRequest parsed = parse_patch_ple_request(req.body);
    const auto resident          = acquire_model();

    try {
        const ninfer::PlePatchResult result =
            parsed.action == PatchPleRequest::Action::Apply
                ? service_->patch_ple_rows(parsed.overlay_id, parsed.rows,
                                           parsed.invalidate_prefix_cache)
                : service_->revert_ple_rows(parsed.overlay_id, parsed.invalidate_prefix_cache);
        nlohmann::json body = {{"ok", true},
                               {"rows_patched", result.rows_patched},
                               {"elapsed_us", result.elapsed_us}};
        res.status          = 200;
        res.set_header("Cache-Control", "no-store");
        res.set_content(body.dump(), "application/json");
    } catch (const ninfer::RequestError& ex) {
        write_openai_error(res, request_error_to_api_error(ex));
    } catch (const std::invalid_argument& ex) {
        patch_ple_bad_request(ex.what(), "rows");
    } catch (const ninfer::PlePatchUnsupportedError& ex) {
        ApiError error;
        error.status  = 501;
        error.type    = "not_implemented_error";
        error.code    = "ple_patch_unsupported";
        error.message = ex.what();
        write_openai_error(res, error);
    }
}

void HttpServer::handle_admin_overlays_get(const httplib::Request& req,
                                           httplib::Response& res) const {
    if (reject_non_loopback_admin(req, res, "GET /admin/overlays")) return;
    const auto resident = residency_->peek();
    if (!resident) {
        write_model_not_resident(res);
        return;
    }
    const auto slots = list_all_overlays();
    nlohmann::json overlays_json = nlohmann::json::array();
    for (const auto& info : slots) { overlays_json.push_back(overlay_slot_to_json(info)); }
    nlohmann::json defaults_json;
    {
        std::lock_guard lock(overlays_mutex_);
        defaults_json = default_overlays_to_json(default_overlays_);
    }
    nlohmann::json body = {
        {"base_artifact_id", service_->artifact_id_hex()},
        {"model_id", served_model_names_.id},
        {"default_overlays", std::move(defaults_json)},
        {"overlays", std::move(overlays_json)},
    };
    res.status = 200;
    res.set_header("Cache-Control", "no-store");
    res.set_content(body.dump(), "application/json");
}

void HttpServer::handle_admin_overlays_load(const httplib::Request& req, httplib::Response& res) {
    if (reject_non_loopback_admin(req, res, "POST /admin/overlays")) return;
    nlohmann::json parsed;
    try {
        parsed = nlohmann::json::parse(req.body);
    } catch (const std::exception& ex) {
        overlay_bad_request(std::string("invalid JSON body: ") + ex.what(), "", "invalid_json");
    }
    if (!parsed.is_object()) {
        overlay_bad_request("request body must be a JSON object");
    }
    if (!parsed.contains("path") || !parsed.at("path").is_string() ||
        parsed.at("path").get_ref<const std::string&>().empty()) {
        overlay_bad_request("path must be a non-empty string", "path");
    }
    const std::string path = parsed.at("path").get<std::string>();
    std::string id;
    if (parsed.contains("id") && !parsed.at("id").is_null()) {
        if (!parsed.at("id").is_string()) {
            overlay_bad_request("id must be a string", "id");
        }
        id = parsed.at("id").get<std::string>();
    }
    if (id.empty()) id = derive_overlay_id_from_path(path);
    if (!is_valid_overlay_id_chars(id)) {
        overlay_bad_request("invalid overlay id '" + id + "'", "id");
    }

    const auto resident = acquire_model();
    try {
        ninfer::OverlaySlotInfo info;
        const auto peeked_kind = peek_overlay_kind_from_file(path);
        if (peeked_kind && *peeked_kind == "kb_cartridge_v1") {
            const auto gpu_loaded = service_->list_overlays();
            for (const auto& gpu_ov : gpu_loaded) {
                if (gpu_ov.id == id) {
                    throw ninfer::OverlayError(ninfer::OverlayErrorKind::Conflict,
                                               "overlay id '" + id + "' is already loaded");
                }
            }
            info = kb_cartridges_.load(id, path);
        } else {
            if (kb_cartridges_.contains(id)) {
                throw ninfer::OverlayError(ninfer::OverlayErrorKind::Conflict,
                                           "overlay id '" + id + "' is already loaded");
            }
            info = service_->load_overlay(id, path);
        }
        {
            std::lock_guard lock(overlays_mutex_);
            auto it = std::find_if(mounted_overlay_specs_.begin(), mounted_overlay_specs_.end(),
                                   [&](const auto& p) { return p.first == id; });
            if (it != mounted_overlay_specs_.end()) {
                it->second = path;
            } else {
                mounted_overlay_specs_.emplace_back(id, path);
            }
        }
        nlohmann::json body = {{"ok", true}, {"overlay", overlay_slot_to_json(info)}};
        res.status          = 200;
        res.set_header("Cache-Control", "no-store");
        res.set_content(body.dump(), "application/json");
    } catch (const ninfer::OverlayError& ex) {
        write_openai_error(res, overlay_error_to_api_error(ex));
    } catch (const ninfer::RequestError& ex) {
        write_openai_error(res, request_error_to_api_error(ex));
    }
}

void HttpServer::handle_admin_overlays_unload(const httplib::Request& req, httplib::Response& res) {
    if (reject_non_loopback_admin(req, res, "DELETE /admin/overlays/:id")) return;
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    if (!is_valid_overlay_id_chars(id)) {
        overlay_bad_request("invalid overlay id '" + id + "'", "id");
    }
    const auto resident = residency_->peek();
    if (!resident) {
        write_model_not_resident(res);
        return;
    }
    try {
        if (kb_cartridges_.contains(id)) {
            kb_cartridges_.unload(id);
        } else {
            service_->unload_overlay(id);
        }
        {
            std::lock_guard lock(overlays_mutex_);
            std::erase_if(mounted_overlay_specs_, [&](const auto& p) { return p.first == id; });
            std::erase_if(default_overlays_, [&](const auto& b) { return b.id == id; });
        }
        nlohmann::json body = {{"ok", true}, {"unloaded", id}};
        res.status          = 200;
        res.set_header("Cache-Control", "no-store");
        res.set_content(body.dump(), "application/json");
    } catch (const ninfer::OverlayError& ex) {
        write_openai_error(res, overlay_error_to_api_error(ex));
    } catch (const ninfer::RequestError& ex) {
        write_openai_error(res, request_error_to_api_error(ex));
    }
}

void HttpServer::handle_admin_overlays_default(const httplib::Request& req,
                                               httplib::Response& res) {
    if (reject_non_loopback_admin(req, res, "POST /admin/overlays/default")) return;
    RequestJson parsed;
    try {
        parsed = RequestJson::parse(req.body);
    } catch (const std::exception& ex) {
        overlay_bad_request(std::string("invalid JSON body: ") + ex.what(), "", "invalid_json");
    }
    if (!parsed.is_object()) {
        overlay_bad_request("request body must be a JSON object");
    }

    std::vector<ninfer::OverlayRequestBinding> next_defaults;
    if (parsed.contains("spec") && !parsed.at("spec").is_null()) {
        if (!parsed.at("spec").is_string()) {
            overlay_bad_request("spec must be a string", "spec");
        }
        next_defaults = parse_overlay_spec(parsed.at("spec").get_ref<const std::string&>());
    } else if (parsed.contains("overlays")) {
        RequestJson wrapper;
        wrapper["ninfer_overlays"] = parsed.at("overlays");
        auto parsed_list           = parse_ninfer_overlays_json(wrapper);
        if (parsed_list) next_defaults = std::move(*parsed_list);
    } else {
        overlay_bad_request("body must provide 'overlays' array or 'spec' string", "overlays");
    }

    const auto resident = residency_->peek();
    if (!resident) {
        write_model_not_resident(res);
        return;
    }

    // Validate every referenced overlay is currently loaded and at most one per GPU kind
    // (multiple kb_cartridge_v1 overlays may compose simultaneously).
    const auto loaded = list_all_overlays();
    std::unordered_map<std::string, ninfer::OverlayKind> loaded_kinds;
    for (const auto& info : loaded) loaded_kinds.emplace(info.id, info.kind);
    std::unordered_set<int> used_gpu_kinds;
    for (const auto& binding : next_defaults) {
        const auto it = loaded_kinds.find(binding.id);
        if (it == loaded_kinds.end()) {
            ApiError error;
            error.status  = 404;
            error.type    = "invalid_request_error";
            error.param   = "overlays";
            error.code    = "overlay_not_found";
            error.message = "overlay '" + binding.id + "' is not loaded";
            write_openai_error(res, error);
            return;
        }
        if (it->second != ninfer::OverlayKind::KbCartridgeV1 &&
            !used_gpu_kinds.insert(static_cast<int>(it->second)).second) {
            ApiError error;
            error.status  = 409;
            error.type    = "conflict";
            error.param   = "overlays";
            error.code    = "overlay_conflict";
            error.message = "cannot set multiple default overlays of the same kind (" +
                            std::string(ninfer::overlay_kind_name(it->second)) + ")";
            write_openai_error(res, error);
            return;
        }
    }

    nlohmann::json defaults_json;
    {
        std::lock_guard lock(overlays_mutex_);
        default_overlays_ = std::move(next_defaults);
        defaults_json     = default_overlays_to_json(default_overlays_);
    }
    nlohmann::json body = {{"ok", true}, {"default_overlays", std::move(defaults_json)}};
    res.status          = 200;
    res.set_header("Cache-Control", "no-store");
    res.set_content(body.dump(), "application/json");
}

} // namespace ninfer::serve
