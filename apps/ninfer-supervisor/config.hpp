#pragma once

#include "frontends.hpp"
#include "logic.hpp"
#include "models/qwen3_5/lane_shape.h"
#include "product/config/options.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <filesystem>
#include <system_error>
#include <string>
#include <vector>

namespace ninfer::supervisor {

struct EngineSpec {
    std::string executable;
    std::vector<std::string> args;
    std::string workdir;
    std::string api_key_file;
    std::string engine_host = "127.0.0.1";
    int engine_port         = 8010;
    std::string request_log;
    int device      = 0;
    std::string gpu_vendor; // optional: "", "auto", "nvidia", "intel"
    bool unmanaged  = false; // observe an engine this process did not spawn
    // Start the engine with the supervisor. false keeps sidecars running and
    // leaves the engine stopped until it is started explicitly.
    bool auto_start = true;
};

// A wildcard is a listening address, not a destination for the supervisor's
// health and memory requests. Keep the configured engine binding unchanged.
inline std::string engine_connect_host(const EngineSpec& spec) {
    if (spec.engine_host == "0.0.0.0") { return "127.0.0.1"; }
    if (spec.engine_host == "::") { return "::1"; }
    return spec.engine_host;
}

// A co-resident auxiliary service (e.g. a dedicated embedding server on :8011 alongside the main
// LLM on :8010) managed by the same supervisor with its own EngineChild lifecycle and health loop.
struct SidecarSpec {
    std::string id;
    std::string name;
    std::string executable;
    std::vector<std::string> args;
    std::string workdir;
    std::string engine_host = "127.0.0.1";
    int engine_port         = 8011;
    std::string api_key_file;
    bool enabled            = true;
    bool auto_start         = true;
};

inline std::string sidecar_connect_host(const SidecarSpec& spec) {
    if (spec.engine_host == "0.0.0.0") { return "127.0.0.1"; }
    if (spec.engine_host == "::") { return "::1"; }
    return spec.engine_host;
}

inline bool valid_sidecar_id(std::string_view id) {
    if (id.empty() || id.size() > 64) { return false; }
    const unsigned char first = static_cast<unsigned char>(id.front());
    const bool first_ok =
        (first >= 'a' && first <= 'z') || (first >= 'A' && first <= 'Z') ||
        (first >= '0' && first <= '9');
    if (!first_ok) { return false; }
    if (id.find("..") != std::string_view::npos) { return false; }
    for (const unsigned char c : id) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.';
        if (!ok) { return false; }
    }
    return true;
}

inline void validate_sidecars(const std::vector<SidecarSpec>& sidecars, int supervisor_port,
                              int engine_port, const std::vector<FrontendSpec>& frontends,
                              bool monitor_only) {
    std::set<std::string> seen_ids;
    std::set<int> used_ports;
    used_ports.insert(supervisor_port);
    used_ports.insert(engine_port);
    for (const auto& fe : frontends) { used_ports.insert(fe.port); }
    for (const auto& sc : sidecars) {
        if (!valid_sidecar_id(sc.id)) {
            throw std::invalid_argument("sidecar id '" + sc.id +
                                        "' must be 1..64 characters of [A-Za-z0-9._-]");
        }
        if (!seen_ids.insert(sc.id).second) {
            throw std::invalid_argument("duplicate sidecar id '" + sc.id + "'");
        }
        if (sc.engine_port < 1 || sc.engine_port > 65535) {
            throw std::invalid_argument("sidecar '" + sc.id +
                                        "' engine_port must be between 1 and 65535");
        }
        if (sc.enabled) {
            if (!used_ports.insert(sc.engine_port).second) {
                throw std::invalid_argument("sidecar '" + sc.id + "' port " +
                                            std::to_string(sc.engine_port) +
                                            " conflicts with another configured port");
            }
            if (!monitor_only && sc.executable.empty()) {
                throw std::invalid_argument("sidecar '" + sc.id +
                                            "' executable is required when enabled");
            }
        }
    }
}

// One servable model. `args` is everything the engine needs BESIDES the artifact
// path, because switching models is not a path swap: the 27B wants
// --kv-dtype int8 --spec mtp --draft-tokens 4, Flash-Next wants
// --kv-dtype fp8 and a different --context-capacity. A catalog
// that carried only paths would produce a configuration that does not start.
struct ModelEntry {
    std::string id;
    std::string artifact;
    std::vector<std::string> args;
    std::string name;
    std::string description;
};

// Inspect only the small directory, never model payloads. The engine remains
// responsible for complete artifact binding and numerical compatibility.
// The engine reads v3 artifacts only: a 32-byte entry header (magic, little-endian directory
// length, artifact id) followed by the JSON directory (docs/maintainer/artifact-container.md).
inline constexpr char kNinferV3Magic[8] = {'N', 'I', 'N', 'F', 'E', 'R', '\0', '\3'};
inline constexpr char kNinferV2Magic[8] = {'N', 'I', 'N', 'F', 'E', 'R', '\0', '\2'};

// The v3 artifact's JSON directory, or null when the file is not a readable v3 artifact.
inline nlohmann::json artifact_directory(const std::string& path) {
    try {
        std::ifstream in(std::filesystem::path(path), std::ios::binary);
        unsigned char header[32]{};
        in.read(reinterpret_cast<char*>(header), sizeof(header));
        if (!in || std::memcmp(header, kNinferV3Magic, 8) != 0) { return nullptr; }
        std::uint64_t size = 0;
        for (unsigned i = 0; i < 8; ++i) { size |= std::uint64_t(header[8 + i]) << (8 * i); }
        if (size == 0 || size > 64 * 1024 * 1024) { return nullptr; }
        std::string directory(static_cast<std::size_t>(size), '\0');
        in.read(directory.data(), static_cast<std::streamsize>(size));
        if (!in) { return nullptr; }
        auto json = nlohmann::json::parse(directory);
        return json.is_object() ? json : nlohmann::json(nullptr);
    } catch (const std::exception&) { return nullptr; }
}

// The artifact's 16-byte v3 artifact_id formatted as 32 lowercase hex characters, or empty.
inline std::string artifact_id_hex(const std::string& path) {
    try {
        std::ifstream in(std::filesystem::path(path), std::ios::binary);
        unsigned char header[32]{};
        in.read(reinterpret_cast<char*>(header), sizeof(header));
        if (!in || std::memcmp(header, kNinferV3Magic, 8) != 0) { return {}; }
        static constexpr char kHex[] = "0123456789abcdef";
        std::string hex(32, '0');
        for (int i = 0; i < 16; ++i) {
            hex[static_cast<std::size_t>(i * 2)]     = kHex[header[16 + i] >> 4U];
            hex[static_cast<std::size_t>(i * 2 + 1)] = kHex[header[16 + i] & 0x0FU];
        }
        return hex;
    } catch (const std::exception&) { return {}; }
}

struct OverlayFileEntry {
    std::string id;
    std::string path;
    std::string filename;
    std::string kind;
    std::string name;
    std::string architecture;
    std::string base_artifact_id;
    float default_scale         = 1.0F;
    std::uint64_t size_bytes    = 0;
    std::uint32_t layer_count   = 0;
    std::uint32_t max_rank      = 0;
    std::uint32_t row_count     = 0;
    bool has_row_norm_scales    = false;
    bool has_routed_expert_mask = false;
    bool compatible             = false;
    bool supported              = false;
    std::string reason;
};

inline std::string derive_supervisor_overlay_id(const std::filesystem::path& path) {
    std::string stem        = path.filename().string();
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
    std::string out;
    out.reserve(stem.size());
    for (const unsigned char c : stem) {
        if (c <= 0x20U || c >= 0x7FU || c == ':' || c == '+' || c == '@' || c == '/' ||
            c == '\\' || c == '?') {
            out.push_back('-');
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out.empty() ? std::string("overlay") : out;
}

// Reads ONLY the safetensors JSON header (never tensor payloads) to classify a `.ninfer-overlay`
// file and check compatibility against the active base artifact ID.
inline OverlayFileEntry inspect_overlay_file(const std::filesystem::path& path,
                                             const std::string& active_artifact_id) {
    OverlayFileEntry out;
    out.path     = path.string();
    out.filename = path.filename().string();
    out.id       = derive_supervisor_overlay_id(path);
    std::error_code ec;
    out.size_bytes = static_cast<std::uint64_t>(std::filesystem::file_size(path, ec));
    if (ec) {
        out.size_bytes = 0;
        out.reason     = "file unreadable";
        return out;
    }
    try {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            out.reason = "cannot open file";
            return out;
        }
        unsigned char len_buf[8]{};
        in.read(reinterpret_cast<char*>(len_buf), 8);
        if (!in) {
            out.reason = "truncated header";
            return out;
        }
        std::uint64_t hdr_len = 0;
        for (int i = 0; i < 8; ++i) hdr_len |= (std::uint64_t(len_buf[i]) << (8 * i));
        if (hdr_len == 0 || hdr_len > 16ULL * 1024ULL * 1024ULL) {
            out.reason = "invalid safetensors header length";
            return out;
        }
        std::string hdr_str(static_cast<std::size_t>(hdr_len), '\0');
        in.read(hdr_str.data(), static_cast<std::streamsize>(hdr_len));
        if (!in) {
            out.reason = "truncated safetensors header";
            return out;
        }
        const auto hdr = nlohmann::json::parse(hdr_str);
        if (!hdr.is_object() || !hdr.contains("__metadata__") || !hdr.at("__metadata__").is_object()) {
            out.reason = "missing __metadata__";
            return out;
        }
        const auto& meta     = hdr.at("__metadata__");
        const std::string fmt = meta.value("format", "");
        if (fmt != "ninfer_overlay_v1") {
            out.reason = "unsupported format '" + fmt + "'";
            return out;
        }
        out.kind             = meta.value("kind", "");
        out.name             = meta.value("name", out.id);
        out.architecture     = meta.value("architecture", "");
        out.base_artifact_id = meta.value("base_artifact_id", "");
        if (meta.contains("default_scale")) {
            if (meta.at("default_scale").is_string()) {
                try {
                    out.default_scale = std::stof(meta.at("default_scale").get<std::string>());
                } catch (...) {}
            } else if (meta.at("default_scale").is_number()) {
                out.default_scale = meta.at("default_scale").get<float>();
            }
        }
        std::set<std::string> lora_layers;
        bool lora_has_supported_target   = false;
        bool lora_has_unsupported_target = false;
        bool kb_has_manifest             = false;
        for (auto it = hdr.begin(); it != hdr.end(); ++it) {
            const std::string& key = it.key();
            if (key == "__metadata__" || !it.value().is_object()) continue;
            if (key.ends_with(".Q")) {
                ++out.layer_count;
                if (it.value().contains("shape") && it.value().at("shape").is_array() &&
                    it.value().at("shape").size() == 2) {
                    const auto rank = it.value().at("shape")[1].get<std::uint32_t>();
                    if (rank > out.max_rank) out.max_rank = rank;
                }
            } else if (key.ends_with(".attn_row_norm_scale") ||
                       key.ends_with(".shared_mlp_row_norm_scale")) {
                out.has_row_norm_scales = true;
            } else if (key.ends_with(".routed_expert_mask")) {
                out.has_routed_expert_mask = true;
            } else if (key == "ple.global_rows" || key == "layers.1.ple.global_rows") {
                if (it.value().contains("shape") && it.value().at("shape").is_array() &&
                    !it.value().at("shape").empty()) {
                    out.row_count = it.value().at("shape")[0].get<std::uint32_t>();
                }
            } else if (key == "kb.manifest_json") {
                kb_has_manifest = true;
            } else if (out.kind == "lora_v1") {
                const auto record_layer = [&]() {
                    const auto dot = key.find('.', 7);
                    if (key.starts_with("layers.") && dot != std::string::npos) {
                        lora_layers.insert(key.substr(0, dot));
                    }
                };
                if (key.ends_with(".attn_in_out.lora_A") || key.ends_with(".mlp_in_out.lora_A") ||
                    key.ends_with(".attn_out.lora_A") || key.ends_with(".shared_mlp_down.lora_A")) {
                    lora_has_supported_target = true;
                    record_layer();
                    if (it.value().contains("shape") && it.value().at("shape").is_array() &&
                        it.value().at("shape").size() == 2) {
                        const auto rank = it.value().at("shape")[0].get<std::uint32_t>();
                        if (rank > out.max_rank) out.max_rank = rank;
                    }
                } else if (key.ends_with(".routed_mlp_down.lora_A")) {
                    lora_has_supported_target  = true;
                    out.has_routed_expert_mask = true;
                    record_layer();
                    if (it.value().contains("shape") && it.value().at("shape").is_array() &&
                        it.value().at("shape").size() == 3) {
                        const auto rank = it.value().at("shape")[1].get<std::uint32_t>();
                        if (rank > out.max_rank) out.max_rank = rank;
                    }
                } else if (key.ends_with(".attn_out.row_norm_scale") ||
                           key.ends_with(".shared_mlp_down.row_norm_scale")) {
                    lora_has_supported_target = true;
                    out.has_row_norm_scales   = true;
                } else if (key.ends_with(".attn_in_out.lora_B") ||
                           key.ends_with(".attn_in_out.lora_bias") ||
                           key.ends_with(".mlp_in_out.lora_B") ||
                           key.ends_with(".mlp_in_out.lora_bias") ||
                           key.ends_with(".attn_out.lora_B") ||
                           key.ends_with(".attn_out.lora_bias") ||
                           key.ends_with(".shared_mlp_down.lora_B") ||
                           key.ends_with(".shared_mlp_down.lora_bias") ||
                           key.ends_with(".routed_mlp_down.lora_B_shared") ||
                           key.ends_with(".routed_mlp_down.expert_indices")) {
                    lora_has_supported_target = true;
                    if (key.ends_with(".routed_mlp_down.expert_indices")) {
                        out.has_routed_expert_mask = true;
                    }
                } else {
                    lora_has_unsupported_target = true;
                }
            }
        }
        if (out.kind == "lora_v1") {
            out.layer_count = static_cast<std::uint32_t>(lora_layers.size());
        } else if (out.kind == "kb_cartridge_v1" && meta.contains("spec_json") &&
                   meta.at("spec_json").is_string()) {
            try {
                const auto spec = nlohmann::json::parse(meta.at("spec_json").get<std::string>());
                if (spec.is_object() && spec.contains("num_chunks") &&
                    spec.at("num_chunks").is_number_unsigned()) {
                    out.row_count = spec.at("num_chunks").get<std::uint32_t>();
                }
            } catch (...) {}
        }
        auto lower = [](std::string s) {
            for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            return s;
        };
        const bool lora_supported =
            (out.kind == "lora_v1") && lora_has_supported_target && !lora_has_unsupported_target;
        const bool kb_supported = (out.kind == "kb_cartridge_v1") && kb_has_manifest;
        const bool any_arch =
            (out.kind == "kb_cartridge_v1") || lower(out.architecture) == "any";
        out.supported = (out.kind == "subspace_v1" || out.kind == "ple_engram_v1" ||
                         lora_supported || kb_supported);
        if (!any_arch && !active_artifact_id.empty() && !out.base_artifact_id.empty() &&
            lower(out.base_artifact_id) != lower(active_artifact_id)) {
            out.compatible = false;
            out.reason     = "built for a different base artifact";
        } else if (!out.supported) {
            out.compatible = true;
            out.reason     = out.kind == "lora_v1"
                                 ? "lora_v1 overlay uses unsupported tensor targets"
                                 : (out.kind == "kb_cartridge_v1"
                                        ? "kb_cartridge_v1 missing kb.manifest_json tensor"
                                        : "unsupported overlay kind '" + out.kind + "'");
        } else {
            out.compatible = true;
        }
    } catch (const std::exception& ex) {
        out.reason = ex.what();
    }
    return out;
}

inline std::vector<OverlayFileEntry> scan_overlays_dir(const std::string& dir,
                                                       const std::string& active_artifact_id) {
    std::vector<OverlayFileEntry> entries;
    if (dir.empty()) return entries;
    std::error_code ec;
    const std::filesystem::path root(dir);
    if (!std::filesystem::is_directory(root, ec) || ec) return entries;
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(root, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec)) continue;
        if (entry.path().extension() == ".ninfer-overlay") { files.push_back(entry.path()); }
    }
    std::sort(files.begin(), files.end());
    entries.reserve(files.size());
    for (const auto& file : files) {
        entries.push_back(inspect_overlay_file(file, active_artifact_id));
    }
    return entries;
}

// The artifact's public model name (`metadata.name`), or empty when it has none or is not v3.
inline std::string artifact_model_identity(const std::string& path) {
    const auto json = artifact_directory(path);
    if (!json.is_object() || !json.contains("metadata") || !json.at("metadata").is_object()) {
        return {};
    }
    try {
        return json.at("metadata").value("name", std::string{});
    } catch (const std::exception&) { return {}; }
}

// The Text and masked-draft position capacities the artifact's component configs declare
// (`max_position_embeddings`), which the Engine enforces and YaRN extends for Text only.
inline ArtifactPositionLimits artifact_position_limits(const std::string& path) {
    ArtifactPositionLimits out;
    const auto json = artifact_directory(path);
    const auto positions = [&](const char* component) -> std::uint32_t {
        try {
            const auto& config = json.at("components").at(component).at("config");
            const auto value   = config.at("max_position_embeddings").get<std::uint64_t>();
            return value <= 0xffffffffULL ? static_cast<std::uint32_t>(value) : 0;
        } catch (const std::exception&) { return 0; }
    };
    if (!json.is_object()) return out;
    out.has_vision = json.contains("components") && json.at("components").contains("vision");
    out.text  = positions("text");
    out.draft = std::max(positions("dflash2"), positions("dflash"));
    try {
        const auto& config = json.at("components").at("text").at("config");
        const auto& names = config.at("architectures");
        if (names.is_array() && names.size() == 1 && names[0].is_string())
            out.architecture = names[0].get<std::string>();
        if (is_qwen4_architecture(out.architecture)) {
            out.max_concurrency = kMaximumConcurrency;
        } else if (out.architecture == "Qwen3_5ForCausalLM" && !config.contains("num_experts")) {
            const models::qwen3_5::DenseLaneShape shape{
                config.value("hidden_size", 0u), config.value("intermediate_size", 0u),
                config.value("num_attention_heads", 0u), config.value("num_key_value_heads", 0u),
                config.value("head_dim", 0u), config.value("linear_num_key_heads", 0u),
                config.value("linear_key_head_dim", 0u), config.value("linear_num_value_heads", 0u),
                config.value("linear_value_head_dim", 0u), config.value("linear_conv_kernel_dim", 0u)};
            if (shape.supports_extended_batch())
                out.max_concurrency = kCompactQwen3_5MaximumConcurrency;
        }
    } catch (const std::exception&) {}
    return out;
}

// What a model's artifact looks like on disk right now. Availability is checked
// rather than assumed: a catalog entry pointing at a moved or half-copied file
// should say so in the dashboard, not at the next restart when the engine fails
// to come up.
struct ModelAvailability {
    bool available = false;
    std::string reason;       // empty when available
    std::uint64_t size_bytes = 0;
};

// Reads the artifact header, so a file that exists but is a partial copy, the wrong format,
// or a stray rename is caught here instead of costing a failed engine start and a crash-loop
// backoff. A v2 artifact is named as such: the v3 engine cannot load it, and
// tools/upgrade_ninfer_v2_to_v3.py converts it.
inline ModelAvailability check_model_available(const ModelEntry& model) {
    ModelAvailability out;
    if (model.artifact.empty()) {
        out.reason = "no artifact path configured";
        return out;
    }
    std::error_code ec;
    const std::filesystem::path path(model.artifact);
    if (!std::filesystem::exists(path, ec) || ec) {
        out.reason = "artifact not found";
        return out;
    }
    if (!std::filesystem::is_regular_file(path, ec) || ec) {
        out.reason = "artifact path is not a file";
        return out;
    }
    out.size_bytes = static_cast<std::uint64_t>(std::filesystem::file_size(path, ec));
    if (ec) {
        out.size_bytes = 0;
        out.reason     = "artifact size is unreadable";
        return out;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        out.reason = "artifact cannot be opened for reading";
        return out;
    }
    char magic[8] = {};
    in.read(magic, sizeof(magic));
    if (in.gcount() != static_cast<std::streamsize>(sizeof(magic))) {
        out.reason = "artifact is truncated";
        return out;
    }
    if (std::memcmp(magic, kNinferV2Magic, sizeof(magic)) == 0) {
        out.reason = "NInfer v2 artifact; upgrade it to v3 with tools/upgrade_ninfer_v2_to_v3.py";
        return out;
    }
    if (std::memcmp(magic, kNinferV3Magic, sizeof(magic)) != 0) {
        out.reason = "not an NInfer v3 artifact";
        return out;
    }
    out.available = true;
    return out;
}

struct SupervisorConfig {
    EngineSpec engine;
    // Optional catalog. Empty means the engine's own args are the only
    // configuration, which is how every config before this worked and still does.
    std::vector<ModelEntry> models;
    std::string active_model;
    // Static web frontends, each served with an engine API proxy on its own loopback port. The
    // dashboard edits and applies them while the Supervisor runs; a hand edit of the file applies
    // at the next start.
    std::vector<FrontendSpec> frontends;
    // Where this config was loaded from. The dashboard writes edits back here, so
    // it must be the resolved path rather than whatever relative string the CLI
    // was given -- the supervisor's working directory is not the user's.
    std::string source_path;
    // The file's write stamp as of the last load or save by this process. A
    // mismatch at save time means someone edited the file while we held it, and
    // writing our copy would silently revert their change.
    std::int64_t source_stamp = 0;
    std::string host = "127.0.0.1";
    int port         = 8099;
    bool bind_any    = false;
    bool monitor_only = false; // never spawn/stop/restart; HTTP observe only
    std::string logs_dir;
    bool run_at_login = false;
    RestartPolicy restart;
    // Runtime overlays persisted across engine restarts (hot-loaded without restarting when running).
    std::string overlays_dir;
    std::vector<std::string> autoload_overlays; // "id=path" entries
    std::string default_overlay;                // spec string ("" = Stock)
    // Optional automatic VRAM-pressure PLE eviction policy.
    VramAutoPlePolicy vram_policy;
    // Optional co-resident sidecar processes (e.g. embedding server). Omitted from JSON when empty.
    std::vector<SidecarSpec> sidecars;
};

inline SupervisorConfig make_sidecar_supervisor_config(const SupervisorConfig& parent,
                                                       const SidecarSpec& spec) {
    SupervisorConfig child_cfg;
    child_cfg.engine.executable   = spec.executable;
    child_cfg.engine.args         = spec.args;
    child_cfg.engine.workdir      = spec.workdir;
    child_cfg.engine.engine_host  = spec.engine_host;
    child_cfg.engine.engine_port  = spec.engine_port;
    child_cfg.engine.api_key_file = spec.api_key_file;
    child_cfg.engine.device       = parent.engine.device;
    child_cfg.engine.gpu_vendor   = parent.engine.gpu_vendor;
    child_cfg.engine.unmanaged    = parent.monitor_only || !spec.enabled;
    child_cfg.monitor_only        = parent.monitor_only;
    child_cfg.logs_dir            = parent.logs_dir;
    child_cfg.restart             = parent.restart;
    return child_cfg;
}

// Synchronizes `--overlay` and `--default-overlay` flags in engine launch args so restarts
// restore the exact overlays and default selected in the dashboard.
inline void sync_overlay_engine_args(std::vector<std::string>& args, const SupervisorConfig& cfg) {
    args = product::remove_serve_argument(std::move(args), "server.overlays");
    args = product::remove_serve_argument(std::move(args), "server.default_overlay");
    for (const auto& entry : cfg.autoload_overlays) {
        if (entry.empty()) continue;
        args.push_back("--overlay");
        args.push_back(entry);
    }
    if (!cfg.default_overlay.empty()) {
        args.push_back("--default-overlay");
        args.push_back(cfg.default_overlay);
    }
}

inline bool manages_engine_process(const SupervisorConfig& cfg) noexcept {
    return !cfg.monitor_only && !cfg.engine.unmanaged;
}

inline std::string read_file_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read " + path); }
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

inline std::string read_api_key(const std::string& path) {
    if (path.empty()) { return {}; }
    std::string raw = read_file_text(path);
    while (!raw.empty() && (raw.back() == '\n' || raw.back() == '\r' || raw.back() == ' ' ||
                            raw.back() == '\t')) {
        raw.pop_back();
    }
    return raw;
}

// Serializes a config back to the on-disk shape. Round-trips the fields the loader
// reads and nothing else, so a hand-written file keeps its meaning after an edit
// made through the dashboard.
//
// The API key is not here and never will be: it lives in the file named by
// api_key_file, and the supervisor only ever reads that file to talk to the engine.
inline nlohmann::json config_to_json(const SupervisorConfig& cfg) {
    nlohmann::json engine = {
        {"executable", cfg.engine.executable},
        {"args", cfg.engine.args},
        {"workdir", cfg.engine.workdir},
        {"api_key_file", cfg.engine.api_key_file},
        {"engine_host", cfg.engine.engine_host},
        {"engine_port", cfg.engine.engine_port},
        {"request_log", cfg.engine.request_log},
        {"device", cfg.engine.device},
        {"unmanaged", cfg.engine.unmanaged},
        {"auto_start", cfg.engine.auto_start},
    };
    if (!cfg.engine.gpu_vendor.empty()) { engine["gpu_vendor"] = cfg.engine.gpu_vendor; }
    nlohmann::json supervisor = {
        {"host", cfg.host},
        {"port", cfg.port},
        {"bind_any", cfg.bind_any},
        {"monitor_only", cfg.monitor_only},
        {"logs_dir", cfg.logs_dir},
        {"run_at_login", cfg.run_at_login},
        {"restart",
         {{"max_backoff_s", cfg.restart.max_backoff_s},
          {"crash_loop_window_s", cfg.restart.crash_loop_window_s},
          {"crash_loop_max", cfg.restart.crash_loop_max},
          {"health_fail_threshold", cfg.restart.health_fail_threshold}}},
    };
    nlohmann::json out = {{"engine", engine}, {"supervisor", supervisor}};
    // Only written when present, so a config that never used a catalog is not
    // rewritten with empty keys the operator did not ask for.
    if (!cfg.models.empty()) {
        nlohmann::json models = nlohmann::json::array();
        for (const auto& m : cfg.models) {
            models.push_back({{"id", m.id}, {"artifact", m.artifact}, {"args", m.args},
                              {"name", m.name}, {"description", m.description}});
        }
        out["models"] = models;
        if (!cfg.active_model.empty()) { out["active_model"] = cfg.active_model; }
    }
    if (!cfg.frontends.empty()) { out["frontends"] = frontends_to_json(cfg.frontends); }
    if (!cfg.overlays_dir.empty() || !cfg.autoload_overlays.empty() ||
        !cfg.default_overlay.empty()) {
        out["overlays"] = {{"overlays_dir", cfg.overlays_dir},
                           {"autoload_overlays", cfg.autoload_overlays},
                           {"default_overlay", cfg.default_overlay}};
    }
    if (cfg.vram_policy.enabled || cfg.vram_policy.release_debounce_s != 5 ||
        cfg.vram_policy.reclaim_cooldown_s != 60 || cfg.vram_policy.reclaim_margin_gib != 2.0) {
        out["vram_policy"] = {{"auto_ple_eviction", cfg.vram_policy.enabled},
                              {"release_debounce_s", cfg.vram_policy.release_debounce_s},
                              {"reclaim_cooldown_s", cfg.vram_policy.reclaim_cooldown_s},
                              {"reclaim_margin_gib", cfg.vram_policy.reclaim_margin_gib}};
    }
    // Omitted when empty so existing single-engine configs are never rewritten with empty keys.
    if (!cfg.sidecars.empty()) {
        nlohmann::json sidecars = nlohmann::json::array();
        for (const auto& sc : cfg.sidecars) {
            sidecars.push_back({{"id", sc.id},
                                {"name", sc.name},
                                {"executable", sc.executable},
                                {"args", sc.args},
                                {"workdir", sc.workdir},
                                {"engine_host", sc.engine_host},
                                {"engine_port", sc.engine_port},
                                {"api_key_file", sc.api_key_file},
                                {"enabled", sc.enabled},
                                {"auto_start", sc.auto_start}});
        }
        out["sidecars"] = std::move(sidecars);
    }
    return out;
}

// The full command line for a catalog entry: the artifact first, because the
// engine takes it positionally, then that model's own flags.
inline std::vector<std::string> model_engine_args(const ModelEntry& model) {
    std::vector<std::string> args;
    args.reserve(model.args.size() + 1);
    args.push_back(model.artifact);
    args.insert(args.end(), model.args.begin(), model.args.end());
    return args;
}

inline const ModelEntry* find_model(const SupervisorConfig& cfg, const std::string& id) {
    for (const auto& m : cfg.models) {
        if (m.id == id) { return &m; }
    }
    return nullptr;
}

// When the config file was last written, as far as this process knows. Used to
// notice that somebody edited it underneath us.
inline std::int64_t config_file_stamp(const std::string& path) {
    if (path.empty()) { return 0; }
    std::error_code ec;
    const auto t = std::filesystem::last_write_time(path, ec);
    if (ec) { return 0; }
    return static_cast<std::int64_t>(t.time_since_epoch().count());
}

// Write to a sibling temp file, then rename over the original. A half-written
// config is a supervisor that will not start at the next login, and the edit that
// produces it is made from a browser where a refresh mid-write is normal.
//
// `expected_stamp` guards against clobbering an external edit. The supervisor
// holds the config in memory from startup and writes that copy back on every
// save, so a file edited while it runs is silently reverted at the next save --
// which is exactly what happened while building the model catalog: a corrected
// model entry was overwritten by the running supervisor's stale copy, and the
// resulting failures looked like bad flags rather than a lost edit. Pass 0 to
// skip the check.
inline void save_config_json(const std::string& path, const SupervisorConfig& cfg,
                             std::int64_t expected_stamp = 0) {
    if (path.empty()) { throw std::runtime_error("no config path to write to"); }
    if (expected_stamp != 0) {
        const std::int64_t actual = config_file_stamp(path);
        if (actual != 0 && actual != expected_stamp) {
            throw std::runtime_error(
                "config file changed on disk since it was loaded; refusing to overwrite it. "
                "Restart the supervisor to pick the edit up, or undo the external change.");
        }
    }
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) { throw std::runtime_error("cannot write " + tmp); }
        out << config_to_json(cfg).dump(2) << "\n";
        if (!out) { throw std::runtime_error("cannot write " + tmp); }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        throw std::runtime_error("cannot replace " + path);
    }
}

// Applied to the launch line and every catalog entry, which become the launch line on a switch.
inline std::vector<std::string> migrate_retired_flags(SupervisorConfig& cfg) {
    auto changes = migrate_retired_engine_flags(cfg.engine.args);
    for (auto& model : cfg.models) {
        for (const auto& change : migrate_retired_engine_flags(model.args)) {
            changes.push_back(model.id + ": " + change);
        }
    }
    return changes;
}

// The first backup is the one that matters: it holds the settings as the older release wrote them.
inline void persist_migrated_config(SupervisorConfig& cfg) {
    const std::filesystem::path source(cfg.source_path);
    std::filesystem::path backup = source;
    backup += ".pre-migration";
    std::filesystem::copy_file(source, backup, std::filesystem::copy_options::skip_existing);
    save_config_json(cfg.source_path, cfg, cfg.source_stamp);
    cfg.source_stamp = config_file_stamp(cfg.source_path);
}

// Same as read_api_key but never throws: used on presentation paths where a
// missing or unreadable key file is a fact to report, not an error to raise.
inline std::string read_api_key_quiet(const std::string& path) noexcept {
    try {
        return read_api_key(path);
    } catch (...) {
        return {};
    }
}

inline SupervisorConfig load_config_json(const std::string& json_text,
                                         bool monitor_only_cli = false) {
    const auto body = nlohmann::json::parse(json_text);
    SupervisorConfig cfg;
    if (body.contains("engine") && body.at("engine").is_object()) {
        const auto& e = body.at("engine");
        cfg.engine.executable   = e.value("executable", "");
        cfg.engine.workdir      = e.value("workdir", "");
        cfg.engine.api_key_file = e.value("api_key_file", "");
        cfg.engine.engine_host  = e.value("engine_host", "127.0.0.1");
        cfg.engine.engine_port  = e.value("engine_port", 8010);
        cfg.engine.request_log  = e.value("request_log", "");
        cfg.engine.device       = e.value("device", 0);
        const std::string raw_vendor = e.value("gpu_vendor", "");
        if (!parse_gpu_vendor_filter(raw_vendor).has_value()) {
            throw std::invalid_argument(
                "engine.gpu_vendor must be one of '', 'auto', 'nvidia', or 'intel'");
        }
        cfg.engine.gpu_vendor   = normalize_gpu_vendor(raw_vendor);
        cfg.engine.unmanaged    = e.value("unmanaged", false);
        cfg.engine.auto_start   = e.value("auto_start", true);
        if (e.contains("args") && e.at("args").is_array()) {
            for (const auto& a : e.at("args")) {
                if (a.is_string()) { cfg.engine.args.push_back(a.get<std::string>()); }
            }
        }
    }
    if (body.contains("models") && body.at("models").is_array()) {
        for (const auto& m : body.at("models")) {
            if (!m.is_object()) { continue; }
            ModelEntry entry;
            entry.id       = m.value("id", "");
            entry.artifact = m.value("artifact", "");
            entry.name = m.value("name", "");
            entry.description = m.value("description", "");
            if (m.contains("args") && m.at("args").is_array()) {
                for (const auto& a : m.at("args")) {
                    if (a.is_string()) { entry.args.push_back(a.get<std::string>()); }
                }
            }
            // An entry with no id cannot be selected, and one with no artifact
            // cannot be launched. Dropping them keeps the catalog honest rather
            // than surfacing entries that can never work.
            if (!entry.id.empty() && !entry.artifact.empty()) {
                cfg.models.push_back(std::move(entry));
            }
        }
    }
    cfg.active_model = body.value("active_model", "");
    if (body.contains("overlays") && body.at("overlays").is_object()) {
        const auto& ov   = body.at("overlays");
        cfg.overlays_dir = ov.value("overlays_dir", "");
        cfg.default_overlay = ov.value("default_overlay", "");
        if (ov.contains("autoload_overlays") && ov.at("autoload_overlays").is_array()) {
            for (const auto& a : ov.at("autoload_overlays")) {
                if (a.is_string() && !a.get_ref<const std::string&>().empty()) {
                    cfg.autoload_overlays.push_back(a.get<std::string>());
                }
            }
        }
    }
    if (body.contains("vram_policy") && body.at("vram_policy").is_object()) {
        const auto& vp = body.at("vram_policy");
        cfg.vram_policy.enabled = vp.value("auto_ple_eviction", false);
        cfg.vram_policy.release_debounce_s =
            std::max(1, vp.value("release_debounce_s", 5));
        cfg.vram_policy.reclaim_cooldown_s =
            std::max(1, vp.value("reclaim_cooldown_s", 60));
        cfg.vram_policy.reclaim_margin_gib =
            std::max(0.0, vp.value("reclaim_margin_gib", 2.0));
    }
    if (body.contains("frontends")) { cfg.frontends = parse_frontends(body.at("frontends")); }
    if (body.contains("sidecars")) {
        if (!body.at("sidecars").is_array()) {
            throw std::invalid_argument("sidecars must be an array");
        }
        for (const auto& item : body.at("sidecars")) {
            if (!item.is_object()) {
                throw std::invalid_argument("each sidecar entry must be a JSON object");
            }
            SidecarSpec sc;
            sc.id           = item.value("id", "");
            sc.name         = item.value("name", "");
            sc.executable   = item.value("executable", "");
            sc.workdir      = item.value("workdir", "");
            sc.engine_host  = item.value("engine_host", "127.0.0.1");
            sc.engine_port  = item.value("engine_port", 8011);
            sc.api_key_file = item.value("api_key_file", "");
            sc.enabled      = item.value("enabled", true);
            sc.auto_start   = item.value("auto_start", true);
            if (item.contains("args")) {
                if (!item.at("args").is_array()) {
                    throw std::invalid_argument("sidecar '" + sc.id + "' args must be an array");
                }
                for (const auto& a : item.at("args")) {
                    if (a.is_string()) { sc.args.push_back(a.get<std::string>()); }
                }
            }
            cfg.sidecars.push_back(std::move(sc));
        }
    }
    if (body.contains("supervisor") && body.at("supervisor").is_object()) {
        const auto& s = body.at("supervisor");
        cfg.host         = s.value("host", "127.0.0.1");
        cfg.port         = s.value("port", 8099);
        cfg.bind_any      = s.value("bind_any", false);
        cfg.monitor_only  = s.value("monitor_only", false) || monitor_only_cli;
        cfg.logs_dir      = s.value("logs_dir", "");
        cfg.run_at_login = s.value("run_at_login", false);
        if (s.contains("restart") && s.at("restart").is_object()) {
            const auto& r = s.at("restart");
            cfg.restart.max_backoff_s         = r.value("max_backoff_s", 60);
            cfg.restart.crash_loop_window_s   = r.value("crash_loop_window_s", 60);
            cfg.restart.crash_loop_max        = r.value("crash_loop_max", 5);
            cfg.restart.health_fail_threshold = r.value("health_fail_threshold", 3);
        }
    }
    if (monitor_only_cli) { cfg.monitor_only = true; }
    if (manages_engine_process(cfg) && cfg.engine.executable.empty()) {
        throw std::invalid_argument(
            "engine.executable is required unless monitor_only or engine.unmanaged");
    }
    if (!cfg.bind_any && !is_loopback_host(cfg.host)) {
        throw std::invalid_argument(
            "supervisor host must be loopback unless bind_any is true");
    }
    validate_frontends(cfg.frontends, cfg.port, cfg.engine.engine_port);
    validate_sidecars(cfg.sidecars, cfg.port, cfg.engine.engine_port, cfg.frontends,
                      cfg.monitor_only);
    return cfg;
}

} // namespace ninfer::supervisor
