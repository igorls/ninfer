#include "models/qwen4_exp/overlays.h"

#include "core/transfer.h"
#include "models/common/frontend/digest.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <utility>

namespace ninfer::models::qwen4_exp {
namespace {

constexpr std::uint64_t kMaxOverlayFileBytes   = 512ULL << 20;
constexpr std::uint64_t kMaxOverlayHeaderBytes = 16ULL << 20;
constexpr std::size_t kPleNf4RowBytes          = 72;
constexpr std::size_t kMaxPleEngramRows        = 1048576;
constexpr std::size_t kDeviceAlign             = 256;

std::size_t align_up(std::size_t value, std::size_t alignment) noexcept {
    return (value + alignment - 1U) & ~(alignment - 1U);
}

bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        char ca = a[i];
        char cb = b[i];
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return true;
}

bool is_all_zero(const artifact::ArtifactId& id) noexcept {
    for (const auto b : id) {
        if (std::to_integer<std::uint8_t>(b) != 0U) return false;
    }
    return true;
}

std::uint64_t read_u64_le(const std::uint8_t* p) noexcept {
    std::uint64_t v = 0;
    for (unsigned i = 0; i < 8; ++i) v |= std::uint64_t(p[i]) << (8U * i);
    return v;
}

std::uint32_t read_u32_le(const std::uint8_t* p) noexcept {
    std::uint32_t v = 0;
    for (unsigned i = 0; i < 4; ++i) v |= std::uint32_t(p[i]) << (8U * i);
    return v;
}

std::uint16_t read_u16_le(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(std::uint16_t(p[0]) | (std::uint16_t(p[1]) << 8U));
}

float read_f32_le(const std::uint8_t* p) noexcept {
    const std::uint32_t bits = read_u32_le(p);
    float out                = 0.0F;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

float read_bf16_le(const std::uint8_t* p) noexcept {
    const std::uint32_t bits = static_cast<std::uint32_t>(read_u16_le(p)) << 16U;
    float out                = 0.0F;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

ops::LoraActivation parse_lora_activation(std::string_view name) {
    if (name.empty() || ascii_iequals(name, "none")) return ops::LoraActivation::None;
    if (ascii_iequals(name, "relu")) return ops::LoraActivation::Relu;
    if (ascii_iequals(name, "silu")) return ops::LoraActivation::Silu;
    throw OverlayError(OverlayErrorKind::InvalidArgument,
                       "unsupported lora_v1 activation '" + std::string(name) +
                           "', expected 'none', 'relu', or 'silu'");
}

bool is_supported_lora_suffix(std::string_view suffix) noexcept {
    return suffix == "attn_in_out.lora_A" || suffix == "attn_in_out.lora_B" ||
           suffix == "attn_in_out.lora_bias" || suffix == "mlp_in_out.lora_A" ||
           suffix == "mlp_in_out.lora_B" || suffix == "mlp_in_out.lora_bias" ||
           suffix == "attn_out.lora_A" || suffix == "attn_out.lora_B" ||
           suffix == "attn_out.lora_bias" || suffix == "attn_out.row_norm_scale" ||
           suffix == "shared_mlp_down.lora_A" || suffix == "shared_mlp_down.lora_B" ||
           suffix == "shared_mlp_down.lora_bias" || suffix == "shared_mlp_down.row_norm_scale" ||
           suffix == "routed_mlp_down.expert_indices" || suffix == "routed_mlp_down.lora_A" ||
           suffix == "routed_mlp_down.lora_B_shared";
}

std::size_t safetensors_dtype_size(std::string_view dtype) noexcept {
    if (dtype == "F32" || dtype == "U32" || dtype == "I32") return 4;
    if (dtype == "F64" || dtype == "U64" || dtype == "I64") return 8;
    if (dtype == "BF16" || dtype == "F16" || dtype == "U16" || dtype == "I16") return 2;
    if (dtype == "U8" || dtype == "I8" || dtype == "BOOL") return 1;
    return 0;
}

struct TensorSlice {
    std::string dtype;
    std::vector<std::uint64_t> shape;
    const std::uint8_t* data = nullptr;
    std::size_t bytes        = 0;
};

float read_float_elem(const TensorSlice& slice, std::size_t index) noexcept {
    if (slice.dtype == "BF16") return read_bf16_le(slice.data + index * 2U);
    return read_f32_le(slice.data + index * 4U);
}

bool parse_layer_tensor_name(std::string_view name, std::uint32_t& layer_out,
                             std::string_view& suffix_out) noexcept {
    constexpr std::string_view kPrefix = "layers.";
    if (!name.starts_with(kPrefix)) return false;
    name.remove_prefix(kPrefix.size());
    const std::size_t dot = name.find('.');
    if (dot == std::string_view::npos || dot == 0 || dot + 1 >= name.size()) return false;
    std::uint64_t val = 0;
    for (std::size_t i = 0; i < dot; ++i) {
        const char c = name[i];
        if (c < '0' || c > '9') return false;
        val = val * 10ULL + static_cast<std::uint64_t>(c - '0');
        if (val > 10000ULL) return false;
    }
    layer_out  = static_cast<std::uint32_t>(val);
    suffix_out = name.substr(dot + 1);
    return true;
}

void read_f32_vector(const TensorSlice& slice, std::string_view name, std::size_t expected_len,
                     std::vector<float>& out) {
    if (slice.dtype != "F32") {
        throw OverlayError(OverlayErrorKind::InvalidArgument,
                           "tensor '" + std::string(name) + "' must have dtype F32, got " +
                               slice.dtype);
    }
    if (slice.bytes != expected_len * sizeof(float)) {
        throw OverlayError(OverlayErrorKind::InvalidArgument,
                           "tensor '" + std::string(name) + "' byte size mismatch");
    }
    out.resize(expected_len);
    for (std::size_t i = 0; i < expected_len; ++i) {
        const float v = read_f32_le(slice.data + i * sizeof(float));
        if (!std::isfinite(v)) {
            throw OverlayError(OverlayErrorKind::InvalidArgument,
                               "tensor '" + std::string(name) + "' contains non-finite float");
        }
        out[i] = v;
    }
}

bool any_nonzero(std::span<const float> values) noexcept {
    for (const float v : values) {
        if (v != 0.0F) return true;
    }
    return false;
}

} // namespace

std::string format_artifact_id_hex(const artifact::ArtifactId& id) {
    if (is_all_zero(id)) return {};
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(id.size() * 2U);
    for (const auto b : id) {
        const auto v = std::to_integer<std::uint8_t>(b);
        out.push_back(kHex[(v >> 4U) & 0xFU]);
        out.push_back(kHex[v & 0xFU]);
    }
    return out;
}

void validate_overlay_id(std::string_view id) {
    if (id.empty() || id.size() > 128U) {
        throw OverlayError(OverlayErrorKind::InvalidArgument,
                           "overlay id must be 1 to 128 characters");
    }
    if (ascii_iequals(id, "stock") || ascii_iequals(id, "none")) {
        throw OverlayError(OverlayErrorKind::InvalidArgument,
                           "overlay id '" + std::string(id) + "' is reserved");
    }
    for (const char c : id) {
        const unsigned char u = static_cast<unsigned char>(c);
        const bool ok         = (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') ||
                        (u >= '0' && u <= '9') || c == '-' || c == '_' || c == '.';
        if (!ok) {
            throw OverlayError(
                OverlayErrorKind::InvalidArgument,
                "overlay id may contain only ASCII letters, digits, '-', '_', and '.'");
        }
    }
}

ParsedOverlayFile parse_overlay_file(const std::string& path, std::uint32_t expected_hidden_size,
                                     std::uint32_t expected_num_layers,
                                     std::uint32_t expected_num_experts,
                                     std::string_view expected_artifact_id_hex) {
    if (path.empty()) {
        throw OverlayError(OverlayErrorKind::InvalidArgument, "overlay path must be non-empty");
    }
    std::error_code ec;
    const std::filesystem::path fs_path(path);
    if (!std::filesystem::exists(fs_path, ec) || ec) {
        throw OverlayError(OverlayErrorKind::NotFound, "overlay file not found: " + path);
    }
    if (!std::filesystem::is_regular_file(fs_path, ec) || ec) {
        throw OverlayError(OverlayErrorKind::InvalidArgument,
                           "overlay path is not a regular file: " + path);
    }
    const std::uint64_t file_size = static_cast<std::uint64_t>(std::filesystem::file_size(fs_path, ec));
    if (ec || file_size < 16ULL || file_size > kMaxOverlayFileBytes) {
        throw OverlayError(OverlayErrorKind::InvalidArgument,
                           "overlay file size is invalid or exceeds 512 MiB limit: " + path);
    }

    std::vector<std::uint8_t> raw(static_cast<std::size_t>(file_size));
    {
        std::ifstream in(fs_path, std::ios::binary);
        if (!in) {
            throw OverlayError(OverlayErrorKind::InvalidArgument,
                               "failed opening overlay file: " + path);
        }
        in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        if (!in || static_cast<std::size_t>(in.gcount()) != raw.size()) {
            throw OverlayError(OverlayErrorKind::InvalidArgument,
                               "failed reading overlay file: " + path);
        }
    }

    const std::uint64_t header_len = read_u64_le(raw.data());
    if (header_len == 0 || header_len > kMaxOverlayHeaderBytes || 8ULL + header_len > file_size) {
        throw OverlayError(OverlayErrorKind::InvalidArgument,
                           "invalid safetensors header length in overlay file");
    }

    nlohmann::json header;
    try {
        header = nlohmann::json::parse(raw.data() + 8, raw.data() + 8 + header_len);
    } catch (const std::exception& ex) {
        throw OverlayError(OverlayErrorKind::InvalidArgument,
                           std::string("invalid safetensors JSON header: ") + ex.what());
    }
    if (!header.is_object() || !header.contains("__metadata__") ||
        !header.at("__metadata__").is_object()) {
        throw OverlayError(OverlayErrorKind::InvalidArgument,
                           "overlay safetensors missing __metadata__ object");
    }

    const auto& meta = header.at("__metadata__");
    const auto meta_str = [&](const char* key) -> std::string {
        if (!meta.contains(key)) return {};
        if (meta.at(key).is_string()) return meta.at(key).get<std::string>();
        return {};
    };

    const std::string format = meta_str("format");
    if (format != "ninfer_overlay_v1") {
        throw OverlayError(OverlayErrorKind::InvalidArgument,
                           "unsupported overlay format '" + format +
                               "', expected 'ninfer_overlay_v1'");
    }

    ParsedOverlayFile out;
    out.path             = path;
    out.file_bytes       = file_size;
    out.sha256_bytes     = frontend::sha256(raw);
    out.sha256_hex       = frontend::sha256_hex(out.sha256_bytes);
    out.name             = meta_str("name");
    if (out.name.empty()) out.name = fs_path.stem().string();
    out.architecture     = meta_str("architecture");
    out.base_model       = meta_str("base_model");
    out.base_artifact_id = meta_str("base_artifact_id");

    const std::string kind_str = meta_str("kind");
    if (kind_str == "subspace_v1") {
        out.kind = OverlayKind::SubspaceV1;
    } else if (kind_str == "ple_engram_v1") {
        out.kind = OverlayKind::PleEngramV1;
    } else if (kind_str == "lora_v1") {
        out.kind = OverlayKind::LoraV1;
    } else {
        throw OverlayError(OverlayErrorKind::InvalidArgument,
                           "unknown overlay kind '" + kind_str + "'");
    }

    if (!out.architecture.empty() && !ascii_iequals(out.architecture, "qwen4_moe") &&
        !ascii_iequals(out.architecture, "Qwen4ExpForCausalLM")) {
        throw OverlayError(OverlayErrorKind::InvalidArgument,
                           "overlay architecture '" + out.architecture +
                               "' is incompatible with Qwen4ExpForCausalLM");
    }

    if (!out.base_artifact_id.empty() && !expected_artifact_id_hex.empty() &&
        !ascii_iequals(out.base_artifact_id, expected_artifact_id_hex)) {
        throw OverlayError(OverlayErrorKind::InvalidArgument,
                           "overlay base_artifact_id '" + out.base_artifact_id +
                               "' does not match loaded model artifact_id '" +
                               std::string(expected_artifact_id_hex) + "'");
    }

    const std::string default_scale_str = meta_str("default_scale");
    if (!default_scale_str.empty()) {
        try {
            std::size_t pos   = 0;
            const float value = std::stof(default_scale_str, &pos);
            if (pos != default_scale_str.size() || !std::isfinite(value)) {
                throw std::invalid_argument("non-finite default_scale");
            }
            out.default_scale = value;
        } catch (const std::exception&) {
            throw OverlayError(OverlayErrorKind::InvalidArgument,
                               "invalid default_scale metadata: '" + default_scale_str + "'");
        }
    }

    const std::uint8_t* payload_base = raw.data() + 8ULL + header_len;
    const std::uint64_t payload_size = file_size - (8ULL + header_len);

    std::map<std::string, TensorSlice> tensors;
    for (const auto& [name, entry] : header.items()) {
        if (name == "__metadata__") continue;
        if (!entry.is_object() || !entry.contains("dtype") || !entry.contains("shape") ||
            !entry.contains("data_offsets")) {
            throw OverlayError(OverlayErrorKind::InvalidArgument,
                               "malformed tensor header for '" + name + "'");
        }
        const std::string dtype   = entry.at("dtype").get<std::string>();
        const std::size_t elem_sz = safetensors_dtype_size(dtype);
        if (elem_sz == 0) {
            throw OverlayError(OverlayErrorKind::InvalidArgument,
                               "unsupported tensor dtype '" + dtype + "' for '" + name + "'");
        }
        const auto& shape_json = entry.at("shape");
        const auto& offs_json  = entry.at("data_offsets");
        if (!shape_json.is_array() || !offs_json.is_array() || offs_json.size() != 2) {
            throw OverlayError(OverlayErrorKind::InvalidArgument,
                               "invalid shape or data_offsets for '" + name + "'");
        }
        TensorSlice slice;
        slice.dtype = dtype;
        std::uint64_t elems = 1;
        for (const auto& d : shape_json) {
            if (!d.is_number_unsigned() && !(d.is_number_integer() && d.get<std::int64_t>() >= 0)) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "negative or non-integer shape dimension for '" + name + "'");
            }
            const std::uint64_t dim = d.get<std::uint64_t>();
            slice.shape.push_back(dim);
            if (dim != 0 && elems > std::numeric_limits<std::uint64_t>::max() / dim) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "shape overflow for '" + name + "'");
            }
            elems *= dim;
        }
        const std::uint64_t begin = offs_json[0].get<std::uint64_t>();
        const std::uint64_t end   = offs_json[1].get<std::uint64_t>();
        if (begin > end || end > payload_size) {
            throw OverlayError(OverlayErrorKind::InvalidArgument,
                               "data_offsets out of bounds for '" + name + "'");
        }
        const std::uint64_t expected_bytes = elems * static_cast<std::uint64_t>(elem_sz);
        if (end - begin != expected_bytes) {
            throw OverlayError(OverlayErrorKind::InvalidArgument,
                               "tensor byte length does not match dtype*shape for '" + name + "'");
        }
        slice.data  = payload_base + begin;
        slice.bytes = static_cast<std::size_t>(end - begin);
        tensors.emplace(name, std::move(slice));
    }

    if (out.kind == OverlayKind::SubspaceV1) {
        if (expected_num_layers > ops::kMaxSubspaceLayers) {
            throw OverlayError(OverlayErrorKind::Unsupported,
                               "model layer count exceeds kMaxSubspaceLayers");
        }
        out.hidden_size = expected_hidden_size;
        std::map<std::uint32_t, std::map<std::string, const TensorSlice*>> by_layer;
        for (const auto& [name, slice] : tensors) {
            std::uint32_t layer = 0;
            std::string_view suffix;
            if (!parse_layer_tensor_name(name, layer, suffix)) continue;
            if (layer >= expected_num_layers) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "subspace layer index " + std::to_string(layer) +
                                       " exceeds model layer count " +
                                       std::to_string(expected_num_layers));
            }
            by_layer[layer][std::string(suffix)] = &slice;
        }
        if (by_layer.empty()) {
            throw OverlayError(OverlayErrorKind::InvalidArgument,
                               "subspace_v1 overlay contains no layer tensors");
        }
        for (const auto& [layer, entries] : by_layer) {
            const auto q_it = entries.find("Q");
            if (q_it == entries.end()) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "layers." + std::to_string(layer) + ".Q is missing");
            }
            const auto& q_slice = *q_it->second;
            if (q_slice.dtype != "F32" || q_slice.shape.size() != 2) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "layers." + std::to_string(layer) + ".Q must be F32 [H, r]");
            }
            const std::uint64_t h = q_slice.shape[0];
            const std::uint64_t r = q_slice.shape[1];
            if (h != expected_hidden_size) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "layers." + std::to_string(layer) + ".Q hidden_size " +
                                       std::to_string(h) + " != model hidden_size " +
                                       std::to_string(expected_hidden_size));
            }
            if (r == 0 || r > ops::kMaxSubspaceRank) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "layers." + std::to_string(layer) + ".Q rank " +
                                       std::to_string(r) + " must be in [1, " +
                                       std::to_string(ops::kMaxSubspaceRank) + "]");
            }

            ParsedSubspaceLayer parsed_layer;
            parsed_layer.layer = layer;
            parsed_layer.rank  = static_cast<std::uint32_t>(r);
            parsed_layer.q_cols.resize(static_cast<std::size_t>(r * h));
            // Transpose row-major [H, r] -> column-major [r, H] for coalesced warp loads.
            for (std::uint64_t i = 0; i < h; ++i) {
                for (std::uint64_t k = 0; k < r; ++k) {
                    const float v =
                        read_f32_le(q_slice.data + static_cast<std::size_t>((i * r + k) * 4ULL));
                    if (!std::isfinite(v)) {
                        throw OverlayError(OverlayErrorKind::InvalidArgument,
                                           "layers." + std::to_string(layer) +
                                               ".Q contains non-finite value");
                    }
                    parsed_layer.q_cols[static_cast<std::size_t>(k * h + i)] = v;
                }
            }

            const auto load_w = [&](const char* key, std::vector<float>& dst) {
                const auto it = entries.find(key);
                if (it == entries.end()) {
                    dst.assign(static_cast<std::size_t>(r), 0.0F);
                    return;
                }
                if (it->second->shape.size() != 1 || it->second->shape[0] != r) {
                    throw OverlayError(OverlayErrorKind::InvalidArgument,
                                       "layers." + std::to_string(layer) + "." + key +
                                           " must have shape [rank]");
                }
                read_f32_vector(*it->second, "layers." + std::to_string(layer) + "." + key,
                                static_cast<std::size_t>(r), dst);
            };
            load_w("w_attn", parsed_layer.w_attn);
            load_w("w_shared_mlp", parsed_layer.w_shared_mlp);
            load_w("w_routed_mlp", parsed_layer.w_routed_mlp);

            const auto load_norm = [&](const char* key, std::vector<float>& dst) {
                const auto it = entries.find(key);
                if (it == entries.end()) return;
                if (it->second->shape.size() != 1 || it->second->shape[0] != h) {
                    throw OverlayError(OverlayErrorKind::InvalidArgument,
                                       "layers." + std::to_string(layer) + "." + key +
                                           " must have shape [hidden_size]");
                }
                read_f32_vector(*it->second, "layers." + std::to_string(layer) + "." + key,
                                static_cast<std::size_t>(h), dst);
                out.has_row_norm_scales = true;
            };
            load_norm("attn_row_norm_scale", parsed_layer.attn_row_norm_scale);
            load_norm("shared_mlp_row_norm_scale", parsed_layer.shared_mlp_row_norm_scale);

            if (const auto it = entries.find("routed_expert_mask"); it != entries.end()) {
                if (it->second->dtype != "U8" || it->second->shape.size() != 1 ||
                    it->second->shape[0] != expected_num_experts) {
                    throw OverlayError(OverlayErrorKind::InvalidArgument,
                                       "layers." + std::to_string(layer) +
                                           ".routed_expert_mask must be U8 [num_experts]");
                }
                parsed_layer.routed_expert_mask.assign(it->second->data,
                                                       it->second->data + it->second->bytes);
                out.has_routed_expert_mask = true;
            }

            out.max_rank = std::max(out.max_rank, parsed_layer.rank);
            out.subspace_layers.push_back(std::move(parsed_layer));
        }
    } else if (out.kind == OverlayKind::LoraV1) {
        if (expected_num_layers > ops::kMaxSubspaceLayers) {
            throw OverlayError(OverlayErrorKind::Unsupported,
                               "model layer count exceeds kMaxSubspaceLayers");
        }
        out.hidden_size = expected_hidden_size;

        ops::LoraActivation activation = ops::LoraActivation::None;
        bool norm_input                = false;
        bool has_spec_activation       = false;
        bool has_spec_norm_input       = false;
        const std::string spec_str     = meta_str("spec_json");
        if (!spec_str.empty()) {
            nlohmann::json spec;
            try {
                spec = nlohmann::json::parse(spec_str);
            } catch (const std::exception& ex) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   std::string("invalid lora_v1 spec_json metadata: ") + ex.what());
            }
            if (!spec.is_object()) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "lora_v1 spec_json metadata must be a JSON object");
            }
            if (spec.contains("activation") && !spec.at("activation").is_null()) {
                if (!spec.at("activation").is_string()) {
                    throw OverlayError(OverlayErrorKind::InvalidArgument,
                                       "lora_v1 spec_json.activation must be a string");
                }
                activation          = parse_lora_activation(spec.at("activation").get<std::string>());
                has_spec_activation = true;
            }
            if (spec.contains("norm_input") && !spec.at("norm_input").is_null()) {
                if (!spec.at("norm_input").is_boolean()) {
                    throw OverlayError(OverlayErrorKind::InvalidArgument,
                                       "lora_v1 spec_json.norm_input must be a boolean");
                }
                norm_input          = spec.at("norm_input").get<bool>();
                has_spec_norm_input = true;
            }
            if (spec.contains("moe_layout") && !spec.at("moe_layout").is_null()) {
                if (!spec.at("moe_layout").is_string()) {
                    throw OverlayError(OverlayErrorKind::InvalidArgument,
                                       "lora_v1 spec_json.moe_layout must be a string");
                }
                const auto& layout = spec.at("moe_layout").get_ref<const std::string&>();
                if (!layout.empty() && layout != "shared_b_sparse_experts") {
                    throw OverlayError(OverlayErrorKind::Unsupported,
                                       "unsupported lora_v1 moe_layout '" + layout + "'");
                }
            }
        }
        if (!has_spec_activation) {
            const std::string act_meta = meta_str("activation");
            if (!act_meta.empty()) activation = parse_lora_activation(act_meta);
        }
        if (!has_spec_norm_input) {
            const std::string norm_meta = meta_str("norm_input");
            if (!norm_meta.empty()) {
                if (ascii_iequals(norm_meta, "true") || norm_meta == "1") {
                    norm_input = true;
                } else if (ascii_iequals(norm_meta, "false") || norm_meta == "0") {
                    norm_input = false;
                } else {
                    throw OverlayError(OverlayErrorKind::InvalidArgument,
                                       "invalid lora_v1 norm_input metadata: '" + norm_meta + "'");
                }
            }
        }

        std::map<std::uint32_t, std::map<std::string, const TensorSlice*>> by_layer;
        for (const auto& [name, slice] : tensors) {
            std::uint32_t layer = 0;
            std::string_view suffix;
            if (!parse_layer_tensor_name(name, layer, suffix)) {
                throw OverlayError(OverlayErrorKind::Unsupported,
                                   "lora_v1 overlay contains unsupported tensor '" + name + "'");
            }
            if (!is_supported_lora_suffix(suffix)) {
                throw OverlayError(OverlayErrorKind::Unsupported,
                                   "lora_v1 overlay uses unsupported target '" + name + "'");
            }
            if (layer >= expected_num_layers) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "lora_v1 layer index " + std::to_string(layer) +
                                       " exceeds model layer count " +
                                       std::to_string(expected_num_layers));
            }
            by_layer[layer][std::string(suffix)] = &slice;
        }
        if (by_layer.empty()) {
            throw OverlayError(OverlayErrorKind::InvalidArgument,
                               "lora_v1 overlay contains no layer tensors");
        }

        const auto parse_target = [&](std::uint32_t layer,
                                      const std::map<std::string, const TensorSlice*>& entries,
                                      std::string_view prefix, bool require_hidden_in,
                                      std::uint32_t in_align,
                                      bool allow_row_norm) -> std::optional<ParsedLoraTarget> {
            const std::string k_a    = std::string(prefix) + ".lora_A";
            const std::string k_b    = std::string(prefix) + ".lora_B";
            const std::string k_bias = std::string(prefix) + ".lora_bias";
            const std::string k_norm = std::string(prefix) + ".row_norm_scale";
            const auto a_it          = entries.find(k_a);
            const auto b_it          = entries.find(k_b);
            const auto bias_it       = entries.find(k_bias);
            const auto norm_it       = entries.find(k_norm);
            if (a_it == entries.end() && b_it == entries.end() && bias_it == entries.end() &&
                norm_it == entries.end()) {
                return std::nullopt;
            }
            if (a_it == entries.end() || b_it == entries.end()) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "layers." + std::to_string(layer) + "." + std::string(prefix) +
                                       " requires both lora_A and lora_B");
            }
            if (norm_it != entries.end() && !allow_row_norm) {
                throw OverlayError(OverlayErrorKind::Unsupported,
                                   "layers." + std::to_string(layer) + "." + k_norm +
                                       " is not supported on this target");
            }
            const auto& a_slice = *a_it->second;
            const auto& b_slice = *b_it->second;
            if ((a_slice.dtype != "BF16" && a_slice.dtype != "F32") || a_slice.shape.size() != 2) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "layers." + std::to_string(layer) + "." + k_a +
                                       " must be BF16 or F32 [r, in_dim]");
            }
            if ((b_slice.dtype != "BF16" && b_slice.dtype != "F32") || b_slice.shape.size() != 2) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "layers." + std::to_string(layer) + "." + k_b +
                                       " must be BF16 or F32 [H, r]");
            }
            const std::uint64_t r     = a_slice.shape[0];
            const std::uint64_t in_d  = a_slice.shape[1];
            const std::uint64_t out_d = b_slice.shape[0];
            const std::uint64_t r_b   = b_slice.shape[1];
            if (out_d != expected_hidden_size) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "layers." + std::to_string(layer) + "." + std::string(prefix) +
                                       " out_dim mismatch (expected " +
                                       std::to_string(expected_hidden_size) + ")");
            }
            if (require_hidden_in) {
                if (in_d != expected_hidden_size) {
                    throw OverlayError(OverlayErrorKind::InvalidArgument,
                                       "layers." + std::to_string(layer) + "." +
                                           std::string(prefix) + " in_dim mismatch (expected " +
                                           std::to_string(expected_hidden_size) + ")");
                }
            } else if (in_d == 0 || in_d > 65536ULL || (in_d % in_align) != 0) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "layers." + std::to_string(layer) + "." + std::string(prefix) +
                                       " in_dim " + std::to_string(in_d) +
                                       " is invalid or unaligned");
            }
            if (r == 0 || r > ops::kMaxLoraRank || r != r_b) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "layers." + std::to_string(layer) + "." + std::string(prefix) +
                                       " rank mismatch or outside [1, " +
                                       std::to_string(ops::kMaxLoraRank) + "]");
            }

            ParsedLoraTarget parsed_target;
            parsed_target.in_dim     = static_cast<std::uint32_t>(in_d);
            parsed_target.out_dim    = static_cast<std::uint32_t>(out_d);
            parsed_target.rank       = static_cast<std::uint32_t>(r);
            parsed_target.activation = activation;
            parsed_target.norm_input = norm_input;
            parsed_target.a_rows.resize(static_cast<std::size_t>(r * in_d));
            parsed_target.b_cols.resize(static_cast<std::size_t>(r * out_d));

            for (std::size_t idx = 0; idx < parsed_target.a_rows.size(); ++idx) {
                const float v = read_float_elem(a_slice, idx);
                if (!std::isfinite(v)) {
                    throw OverlayError(OverlayErrorKind::InvalidArgument,
                                       "layers." + std::to_string(layer) + "." + k_a +
                                           " contains non-finite value");
                }
                parsed_target.a_rows[idx] = v;
            }
            // Transpose lora_B from row-major [out_dim, r] to column-major [r, out_dim].
            for (std::uint64_t i = 0; i < out_d; ++i) {
                for (std::uint64_t k = 0; k < r; ++k) {
                    const float v = read_float_elem(b_slice, static_cast<std::size_t>(i * r + k));
                    if (!std::isfinite(v)) {
                        throw OverlayError(OverlayErrorKind::InvalidArgument,
                                           "layers." + std::to_string(layer) + "." + k_b +
                                               " contains non-finite value");
                    }
                    parsed_target.b_cols[static_cast<std::size_t>(k * out_d + i)] = v;
                }
            }

            if (bias_it != entries.end()) {
                const auto& bias_slice = *bias_it->second;
                if ((bias_slice.dtype != "F32" && bias_slice.dtype != "BF16") ||
                    bias_slice.shape.size() != 1 || bias_slice.shape[0] != r) {
                    throw OverlayError(OverlayErrorKind::InvalidArgument,
                                       "layers." + std::to_string(layer) + "." + k_bias +
                                           " must be F32 or BF16 [r]");
                }
                parsed_target.bias.resize(static_cast<std::size_t>(r));
                for (std::size_t k = 0; k < static_cast<std::size_t>(r); ++k) {
                    const float v = read_float_elem(bias_slice, k);
                    if (!std::isfinite(v)) {
                        throw OverlayError(OverlayErrorKind::InvalidArgument,
                                           "layers." + std::to_string(layer) + "." + k_bias +
                                               " contains non-finite value");
                    }
                    parsed_target.bias[k] = v;
                }
            }
            if (norm_it != entries.end()) {
                const auto& norm_slice = *norm_it->second;
                if (norm_slice.shape.size() != 1 || norm_slice.shape[0] != out_d) {
                    throw OverlayError(OverlayErrorKind::InvalidArgument,
                                       "layers." + std::to_string(layer) + "." + k_norm +
                                           " must have shape [hidden_size]");
                }
                read_f32_vector(norm_slice, "layers." + std::to_string(layer) + "." + k_norm,
                                static_cast<std::size_t>(out_d), parsed_target.row_norm_scale);
                out.has_row_norm_scales = true;
            }
            return parsed_target;
        };

        const auto parse_routed =
            [&](std::uint32_t layer,
                const std::map<std::string, const TensorSlice*>& entries)
            -> std::optional<ParsedLoraRoutedMoe> {
            const auto idx_it = entries.find("routed_mlp_down.expert_indices");
            const auto a_it   = entries.find("routed_mlp_down.lora_A");
            const auto b_it   = entries.find("routed_mlp_down.lora_B_shared");
            if (idx_it == entries.end() && a_it == entries.end() && b_it == entries.end()) {
                return std::nullopt;
            }
            if (idx_it == entries.end() || a_it == entries.end() || b_it == entries.end()) {
                throw OverlayError(
                    OverlayErrorKind::InvalidArgument,
                    "layers." + std::to_string(layer) +
                        ".routed_mlp_down requires expert_indices, lora_A, and lora_B_shared");
            }
            if (expected_num_experts == 0 || expected_num_experts > 32767U) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "routed_mlp_down requires valid expert count");
            }
            const auto& idx_slice = *idx_it->second;
            const auto& a_slice   = *a_it->second;
            const auto& b_slice   = *b_it->second;
            if (idx_slice.dtype != "U32" || idx_slice.shape.size() != 1) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "layers." + std::to_string(layer) +
                                       ".routed_mlp_down.expert_indices must be U32 [E_sel]");
            }
            const std::uint64_t e_sel = idx_slice.shape[0];
            if (e_sel == 0 || e_sel > expected_num_experts) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "layers." + std::to_string(layer) +
                                       ".routed_mlp_down.expert_indices count out of range");
            }
            if ((a_slice.dtype != "BF16" && a_slice.dtype != "F32") || a_slice.shape.size() != 3) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "layers." + std::to_string(layer) +
                                       ".routed_mlp_down.lora_A must be BF16 or F32 [E_sel, r, I]");
            }
            if ((b_slice.dtype != "BF16" && b_slice.dtype != "F32") || b_slice.shape.size() != 2) {
                throw OverlayError(
                    OverlayErrorKind::InvalidArgument,
                    "layers." + std::to_string(layer) +
                        ".routed_mlp_down.lora_B_shared must be BF16 or F32 [H, r]");
            }
            const std::uint64_t a_e   = a_slice.shape[0];
            const std::uint64_t r     = a_slice.shape[1];
            const std::uint64_t in_d  = a_slice.shape[2];
            const std::uint64_t out_d = b_slice.shape[0];
            const std::uint64_t r_b   = b_slice.shape[1];
            if (a_e != e_sel || out_d != expected_hidden_size || r == 0 || r > ops::kMaxLoraRank ||
                r != r_b || in_d == 0 || in_d > 65536ULL || (in_d % 2) != 0) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "layers." + std::to_string(layer) +
                                       ".routed_mlp_down shape or rank mismatch");
            }

            ParsedLoraRoutedMoe parsed;
            parsed.in_dim       = static_cast<std::uint32_t>(in_d);
            parsed.out_dim      = static_cast<std::uint32_t>(out_d);
            parsed.rank         = static_cast<std::uint32_t>(r);
            parsed.num_selected = static_cast<std::uint32_t>(e_sel);
            parsed.expert_to_slot.assign(expected_num_experts, static_cast<std::int16_t>(-1));
            for (std::uint64_t slot = 0; slot < e_sel; ++slot) {
                const std::uint32_t eid =
                    read_u32_le(idx_slice.data + static_cast<std::size_t>(slot * 4ULL));
                if (eid >= expected_num_experts) {
                    throw OverlayError(OverlayErrorKind::InvalidArgument,
                                       "layers." + std::to_string(layer) +
                                           ".routed_mlp_down.expert_indices contains expert id " +
                                           std::to_string(eid) + " >= " +
                                           std::to_string(expected_num_experts));
                }
                if (parsed.expert_to_slot[eid] >= 0) {
                    throw OverlayError(OverlayErrorKind::InvalidArgument,
                                       "layers." + std::to_string(layer) +
                                           ".routed_mlp_down.expert_indices contains duplicate id " +
                                           std::to_string(eid));
                }
                parsed.expert_to_slot[eid] = static_cast<std::int16_t>(slot);
            }

            parsed.a_experts.resize(static_cast<std::size_t>(e_sel * r * in_d));
            for (std::size_t idx = 0; idx < parsed.a_experts.size(); ++idx) {
                const float v = read_float_elem(a_slice, idx);
                if (!std::isfinite(v)) {
                    throw OverlayError(OverlayErrorKind::InvalidArgument,
                                       "layers." + std::to_string(layer) +
                                           ".routed_mlp_down.lora_A contains non-finite value");
                }
                parsed.a_experts[idx] = v;
            }
            parsed.b_shared_cols.resize(static_cast<std::size_t>(r * out_d));
            for (std::uint64_t i = 0; i < out_d; ++i) {
                for (std::uint64_t k = 0; k < r; ++k) {
                    const float v = read_float_elem(b_slice, static_cast<std::size_t>(i * r + k));
                    if (!std::isfinite(v)) {
                        throw OverlayError(
                            OverlayErrorKind::InvalidArgument,
                            "layers." + std::to_string(layer) +
                                ".routed_mlp_down.lora_B_shared contains non-finite value");
                    }
                    parsed.b_shared_cols[static_cast<std::size_t>(k * out_d + i)] = v;
                }
            }
            out.has_routed_expert_mask = true;
            return parsed;
        };

        for (const auto& [layer, entries] : by_layer) {
            ParsedLoraLayer parsed_layer;
            parsed_layer.layer = layer;
            parsed_layer.attn_in_out =
                parse_target(layer, entries, "attn_in_out", true, 8U, false);
            parsed_layer.mlp_in_out = parse_target(layer, entries, "mlp_in_out", true, 8U, false);
            parsed_layer.attn_out   = parse_target(layer, entries, "attn_out", false, 8U, true);
            parsed_layer.shared_mlp_down =
                parse_target(layer, entries, "shared_mlp_down", false, 2U, true);
            parsed_layer.routed_mlp_down = parse_routed(layer, entries);
            if (parsed_layer.attn_in_out) {
                out.max_rank = std::max(out.max_rank, parsed_layer.attn_in_out->rank);
            }
            if (parsed_layer.mlp_in_out) {
                out.max_rank = std::max(out.max_rank, parsed_layer.mlp_in_out->rank);
            }
            if (parsed_layer.attn_out) {
                out.max_rank = std::max(out.max_rank, parsed_layer.attn_out->rank);
            }
            if (parsed_layer.shared_mlp_down) {
                out.max_rank = std::max(out.max_rank, parsed_layer.shared_mlp_down->rank);
            }
            if (parsed_layer.routed_mlp_down) {
                out.max_rank = std::max(out.max_rank, parsed_layer.routed_mlp_down->rank);
            }
            out.lora_layers.push_back(std::move(parsed_layer));
        }
    } else if (out.kind == OverlayKind::PleEngramV1) {
        const auto rows_it = tensors.find("ple.global_rows");
        const auto nf4_it  = tensors.find("ple.nf4_rows");
        if (rows_it == tensors.end() || nf4_it == tensors.end()) {
            throw OverlayError(OverlayErrorKind::InvalidArgument,
                               "ple_engram_v1 overlay requires ple.global_rows and ple.nf4_rows");
        }
        const auto& rows_slice = rows_it->second;
        const auto& nf4_slice  = nf4_it->second;
        if ((rows_slice.dtype != "U64" && rows_slice.dtype != "I64") ||
            rows_slice.shape.size() != 1) {
            throw OverlayError(OverlayErrorKind::InvalidArgument,
                               "ple.global_rows must be U64/I64 [N]");
        }
        const std::uint64_t n = rows_slice.shape[0];
        if (n == 0 || n > kMaxPleEngramRows) {
            throw OverlayError(OverlayErrorKind::InvalidArgument,
                               "ple.global_rows count must be in [1, 1048576]");
        }
        if (nf4_slice.dtype != "U8" || nf4_slice.shape.size() != 2 || nf4_slice.shape[0] != n ||
            nf4_slice.shape[1] != kPleNf4RowBytes) {
            throw OverlayError(OverlayErrorKind::InvalidArgument,
                               "ple.nf4_rows must be U8 [N, 72]");
        }

        out.ple_engram.global_rows.resize(static_cast<std::size_t>(n));
        std::set<std::uint64_t> seen;
        for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) {
            const std::uint64_t row_id = read_u64_le(rows_slice.data + i * 8U);
            if (rows_slice.dtype == "I64" && static_cast<std::int64_t>(row_id) < 0) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "ple.global_rows contains negative row id");
            }
            if (row_id >= std::numeric_limits<std::uint32_t>::max()) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "ple.global_rows entry exceeds uint32 domain");
            }
            if (!seen.insert(row_id).second) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "ple.global_rows contains duplicate global_row " +
                                       std::to_string(row_id));
            }
            out.ple_engram.global_rows[i] = row_id;
        }
        out.ple_engram.nf4_rows.assign(nf4_slice.data, nf4_slice.data + nf4_slice.bytes);

        if (const auto shard_it = tensors.find("ple.shard_ids"); shard_it != tensors.end()) {
            const auto& sh = shard_it->second;
            if ((sh.dtype != "U32" && sh.dtype != "U16") || sh.shape.size() != 1 ||
                sh.shape[0] != n) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "ple.shard_ids must be U32/U16 [N]");
            }
            out.ple_engram.shard_ids.resize(static_cast<std::size_t>(n));
            for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) {
                out.ple_engram.shard_ids[i] = (sh.dtype == "U32")
                                                  ? read_u32_le(sh.data + i * 4U)
                                                  : static_cast<std::uint32_t>(
                                                        read_u16_le(sh.data + i * 2U));
            }
        }
    }

    return out;
}

std::array<std::uint64_t, 2>
compute_overlay_signature(std::span<const SignatureComponent> components) {
    std::vector<SignatureComponent> sorted;
    sorted.reserve(components.size());
    for (const auto& c : components) {
        if (c.quantized_scale != 0) sorted.push_back(c);
    }
    if (sorted.empty()) return {0ULL, 0ULL};

    std::sort(sorted.begin(), sorted.end(), [](const SignatureComponent& a, const SignatureComponent& b) {
        if (a.kind != b.kind) return static_cast<std::uint8_t>(a.kind) < static_cast<std::uint8_t>(b.kind);
        if (a.sha256 != b.sha256) return a.sha256 < b.sha256;
        return a.quantized_scale < b.quantized_scale;
    });

    constexpr std::string_view kTag = "ninfer_overlay_sig_v1";
    std::vector<std::uint8_t> buf;
    buf.reserve(kTag.size() + 4 + sorted.size() * 37U);
    buf.insert(buf.end(), kTag.begin(), kTag.end());
    const std::uint32_t count = static_cast<std::uint32_t>(sorted.size());
    for (unsigned i = 0; i < 4; ++i) buf.push_back(static_cast<std::uint8_t>((count >> (8U * i)) & 0xFFU));
    for (const auto& c : sorted) {
        buf.push_back(static_cast<std::uint8_t>(c.kind));
        buf.insert(buf.end(), c.sha256.begin(), c.sha256.end());
        const auto s = static_cast<std::uint32_t>(c.quantized_scale);
        for (unsigned i = 0; i < 4; ++i) buf.push_back(static_cast<std::uint8_t>((s >> (8U * i)) & 0xFFU));
    }

    const auto digest = frontend::sha256(buf);
    std::array<std::uint64_t, 2> sig{read_u64_le(digest.data()), read_u64_le(digest.data() + 8)};
    if (sig[0] == 0ULL && sig[1] == 0ULL) sig[0] = 1ULL;
    return sig;
}

struct OverlayRegistry::State {
    struct MountedEntry {
        OverlaySlotInfo info;
        std::array<std::uint8_t, 32> sha256_bytes{};
        std::unique_ptr<DeviceBuffer> device_storage;
    };

    std::uint32_t hidden_size             = 0;
    std::uint32_t num_layers              = 0;
    std::uint32_t num_experts             = 0;
    std::uint32_t gdn_value_width         = 0;
    std::uint32_t qsa_query_width         = 0;
    std::uint32_t moe_shared_intermediate = 0;
    std::uint32_t moe_routed_intermediate = 0;
    std::vector<MixerKind> layer_mixers;
    Device device;

    mutable std::mutex mutex;
    std::map<std::string, MountedEntry, std::less<>> entries;
    std::array<bool, ops::kMaxOverlaySlots> subspace_used{};
    std::array<bool, ops::kMaxOverlaySlots> lora_used{};
    std::array<bool, ops::kMaxOverlaySlots> engram_used{};
    std::array<ops::SubspaceOverlayDeviceSlot, ops::kMaxOverlaySlots> subspace_host{};
    std::array<ops::LoraOverlayDeviceSlot, ops::kMaxOverlaySlots> lora_host{};
    std::array<ops::PleEngramDeviceSlot, ops::kMaxOverlaySlots> engram_host{};
    DeviceBuffer subspace_dev;
    DeviceBuffer lora_dev;
    DeviceBuffer engram_dev;

    State(const Config& config, DeviceContext& dev)
        : hidden_size(config.text.hidden),
          num_layers(static_cast<std::uint32_t>(config.text.layers.size())),
          num_experts(config.text.moe.experts),
          gdn_value_width(static_cast<std::uint32_t>(config.text.gdn.value_width())),
          qsa_query_width(static_cast<std::uint32_t>(config.text.qsa.query_width())),
          moe_shared_intermediate(config.text.moe.shared_intermediate),
          moe_routed_intermediate(config.text.moe.intermediate), device(dev.device()),
          subspace_dev(dev.device(),
                       sizeof(ops::SubspaceOverlayDeviceSlot) * ops::kMaxOverlaySlots),
          lora_dev(dev.device(), sizeof(ops::LoraOverlayDeviceSlot) * ops::kMaxOverlaySlots),
          engram_dev(dev.device(), sizeof(ops::PleEngramDeviceSlot) * ops::kMaxOverlaySlots) {
        layer_mixers.reserve(config.text.layers.size());
        for (const auto& l : config.text.layers) layer_mixers.push_back(l.mixer);
        CUDA_CHECK(cudaMemsetAsync(subspace_dev.data(), 0, subspace_dev.size(), dev.stream()));
        CUDA_CHECK(cudaMemsetAsync(lora_dev.data(), 0, lora_dev.size(), dev.stream()));
        CUDA_CHECK(cudaMemsetAsync(engram_dev.data(), 0, engram_dev.size(), dev.stream()));
        CUDA_CHECK(cudaStreamSynchronize(dev.stream()));
    }
};

OverlayRegistry::OverlayRegistry(const Config& config, const artifact::ArtifactId& artifact_id,
                                 DeviceContext& device)
    : state_(std::make_shared<State>(config, device)),
      artifact_id_hex_(format_artifact_id_hex(artifact_id)) {}

OverlayRegistry::~OverlayRegistry() = default;

const ops::SubspaceOverlayDeviceSlot* OverlayRegistry::subspace_device_slots() const noexcept {
    return static_cast<const ops::SubspaceOverlayDeviceSlot*>(state_->subspace_dev.data());
}

const ops::LoraOverlayDeviceSlot* OverlayRegistry::lora_device_slots() const noexcept {
    return static_cast<const ops::LoraOverlayDeviceSlot*>(state_->lora_dev.data());
}

const ops::PleEngramDeviceSlot* OverlayRegistry::engram_device_slots() const noexcept {
    return static_cast<const ops::PleEngramDeviceSlot*>(state_->engram_dev.data());
}

OverlaySlotInfo OverlayRegistry::load_overlay(std::string_view id, const std::string& path,
                                              std::span<const ops::Nf4EmbeddingShard> ple_shards,
                                              CudaExecutionView transfer) {
    validate_overlay_id(id);
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->entries.contains(id)) {
            throw OverlayError(OverlayErrorKind::Conflict,
                               "overlay id '" + std::string(id) + "' is already loaded");
        }
    }

    const ParsedOverlayFile parsed = parse_overlay_file(
        path, state_->hidden_size, state_->num_layers, state_->num_experts, artifact_id_hex_);

    if (parsed.kind == OverlayKind::SubspaceV1) {
        std::int32_t slot_idx = -1;
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            for (std::uint32_t i = 0; i < ops::kMaxOverlaySlots; ++i) {
                if (!state_->subspace_used[i]) {
                    slot_idx = static_cast<std::int32_t>(i);
                    break;
                }
            }
        }
        if (slot_idx < 0) {
            throw OverlayError(OverlayErrorKind::Conflict,
                               "subspace_v1 overlay slot capacity (" +
                                   std::to_string(ops::kMaxOverlaySlots) + ") reached");
        }

        // Compute contiguous device payload layout (256-byte aligned per tensor).
        struct LayerOffsets {
            std::size_t q_off      = 0;
            std::size_t attn_d_off = std::numeric_limits<std::size_t>::max();
            std::size_t shrd_d_off = std::numeric_limits<std::size_t>::max();
            std::size_t mask_off   = std::numeric_limits<std::size_t>::max();
        };
        std::vector<LayerOffsets> offsets(parsed.subspace_layers.size());
        std::size_t total_bytes = 0;
        for (std::size_t idx = 0; idx < parsed.subspace_layers.size(); ++idx) {
            const auto& l = parsed.subspace_layers[idx];
            offsets[idx].q_off = total_bytes;
            total_bytes        = align_up(total_bytes + l.q_cols.size() * sizeof(float), kDeviceAlign);
            if (!l.attn_row_norm_scale.empty()) {
                offsets[idx].attn_d_off = total_bytes;
                total_bytes = align_up(total_bytes + l.attn_row_norm_scale.size() * sizeof(float),
                                       kDeviceAlign);
            }
            if (!l.shared_mlp_row_norm_scale.empty()) {
                offsets[idx].shrd_d_off = total_bytes;
                total_bytes =
                    align_up(total_bytes + l.shared_mlp_row_norm_scale.size() * sizeof(float),
                             kDeviceAlign);
            }
            if (!l.routed_expert_mask.empty()) {
                offsets[idx].mask_off = total_bytes;
                total_bytes = align_up(total_bytes + l.routed_expert_mask.size(), kDeviceAlign);
            }
        }

        std::vector<std::uint8_t> staging(total_bytes, 0);
        for (std::size_t idx = 0; idx < parsed.subspace_layers.size(); ++idx) {
            const auto& l   = parsed.subspace_layers[idx];
            const auto& off = offsets[idx];
            std::memcpy(staging.data() + off.q_off, l.q_cols.data(), l.q_cols.size() * sizeof(float));
            if (off.attn_d_off != std::numeric_limits<std::size_t>::max()) {
                std::memcpy(staging.data() + off.attn_d_off, l.attn_row_norm_scale.data(),
                            l.attn_row_norm_scale.size() * sizeof(float));
            }
            if (off.shrd_d_off != std::numeric_limits<std::size_t>::max()) {
                std::memcpy(staging.data() + off.shrd_d_off, l.shared_mlp_row_norm_scale.data(),
                            l.shared_mlp_row_norm_scale.size() * sizeof(float));
            }
            if (off.mask_off != std::numeric_limits<std::size_t>::max()) {
                std::memcpy(staging.data() + off.mask_off, l.routed_expert_mask.data(),
                            l.routed_expert_mask.size());
            }
        }

        auto dev_buf = std::make_unique<DeviceBuffer>(state_->device, total_bytes);
        copy_bytes({dev_buf->data(), total_bytes, state_->device},
                   {staging.data(), total_bytes, Device::cpu()}, transfer);

        ops::SubspaceOverlayDeviceSlot slot{};
        slot.active       = 1;
        slot.hidden_size  = state_->hidden_size;
        slot.num_layers   = state_->num_layers;
        slot.num_experts  = state_->num_experts;
        slot.has_any_mask = parsed.has_routed_expert_mask ? 1U : 0U;
        const auto* base  = static_cast<const std::uint8_t*>(dev_buf->data());
        for (std::size_t idx = 0; idx < parsed.subspace_layers.size(); ++idx) {
            const auto& l   = parsed.subspace_layers[idx];
            const auto& off = offsets[idx];
            auto& d         = slot.layers[l.layer];
            d.q_cols        = reinterpret_cast<const float*>(base + off.q_off);
            if (off.attn_d_off != std::numeric_limits<std::size_t>::max()) {
                d.attn_row_norm_scale = reinterpret_cast<const float*>(base + off.attn_d_off);
            }
            if (off.shrd_d_off != std::numeric_limits<std::size_t>::max()) {
                d.shared_mlp_row_norm_scale = reinterpret_cast<const float*>(base + off.shrd_d_off);
            }
            if (off.mask_off != std::numeric_limits<std::size_t>::max()) {
                d.routed_expert_mask = base + off.mask_off;
                d.has_mask           = 1;
            }
            d.rank = static_cast<std::int32_t>(l.rank);
            std::copy(l.w_attn.begin(), l.w_attn.end(), d.w_attn);
            std::copy(l.w_shared_mlp.begin(), l.w_shared_mlp.end(), d.w_shared_mlp);
            std::copy(l.w_routed_mlp.begin(), l.w_routed_mlp.end(), d.w_routed_mlp);
            d.has_attn   = any_nonzero(l.w_attn) ? 1U : 0U;
            d.has_shared = any_nonzero(l.w_shared_mlp) ? 1U : 0U;
            d.has_routed = any_nonzero(l.w_routed_mlp) ? 1U : 0U;
        }

        OverlaySlotInfo info;
        info.id                     = std::string(id);
        info.kind                   = OverlayKind::SubspaceV1;
        info.name                   = parsed.name;
        info.path                   = parsed.path;
        info.sha256                 = parsed.sha256_hex;
        info.base_artifact_id       = parsed.base_artifact_id;
        info.architecture           = parsed.architecture;
        info.base_model             = parsed.base_model;
        info.default_scale          = parsed.default_scale;
        info.slot_index             = slot_idx;
        info.vram_bytes             = total_bytes;
        info.file_bytes             = parsed.file_bytes;
        info.layer_count            = static_cast<std::uint32_t>(parsed.subspace_layers.size());
        info.max_rank               = parsed.max_rank;
        info.has_row_norm_scales    = parsed.has_row_norm_scales;
        info.has_routed_expert_mask = parsed.has_routed_expert_mask;

        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            state_->subspace_used[slot_idx] = true;
            state_->subspace_host[slot_idx] = slot;
            copy_bytes(
                {static_cast<std::uint8_t*>(state_->subspace_dev.data()) +
                     std::size_t(slot_idx) * sizeof(ops::SubspaceOverlayDeviceSlot),
                 sizeof(ops::SubspaceOverlayDeviceSlot), state_->device},
                {&state_->subspace_host[slot_idx], sizeof(ops::SubspaceOverlayDeviceSlot),
                 Device::cpu()},
                transfer);
            CUDA_CHECK(cudaStreamSynchronize(transfer.stream()));
            State::MountedEntry mounted;
            mounted.info           = info;
            mounted.sha256_bytes   = parsed.sha256_bytes;
            mounted.device_storage = std::move(dev_buf);
            state_->entries.emplace(info.id, std::move(mounted));
        }
        return info;
    }

    if (parsed.kind == OverlayKind::LoraV1) {
        // Validate exact per-layer input dimensions against active model geometry.
        for (const auto& l : parsed.lora_layers) {
            if (l.attn_out) {
                const std::uint32_t expected_in =
                    (l.layer < state_->layer_mixers.size() &&
                     state_->layer_mixers[l.layer] == MixerKind::Gdn)
                        ? state_->gdn_value_width
                        : state_->qsa_query_width;
                if (l.attn_out->in_dim != expected_in) {
                    throw OverlayError(OverlayErrorKind::InvalidArgument,
                                       "layers." + std::to_string(l.layer) +
                                           ".attn_out in_dim " +
                                           std::to_string(l.attn_out->in_dim) +
                                           " does not match model width " +
                                           std::to_string(expected_in));
                }
            }
            if (l.shared_mlp_down &&
                l.shared_mlp_down->in_dim != state_->moe_shared_intermediate) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "layers." + std::to_string(l.layer) +
                                       ".shared_mlp_down in_dim " +
                                       std::to_string(l.shared_mlp_down->in_dim) +
                                       " does not match model shared intermediate " +
                                       std::to_string(state_->moe_shared_intermediate));
            }
            if (l.routed_mlp_down &&
                l.routed_mlp_down->in_dim != state_->moe_routed_intermediate) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "layers." + std::to_string(l.layer) +
                                       ".routed_mlp_down in_dim " +
                                       std::to_string(l.routed_mlp_down->in_dim) +
                                       " does not match model routed intermediate " +
                                       std::to_string(state_->moe_routed_intermediate));
            }
        }

        std::int32_t slot_idx = -1;
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            for (std::uint32_t i = 0; i < ops::kMaxOverlaySlots; ++i) {
                if (!state_->lora_used[i]) {
                    slot_idx = static_cast<std::int32_t>(i);
                    break;
                }
            }
        }
        if (slot_idx < 0) {
            throw OverlayError(OverlayErrorKind::Conflict,
                               "lora_v1 overlay slot capacity (" +
                                   std::to_string(ops::kMaxOverlaySlots) + ") reached");
        }

        struct TargetOffsets {
            std::size_t a_off    = std::numeric_limits<std::size_t>::max();
            std::size_t b_off    = std::numeric_limits<std::size_t>::max();
            std::size_t bias_off = std::numeric_limits<std::size_t>::max();
            std::size_t norm_off = std::numeric_limits<std::size_t>::max();
        };
        struct RoutedOffsets {
            std::size_t a_off   = std::numeric_limits<std::size_t>::max();
            std::size_t b_off   = std::numeric_limits<std::size_t>::max();
            std::size_t lut_off = std::numeric_limits<std::size_t>::max();
        };
        struct LayerOffsets {
            TargetOffsets attn_in_out;
            TargetOffsets mlp_in_out;
            TargetOffsets attn_out;
            TargetOffsets shared_mlp_down;
            RoutedOffsets routed_mlp_down;
        };
        std::vector<LayerOffsets> offsets(parsed.lora_layers.size());
        std::size_t total_bytes = 0;
        const auto reserve_target = [&](const std::optional<ParsedLoraTarget>& t,
                                        TargetOffsets& off) {
            if (!t) return;
            off.a_off   = total_bytes;
            total_bytes = align_up(total_bytes + t->a_rows.size() * sizeof(float), kDeviceAlign);
            off.b_off   = total_bytes;
            total_bytes = align_up(total_bytes + t->b_cols.size() * sizeof(float), kDeviceAlign);
            if (!t->bias.empty()) {
                off.bias_off = total_bytes;
                total_bytes  = align_up(total_bytes + t->bias.size() * sizeof(float), kDeviceAlign);
            }
            if (!t->row_norm_scale.empty()) {
                off.norm_off = total_bytes;
                total_bytes  = align_up(total_bytes + t->row_norm_scale.size() * sizeof(float),
                                        kDeviceAlign);
            }
        };
        const auto reserve_routed = [&](const std::optional<ParsedLoraRoutedMoe>& r,
                                        RoutedOffsets& off) {
            if (!r) return;
            off.a_off = total_bytes;
            total_bytes =
                align_up(total_bytes + r->a_experts.size() * sizeof(float), kDeviceAlign);
            off.b_off = total_bytes;
            total_bytes =
                align_up(total_bytes + r->b_shared_cols.size() * sizeof(float), kDeviceAlign);
            off.lut_off = total_bytes;
            total_bytes = align_up(total_bytes + r->expert_to_slot.size() * sizeof(std::int16_t),
                                   kDeviceAlign);
        };
        for (std::size_t idx = 0; idx < parsed.lora_layers.size(); ++idx) {
            const auto& l = parsed.lora_layers[idx];
            reserve_target(l.attn_in_out, offsets[idx].attn_in_out);
            reserve_target(l.mlp_in_out, offsets[idx].mlp_in_out);
            reserve_target(l.attn_out, offsets[idx].attn_out);
            reserve_target(l.shared_mlp_down, offsets[idx].shared_mlp_down);
            reserve_routed(l.routed_mlp_down, offsets[idx].routed_mlp_down);
        }

        std::vector<std::uint8_t> staging(total_bytes, 0);
        const auto stage_target = [&](const std::optional<ParsedLoraTarget>& t,
                                      const TargetOffsets& off) {
            if (!t) return;
            std::memcpy(staging.data() + off.a_off, t->a_rows.data(),
                        t->a_rows.size() * sizeof(float));
            std::memcpy(staging.data() + off.b_off, t->b_cols.data(),
                        t->b_cols.size() * sizeof(float));
            if (off.bias_off != std::numeric_limits<std::size_t>::max()) {
                std::memcpy(staging.data() + off.bias_off, t->bias.data(),
                            t->bias.size() * sizeof(float));
            }
            if (off.norm_off != std::numeric_limits<std::size_t>::max()) {
                std::memcpy(staging.data() + off.norm_off, t->row_norm_scale.data(),
                            t->row_norm_scale.size() * sizeof(float));
            }
        };
        const auto stage_routed = [&](const std::optional<ParsedLoraRoutedMoe>& r,
                                      const RoutedOffsets& off) {
            if (!r) return;
            std::memcpy(staging.data() + off.a_off, r->a_experts.data(),
                        r->a_experts.size() * sizeof(float));
            std::memcpy(staging.data() + off.b_off, r->b_shared_cols.data(),
                        r->b_shared_cols.size() * sizeof(float));
            std::memcpy(staging.data() + off.lut_off, r->expert_to_slot.data(),
                        r->expert_to_slot.size() * sizeof(std::int16_t));
        };
        for (std::size_t idx = 0; idx < parsed.lora_layers.size(); ++idx) {
            const auto& l = parsed.lora_layers[idx];
            stage_target(l.attn_in_out, offsets[idx].attn_in_out);
            stage_target(l.mlp_in_out, offsets[idx].mlp_in_out);
            stage_target(l.attn_out, offsets[idx].attn_out);
            stage_target(l.shared_mlp_down, offsets[idx].shared_mlp_down);
            stage_routed(l.routed_mlp_down, offsets[idx].routed_mlp_down);
        }

        auto dev_buf = std::make_unique<DeviceBuffer>(state_->device, total_bytes);
        copy_bytes({dev_buf->data(), total_bytes, state_->device},
                   {staging.data(), total_bytes, Device::cpu()}, transfer);

        ops::LoraOverlayDeviceSlot slot{};
        slot.active      = 1;
        slot.hidden_size = state_->hidden_size;
        slot.num_layers  = state_->num_layers;
        slot.num_experts = state_->num_experts;
        const auto* base = static_cast<const std::uint8_t*>(dev_buf->data());
        const auto bind_target = [&](const std::optional<ParsedLoraTarget>& t,
                                     const TargetOffsets& off, ops::LoraTargetDevice& dst) {
            if (!t) return;
            dst.a_rows = reinterpret_cast<const float*>(base + off.a_off);
            dst.b_cols = reinterpret_cast<const float*>(base + off.b_off);
            if (off.bias_off != std::numeric_limits<std::size_t>::max()) {
                dst.bias = reinterpret_cast<const float*>(base + off.bias_off);
            }
            if (off.norm_off != std::numeric_limits<std::size_t>::max()) {
                dst.row_norm_scale = reinterpret_cast<const float*>(base + off.norm_off);
            }
            dst.in_dim     = static_cast<std::int32_t>(t->in_dim);
            dst.out_dim    = static_cast<std::int32_t>(t->out_dim);
            dst.rank       = static_cast<std::int32_t>(t->rank);
            dst.activation = static_cast<std::uint8_t>(t->activation);
            dst.norm_input = t->norm_input ? 1U : 0U;
        };
        const auto bind_routed = [&](const std::optional<ParsedLoraRoutedMoe>& r,
                                     const RoutedOffsets& off, ops::LoraRoutedMoeDevice& dst) {
            if (!r) return;
            dst.a_experts      = reinterpret_cast<const float*>(base + off.a_off);
            dst.b_shared_cols  = reinterpret_cast<const float*>(base + off.b_off);
            dst.expert_to_slot = reinterpret_cast<const std::int16_t*>(base + off.lut_off);
            dst.in_dim         = static_cast<std::int32_t>(r->in_dim);
            dst.out_dim        = static_cast<std::int32_t>(r->out_dim);
            dst.rank           = static_cast<std::int32_t>(r->rank);
            dst.num_selected   = static_cast<std::int32_t>(r->num_selected);
            dst.num_experts    = state_->num_experts;
        };
        for (std::size_t idx = 0; idx < parsed.lora_layers.size(); ++idx) {
            const auto& l = parsed.lora_layers[idx];
            auto& d       = slot.layers[l.layer];
            bind_target(l.attn_in_out, offsets[idx].attn_in_out, d.attn_in_out);
            bind_target(l.mlp_in_out, offsets[idx].mlp_in_out, d.mlp_in_out);
            bind_target(l.attn_out, offsets[idx].attn_out, d.attn_out);
            bind_target(l.shared_mlp_down, offsets[idx].shared_mlp_down, d.shared_mlp_down);
            bind_routed(l.routed_mlp_down, offsets[idx].routed_mlp_down, d.routed_mlp_down);
        }

        OverlaySlotInfo info;
        info.id                     = std::string(id);
        info.kind                   = OverlayKind::LoraV1;
        info.name                   = parsed.name;
        info.path                   = parsed.path;
        info.sha256                 = parsed.sha256_hex;
        info.base_artifact_id       = parsed.base_artifact_id;
        info.architecture           = parsed.architecture;
        info.base_model             = parsed.base_model;
        info.default_scale          = parsed.default_scale;
        info.slot_index             = slot_idx;
        info.vram_bytes             = total_bytes;
        info.file_bytes             = parsed.file_bytes;
        info.layer_count            = static_cast<std::uint32_t>(parsed.lora_layers.size());
        info.max_rank               = parsed.max_rank;
        info.has_row_norm_scales    = parsed.has_row_norm_scales;
        info.has_routed_expert_mask = parsed.has_routed_expert_mask;

        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            state_->lora_used[slot_idx] = true;
            state_->lora_host[slot_idx] = slot;
            copy_bytes(
                {static_cast<std::uint8_t*>(state_->lora_dev.data()) +
                     std::size_t(slot_idx) * sizeof(ops::LoraOverlayDeviceSlot),
                 sizeof(ops::LoraOverlayDeviceSlot), state_->device},
                {&state_->lora_host[slot_idx], sizeof(ops::LoraOverlayDeviceSlot), Device::cpu()},
                transfer);
            CUDA_CHECK(cudaStreamSynchronize(transfer.stream()));
            State::MountedEntry mounted;
            mounted.info           = info;
            mounted.sha256_bytes   = parsed.sha256_bytes;
            mounted.device_storage = std::move(dev_buf);
            state_->entries.emplace(info.id, std::move(mounted));
        }
        return info;
    }

    // ple_engram_v1
    if (ple_shards.empty()) {
        throw OverlayError(OverlayErrorKind::Unsupported,
                           "ple_engram_v1 overlays require resident NF4 DevicePleTable");
    }
    for (const std::uint64_t row_id : parsed.ple_engram.global_rows) {
        bool covered = false;
        for (const auto& shard : ple_shards) {
            if (row_id >= shard.row_begin && row_id - shard.row_begin < shard.rows) {
                covered = true;
                break;
            }
        }
        if (!covered) {
            throw OverlayError(OverlayErrorKind::InvalidArgument,
                               "ple_engram_v1 global_row " + std::to_string(row_id) +
                                   " is outside resident PLE shard ranges");
        }
    }

    std::int32_t slot_idx = -1;
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        for (std::uint32_t i = 0; i < ops::kMaxOverlaySlots; ++i) {
            if (!state_->engram_used[i]) {
                slot_idx = static_cast<std::int32_t>(i);
                break;
            }
        }
    }
    if (slot_idx < 0) {
        throw OverlayError(OverlayErrorKind::Conflict,
                           "ple_engram_v1 overlay slot capacity (" +
                               std::to_string(ops::kMaxOverlaySlots) + ") reached");
    }

    const std::size_t n   = parsed.ple_engram.global_rows.size();
    const std::size_t cap = std::bit_ceil(std::max<std::size_t>(16U, n * 4U));
    const std::uint32_t mask = static_cast<std::uint32_t>(cap - 1U);
    std::vector<std::uint64_t> h_keys(cap, UINT64_MAX);
    std::vector<std::uint32_t> h_vals(cap, 0U);
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t key = parsed.ple_engram.global_rows[i];
        std::uint32_t idx       = ops::ple_engram_hash_slot(key, mask);
        while (h_keys[idx] != UINT64_MAX) idx = (idx + 1U) & mask;
        h_keys[idx] = key;
        h_vals[idx] = static_cast<std::uint32_t>(i);
    }

    const std::size_t keys_off  = 0;
    const std::size_t vals_off  = align_up(keys_off + cap * sizeof(std::uint64_t), kDeviceAlign);
    const std::size_t rows_off  = align_up(vals_off + cap * sizeof(std::uint32_t), kDeviceAlign);
    const std::size_t total_sz  = align_up(rows_off + parsed.ple_engram.nf4_rows.size(), kDeviceAlign);
    std::vector<std::uint8_t> staging(total_sz, 0);
    std::memcpy(staging.data() + keys_off, h_keys.data(), cap * sizeof(std::uint64_t));
    std::memcpy(staging.data() + vals_off, h_vals.data(), cap * sizeof(std::uint32_t));
    std::memcpy(staging.data() + rows_off, parsed.ple_engram.nf4_rows.data(),
                parsed.ple_engram.nf4_rows.size());

    auto dev_buf = std::make_unique<DeviceBuffer>(state_->device, total_sz);
    copy_bytes({dev_buf->data(), total_sz, state_->device},
               {staging.data(), total_sz, Device::cpu()}, transfer);

    const auto* base = static_cast<const std::uint8_t*>(dev_buf->data());
    ops::PleEngramDeviceSlot slot{};
    slot.keys     = reinterpret_cast<const std::uint64_t*>(base + keys_off);
    slot.val_idx  = reinterpret_cast<const std::uint32_t*>(base + vals_off);
    slot.nf4_rows = base + rows_off;
    slot.mask     = mask;
    slot.num_rows = static_cast<std::uint32_t>(n);

    OverlaySlotInfo info;
    info.id               = std::string(id);
    info.kind             = OverlayKind::PleEngramV1;
    info.name             = parsed.name;
    info.path             = parsed.path;
    info.sha256           = parsed.sha256_hex;
    info.base_artifact_id = parsed.base_artifact_id;
    info.architecture     = parsed.architecture;
    info.base_model       = parsed.base_model;
    info.default_scale    = parsed.default_scale;
    info.slot_index       = slot_idx;
    info.vram_bytes       = total_sz;
    info.file_bytes       = parsed.file_bytes;
    info.layer_count      = 1;
    info.row_count        = static_cast<std::uint32_t>(n);

    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->engram_used[slot_idx] = true;
        state_->engram_host[slot_idx] = slot;
        copy_bytes(
            {static_cast<std::uint8_t*>(state_->engram_dev.data()) +
                 std::size_t(slot_idx) * sizeof(ops::PleEngramDeviceSlot),
             sizeof(ops::PleEngramDeviceSlot), state_->device},
            {&state_->engram_host[slot_idx], sizeof(ops::PleEngramDeviceSlot), Device::cpu()},
            transfer);
        CUDA_CHECK(cudaStreamSynchronize(transfer.stream()));
        State::MountedEntry mounted;
        mounted.info           = info;
        mounted.sha256_bytes   = parsed.sha256_bytes;
        mounted.device_storage = std::move(dev_buf);
        state_->entries.emplace(info.id, std::move(mounted));
    }
    return info;
}

void OverlayRegistry::unload_overlay(std::string_view id, CudaExecutionView transfer) {
    std::unique_ptr<DeviceBuffer> retired_storage;
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        const auto it = state_->entries.find(id);
        if (it == state_->entries.end()) {
            throw OverlayError(OverlayErrorKind::NotFound,
                               "overlay id '" + std::string(id) + "' is not loaded");
        }
        if (it->second.info.active_requests > 0) {
            throw OverlayError(OverlayErrorKind::Conflict,
                               "overlay '" + std::string(id) + "' is in use by " +
                                   std::to_string(it->second.info.active_requests) +
                                   " active request(s)");
        }
        const auto slot_idx = it->second.info.slot_index;
        if (it->second.info.kind == OverlayKind::SubspaceV1) {
            state_->subspace_host[slot_idx] = {};
            state_->subspace_used[slot_idx] = false;
            copy_bytes(
                {static_cast<std::uint8_t*>(state_->subspace_dev.data()) +
                     std::size_t(slot_idx) * sizeof(ops::SubspaceOverlayDeviceSlot),
                 sizeof(ops::SubspaceOverlayDeviceSlot), state_->device},
                {&state_->subspace_host[slot_idx], sizeof(ops::SubspaceOverlayDeviceSlot),
                 Device::cpu()},
                transfer);
        } else if (it->second.info.kind == OverlayKind::LoraV1) {
            state_->lora_host[slot_idx] = {};
            state_->lora_used[slot_idx] = false;
            copy_bytes(
                {static_cast<std::uint8_t*>(state_->lora_dev.data()) +
                     std::size_t(slot_idx) * sizeof(ops::LoraOverlayDeviceSlot),
                 sizeof(ops::LoraOverlayDeviceSlot), state_->device},
                {&state_->lora_host[slot_idx], sizeof(ops::LoraOverlayDeviceSlot), Device::cpu()},
                transfer);
        } else if (it->second.info.kind == OverlayKind::PleEngramV1) {
            state_->engram_host[slot_idx] = {};
            state_->engram_used[slot_idx] = false;
            copy_bytes(
                {static_cast<std::uint8_t*>(state_->engram_dev.data()) +
                     std::size_t(slot_idx) * sizeof(ops::PleEngramDeviceSlot),
                 sizeof(ops::PleEngramDeviceSlot), state_->device},
                {&state_->engram_host[slot_idx], sizeof(ops::PleEngramDeviceSlot), Device::cpu()},
                transfer);
        }
        CUDA_CHECK(cudaStreamSynchronize(transfer.stream()));
        retired_storage = std::move(it->second.device_storage);
        state_->entries.erase(it);
    }
    retired_storage.reset();
}

std::vector<OverlaySlotInfo> OverlayRegistry::list_overlays() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    std::vector<OverlaySlotInfo> out;
    out.reserve(state_->entries.size());
    for (const auto& [_, entry] : state_->entries) {
        out.push_back(entry.info);
    }
    return out;
}

SubspaceLayerPlan OverlayRegistry::subspace_layer_plan() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    SubspaceLayerPlan plan;
    plan.num_layers = state_->num_layers;
    for (std::uint32_t s = 0; s < ops::kMaxOverlaySlots; ++s) {
        if (!state_->subspace_used[s]) continue;
        const auto& slot = state_->subspace_host[s];
        if (!slot.active) continue;
        plan.any_loaded           = true;
        const std::uint32_t limit = std::min(slot.num_layers, ops::kMaxSubspaceLayers);
        for (std::uint32_t l = 0; l < limit; ++l) {
            const auto& ld = slot.layers[l];
            if (ld.rank <= 0 || !ld.q_cols) continue;
            if (ld.has_attn || ld.attn_row_norm_scale != nullptr) {
                plan.has_attn[l] = true;
            }
            const bool touches_moe =
                ld.has_shared || ld.has_routed || ld.shared_mlp_row_norm_scale != nullptr;
            if (!touches_moe) continue;

            bool uniform_unmasked =
                (ld.has_mask == 0) && (ld.shared_mlp_row_norm_scale == nullptr);
            if (uniform_unmasked) {
                for (int k = 0; k < ld.rank; ++k) {
                    if (ld.w_shared_mlp[k] != ld.w_routed_mlp[k]) {
                        uniform_unmasked = false;
                        break;
                    }
                }
            }
            const auto needed = uniform_unmasked ? SubspaceLayerMoEMode::FusedOnePass
                                                 : SubspaceLayerMoEMode::Split3;
            if (static_cast<std::uint8_t>(needed) >
                static_cast<std::uint8_t>(plan.moe_mode[l])) {
                plan.moe_mode[l] = needed;
            }
        }
    }
    const std::uint32_t limit = std::min(plan.num_layers, ops::kMaxSubspaceLayers);
    for (std::uint32_t l = 0; l < limit; ++l) {
        if (plan.moe_mode[l] == SubspaceLayerMoEMode::Split3) {
            plan.any_split3 = true;
            break;
        }
    }
    return plan;
}

LoraLayerPlan OverlayRegistry::lora_layer_plan() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    LoraLayerPlan plan;
    plan.num_layers = state_->num_layers;
    for (std::uint32_t s = 0; s < ops::kMaxOverlaySlots; ++s) {
        if (!state_->lora_used[s]) continue;
        const auto& slot = state_->lora_host[s];
        if (!slot.active) continue;
        plan.any_loaded           = true;
        const std::uint32_t limit = std::min(slot.num_layers, ops::kMaxSubspaceLayers);
        for (std::uint32_t l = 0; l < limit; ++l) {
            const auto& ld = slot.layers[l];
            if (ld.attn_in_out.rank > 0 && ld.attn_in_out.a_rows && ld.attn_in_out.b_cols) {
                plan.has_attn_in_out[l] = true;
            }
            if (ld.mlp_in_out.rank > 0 && ld.mlp_in_out.a_rows && ld.mlp_in_out.b_cols) {
                plan.has_mlp_in_out[l] = true;
            }
            if ((ld.attn_out.rank > 0 && ld.attn_out.a_rows && ld.attn_out.b_cols) ||
                ld.attn_out.row_norm_scale != nullptr) {
                plan.has_attn_out[l] = true;
            }
            const bool sh_active = (ld.shared_mlp_down.rank > 0 && ld.shared_mlp_down.a_rows &&
                                    ld.shared_mlp_down.b_cols) ||
                                   ld.shared_mlp_down.row_norm_scale != nullptr;
            const bool rt_active =
                (ld.routed_mlp_down.rank > 0 && ld.routed_mlp_down.a_experts &&
                 ld.routed_mlp_down.b_shared_cols && ld.routed_mlp_down.expert_to_slot);
            if (sh_active || rt_active) {
                plan.has_moe_down[l] = true;
            }
            if (ld.shared_mlp_down.row_norm_scale != nullptr) {
                plan.has_shared_row_norm[l] = true;
            }
        }
    }
    return plan;
}

OverlayGraphPlan OverlayRegistry::overlay_graph_plan() const {
    return {subspace_layer_plan(), lora_layer_plan()};
}

ResolvedOverlaySelection
OverlayRegistry::resolve(std::span<const OverlayRequestBinding> requests) const {
    ResolvedOverlaySelection out;
    if (requests.empty()) return out;

    std::lock_guard<std::mutex> lock(state_->mutex);
    std::vector<SignatureComponent> sig_parts;
    sig_parts.reserve(requests.size());
    std::vector<std::string> leased_ids;
    leased_ids.reserve(requests.size());
    bool has_subspace = false;
    bool has_lora     = false;
    bool has_engram   = false;

    for (const auto& req : requests) {
        const auto it = state_->entries.find(req.id);
        if (it == state_->entries.end()) {
            throw OverlayError(OverlayErrorKind::NotFound,
                               "requested overlay '" + req.id + "' is not loaded");
        }
        const auto& entry = it->second;
        const float scale = req.scale.value_or(entry.info.default_scale);
        if (!std::isfinite(scale)) {
            throw OverlayError(OverlayErrorKind::InvalidArgument,
                               "overlay '" + req.id + "' scale must be finite");
        }
        const auto q_scale =
            static_cast<std::int64_t>(std::llround(static_cast<double>(scale) * 10000.0));
        if (q_scale < std::numeric_limits<std::int32_t>::min() ||
            q_scale > std::numeric_limits<std::int32_t>::max()) {
            throw OverlayError(OverlayErrorKind::InvalidArgument,
                               "overlay '" + req.id + "' scale out of range");
        }
        const auto q_scale_i32 = static_cast<std::int32_t>(q_scale);

        if (entry.info.kind == OverlayKind::SubspaceV1) {
            if (has_subspace) {
                throw OverlayError(
                    OverlayErrorKind::InvalidArgument,
                    "at most one subspace_v1 overlay may be active per request");
            }
            has_subspace = true;
            if (q_scale_i32 != 0) {
                out.binding.subspace_slot  = entry.info.slot_index;
                out.binding.subspace_scale = scale;
                sig_parts.push_back({OverlayKind::SubspaceV1, entry.sha256_bytes, q_scale_i32});
                leased_ids.push_back(entry.info.id);
            }
        } else if (entry.info.kind == OverlayKind::LoraV1) {
            if (has_lora) {
                throw OverlayError(
                    OverlayErrorKind::InvalidArgument,
                    "at most one lora_v1 overlay may be active per request");
            }
            has_lora = true;
            if (q_scale_i32 != 0) {
                out.binding.lora_slot  = entry.info.slot_index;
                out.binding.lora_scale = scale;
                sig_parts.push_back({OverlayKind::LoraV1, entry.sha256_bytes, q_scale_i32});
                leased_ids.push_back(entry.info.id);
            }
        } else if (entry.info.kind == OverlayKind::PleEngramV1) {
            if (has_engram) {
                throw OverlayError(
                    OverlayErrorKind::InvalidArgument,
                    "at most one ple_engram_v1 overlay may be active per request");
            }
            has_engram = true;
            if (q_scale_i32 != 0) {
                out.binding.engram_slot  = entry.info.slot_index;
                out.binding.engram_scale = scale;
                sig_parts.push_back({OverlayKind::PleEngramV1, entry.sha256_bytes, q_scale_i32});
                leased_ids.push_back(entry.info.id);
            }
        }
    }

    if (!leased_ids.empty()) {
        for (const auto& lid : leased_ids) {
            ++state_->entries.at(lid).info.active_requests;
        }
        out.signature = compute_overlay_signature(sig_parts);
        struct LeaseGuard {
            std::shared_ptr<State> state;
            std::vector<std::string> ids;
            LeaseGuard(std::shared_ptr<State> s, std::vector<std::string> i)
                : state(std::move(s)), ids(std::move(i)) {}
            LeaseGuard(const LeaseGuard&)            = delete;
            LeaseGuard& operator=(const LeaseGuard&) = delete;
            ~LeaseGuard() {
                if (!state) return;
                std::lock_guard<std::mutex> guard(state->mutex);
                for (const auto& lid : ids) {
                    const auto it = state->entries.find(lid);
                    if (it != state->entries.end() && it->second.info.active_requests > 0) {
                        --it->second.info.active_requests;
                    }
                }
            }
        };
        out.lease = std::make_shared<LeaseGuard>(state_, std::move(leased_ids));
    }
    return out;
}

} // namespace ninfer::models::qwen4_exp
