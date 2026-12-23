#include "models/muse_glimmer/overlays.h"

#include "core/transfer.h"
#include "models/common/frontend/digest.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <utility>

namespace ninfer::models::muse_glimmer {
namespace {

constexpr std::uint64_t kMaxOverlayFileBytes   = 512ULL << 20;
constexpr std::uint64_t kMaxOverlayHeaderBytes = 16ULL << 20;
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

float read_f32_le(const std::uint8_t* p) noexcept {
    const std::uint32_t bits = read_u32_le(p);
    float out                = 0.0F;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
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
    const std::uint64_t file_size =
        static_cast<std::uint64_t>(std::filesystem::file_size(fs_path, ec));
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

    const auto& meta    = header.at("__metadata__");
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
    } else if (kind_str == "lora_v1" || kind_str == "ple_engram_v1") {
        throw OverlayError(OverlayErrorKind::Unsupported,
                           "MuseGlimmer currently supports only subspace_v1 runtime overlays (got '" +
                               kind_str + "')");
    } else {
        throw OverlayError(OverlayErrorKind::InvalidArgument,
                           "unknown overlay kind '" + kind_str + "'");
    }

    if (!out.architecture.empty() && !ascii_iequals(out.architecture, "generic_dense") &&
        !ascii_iequals(out.architecture, "muse_glimmer") &&
        !ascii_iequals(out.architecture, "MuseGlimmerForCausalLM") &&
        !ascii_iequals(out.architecture, "MuseGlimmerForConditionalGeneration")) {
        throw OverlayError(OverlayErrorKind::InvalidArgument,
                           "overlay architecture '" + out.architecture +
                               "' is incompatible with MuseGlimmer");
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

    if (expected_num_layers > ops::kMaxSubspaceLayers) {
        throw OverlayError(OverlayErrorKind::Unsupported,
                           "model layer count exceeds kMaxSubspaceLayers");
    }
    out.hidden_size = expected_hidden_size;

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
        slice.dtype         = dtype;
        std::uint64_t elems = 1;
        for (const auto& d : shape_json) {
            if (!d.is_number_unsigned() &&
                !(d.is_number_integer() && d.get<std::int64_t>() >= 0)) {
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

        if (entries.contains("w_routed_mlp")) {
            std::vector<float> routed;
            load_w("w_routed_mlp", routed);
            if (any_nonzero(routed)) {
                throw OverlayError(OverlayErrorKind::InvalidArgument,
                                   "layers." + std::to_string(layer) +
                                       ".w_routed_mlp is non-zero, but MuseGlimmer is a dense model");
            }
        }
        if (entries.contains("routed_expert_mask")) {
            throw OverlayError(OverlayErrorKind::InvalidArgument,
                               "layers." + std::to_string(layer) +
                                   ".routed_expert_mask is not supported on dense MuseGlimmer");
        }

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

        out.max_rank = std::max(out.max_rank, parsed_layer.rank);
        out.subspace_layers.push_back(std::move(parsed_layer));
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

    std::sort(sorted.begin(), sorted.end(),
              [](const SignatureComponent& a, const SignatureComponent& b) {
                  if (a.kind != b.kind)
                      return static_cast<std::uint8_t>(a.kind) < static_cast<std::uint8_t>(b.kind);
                  if (a.sha256 != b.sha256) return a.sha256 < b.sha256;
                  return a.quantized_scale < b.quantized_scale;
              });

    constexpr std::string_view kTag = "ninfer_overlay_sig_v1";
    std::vector<std::uint8_t> buf;
    buf.reserve(kTag.size() + 4 + sorted.size() * 37U);
    buf.insert(buf.end(), kTag.begin(), kTag.end());
    const std::uint32_t count = static_cast<std::uint32_t>(sorted.size());
    for (unsigned i = 0; i < 4; ++i)
        buf.push_back(static_cast<std::uint8_t>((count >> (8U * i)) & 0xFFU));
    for (const auto& c : sorted) {
        buf.push_back(static_cast<std::uint8_t>(c.kind));
        buf.insert(buf.end(), c.sha256.begin(), c.sha256.end());
        const auto s = static_cast<std::uint32_t>(c.quantized_scale);
        for (unsigned i = 0; i < 4; ++i)
            buf.push_back(static_cast<std::uint8_t>((s >> (8U * i)) & 0xFFU));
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

    std::uint32_t hidden_size = 0;
    std::uint32_t num_layers  = 0;
    Device device;

    mutable std::mutex mutex;
    std::map<std::string, MountedEntry, std::less<>> entries;
    std::array<bool, ops::kMaxOverlaySlots> subspace_used{};
    std::array<ops::SubspaceOverlayDeviceSlot, ops::kMaxOverlaySlots> subspace_host{};
    DeviceBuffer subspace_dev;

    State(const Config& config, DeviceContext& dev)
        : hidden_size(config.text.hidden),
          num_layers(static_cast<std::uint32_t>(config.text.layers.size())), device(dev.device()),
          subspace_dev(dev.device(),
                       sizeof(ops::SubspaceOverlayDeviceSlot) * ops::kMaxOverlaySlots) {
        fill_bytes_async(subspace_dev.span(), 0, dev.execution_view());
        dev.synchronize();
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

OverlaySlotInfo OverlayRegistry::load_overlay(std::string_view id, const std::string& path,
                                              CudaExecutionView transfer) {
    validate_overlay_id(id);
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->entries.contains(id)) {
            throw OverlayError(OverlayErrorKind::Conflict,
                               "overlay id '" + std::string(id) + "' is already loaded");
        }
    }

    const ParsedOverlayFile parsed =
        parse_overlay_file(path, state_->hidden_size, state_->num_layers, artifact_id_hex_);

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

    struct LayerOffsets {
        std::size_t q_off      = 0;
        std::size_t attn_d_off = std::numeric_limits<std::size_t>::max();
        std::size_t shrd_d_off = std::numeric_limits<std::size_t>::max();
    };
    std::vector<LayerOffsets> offsets(parsed.subspace_layers.size());
    std::size_t total_bytes = 0;
    for (std::size_t idx = 0; idx < parsed.subspace_layers.size(); ++idx) {
        const auto& l      = parsed.subspace_layers[idx];
        offsets[idx].q_off = total_bytes;
        total_bytes        = align_up(total_bytes + l.q_cols.size() * sizeof(float), kDeviceAlign);
        if (!l.attn_row_norm_scale.empty()) {
            offsets[idx].attn_d_off = total_bytes;
            total_bytes = align_up(total_bytes + l.attn_row_norm_scale.size() * sizeof(float),
                                   kDeviceAlign);
        }
        if (!l.shared_mlp_row_norm_scale.empty()) {
            offsets[idx].shrd_d_off = total_bytes;
            total_bytes = align_up(total_bytes + l.shared_mlp_row_norm_scale.size() * sizeof(float),
                                   kDeviceAlign);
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
    }

    auto dev_buf = std::make_unique<DeviceBuffer>(state_->device, total_bytes);
    copy_bytes({dev_buf->data(), total_bytes, state_->device},
               {staging.data(), total_bytes, Device::cpu()}, transfer);

    ops::SubspaceOverlayDeviceSlot slot{};
    slot.active       = 1;
    slot.hidden_size  = state_->hidden_size;
    slot.num_layers   = state_->num_layers;
    slot.num_experts  = 0;
    slot.has_any_mask = 0;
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
        d.rank = static_cast<std::int32_t>(l.rank);
        std::copy(l.w_attn.begin(), l.w_attn.end(), d.w_attn);
        std::copy(l.w_shared_mlp.begin(), l.w_shared_mlp.end(), d.w_shared_mlp);
        d.has_attn   = any_nonzero(l.w_attn) ? 1U : 0U;
        d.has_shared = any_nonzero(l.w_shared_mlp) ? 1U : 0U;
        d.has_routed = 0U;
        d.has_mask   = 0U;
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
    info.has_routed_expert_mask = false;

    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->subspace_used[slot_idx] = true;
        state_->subspace_host[slot_idx] = slot;
        copy_bytes({static_cast<std::uint8_t*>(state_->subspace_dev.data()) +
                        std::size_t(slot_idx) * sizeof(ops::SubspaceOverlayDeviceSlot),
                    sizeof(ops::SubspaceOverlayDeviceSlot), state_->device},
                   {&state_->subspace_host[slot_idx], sizeof(ops::SubspaceOverlayDeviceSlot),
                    Device::cpu()},
                   transfer);
        stream_synchronize(transfer);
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
        const auto slot_idx             = it->second.info.slot_index;
        state_->subspace_host[slot_idx] = {};
        state_->subspace_used[slot_idx] = false;
        copy_bytes({static_cast<std::uint8_t*>(state_->subspace_dev.data()) +
                        std::size_t(slot_idx) * sizeof(ops::SubspaceOverlayDeviceSlot),
                    sizeof(ops::SubspaceOverlayDeviceSlot), state_->device},
                   {&state_->subspace_host[slot_idx], sizeof(ops::SubspaceOverlayDeviceSlot),
                    Device::cpu()},
                   transfer);
        stream_synchronize(transfer);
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
            if (ld.has_shared || ld.shared_mlp_row_norm_scale != nullptr) {
                plan.has_shared[l] = true;
            }
        }
    }
    return plan;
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

        if (has_subspace) {
            throw OverlayError(OverlayErrorKind::InvalidArgument,
                               "at most one subspace_v1 overlay may be active per request");
        }
        has_subspace = true;
        if (q_scale_i32 != 0) {
            out.binding.subspace_slot  = entry.info.slot_index;
            out.binding.subspace_scale = scale;
            sig_parts.push_back({OverlayKind::SubspaceV1, entry.sha256_bytes, q_scale_i32});
            leased_ids.push_back(entry.info.id);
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

} // namespace ninfer::models::muse_glimmer
