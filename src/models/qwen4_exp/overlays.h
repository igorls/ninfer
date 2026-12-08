#pragma once

#include "artifact/framing.h"
#include "core/buffer.h"
#include "core/device.h"
#include "core/memory.h"
#include "models/qwen4_exp/config.h"
#include "ninfer/ops/overlay.h"
#include "ninfer/ops/ple.h"
#include "ninfer/types.h"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::qwen4_exp {

struct ParsedSubspaceLayer {
    std::uint32_t layer = 0;
    std::uint32_t rank  = 0;
    // Column-major orthonormal basis Q_col[k * hidden + i] (already transposed from [hidden, rank]).
    std::vector<float> q_cols;
    std::vector<float> w_attn;
    std::vector<float> w_shared_mlp;
    std::vector<float> w_routed_mlp;
    std::vector<float> attn_row_norm_scale;
    std::vector<float> shared_mlp_row_norm_scale;
    std::vector<std::uint8_t> routed_expert_mask;
};

struct ParsedPleEngramData {
    std::vector<std::uint64_t> global_rows;
    std::vector<std::uint32_t> shard_ids;
    std::vector<std::uint8_t> nf4_rows; // [num_rows * 72]
};

struct ParsedLoraTarget {
    std::uint32_t in_dim           = 0;
    std::uint32_t out_dim          = 0;
    std::uint32_t rank             = 0;
    ops::LoraActivation activation = ops::LoraActivation::None;
    bool norm_input                = false;
    // Row-major A[k * in_dim + j] (FP32 [rank, in_dim]).
    std::vector<float> a_rows;
    // Column-major B_col[k * out_dim + i] (FP32 [rank, out_dim], transposed from [out_dim, rank]).
    std::vector<float> b_cols;
    // Optional FP32 [rank] bias.
    std::vector<float> bias;
    // Optional FP32 [out_dim] MPOA row_norm_scale.
    std::vector<float> row_norm_scale;
};

struct ParsedLoraRoutedMoe {
    std::uint32_t in_dim       = 0;
    std::uint32_t out_dim      = 0;
    std::uint32_t rank         = 0;
    std::uint32_t num_selected = 0;
    // Dense LUT [num_experts] mapping global expert id -> slot [0, num_selected) or -1.
    std::vector<std::int16_t> expert_to_slot;
    // Packed row-major A_experts[(slot * rank + k) * in_dim + j] (FP32 [num_selected, rank, in_dim]).
    std::vector<float> a_experts;
    // Column-major B_shared_col[k * out_dim + i] (FP32 [rank, out_dim]).
    std::vector<float> b_shared_cols;
};

struct ParsedLoraLayer {
    std::uint32_t layer = 0;
    std::optional<ParsedLoraTarget> attn_in_out;
    std::optional<ParsedLoraTarget> mlp_in_out;
    std::optional<ParsedLoraTarget> attn_out;
    std::optional<ParsedLoraTarget> shared_mlp_down;
    std::optional<ParsedLoraRoutedMoe> routed_mlp_down;
};

struct ParsedOverlayFile {
    OverlayKind kind = OverlayKind::SubspaceV1;
    std::string name;
    std::string path;
    std::string architecture;
    std::string base_model;
    std::string base_artifact_id;
    std::string sha256_hex;
    std::array<std::uint8_t, 32> sha256_bytes{};
    float default_scale      = 1.0F;
    std::uint64_t file_bytes = 0;
    std::uint32_t hidden_size = 0;
    std::uint32_t max_rank    = 0;
    bool has_row_norm_scales    = false;
    bool has_routed_expert_mask = false;
    std::vector<ParsedSubspaceLayer> subspace_layers;
    std::vector<ParsedLoraLayer> lora_layers;
    ParsedPleEngramData ple_engram;
};

// Format a 16-byte v3 ArtifactId as a 32-character lowercase hexadecimal string.
[[nodiscard]] std::string format_artifact_id_hex(const artifact::ArtifactId& id);

// Validate overlay ID syntax (1..128 ASCII chars; no whitespace, ':', '+', '@', '/', or '\\').
void validate_overlay_id(std::string_view id);

// Pure CPU parser & validator for `.ninfer-overlay` v1 safetensors files.
// Throws OverlayError(InvalidArgument | Unsupported) on malformed or unsupported files.
[[nodiscard]] ParsedOverlayFile parse_overlay_file(const std::string& path,
                                                   std::uint32_t expected_hidden_size,
                                                   std::uint32_t expected_num_layers,
                                                   std::uint32_t expected_num_experts,
                                                   std::string_view expected_artifact_id_hex = {});

// Deterministic 128-bit prefix-cache isolation signature for a sorted set of active overlays.
// Returns {0, 0} when no overlays are active (Stock).
struct SignatureComponent {
    OverlayKind kind = OverlayKind::SubspaceV1;
    std::array<std::uint8_t, 32> sha256{};
    std::int32_t quantized_scale = 0; // round(scale * 10000)
};
[[nodiscard]] std::array<std::uint64_t, 2>
compute_overlay_signature(std::span<const SignatureComponent> components);

struct ResolvedOverlaySelection {
    ops::RowOverlayBinding binding{};
    std::array<std::uint64_t, 2> signature{0, 0};
    // RAII lease keeping active_requests incremented for the lifetime of the request.
    std::shared_ptr<void> lease;

    [[nodiscard]] bool active() const noexcept {
        return signature[0] != 0 || signature[1] != 0;
    }
};

enum class SubspaceLayerMoEMode : std::uint8_t {
    Untouched    = 0, // Pure Stock fused moe::execute (no MoE hook on this layer)
    FusedOnePass = 1, // Pure Stock fused moe::execute + single subspace_project(RoutedMlp)
    Split3       = 2, // Single-weight-read split3 MoE + fused L2 subspace_project_moe_combine
};

struct SubspaceLayerPlan {
    std::uint32_t num_layers = 0;
    bool any_loaded          = false;
    bool any_split3          = false;
    std::array<bool, ops::kMaxSubspaceLayers> has_attn{};
    std::array<SubspaceLayerMoEMode, ops::kMaxSubspaceLayers> moe_mode{};

    [[nodiscard]] bool covers(const SubspaceLayerPlan& required) const noexcept {
        if (!required.any_loaded) return true;
        if (!any_loaded || num_layers != required.num_layers) return false;
        const std::uint32_t limit = std::min(num_layers, ops::kMaxSubspaceLayers);
        for (std::uint32_t l = 0; l < limit; ++l) {
            if (required.has_attn[l] && !has_attn[l]) return false;
            if (static_cast<std::uint8_t>(required.moe_mode[l]) >
                static_cast<std::uint8_t>(moe_mode[l])) {
                return false;
            }
        }
        return true;
    }
};

struct LoraLayerPlan {
    std::uint32_t num_layers = 0;
    bool any_loaded          = false;
    std::array<bool, ops::kMaxSubspaceLayers> has_attn_in_out{};
    std::array<bool, ops::kMaxSubspaceLayers> has_mlp_in_out{};
    std::array<bool, ops::kMaxSubspaceLayers> has_attn_out{};
    std::array<bool, ops::kMaxSubspaceLayers> has_moe_down{};
    std::array<bool, ops::kMaxSubspaceLayers> has_shared_row_norm{};

    [[nodiscard]] bool covers(const LoraLayerPlan& required) const noexcept {
        if (!required.any_loaded) return true;
        if (!any_loaded || num_layers != required.num_layers) return false;
        const std::uint32_t limit = std::min(num_layers, ops::kMaxSubspaceLayers);
        for (std::uint32_t l = 0; l < limit; ++l) {
            if (required.has_attn_in_out[l] && !has_attn_in_out[l]) return false;
            if (required.has_mlp_in_out[l] && !has_mlp_in_out[l]) return false;
            if (required.has_attn_out[l] && !has_attn_out[l]) return false;
            if (required.has_moe_down[l] && !has_moe_down[l]) return false;
            if (required.has_shared_row_norm[l] && !has_shared_row_norm[l]) return false;
        }
        return true;
    }
};

struct OverlayGraphPlan {
    SubspaceLayerPlan subspace;
    LoraLayerPlan lora;

    [[nodiscard]] bool any_loaded() const noexcept {
        return subspace.any_loaded || lora.any_loaded;
    }

    [[nodiscard]] bool covers(const OverlayGraphPlan& required) const noexcept {
        if (!required.any_loaded()) return true;
        if (required.subspace.any_loaded && !subspace.covers(required.subspace)) return false;
        if (required.lora.any_loaded && !lora.covers(required.lora)) return false;
        return true;
    }
};

// Fixed-capacity GPU overlay registry owned by ModelShard.
// The device slot table addresses are allocated once at construction and never move,
// preserving full CUDA Graph invariance across dynamic load/unload operations.
class OverlayRegistry {
public:
    OverlayRegistry(const Config& config, const artifact::ArtifactId& artifact_id,
                    DeviceContext& device);
    ~OverlayRegistry();

    OverlayRegistry(const OverlayRegistry&)            = delete;
    OverlayRegistry& operator=(const OverlayRegistry&) = delete;

    [[nodiscard]] const ops::SubspaceOverlayDeviceSlot* subspace_device_slots() const noexcept;
    [[nodiscard]] const ops::LoraOverlayDeviceSlot* lora_device_slots() const noexcept;
    [[nodiscard]] const ops::PleEngramDeviceSlot* engram_device_slots() const noexcept;
    [[nodiscard]] const std::string& artifact_id_hex() const noexcept { return artifact_id_hex_; }

    // Called at engine quiescence on the worker thread.
    [[nodiscard]] OverlaySlotInfo
    load_overlay(std::string_view id, const std::string& path,
                 std::span<const ops::Nf4EmbeddingShard> ple_shards, CudaExecutionView transfer);
    void unload_overlay(std::string_view id, CudaExecutionView transfer);

    // Thread-safe reads and per-request resolution.
    [[nodiscard]] std::vector<OverlaySlotInfo> list_overlays() const;
    [[nodiscard]] SubspaceLayerPlan subspace_layer_plan() const;
    [[nodiscard]] LoraLayerPlan lora_layer_plan() const;
    [[nodiscard]] OverlayGraphPlan overlay_graph_plan() const;
    [[nodiscard]] ResolvedOverlaySelection
    resolve(std::span<const OverlayRequestBinding> requests) const;

private:
    struct State;
    std::shared_ptr<State> state_;
    std::string artifact_id_hex_;
};

} // namespace ninfer::models::qwen4_exp
