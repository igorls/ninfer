#pragma once

#include "artifact/schema.h"
#include "ninfer/ops/attention_geometry.h"
#include "ninfer/ops/dflash2_context.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::models::qwen4_exp {
struct TextConfig;
}

namespace ninfer::models::qwen4_exp::dflash2 {

/**
 * Validated configuration for Qwen4-35B-A3B Causal DFlash2 speculative drafting
 * (RadixArk/Qwen4-35B-A3B-Dflash2: 5-layer causal sliding-window W=2048, block_size=8,
 * conv_k=2/group=16, selector_rank=256/top16, target_layer_ids=[19,23,27,31,35]).
 */
struct DrafterConfig {
    std::uint32_t hidden_size         = 2048;
    std::uint32_t vocabulary          = 248320;
    std::uint32_t intermediate_size   = 6144;
    std::uint32_t num_attention_heads = 16;
    std::uint32_t num_key_value_heads = 2;
    std::uint32_t head_dim            = 128;
    std::uint32_t num_hidden_layers   = 5;
    std::uint32_t sliding_window      = 2048;
    std::uint32_t block_size          = 8;
    bool is_causal                    = true;
    float rms_norm_eps                = 1e-6f;
    float rope_theta                  = 1e7f;
    std::uint32_t mask_token_id       = 248077;
    std::uint32_t conv_kernel_size    = 2;
    std::uint32_t conv_group_size     = 16;
    std::uint32_t selector_rank       = 256;
    std::uint32_t selector_top_k      = 16;
    std::vector<std::uint32_t> target_layer_ids = {19, 23, 27, 31, 35};

    [[nodiscard]] ops::AttentionHeadGeometry attention_geometry() const noexcept {
        return {static_cast<std::int32_t>(head_dim), static_cast<std::int32_t>(num_attention_heads),
                static_cast<std::int32_t>(num_key_value_heads)};
    }

    [[nodiscard]] std::uint32_t default_draft_tokens() const noexcept {
        return block_size > 1 ? (block_size - 1) : 1;
    }

    [[nodiscard]] std::uint32_t feature_width() const noexcept {
        return static_cast<std::uint32_t>(target_layer_ids.size()) * hidden_size;
    }

    // Returns zero-based slot index in [0, target_layer_ids.size()) when target layer `layer_idx`
    // is an attention_hc capture boundary (layer_idx == target_layer_ids[s] + 1), or -1 otherwise.
    [[nodiscard]] std::int32_t feature_slot_at_target_layer(std::uint32_t layer_idx) const noexcept;

    // Cyclic KV ring payload per request state image (5L * (2B K + 2B V) * Hkv * D * W).
    // For RadixArk/Qwen4-35B-A3B-Dflash2: 5 * 4 * 2 * 128 * 2048 = 10 MiB per state image.
    [[nodiscard]] std::size_t cyclic_kv_state_bytes() const noexcept {
        return std::size_t(num_hidden_layers) * (sizeof(std::uint16_t) * 2) *
               std::size_t(num_key_value_heads) * std::size_t(head_dim) *
               std::size_t(sliding_window);
    }

    [[nodiscard]] ops::dflash2::ContextMaterializeProfile
    context_profile(QType kv_weight_qtype) const noexcept {
        return {static_cast<std::int32_t>(hidden_size), static_cast<std::int32_t>(head_dim),
                static_cast<std::int32_t>(num_key_value_heads), sliding_window, kv_weight_qtype,
                rms_norm_eps, rope_theta};
    }
};

// Returns the verified RadixArk/Qwen4-35B-A3B-Dflash2 geometry defaults.
[[nodiscard]] DrafterConfig radixark_qwen4_35b_a3b_defaults();

// Parses and validates a `dflash2` component record from a v3 `.ninfer` directory against
// the target Qwen4 text configuration.
[[nodiscard]] DrafterConfig parse_drafter_config(const artifact::Component& component,
                                                 const TextConfig& text);

// Standalone JSON validation against explicit (hidden, vocabulary, num_target_layers).
[[nodiscard]] DrafterConfig parse_drafter_config_json(const artifact::Json& config,
                                                      std::uint32_t target_hidden,
                                                      std::uint32_t target_vocab,
                                                      std::uint32_t target_layers);

} // namespace ninfer::models::qwen4_exp::dflash2
