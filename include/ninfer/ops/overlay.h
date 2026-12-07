#pragma once

#include "core/device.h"
#include "core/tensor.h"

#include <cstdint>

namespace ninfer::ops {

inline constexpr std::uint32_t kMaxOverlaySlots   = 16;
inline constexpr std::uint32_t kMaxSubspaceRank   = 16;
inline constexpr std::uint32_t kMaxLoraRank       = 256;
inline constexpr std::uint32_t kMaxSubspaceLayers = 64;

// Per-batch-row runtime overlay binding uploaded into decode/prefill ingress.
// Fixed 32-byte layout so CUDA Graphs read bindings directly without re-capture.
struct alignas(16) RowOverlayBinding {
    std::int32_t subspace_slot  = -1;   // [0, kMaxOverlaySlots) or -1 (disabled)
    float subspace_scale        = 0.0F; // live multiplier; 0.0f = bit-exact Stock
    std::int32_t lora_slot      = -1;   // [0, kMaxOverlaySlots) or -1 (disabled)
    float lora_scale            = 0.0F; // live multiplier; 0.0f = bit-exact Stock
    std::int32_t engram_slot    = -1;   // [0, kMaxOverlaySlots) or -1 (disabled)
    float engram_scale          = 0.0F; // 1.0f = exact NF4 row swap; 0.0f = Stock
    std::int32_t reserved0      = 0;
    std::int32_t reserved1      = 0;
};
static_assert(sizeof(RowOverlayBinding) == 32);

struct SubspaceLayerDevice {
    // Column-major orthonormal basis Q_col[k * hidden + i] (FP32 [rank, hidden]),
    // 16-byte aligned per column for coalesced warp loads.
    const float* q_cols                    = nullptr;
    const float* attn_row_norm_scale       = nullptr; // optional FP32 [hidden]
    const float* shared_mlp_row_norm_scale = nullptr; // optional FP32 [hidden]
    const std::uint8_t* routed_expert_mask = nullptr; // optional U8 [num_experts]
    float w_attn[kMaxSubspaceRank]{};
    float w_shared_mlp[kMaxSubspaceRank]{};
    float w_routed_mlp[kMaxSubspaceRank]{};
    std::int32_t rank        = 0; // 0 = layer untouched
    std::uint8_t has_attn    = 0;
    std::uint8_t has_shared  = 0;
    std::uint8_t has_routed  = 0;
    std::uint8_t has_mask    = 0;
};

struct SubspaceOverlayDeviceSlot {
    std::uint32_t active          = 0;
    std::uint32_t hidden_size     = 0;
    std::uint32_t num_layers      = 0;
    std::uint32_t num_experts     = 0;
    std::uint32_t has_any_mask    = 0;
    std::uint32_t reserved        = 0;
    SubspaceLayerDevice layers[kMaxSubspaceLayers]{};
};

enum class LoraActivation : std::uint8_t {
    None = 0,
    Relu = 1,
    Silu = 2,
};

enum class LoraTarget : std::uint8_t {
    AttnInOut = 0,
    MlpInOut  = 1,
};

struct LoraTargetDevice {
    // Row-major A[k * hidden + i] (FP32 [rank, hidden]), 16-byte aligned per row.
    const float* a_rows = nullptr;
    // Column-major B_col[k * hidden + i] (FP32 [rank, hidden], transposed from [hidden, rank]),
    // 16-byte aligned per column for coalesced warp loads.
    const float* b_cols = nullptr;
    // Optional FP32 [rank] bias added to A @ x before activation.
    const float* bias       = nullptr;
    std::int32_t rank       = 0; // 0 = target disabled
    std::uint8_t activation = static_cast<std::uint8_t>(LoraActivation::None);
    std::uint8_t norm_input = 0; // 1 = L2-normalize x / sqrt(||x||^2 + 1e-6f) before A @ x
    std::uint8_t reserved0  = 0;
    std::uint8_t reserved1  = 0;
};

struct LoraLayerDevice {
    LoraTargetDevice attn_in_out{};
    LoraTargetDevice mlp_in_out{};
};

struct LoraOverlayDeviceSlot {
    std::uint32_t active      = 0;
    std::uint32_t hidden_size = 0;
    std::uint32_t num_layers  = 0;
    std::uint32_t reserved    = 0;
    LoraLayerDevice layers[kMaxSubspaceLayers]{};
};

// L2-resident open-addressed hash table for one ple_engram_v1 cartridge.
// Empty key sentinel is UINT64_MAX (valid global PLE rows are < 2^32).
struct PleEngramDeviceSlot {
    const std::uint64_t* keys     = nullptr; // [mask + 1]
    const std::uint32_t* val_idx  = nullptr; // [mask + 1]
    const std::uint8_t* nf4_rows  = nullptr; // [num_rows, 72] (8-byte aligned per row)
    std::uint32_t mask            = 0;       // power_of_2 - 1
    std::uint32_t num_rows        = 0;
};

struct PleEngramOverlayView {
    const PleEngramDeviceSlot* slots  = nullptr; // device array [kMaxOverlaySlots]
    const RowOverlayBinding* bindings = nullptr; // device array [batch or num_seqs]
};

enum class SubspaceTarget : std::uint8_t {
    AttnOut,           // w_attn + optional attn_row_norm_scale
    SharedMlp,         // w_shared_mlp + optional shared_mlp_row_norm_scale
    RoutedMlp,         // w_routed_mlp (MaskOnes pass — applies to both masked and unmasked)
    RoutedMlpUnmasked, // w_routed_mlp ONLY when layer.has_mask == 0 (MaskZeros pass)
};

// Applies subspace_v1 projection hook per column m in [0, M) of BF16 [H, M]:
//   y' = d_eff * (y - scale * sum_k w[k] * <Q_k, y> * Q_k)
// where d_eff = (d ? (1 + scale * (d - 1)) : 1).
//
// When `accumulate_into` is null: modifies `y` in-place; untouched rows (slot < 0, scale == 0,
// layer rank == 0, or target disabled) perform zero writes (bit-exact).
// When `accumulate_into` is non-null (`BF16 [H, M]`, disjoint from `y`): adds `y'` (or raw `y`
// for untouched rows) into `accumulate_into` in FP32 with one final BF16 RNE rounding.
//
// `row_bindings` is a device array of RowOverlayBinding indexed by:
//   - `token_to_row[m]` when `token_to_row != nullptr` (ragged packed prefill), or
//   - `m / tokens_per_row` when `token_to_row == nullptr` (uniform [tokens, batch]).
void subspace_project(Tensor& y, Tensor* accumulate_into, SubspaceTarget target,
                      std::uint32_t layer, const SubspaceOverlayDeviceSlot* device_slots,
                      const RowOverlayBinding* row_bindings, std::int32_t tokens_per_row,
                      const std::int32_t* token_to_row, CudaExecutionView execution);

// Fused L2-resident MoE subspace projection & combine: reads BF16 [H, M] `shared`, `routed_ones`,
// and `routed_zeros`, reads `Q_cols` once per column, applies SharedMlp (w_shared + optional
// shared_mlp_row_norm_scale), RoutedMlp (w_routed on routed_ones), and RoutedMlpUnmasked
// (w_routed on routed_zeros iff layer.has_mask == 0), sums in FP32, and writes BF16 `output`.
// For untouched rows (slot < 0, scale == 0, or layer untouched), sums all three in FP32 directly.
void subspace_project_moe_combine(const Tensor& shared, const Tensor& routed_ones,
                                  const Tensor& routed_zeros, Tensor& output, std::uint32_t layer,
                                  const SubspaceOverlayDeviceSlot* device_slots,
                                  const RowOverlayBinding* row_bindings,
                                  std::int32_t tokens_per_row, const std::int32_t* token_to_row,
                                  CudaExecutionView execution);

// Expands the first active custom routed_expert_mask (or all 1s when none) into
// `active_masks` (contiguous Device I32 [num_experts, num_layers]) on execution.stream().
void prepare_active_expert_masks(const SubspaceOverlayDeviceSlot* device_slots,
                                 const RowOverlayBinding* row_bindings, std::int32_t num_rows,
                                 std::uint32_t num_layers, std::uint32_t num_experts,
                                 std::int32_t* active_masks, CudaExecutionView execution);

// Applies Phase 3a dense residual lora_v1 hook per column m in [0, M) of BF16 [H, M]:
//   x = fp32(input[:, m])
//   if norm_input: x = x / sqrt(dot(x, x) + 1e-6f)
//   z = act(A @ x + bias)        where act in {none, relu, silu}
//   output[:, m] = bf16_rne(fp32(output[:, m]) + scale * (B @ z))
//
// Untouched rows (lora_slot < 0, lora_scale == 0, layer target rank == 0, or all z == 0)
// perform zero writes to `output` (bit-exact Stock preservation).
void lora_residual_add(const Tensor& input, Tensor& output, LoraTarget target, std::uint32_t layer,
                       const LoraOverlayDeviceSlot* device_slots,
                       const RowOverlayBinding* row_bindings, std::int32_t tokens_per_row,
                       const std::int32_t* token_to_row, CudaExecutionView execution);

// Deterministic 64-bit hash used by both host table builder and device lookup for ple_engram_v1.
#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr std::uint32_t ple_engram_hash_slot(std::uint64_t global_row,
                                                    std::uint32_t mask) noexcept {
    std::uint64_t h = global_row * 0x9E3779B97F4A7C15ULL;
    h ^= (h >> 30U);
    return static_cast<std::uint32_t>(h) & mask;
}

} // namespace ninfer::ops
