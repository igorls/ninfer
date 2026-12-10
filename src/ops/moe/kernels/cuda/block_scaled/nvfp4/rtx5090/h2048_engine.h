#pragma once

#include "ninfer/ops/moe.h"
#include "ops/moe/kernels/cuda/block_scaled/launch.h"
#include "ops/moe/kernels/cuda/launch.h"
#include "ops/moe/kernels/cuda/routing/launch.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048 {

using Shape = SwiGLUH2048I512E256K8;

inline constexpr int kDecode                  = 1;
inline constexpr int kSmallBatch              = 16;
inline constexpr int kUncalibratedA16MaxTokens = 48;
inline constexpr int kSingleBlock             = 64;
inline constexpr int kMediumSmall             = 128;
inline constexpr int kMedium                  = 513;
inline constexpr int kLarge                   = 3840;

inline constexpr std::array kAllocationBoundaries{
    kDecode + 1,   kSmallBatch + 1, kUncalibratedA16MaxTokens + 1,
    kSingleBlock + 1, kMediumSmall + 1, kMedium, kLarge};

inline constexpr int kHistogramAssignments = 1024;

inline int histogram_tiles(int assignments) {
    return (assignments + kHistogramAssignments - 1) / kHistogramAssignments;
}

inline int job_columns(int tokens) { return tokens <= kSingleBlock ? 32 : 64; }

inline int tma_columns(int tokens) {
    if (tokens <= kSingleBlock) return 16;
    if (tokens <= kMediumSmall) return 32;
    if (tokens < kMedium) return 64;
    return 128;
}

inline bool allow_a4(const SwiGLUProfile& profile) {
    return allows_a4(profile.gate_up_policy) && allows_a4(profile.down_policy);
}

// Offline-calibrated W4A4 profiles store non-unit activation divisors; uncalibrated standard
// NVFP4 artifacts store unit 1.0 divisors and stay on exact A16 through T<=48 (matching pre-#60
// BlockScaled's vector limit) while still using TMA W4A4 for wide prefill (T>=49).
inline bool is_calibrated_a4(const ExpertActivationCalibration& calibration) {
    return calibration.gate_up.scalar_divisor() != 1.0F ||
           calibration.down.scalar_divisor() != 1.0F;
}

inline bool use_a4(const SwiGLUProfile& profile,
                   const ExpertActivationCalibration& calibration, int tokens) {
    return allow_a4(profile) &&
           (tokens > kUncalibratedA16MaxTokens || is_calibrated_a4(calibration));
}

// Compact representation of one unique active expert in Regime 2 (T = 2..16).
// tokens is a 16-bit bitmask of active tokens; slots packs 16 three-bit route ranks.
struct alignas(16) SmallExpert {
    int expert;
    unsigned tokens;
    unsigned slots[2];
};

struct SmallGroups {
    SmallExpert* list = nullptr;
    int* count        = nullptr;
};

struct PackedRows {
    std::uint8_t* codes  = nullptr;
    std::uint8_t* scales = nullptr;
};

struct Storage {
    SmallGroups small_groups{};
    PackedRows small_input{};
    PackedRows small_product{};

    // Regime 1 (T=1) & A16 paths store exact FP32 SwiGLU intermediates.
    float* vector_product = nullptr;

    // Regime 3 (T>=17) grouping, dynamic TMA work cursors, deterministic contributions, and A4 buffers.
    // On AllowA4 routes, contributions_bf16 stores packed BF16 expert outputs (halving L2/DRAM
    // traffic and workspace while keeping FP32 register accumulation in Down and reduction, and
    // preserving bit-exact wide-row parity from M=24..4096). Non-TMA paths (A16Only, uncalibrated
    // T<=48, indexed-bank fallback) write FP32 contributions (or BF16 via indexed fallback).
    block_scaled::Groups groups{};
    int* gate_work_cursor             = nullptr;
    int* down_work_cursor             = nullptr;
    int* histograms                   = nullptr;
    float* contributions              = nullptr;
    __nv_bfloat16* contributions_bf16 = nullptr;
    std::uint8_t* input_codes         = nullptr;
    std::uint8_t* input_scales    = nullptr;
    std::uint8_t* product_codes   = nullptr;
    std::uint8_t* product_scales  = nullptr;

    // Shared-expert intermediates: FP32 for T<=16 (fused vector down),
    // 2-plane split BF16 (hi + residual lo) for T>=17 (shared_mma).
    float* shared_activation_f32          = nullptr;
    __nv_bfloat16* shared_activation_bf16 = nullptr;
};

template <class Arena>
Storage allocate(Arena& arena, const SwiGLUProfile& profile, const SwiGLUProfile* shared,
                 int tokens, ExpertSubsetKind subset) {
    Storage s{};
    constexpr int H = Shape::hidden;
    constexpr int I = Shape::intermediate;
    constexpr int E = Shape::experts;
    constexpr int K = Shape::top_k;
    const int assignments = K * tokens;

    if (shared) {
        if (tokens <= kSmallBatch) {
            s.shared_activation_f32 =
                static_cast<float*>(arena.alloc(DType::FP32, {I, tokens}).data);
        } else {
            s.shared_activation_bf16 =
                static_cast<__nv_bfloat16*>(arena.alloc(DType::BF16, {I, tokens, 2}).data);
        }
    }
    if (subset == ExpertSubsetKind::None) return s;

    const auto bytes = [&](std::size_t count) {
        return static_cast<std::uint8_t*>(arena.alloc_bytes(count).data);
    };
    const auto ints = [&](int count) {
        return static_cast<int*>(arena.alloc(DType::I32, {count}).data);
    };

    if (tokens <= kDecode) {
        s.vector_product = static_cast<float*>(arena.alloc(DType::FP32, {I, assignments}).data);
        return s;
    }

    if (tokens <= kSmallBatch) {
        s.small_groups.list = static_cast<SmallExpert*>(
            arena.alloc_bytes(sizeof(SmallExpert) * assignments).data);
        s.small_groups.count = ints(1);
        if (allow_a4(profile)) {
            s.small_input   = {bytes(std::size_t(tokens) * (H / 2)),
                               bytes(std::size_t(tokens) * (H / 16))};
            s.small_product = {bytes(std::size_t(assignments) * (I / 2)),
                               bytes(std::size_t(assignments) * (I / 16))};
            // Reserve FP32 intermediate buffer for uncalibrated AllowA4 artifacts running A16.
            s.vector_product =
                static_cast<float*>(arena.alloc(DType::FP32, {I, assignments}).data);
        } else {
            s.vector_product =
                static_cast<float*>(arena.alloc(DType::FP32, {I, assignments}).data);
        }
        return s;
    }

    // Regime 3 (T >= 17).
    const int min_cols =
        allow_a4(profile) ? std::min(job_columns(tokens), tma_columns(tokens))
                          : job_columns(tokens);
    const int max_jobs = assignments / min_cols + E;
    s.groups.counts      = ints(E);
    s.groups.offsets     = ints(E + 1);
    s.groups.cursors     = tokens > kSingleBlock ? ints(E) : nullptr;
    s.groups.job_experts = ints(max_jobs);
    s.groups.job_columns = ints(max_jobs);
    s.groups.jobs        = ints(1);
    s.groups.assignments = ints(assignments);
    s.groups.inverse     = ints(assignments);
    s.groups.load_range  = ints(3);
    s.gate_work_cursor   = ints(1);
    s.down_work_cursor   = ints(1);
    if (tokens > kSingleBlock) {
        s.histograms = ints(histogram_tiles(assignments) * E);
    }
    s.contributions = static_cast<float*>(arena.alloc(DType::FP32, {H, assignments}).data);
    if (allow_a4(profile)) {
        // Alias BF16 contributions onto the first half of the FP32 contributions buffer on TMA
        // W4A4: halves Down write and Reduction read L2/DRAM traffic (64 MiB vs 128 MiB at M=2048,
        // fitting inside PRO 6000's 128 MiB L2 and RTX 5090's 96 MiB L2) while preserving FP32
        // storage for A16Only, uncalibrated T<=48, and non-affine indexed-bank fallback.
        s.contributions_bf16 = reinterpret_cast<__nv_bfloat16*>(s.contributions);
        s.input_codes    = bytes(std::size_t(assignments) * (H / 2));
        s.input_scales   = bytes(std::size_t(assignments) * (H / 16));
        s.product_codes  = bytes(std::size_t(assignments) * (I / 2));
        s.product_scales = bytes(std::size_t(assignments) * (I / 16));
        if (tokens <= kUncalibratedA16MaxTokens) {
            s.vector_product =
                static_cast<float*>(arena.alloc(DType::FP32, {I, assignments}).data);
        }
    } else {
        s.vector_product = static_cast<float*>(arena.alloc(DType::FP32, {I, assignments}).data);
    }
    return s;
}

// Complete MoE front-end: fuses router + shared gate/up (+ A4 quant in Regime 2) + top-8
// selection (+ expert compaction in Regime 2).
void launch_control_shared(const Tensor& x, const SwiGLUProfile& routed_profile,
                           const MoeWeights& weights, const ExpertRoutes& routes,
                           ExpertSubset subset, const Tensor& shared_gate, float* scores,
                           const Storage& storage, TokenValidity validity,
                           CudaExecutionView execution);

// Routed (+ optional fused/separate shared) execution across all three regimes.
void launch(const Tensor& x, const SwiGLUProfile& profile, const CudaSwiGLUExperts& experts,
            const ExpertRoutes& routes, ExpertSubset subset, const ScaledSwiGLUTerm* shared,
            MoeEpilogue mode, Tensor& destination, const Storage& storage, TokenValidity validity,
            CudaExecutionView execution, bool programmatic_input = false,
            bool shared_prepared = false, bool small_groups_prepared = false,
            bool small_input_prepared = false);

// Single-weight-read split-3 execution across all three regimes: computes all K=8 routed experts
// plus the shared expert in one fused pass and splits the final output into BF16 (shared,
// routed_ones, routed_zeros) according to `expert_mask` (I32 [E], 0 -> zeros, nonzero -> ones).
void launch_split3(const Tensor& x, const SwiGLUProfile& profile, const CudaSwiGLUExperts& experts,
                   const ExpertRoutes& routes, const Tensor& expert_mask,
                   const ScaledSwiGLUTerm& shared, MoeSplit3Outputs outputs,
                   const Storage& storage, TokenValidity validity, CudaExecutionView execution,
                   bool programmatic_input = false, bool shared_prepared = false,
                   bool small_groups_prepared = false, bool small_input_prepared = false);

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048
