#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/sycl_interop.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"

#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ninfer::ops::arc_b70_linear {

using bf16            = sycl::ext::oneapi::bfloat16;
namespace sycl_matrix = sycl::ext::oneapi::experimental::matrix;

inline constexpr int kSubGroupSize     = 16;
inline constexpr int kMaxScratchTokens = 2048;

inline std::size_t align_up_size(std::size_t value, std::size_t alignment) {
    if (value > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
        throw std::overflow_error("arc_b70 linear: byte size overflows");
    }
    return ((value + alignment - 1) / alignment) * alignment;
}

inline int align_up_int(int value, int alignment) noexcept {
    return ((value + alignment - 1) / alignment) * alignment;
}

// >= 64 and multiple of 64 satisfies Xe2 lsc_load_2d minimum 64B surface pitch
// and guarantees every 16-column XMX tile starting at < t stays within t_stride.
inline int padded_t_stride(int t) noexcept {
    return (t <= 64) ? 64 : (((t + 63) / 64) * 64);
}

// Small-T (5..16) token-major activation strides for transposed ESIMD kernels (C^T = X^T * W^T):
// k_stride is >= 64 and multiple of 64 (Xe2 lsc_load_2d minimum 64B pitch);
// scale_stride is 8 for T <= 8 (kBn=8) or 16 for 9 <= T <= 16 (kBn=16).
inline int small_t_scale_stride(int t) noexcept { return (t <= 8) ? 8 : 16; }

inline int small_t_k_stride(int k) noexcept { return align_up_int(k, 64); }

// Deterministic Split-K factor depending ONLY on (n, k, group_size) — never on t!
// Split-Token decode (TgN=2/4 with dpas<8,2>/<8,4>) and fine-grained 128-GRF prefill
// outperform Split-K on 100% of decode (T=5..16) and prefill (T>=17) shapes while
// preserving exact 0-bit col-0 invariance across all T >= 5 with zero partial buffers.
inline int select_esimd_split_k(int /*n*/, int /*k*/, int /*group_size*/) noexcept { return 1; }

// Partition [0, logical_groups) into split_k deterministic slices aligned to 8-group
// boundaries when logical_groups >= split_k * 8 (else 2-group boundaries), keeping
// 2D FP16 w_scales loads aligned and avoiding scalar tail loops across K-slices.
inline void split_k_group_range(int logical_groups, int split_k, int s, int& g_begin,
                                int& g_end) noexcept {
    if (split_k <= 1) {
        g_begin = 0;
        g_end   = logical_groups;
        return;
    }
    const int unit    = (logical_groups >= split_k * 8) ? 8 : 2;
    const int total_u = logical_groups / unit;
    const int base_u  = total_u / split_k;
    const int rem_u   = total_u % split_k;
    const int u_begin = s * base_u + (s < rem_u ? s : rem_u);
    const int u_end   = u_begin + base_u + (s < rem_u ? 1 : 0);
    g_begin           = u_begin * unit;
    g_end             = (s + 1 == split_k) ? logical_groups : (u_end * unit);
}

// Choose chunk size <= max_chunk while avoiding a tiny tail chunk in [1, 4] that
// would switch from XMX (T >= 5) to ALU GEMV (T <= 4), and keeping every chunk
// start column a multiple of 8 so BF16 column slices remain 16-byte aligned.
inline int next_token_chunk(int remaining, int max_chunk) noexcept {
    if (remaining <= max_chunk) return remaining;
    const int tail = remaining - max_chunk;
    if (tail < 5) {
        const int half = (remaining / 2) & ~7;
        return std::max(8, std::min(max_chunk, half));
    }
    return max_chunk;
}

// ---------------------------------------------------------------------------
// Device-Safe Scalar & Vector Codecs (Exact IEEE-754 RNE with NaN-Quieting)
// ---------------------------------------------------------------------------

inline std::uint32_t bit_cast_u32(float f) noexcept { return sycl::bit_cast<std::uint32_t>(f); }

inline float bit_cast_f32(std::uint32_t u) noexcept { return sycl::bit_cast<float>(u); }

inline bf16 bf16_from_bits(std::uint16_t bits) noexcept { return sycl::bit_cast<bf16>(bits); }

inline std::uint16_t f32_to_bf16_bits(float f) noexcept {
    const std::uint32_t u = bit_cast_u32(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<std::uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline float bf16_bits_to_f32(std::uint16_t w) noexcept {
    return bit_cast_f32(static_cast<std::uint32_t>(w) << 16);
}

// Exact packed_swiglu contract: RN_BF16(RN_BF16(SiLU(gate)) * up).
inline std::uint16_t eval_swiglu_bf16_bits(std::uint16_t gate_bits,
                                           std::uint16_t up_bits) noexcept {
    const float x                 = bf16_bits_to_f32(gate_bits);
    const std::uint16_t gate_bf16 = f32_to_bf16_bits(x / (1.0f + sycl::exp(-x)));
    return f32_to_bf16_bits(bf16_bits_to_f32(gate_bf16) * bf16_bits_to_f32(up_bits));
}

inline std::uint32_t pack_rne_bf16x2(float a, float b) noexcept {
    return static_cast<std::uint32_t>(f32_to_bf16_bits(a)) |
           (static_cast<std::uint32_t>(f32_to_bf16_bits(b)) << 16);
}

// Branchless exact FP32 -> BF16x2 pack for finite E2M1 * E4M3FN products (<= 6 mantissa bits).
inline std::uint32_t pack_exact_bf16x2(float v0, float v1) noexcept {
    return (bit_cast_u32(v0) >> 16) | (bit_cast_u32(v1) & 0xffff0000u);
}

inline float decode_e2m1_f32(std::uint32_t nib) noexcept {
    const std::uint32_t mag  = nib & 7u;
    const std::uint32_t bits = ((nib & 8u) << 28) |
                               (mag >= 2u ? ((mag + 252u) << 22) : (mag * 0x3f000000u));
    return bit_cast_f32(bits);
}

inline float decode_e4m3fn_f32(std::uint8_t s) noexcept {
    const std::uint32_t sign  = (static_cast<std::uint32_t>(s) & 0x80u) << 24;
    const std::uint32_t abs_s = static_cast<std::uint32_t>(s) & 0x7fu;
    if (abs_s == 0x7fu) { return bit_cast_f32(sign | 0x7fc00000u); }
    const std::uint32_t mag_bits =
        abs_s >= 8u ? ((abs_s << 20) + 0x3c000000u)
                    : bit_cast_u32(static_cast<float>(abs_s) * 0x1p-9f);
    return bit_cast_f32(sign | mag_bits);
}

inline float decode_ue8m0_f32(std::uint8_t code) noexcept {
    if (code == 255u) { return bit_cast_f32(0x7fc00000u); }
    if (code == 0u) { return bit_cast_f32(0x00400000u); }
    return bit_cast_f32(static_cast<std::uint32_t>(code) << 23);
}

inline std::int64_t nvfp4_scale_byte_offset(int row, int group, int k) noexcept {
    return static_cast<std::int64_t>((row / 128) * (k / 64) + (group / 4)) * 512 +
           (row & 31) * 16 + ((row & 127) >> 5) * 4 + (group & 3);
}

inline sycl::uint4 dequant_e2m1_u32_to_bf16x8_u4(std::uint32_t word, float scale) noexcept {
    const float v0 = decode_e2m1_f32((word >> 0) & 0x0fu) * scale;
    const float v1 = decode_e2m1_f32((word >> 4) & 0x0fu) * scale;
    const float v2 = decode_e2m1_f32((word >> 8) & 0x0fu) * scale;
    const float v3 = decode_e2m1_f32((word >> 12) & 0x0fu) * scale;
    const float v4 = decode_e2m1_f32((word >> 16) & 0x0fu) * scale;
    const float v5 = decode_e2m1_f32((word >> 20) & 0x0fu) * scale;
    const float v6 = decode_e2m1_f32((word >> 24) & 0x0fu) * scale;
    const float v7 = decode_e2m1_f32((word >> 28) & 0x0fu) * scale;
    if (sycl::isfinite(scale)) {
        return sycl::uint4(pack_exact_bf16x2(v0, v1), pack_exact_bf16x2(v2, v3),
                           pack_exact_bf16x2(v4, v5), pack_exact_bf16x2(v6, v7));
    }
    return sycl::uint4(pack_rne_bf16x2(v0, v1), pack_rne_bf16x2(v2, v3),
                       pack_rne_bf16x2(v4, v5), pack_rne_bf16x2(v6, v7));
}

inline sycl::uint4 dequant_s4_u32_to_bf16x8_u4(std::uint32_t word, float scale) noexcept {
    const float v0 = static_cast<float>(static_cast<std::int32_t>(word << 28) >> 28) * scale;
    const float v1 = static_cast<float>(static_cast<std::int32_t>(word << 24) >> 28) * scale;
    const float v2 = static_cast<float>(static_cast<std::int32_t>(word << 20) >> 28) * scale;
    const float v3 = static_cast<float>(static_cast<std::int32_t>(word << 16) >> 28) * scale;
    const float v4 = static_cast<float>(static_cast<std::int32_t>(word << 12) >> 28) * scale;
    const float v5 = static_cast<float>(static_cast<std::int32_t>(word << 8) >> 28) * scale;
    const float v6 = static_cast<float>(static_cast<std::int32_t>(word << 4) >> 28) * scale;
    const float v7 = static_cast<float>(static_cast<std::int32_t>(word) >> 28) * scale;
    return sycl::uint4(pack_rne_bf16x2(v0, v1), pack_rne_bf16x2(v2, v3),
                       pack_rne_bf16x2(v4, v5), pack_rne_bf16x2(v6, v7));
}

inline sycl::uint4 dequant_s8_u2_to_bf16x8_u4(sycl::uint2 words, float scale) noexcept {
    const auto b0  = sycl::bit_cast<sycl::char4>(words.x());
    const auto b1  = sycl::bit_cast<sycl::char4>(words.y());
    const float v0 = static_cast<float>(b0.x()) * scale;
    const float v1 = static_cast<float>(b0.y()) * scale;
    const float v2 = static_cast<float>(b0.z()) * scale;
    const float v3 = static_cast<float>(b0.w()) * scale;
    const float v4 = static_cast<float>(b1.x()) * scale;
    const float v5 = static_cast<float>(b1.y()) * scale;
    const float v6 = static_cast<float>(b1.z()) * scale;
    const float v7 = static_cast<float>(b1.w()) * scale;
    return sycl::uint4(pack_rne_bf16x2(v0, v1), pack_rne_bf16x2(v2, v3),
                       pack_rne_bf16x2(v4, v5), pack_rne_bf16x2(v6, v7));
}

inline sycl::uint2 unpack_s4_u32_to_i8x8_u2(std::uint32_t w) noexcept {
    auto sext4 = [](std::uint32_t x) -> std::uint32_t {
        return static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(static_cast<std::int32_t>(x << 28) >> 28)));
    };
    const std::uint32_t lo =
        sext4(w) | (sext4(w >> 4) << 8) | (sext4(w >> 8) << 16) | (sext4(w >> 12) << 24);
    const std::uint32_t hi =
        sext4(w >> 16) | (sext4(w >> 20) << 8) | (sext4(w >> 24) << 16) | (sext4(w >> 28) << 24);
    return sycl::uint2(lo, hi);
}

inline sycl::multi_ptr<bf16, sycl::access::address_space::local_space, sycl::access::decorated::no>
local_u4_as_bf16_ptr(const sycl::local_accessor<sycl::uint4, 1>& acc) noexcept {
    return sycl::address_space_cast<sycl::access::address_space::local_space,
                                    sycl::access::decorated::no>(
        reinterpret_cast<bf16*>(acc.get_multi_ptr<sycl::access::decorated::no>().get()));
}

inline sycl::multi_ptr<std::int8_t, sycl::access::address_space::local_space,
                       sycl::access::decorated::no>
local_u4_as_i8_ptr(const sycl::local_accessor<sycl::uint4, 1>& acc) noexcept {
    return sycl::address_space_cast<sycl::access::address_space::local_space,
                                    sycl::access::decorated::no>(
        reinterpret_cast<std::int8_t*>(acc.get_multi_ptr<sycl::access::decorated::no>().get()));
}

// Store a single 8x16 FP32 joint_matrix accumulator tile into column-major BF16 out[N, T].
// Free inline helper avoids IGC ICE on lambdas capturing or referencing CooperativeMatrixKHR.
inline void store_bf16_acc_tile(
    const sycl::sub_group& sg,
    sycl_matrix::joint_matrix<sycl::sub_group, float, sycl_matrix::use::accumulator, 8, 16>& tile,
    std::uint16_t* out, int n, int t, int row_base, int col_base, int lane) noexcept {
    const int out_col = col_base + lane;
    auto wi           = sycl::ext::oneapi::detail::get_wi_data(sg, tile);
    if (out_col < t) {
        const std::size_t col_off =
            static_cast<std::size_t>(out_col) * static_cast<std::size_t>(n);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int out_row = row_base + r;
            if (out_row < n) {
                out[col_off + static_cast<std::size_t>(out_row)] =
                    f32_to_bf16_bits(static_cast<float>(wi[r]));
            }
        }
    }
}

inline void store_bf16_acc_tile_scaled(
    const sycl::sub_group& sg,
    sycl_matrix::joint_matrix<sycl::sub_group, float, sycl_matrix::use::accumulator, 8, 16>& tile,
    std::uint16_t* out, int n, int t, int row_base, int col_base, int lane, float scale) noexcept {
    const int out_col = col_base + lane;
    auto wi           = sycl::ext::oneapi::detail::get_wi_data(sg, tile);
    if (out_col < t) {
        const std::size_t col_off =
            static_cast<std::size_t>(out_col) * static_cast<std::size_t>(n);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int out_row = row_base + r;
            if (out_row < n) {
                out[col_off + static_cast<std::size_t>(out_row)] =
                    f32_to_bf16_bits(static_cast<float>(wi[r]) * scale);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Internal Activation Prep & Format Dispatch Declarations
// ---------------------------------------------------------------------------

void launch_transpose_x_bf16(sycl::queue& q, const std::uint16_t* x_col, bf16* x_row, int k,
                             int k_pad, int t, int t_stride);

template <int GroupSize>
void launch_quant_x_bf16_to_i8(sycl::queue& q, const std::uint16_t* x_col, std::int8_t* x_i8,
                               float* x_scale, int k, int t, int t_stride);

template <int GroupSize>
void launch_quant_x_bf16_to_i8_tokmajor(sycl::queue& q, const std::uint16_t* x_col,
                                        std::int8_t* x_i8, float* x_scale, int k, int k_stride,
                                        int t, int t_scale_stride);

template <int GroupSize>
void launch_fused_swiglu_quant_x_to_i8(sycl::queue& q, const std::uint16_t* gate_up,
                                       std::int8_t* x_i8, float* x_scale, int k, int t,
                                       int t_stride);

template <int GroupSize>
void launch_fused_swiglu_quant_x_to_i8_tokmajor(sycl::queue& q, const std::uint16_t* gate_up,
                                                std::int8_t* x_i8, float* x_scale, int k,
                                                int k_stride, int t, int t_scale_stride);

void launch_split_k_reduce_f32_to_bf16(sycl::queue& q, const float* partial, std::uint16_t* out,
                                       int n, int n_pad16, int t, int split_k);

void launch_q4_g64_w4a8_esimd_small_t(sycl::queue& q, const std::uint8_t* w_codes,
                                      const sycl::half* w_scales, const std::int8_t* x_i8,
                                      const float* x_scale, float* partial, std::uint16_t* out,
                                      int n, int n_pad16, int k, int padded_k, int k_stride, int t,
                                      int t_scale_stride, int split_k);

void launch_q4_g64_w4a8_esimd_dispatch(sycl::queue& q, const std::uint8_t* w_codes,
                                       const sycl::half* w_scales, const std::int8_t* x_i8,
                                       const float* x_scale, std::uint16_t* out, int n, int k,
                                       int padded_k, int k_stride, int t, int t_scale_stride,
                                       int split_k);

void launch_q4_g64_w4a16_xmx_dispatch(sycl::queue& q, const std::uint8_t* w_codes,
                                      const sycl::half* w_scales, const bf16* x_rm,
                                      std::uint16_t* out, int n, int k, int padded_k, int t,
                                      int t_stride);

void launch_q4_g64_w4a16_slm_dispatch(sycl::queue& q, const std::uint8_t* w_codes,
                                      const sycl::half* w_scales, const std::uint16_t* x,
                                      std::uint16_t* out, int n, int k, int padded_k, int t);

void launch_q8_g32_w8a8_esimd_small_t(sycl::queue& q, const std::int8_t* w_codes,
                                      const sycl::half* w_scales, const std::int8_t* x_i8,
                                      const float* x_scale, float* partial, std::uint16_t* out,
                                      int n, int n_pad16, int k, int padded_k, int k_stride, int t,
                                      int t_scale_stride, int split_k);

void launch_q8_g32_w8a8_esimd_dispatch(sycl::queue& q, const std::int8_t* w_codes,
                                       const sycl::half* w_scales, const std::int8_t* x_i8,
                                       const float* x_scale, std::uint16_t* out, int n, int k,
                                       int padded_k, int k_stride, int t, int t_scale_stride,
                                       int split_k);

[[nodiscard]] std::size_t q4_g64_workspace_bytes(int n, int k, LinearPolicy policy, int min_tokens,
                                                 int max_tokens);
[[nodiscard]] bool q4_g64_supports_esimd_prequantized(const Weight& w, int t) noexcept;
void q4_g64_dispatch_prequantized(sycl::queue& q, const Weight& w, const std::int8_t* x_i8,
                                  const float* x_scale, std::uint16_t* out, int k_stride, int t,
                                  int t_scale_stride, MemoryArena& workspace);
void q4_g64_dispatch_gate_up_swiglu_down_prequantized(sycl::queue& q, const Weight& w_gate_up,
                                                      const Weight& w_down, const std::int8_t* x_i8,
                                                      const float* x_scale, std::uint16_t* out,
                                                      int k_stride, int t, int t_scale_stride,
                                                      MemoryArena& workspace);
void q4_g64_dispatch_gate_up_swiglu_down(const Tensor& x, const Weight& w_gate_up,
                                         const Weight& w_down, Tensor& out, MemoryArena& workspace,
                                         CudaExecutionView execution);
void q4_g64_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                     MemoryArena* workspace, CudaExecutionView execution);
void q4_g64_dispatch_fused_swiglu(const Tensor& gate_up, const Weight& w, Tensor& out,
                                  MemoryArena& workspace, CudaExecutionView execution);

[[nodiscard]] std::size_t q8_g32_workspace_bytes(int n, int k, LinearPolicy policy, int min_tokens,
                                                 int max_tokens);
void q8_g32_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                     MemoryArena* workspace, CudaExecutionView execution);
void q8_g32_dispatch_fused_swiglu(const Tensor& gate_up, const Weight& w, Tensor& out,
                                  MemoryArena& workspace, CudaExecutionView execution);

[[nodiscard]] std::size_t bf16_workspace_bytes(int n, int k, LinearPolicy policy, int min_tokens,
                                               int max_tokens);
void bf16_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                   MemoryArena* workspace, CudaExecutionView execution);

[[nodiscard]] std::size_t nvfp4_mul_workspace_bytes(int n, int k, LinearPolicy policy,
                                                    int min_tokens, int max_tokens);
void nvfp4_mul_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                        MemoryArena* workspace, CudaExecutionView execution);

[[nodiscard]] std::size_t mxfp8_workspace_bytes(int n, int k, LinearPolicy policy, int min_tokens,
                                                int max_tokens);
void mxfp8_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                    MemoryArena* workspace, CudaExecutionView execution);

} // namespace ninfer::ops::arc_b70_linear
