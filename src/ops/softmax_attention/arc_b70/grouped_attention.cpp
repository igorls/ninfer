#include "ninfer/ops/grouped_attention.h"

#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

using Bf16 = sycl::ext::oneapi::bfloat16;
using Fp16 = sycl::half;
namespace op        = common::operand;
namespace esimd     = sycl::ext::intel::esimd;
namespace esimd_xmx = sycl::ext::intel::esimd::xmx;
namespace esimd_lsc = sycl::ext::intel::experimental::esimd;

constexpr int kDim           = 128;
constexpr int kQueries       = 32;
constexpr int kHeads         = 2;
constexpr int kGroup         = kQueries / kHeads;  // 16
constexpr int kQDim          = kQueries * kDim;    // 4096
constexpr int kKvDim         = kHeads * kDim;      // 256
constexpr int kGateOff       = kQDim + 2 * kKvDim; // 4608
constexpr int kStride        = kGateOff + kQDim;   // 8704
constexpr int kWindow        = 2048;
constexpr int kPage          = kPagedKVPageSize;   // 64
constexpr int kPartialStride = kDim + 4;           // 132
constexpr float kScaleLog2E  = 1.4426950408889634074f * 0.08838834764831845f;
constexpr float kNegInf      = -std::numeric_limits<float>::infinity();
constexpr const char* kName  = "grouped_attention";

// Fixed per-layer max split counts keep decode reduction order independent of batch size and
// speculative verify width (width=1 and width=2..16 share the exact same ESIMD XMX kernel and
// split-KV partition so solo vs paired decode stays 0-bit identical even at the last token).
constexpr int kGlobalDecodeParts  = 64;
constexpr int kSlidingDecodeParts = 16;
constexpr int kMaxDecodeParts     = 64;
static_assert(kGlobalDecodeParts <= kMaxDecodeParts && kSlidingDecodeParts <= kMaxDecodeParts);

inline int decode_grouped_active_parts(int tiles32, int max_parts) noexcept {
    int p = 64;
    if (tiles32 <= 2) {
        p = 1;
    } else if (tiles32 <= 4) {
        p = tiles32;
    } else if (tiles32 <= 16) {
        p = 8;
    } else if (tiles32 <= 32) {
        p = 16;
    } else if (tiles32 <= 128) {
        p = 32;
    }
    return p < max_parts ? p : max_parts;
}

struct Batch {
    const int* pos;
    const int* lengths;
    const int* cu;
    const int* segments;
    int width;
    int n;

    int row(int col) const noexcept { return segments ? segments[col] : col / width; }

    int start(int r) const noexcept { return cu ? cu[r] : r * width; }
};

template <bool Sliding>
inline int decode_grouped_row_active_parts(const Batch& batch, int r, int max_parts) noexcept {
    const int first        = r * batch.width;
    const int past         = batch.pos[first];
    const int visible_base = Sliding ? (past + 1 < kWindow ? past + 1 : kWindow) : (past + 1);
    const int tiles32      = (visible_base + 31) / 32;
    return decode_grouped_active_parts(tiles32, max_parts);
}

struct KvStore {
    Bf16* k;
    Fp16* v;
    const std::int64_t* offsets;
    const int* tables;
    int pitch;

    template <bool Sliding>
    std::int64_t offset(int r, int h, int p) const noexcept {
        if constexpr (Sliding) {
            return offsets[r] / 2 +
                   static_cast<std::int64_t>(h * kWindow + (p & (kWindow - 1))) * kDim;
        } else {
            const auto index = static_cast<std::int64_t>(tables[r]) * pitch + p / kPage;
            return offsets[index] / 2 + static_cast<std::int64_t>(h * kPage + p % kPage) * kDim;
        }
    }
};

inline float bf16_bits_to_f32(std::uint16_t bits) noexcept {
    return sycl::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

inline std::uint16_t f32_to_bf16_bits(float value) noexcept {
    std::uint32_t u = sycl::bit_cast<std::uint32_t>(value);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}

inline Bf16 f32_to_bf16(float value) noexcept {
    return sycl::bit_cast<Bf16>(f32_to_bf16_bits(value));
}

inline float bf16_to_f32(Bf16 value) noexcept {
    return bf16_bits_to_f32(sycl::bit_cast<std::uint16_t>(value));
}

inline float round_bf16(float value) noexcept { return bf16_bits_to_f32(f32_to_bf16_bits(value)); }

// Exact IEEE-754 float32 -> binary16 RNE conversion preserving subnormals regardless of FTZ mode.
inline std::uint16_t f32_to_fp16_bits_rne(float value) noexcept {
    const std::uint32_t u    = sycl::bit_cast<std::uint32_t>(value);
    const std::uint32_t sign = (u >> 16) & 0x8000u;
    const std::uint32_t abs  = u & 0x7fffffffu;
    if (abs >= 0x47800000u) {
        if (abs > 0x7f800000u) { return static_cast<std::uint16_t>(sign | 0x7e00u); }
        return static_cast<std::uint16_t>(sign | 0x7c00u);
    }
    if (abs < 0x38800000u) {
        if (abs < 0x33000000u) { return static_cast<std::uint16_t>(sign); }
        const std::uint32_t exp   = abs >> 23;
        const std::uint32_t mant  = (abs & 0x007fffffu) | 0x00800000u;
        const std::uint32_t shift = 126u - exp;
        const std::uint32_t half  = 1u << (shift - 1u);
        const std::uint32_t rem   = mant & ((1u << shift) - 1u);
        std::uint32_t rounded     = mant >> shift;
        if (rem > half || (rem == half && (rounded & 1u))) { ++rounded; }
        return static_cast<std::uint16_t>(sign | rounded);
    }
    const std::uint32_t exp   = (abs >> 23) - 112u;
    const std::uint32_t mant  = abs & 0x007fffffu;
    const std::uint32_t lsb   = (mant >> 13) & 1u;
    const std::uint32_t round = mant + 0x00000fffu + lsb;
    return static_cast<std::uint16_t>(sign | ((exp << 10) + (round >> 13)));
}

inline float fp16_bits_to_f32(std::uint16_t bits) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    const std::uint32_t exp  = (bits >> 10) & 0x1fu;
    const std::uint32_t mant = bits & 0x03ffu;
    if (exp == 0u) {
        if (mant == 0u) { return sycl::bit_cast<float>(sign); }
        const float mag = static_cast<float>(mant) * 5.9604644775390625e-8f;
        return sign ? -mag : mag;
    }
    if (exp == 31u) { return sycl::bit_cast<float>(sign | 0x7f800000u | (mant << 13)); }
    return sycl::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline Bf16 gated_bf16(float x, Bf16 g) noexcept {
    const float sig = round_bf16(1.0f / (1.0f + sycl::native::exp(-bf16_to_f32(g))));
    return f32_to_bf16(round_bf16(x) * sig);
}

inline sycl::uint4 bf16x8_to_fp16x8_rne_u4(sycl::uint4 packed) noexcept {
    const auto in = sycl::bit_cast<sycl::vec<std::uint16_t, 8>>(packed);
    sycl::vec<std::uint16_t, 8> out;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = f32_to_fp16_bits_rne(bf16_bits_to_f32(in[i]));
    }
    return sycl::bit_cast<sycl::uint4>(out);
}

inline SYCL_ESIMD_FUNCTION int esimd_decode_grouped_active_parts(int tiles32,
                                                                 int max_parts) noexcept {
    int p = 64;
    if (tiles32 <= 2) {
        p = 1;
    } else if (tiles32 <= 4) {
        p = tiles32;
    } else if (tiles32 <= 16) {
        p = 8;
    } else if (tiles32 <= 32) {
        p = 16;
    } else if (tiles32 <= 128) {
        p = 32;
    }
    return p < max_parts ? p : max_parts;
}

template <bool Sliding>
inline SYCL_ESIMD_FUNCTION int esimd_decode_grouped_row_active_parts(const Batch& batch, int r,
                                                                     int max_parts) noexcept {
    const int first        = r * batch.width;
    const int past         = batch.pos[first];
    const int visible_base = Sliding ? (past + 1 < kWindow ? past + 1 : kWindow) : (past + 1);
    const int tiles32      = (visible_base + 31) / 32;
    return esimd_decode_grouped_active_parts(tiles32, max_parts);
}

template <bool Sliding>
inline SYCL_ESIMD_FUNCTION std::int64_t esimd_kv_offset(const KvStore& cache, int r, int h,
                                                        int p) noexcept {
    if constexpr (Sliding) {
        return cache.offsets[r] / 2 +
               static_cast<std::int64_t>(h * kWindow + (p & (kWindow - 1))) * kDim;
    } else {
        const auto index = static_cast<std::int64_t>(cache.tables[r]) * cache.pitch + (p >> 6);
        return cache.offsets[index] / 2 + static_cast<std::int64_t>(h * kPage + (p & 63)) * kDim;
    }
}

template <int N>
inline SYCL_ESIMD_FUNCTION esimd::simd<float, N> esimd_bf16_bits_to_f32(
    esimd::simd<std::uint16_t, N> bits) noexcept {
    esimd::simd<std::uint32_t, N> u = esimd::convert<std::uint32_t>(bits) << 16;
    return u.template bit_cast_view<float>().read();
}

template <int N>
inline SYCL_ESIMD_FUNCTION esimd::simd<std::uint16_t, N> esimd_f32_to_bf16_bits(
    esimd::simd<float, N> v) noexcept {
    esimd::simd<std::uint32_t, N> u       = v.template bit_cast_view<std::uint32_t>().read();
    esimd::simd_mask<N> is_nan            = (u & 0x7fffffffu) > 0x7f800000u;
    esimd::simd<std::uint32_t, N> rounded = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    esimd::simd<std::uint32_t, N> qnan    = (u >> 16) | 0x0040u;
    rounded.merge(qnan, is_nan);
    return esimd::convert<std::uint16_t>(rounded);
}

template <int N>
inline SYCL_ESIMD_FUNCTION esimd::simd<float, N> esimd_round_bf16(
    esimd::simd<float, N> v) noexcept {
    return esimd_bf16_bits_to_f32<N>(esimd_f32_to_bf16_bits<N>(v));
}

template <int N>
inline SYCL_ESIMD_FUNCTION esimd::simd<std::uint16_t, N> esimd_gated_bf16(
    esimd::simd<float, N> x, esimd::simd<std::uint16_t, N> g_bits) noexcept {
    constexpr float kLog2E = 1.4426950408889634074f;
    const auto g           = esimd_bf16_bits_to_f32<N>(g_bits);
    const auto sig         = esimd_round_bf16<N>(1.0f / (1.0f + esimd::exp2(-g * kLog2E)));
    return esimd_f32_to_bf16_bits<N>(esimd_round_bf16<N>(x) * sig);
}

struct InvFreqTable {
    float v[kDim / 2];
};

inline InvFreqTable make_inv_freq(float theta) noexcept {
    InvFreqTable tbl{};
    if (theta > 0.0f) {
        for (int i = 0; i < kDim / 2; ++i) {
            tbl.v[i] = 1.0f / std::pow(theta, static_cast<float>(i) / 64.0f);
        }
    }
    return tbl;
}

template <bool Sliding>
inline SYCL_ESIMD_FUNCTION esimd::simd<std::uint32_t, 128> esimd_load_k_tile_fallback(
    const Bf16* data, const KvStore& cache, int r, int first, int past, int kv_h, int k0, int end,
    int dt) noexcept {
    esimd::simd<std::uint32_t, 128> out(0u);
    auto out2d = out.template bit_cast_view<std::uint32_t, 8, 16>();
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int p = k0 + j;
        if (p < end) {
            const Bf16* row_ptr = nullptr;
            if (p < past || !Sliding) {
                row_ptr = cache.k + esimd_kv_offset<Sliding>(cache, r, kv_h, p);
            } else {
                row_ptr = data + static_cast<std::int64_t>(first + p - past) * kStride + kQDim +
                          kv_h * kDim;
            }
            esimd::simd<std::uint32_t, 8> v = esimd::block_load<std::uint32_t, 8>(
                reinterpret_cast<const std::uint32_t*>(row_ptr + dt * 16),
                esimd::properties{esimd::alignment<4>});
            out2d.template select<8, 1, 1, 1>(0, j) = v;
        }
    }
    return out;
}

template <bool Sliding>
inline SYCL_ESIMD_FUNCTION esimd::simd<std::uint32_t, 128> esimd_load_v_tile_fallback(
    const Bf16* data, const KvStore& cache, int r, int first, int past, int kv_h, int k0, int end,
    int dt) noexcept {
    auto load_v_half16 = [&](int p) SYCL_ESIMD_FUNCTION -> esimd::simd<std::uint16_t, 16> {
        if (p >= end) { return esimd::simd<std::uint16_t, 16>(0u); }
        if (p < past || !Sliding) {
            return esimd::block_load<std::uint16_t, 16>(
                reinterpret_cast<const std::uint16_t*>(
                    cache.v + esimd_kv_offset<Sliding>(cache, r, kv_h, p) + dt * 16),
                esimd::properties{esimd::alignment<4>});
        }
        const Bf16* vs = data + static_cast<std::int64_t>(first + p - past) * kStride + kQDim +
                         kKvDim + kv_h * kDim + dt * 16;
        const auto v_bf16 = esimd::block_load<std::uint16_t, 16>(
            reinterpret_cast<const std::uint16_t*>(vs), esimd::properties{esimd::alignment<4>});
        const auto v_f32  = esimd_bf16_bits_to_f32<16>(v_bf16);
        auto v_fp16 = esimd::convert<sycl::half>(v_f32);
        return v_fp16.template bit_cast_view<std::uint16_t>().read();
    };

    esimd::simd<std::uint16_t, 256> out_u16(0u);
    auto out2d = out_u16.template bit_cast_view<std::uint16_t, 8, 32>();
#pragma unroll
    for (int kp = 0; kp < 8; ++kp) {
        const auto v_even                         = load_v_half16(k0 + 2 * kp + 0);
        const auto v_odd                          = load_v_half16(k0 + 2 * kp + 1);
        out2d.template select<1, 1, 16, 2>(kp, 0) = v_even;
        out2d.template select<1, 1, 16, 2>(kp, 1) = v_odd;
    }
    return out_u16.template bit_cast_view<std::uint32_t>().read();
}

template <bool Aligned64>
inline SYCL_ESIMD_FUNCTION void esimd_load_q_m8(const Bf16* q_gmem,
                                                esimd::simd<std::uint32_t, 64> (&q_reg)[8]) noexcept {
    if constexpr (Aligned64) {
        esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 8, 2> cfg_q(
            reinterpret_cast<const std::uint32_t*>(q_gmem), 255u, 7u, 255u, 0, 0);
#pragma unroll
        for (int dt2 = 0; dt2 < 4; ++dt2) {
            cfg_q.set_x(dt2 * 16);
            auto qr            = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 8, 2, false, false>(cfg_q);
            q_reg[dt2 * 2 + 0] = qr.template select<64, 1>(0).read();
            q_reg[dt2 * 2 + 1] = qr.template select<64, 1>(64).read();
        }
    } else {
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const auto* row_u32 = reinterpret_cast<const std::uint32_t*>(q_gmem + rr * kDim);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                q_reg[dt].template select<8, 1>(rr * 8) = esimd::block_load<std::uint32_t, 8>(
                    row_u32 + dt * 8, esimd::properties{esimd::alignment<4>});
            }
        }
    }
}

template <bool Aligned64>
inline SYCL_ESIMD_FUNCTION void esimd_write_gated_out_m8(
    const Bf16* data, Bf16* out, int col, int kv_h, int m_half,
    esimd::simd<float, 128> (&o_reg)[8], const esimd::simd<float, 8>& z_vec) noexcept {
    const int head_base = kv_h * kGroup + m_half * 8;
    const std::uint16_t* g_base =
        reinterpret_cast<const std::uint16_t*>(data + static_cast<std::int64_t>(col) * kStride +
                                               kGateOff + head_base * kDim);
    std::uint16_t* o_base = reinterpret_cast<std::uint16_t*>(
        out + (static_cast<std::int64_t>(col) * kQueries + head_base) * kDim);

#pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
        const float zv            = z_vec[rr];
        const float inv_z         = zv > 0.0f ? (1.0f / zv) : 0.0f;
        const std::size_t row_off = static_cast<std::size_t>(rr) * kDim;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const auto o_row =
                o_reg[dt].template bit_cast_view<float, 8, 16>().row(rr).read();
            const auto g_u16 = esimd::block_load<std::uint16_t, 16>(
                g_base + row_off + dt * 16,
                esimd::properties{esimd::alignment<Aligned64 ? 32 : 4>});
            const auto out_u16 = esimd_gated_bf16<16>(o_row * inv_z, g_u16);
            esimd::block_store<std::uint16_t, 16>(
                o_base + row_off + dt * 16, out_u16,
                esimd::properties{esimd::alignment<Aligned64 ? 32 : 4>});
        }
    }
}

// Pipelined branchless full-32-key block on any 64B-aligned 2D K/V surface:
// - VIsFp16 = true : FP16 V (paged cache, cyclic ring, or compact staged sliding K/V), FP16 P@V.
// - VIsFp16 = false: BF16 V (unstaged live data fallback), native BF16 P@V (0 BF16->FP16 ALU!).
// - 1-stage software pipelining on K (dt) and V (dt2) hides L1 load latency behind XMX DPAS.
// - Stage 2 batches exp2 in simd<float, 32> (8 SFU calls instead of 16).
template <bool VIsFp16, esimd_lsc::cache_hint L1H, esimd_lsc::cache_hint L2H>
inline SYCL_ESIMD_FUNCTION void esimd_attend_full32_2d_m8(
    const std::uint32_t* k_base, const std::uint16_t* v_base, std::uint32_t surf_h_m1,
    std::uint32_t pitch_m1, int y0, int y1, int wg_lane,
    const esimd::simd<std::uint32_t, 64> (&q_reg)[8], esimd::simd<float, 128> (&o_reg)[8],
    esimd::simd<float, 8>& m_vec, esimd::simd<float, 8>& z_vec,
    const std::uint32_t* next_k_base, std::uint32_t next_k_h_m1, std::uint32_t next_k_pitch_m1,
    int next_k_y) noexcept {
    // Cooperative L1/L2 prefetch of this 32-key block's V while Q@K^T runs.
    // Every 4-thread group prefetches for itself since WGs have no barrier.
    {
        const int pf_x = (wg_lane & 3) * 32;
        const int pf_y = ((wg_lane >> 2) & 1) ? y1 : y0;
        esimd_lsc::config_2d_mem_access<std::uint16_t, 16, 16, 2> cfg_vpf(
            v_base, 255u, surf_h_m1, pitch_m1, pf_x, pf_y);
        esimd_lsc::lsc_prefetch_2d<std::uint16_t, 16, 16, 2, false, false, L1H, L2H>(cfg_vpf);
    }

    // Stage 1: Q @ K^T -> s0, s1.
    esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 16, 1> cfg_k(
        k_base, 255u, surf_h_m1, pitch_m1, 0, y0);
    esimd::simd<float, 128> s0;
    esimd::simd<float, 128> s1;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        cfg_k.set_x(dt * 8);
        cfg_k.set_y(y0);
        auto k0 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false, L1H, L2H>(cfg_k);
        cfg_k.set_y(y1);
        auto k1 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false, L1H, L2H>(cfg_k);
        if (dt == 0) {
            s0 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                 esimd_xmx::dpas_argument_type::bf16,
                                 esimd_xmx::dpas_argument_type::bf16>(k0, q_reg[0]);
            s1 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                 esimd_xmx::dpas_argument_type::bf16,
                                 esimd_xmx::dpas_argument_type::bf16>(k1, q_reg[0]);
        } else {
            s0 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                 esimd_xmx::dpas_argument_type::bf16,
                                 esimd_xmx::dpas_argument_type::bf16>(s0, k0, q_reg[dt]);
            s1 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                 esimd_xmx::dpas_argument_type::bf16,
                                 esimd_xmx::dpas_argument_type::bf16>(s1, k1, q_reg[dt]);
        }
    }

    // Stage 2: Branchless in-register Online Softmax across Bc=32 keys (simd<float, 32> exp2).
    auto s0_2d = s0.template bit_cast_view<float, 8, 16>();
    auto s1_2d = s1.template bit_cast_view<float, 8, 16>();
    esimd::simd<float, 8> bmax_vec;
#pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
        bmax_vec[rr] = esimd::hmax<float>(esimd::max(s0_2d.row(rr).read(), s1_2d.row(rr).read()));
    }

    esimd::simd<float, 8> bmax_l2 = bmax_vec * kScaleLog2E;
    bmax_l2.merge(kNegInf, bmax_vec <= kNegInf);
    const esimd::simd<float, 8> prev_m = m_vec;
    const esimd::simd<float, 8> next_m = esimd::max(prev_m, bmax_l2);
    const esimd::simd_mask<8> is_first = (prev_m == kNegInf);
    const esimd::simd_mask<8> grew     = (next_m > prev_m) & (~is_first);
    esimd::simd<float, 8> alpha_vec(1.0f);
    alpha_vec.merge(0.0f, is_first);
    if (grew.any()) {
        const esimd::simd<float, 8> exp_diff = esimd::exp2(prev_m - next_m);
        alpha_vec.merge(exp_diff, grew);
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const float a = alpha_vec[rr];
            if (a != 1.0f && prev_m[rr] != kNegInf) {
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    auto o2d    = o_reg[dt].template bit_cast_view<float, 8, 16>();
                    o2d.row(rr) = o2d.row(rr).read() * a;
                }
            }
        }
    }
    m_vec = next_m;

    esimd::simd<std::uint32_t, 64> p0;
    esimd::simd<std::uint32_t, 64> p1;
    const esimd::simd<float, 32> scale_v(kScaleLog2E);
    esimd::simd<float, 8> bsum_vec;
    if constexpr (VIsFp16) {
        auto p0_h = p0.template bit_cast_view<sycl::half, 8, 16>();
        auto p1_h = p1.template bit_cast_view<sycl::half, 8, 16>();
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            esimd::simd<float, 32> sr;
            sr.template select<16, 1>(0)  = s0_2d.row(rr).read();
            sr.template select<16, 1>(16) = s1_2d.row(rr).read();
            esimd::simd<float, 32> er =
                esimd::exp2(esimd_lsc::fma(sr, scale_v, esimd::simd<float, 32>(-next_m[rr])));
            const auto e0 = er.template select<16, 1>(0).read();
            const auto e1 = er.template select<16, 1>(16).read();
            p0_h.row(rr)  = esimd::convert<sycl::half>(e0);
            p1_h.row(rr)  = esimd::convert<sycl::half>(e1);
            bsum_vec[rr]  = esimd::reduce<float>(e0 + e1, std::plus<>{});
        }
    } else {
        auto p0_b = p0.template bit_cast_view<std::uint16_t, 8, 16>();
        auto p1_b = p1.template bit_cast_view<std::uint16_t, 8, 16>();
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            esimd::simd<float, 32> sr;
            sr.template select<16, 1>(0)  = s0_2d.row(rr).read();
            sr.template select<16, 1>(16) = s1_2d.row(rr).read();
            esimd::simd<float, 32> er =
                esimd::exp2(esimd_lsc::fma(sr, scale_v, esimd::simd<float, 32>(-next_m[rr])));
            const auto e0 = er.template select<16, 1>(0).read();
            const auto e1 = er.template select<16, 1>(16).read();
            p0_b.row(rr)  = esimd_f32_to_bf16_bits<16>(e0);
            p1_b.row(rr)  = esimd_f32_to_bf16_bits<16>(e1);
            bsum_vec[rr]  = esimd::reduce<float>(e0 + e1, std::plus<>{});
        }
    }
    z_vec = esimd_lsc::fma(z_vec, alpha_vec, bsum_vec);

    // Cooperative prefetch of NEXT 32-key block's K while P@V runs.
    if (next_k_base != nullptr) {
        const int pf_x = (wg_lane & 3) * 16;
        esimd_lsc::config_2d_mem_access<std::uint32_t, 16, 32, 1> cfg_kpf(
            next_k_base, 255u, next_k_h_m1, next_k_pitch_m1, pf_x, next_k_y);
        esimd_lsc::lsc_prefetch_2d<std::uint32_t, 16, 32, 1, false, false, L1H, L2H>(cfg_kpf);
    }

    // Stage 3: P @ V -> o_reg[8] (hardware 2-block VNNI d16v2 loads).
    constexpr auto kPvType = VIsFp16 ? esimd_xmx::dpas_argument_type::fp16
                                     : esimd_xmx::dpas_argument_type::bf16;
    esimd_lsc::config_2d_mem_access<std::uint16_t, 16, 16, 2> cfg_v(
        v_base, 255u, surf_h_m1, pitch_m1, 0, y0);
#pragma unroll
    for (int dt2 = 0; dt2 < 4; ++dt2) {
        cfg_v.set_x(dt2 * 32);
        cfg_v.set_y(y0);
        auto v0_raw =
            esimd_lsc::lsc_load_2d<std::uint16_t, 16, 16, 2, false, true, L1H, L2H>(cfg_v);
        auto v0_u32        = v0_raw.template bit_cast_view<std::uint32_t>();
        auto v0_a          = v0_u32.template select<128, 1>(0).read();
        auto v0_b          = v0_u32.template select<128, 1>(128).read();
        o_reg[dt2 * 2 + 0] = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                             kPvType, kPvType>(o_reg[dt2 * 2 + 0], v0_a, p0);
        o_reg[dt2 * 2 + 1] = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                             kPvType, kPvType>(o_reg[dt2 * 2 + 1], v0_b, p0);
        cfg_v.set_y(y1);
        auto v1_raw =
            esimd_lsc::lsc_load_2d<std::uint16_t, 16, 16, 2, false, true, L1H, L2H>(cfg_v);
        auto v1_u32        = v1_raw.template bit_cast_view<std::uint32_t>();
        auto v1_a          = v1_u32.template select<128, 1>(0).read();
        auto v1_b          = v1_u32.template select<128, 1>(128).read();
        o_reg[dt2 * 2 + 0] = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                             kPvType, kPvType>(o_reg[dt2 * 2 + 0], v1_a, p1);
        o_reg[dt2 * 2 + 1] = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                             kPvType, kPvType>(o_reg[dt2 * 2 + 1], v1_b, p1);
    }
}

// Masked / boundary 2D hardware block (1..32 keys) on any 64B-aligned K/V surface.
// Used for causal tail, sliding window head, and the split halves of a past-straddling tile,
// completely eliminating the slow scalar mode0==2 fallback for all 64B-aligned production calls!
template <bool VIsFp16, esimd_lsc::cache_hint L1H, esimd_lsc::cache_hint L2H>
inline SYCL_ESIMD_FUNCTION void esimd_attend_masked_2d_m8(
    const std::uint32_t* k_base, const std::uint16_t* v_base, std::uint32_t surf_h_m1,
    std::uint32_t pitch_m1, int y0, int y1, int block_tile, int begin, int block_end,
    const esimd::simd<std::uint32_t, 64> (&q_reg)[8], esimd::simd<float, 128> (&o_reg)[8],
    esimd::simd<float, 8>& m_vec, esimd::simd<float, 8>& z_vec) noexcept {
    if (block_tile >= block_end) { return; }
    const bool has_kt1 = (block_tile + 16) < block_end;

    esimd::simd<float, 128> s0(0.0f);
    esimd::simd<float, 128> s1(0.0f);
    esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 16, 1> cfg_k(
        k_base, 255u, surf_h_m1, pitch_m1, 0, y0);
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        cfg_k.set_x(dt * 8);
        cfg_k.set_y(y0);
        auto k0 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false, L1H, L2H>(cfg_k);
        if (dt == 0) {
            s0 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                 esimd_xmx::dpas_argument_type::bf16,
                                 esimd_xmx::dpas_argument_type::bf16>(k0, q_reg[0]);
        } else {
            s0 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                 esimd_xmx::dpas_argument_type::bf16,
                                 esimd_xmx::dpas_argument_type::bf16>(s0, k0, q_reg[dt]);
        }
        if (has_kt1) {
            cfg_k.set_y(y1);
            auto k1 =
                esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false, L1H, L2H>(cfg_k);
            if (dt == 0) {
                s1 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                     esimd_xmx::dpas_argument_type::bf16,
                                     esimd_xmx::dpas_argument_type::bf16>(k1, q_reg[0]);
            } else {
                s1 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                     esimd_xmx::dpas_argument_type::bf16,
                                     esimd_xmx::dpas_argument_type::bf16>(s1, k1, q_reg[dt]);
            }
        }
    }

    esimd::simd<int, 16> k_idx0(block_tile, 1);
    const esimd::simd_mask<16> mask0 = (k_idx0 < begin) | (k_idx0 >= block_end);
    esimd::simd_mask<16> mask1(1);
    if (has_kt1) {
        esimd::simd<int, 16> k_idx1(block_tile + 16, 1);
        mask1 = (k_idx1 < begin) | (k_idx1 >= block_end);
    }

    auto s0_2d = s0.template bit_cast_view<float, 8, 16>();
    auto s1_2d = s1.template bit_cast_view<float, 8, 16>();
    esimd::simd<float, 8> bmax_vec;
#pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
        esimd::simd<float, 16> r0 = s0_2d.row(rr).read();
        r0.merge(kNegInf, mask0);
        s0_2d.row(rr) = r0;
        if (has_kt1) {
            esimd::simd<float, 16> r1 = s1_2d.row(rr).read();
            r1.merge(kNegInf, mask1);
            s1_2d.row(rr) = r1;
            bmax_vec[rr]  = esimd::hmax<float>(esimd::max(r0, r1));
        } else {
            bmax_vec[rr] = esimd::hmax<float>(r0);
        }
    }

    esimd::simd<float, 8> bmax_l2 = bmax_vec * kScaleLog2E;
    bmax_l2.merge(kNegInf, bmax_vec <= kNegInf);
    const esimd::simd<float, 8> prev_m = m_vec;
    const esimd::simd<float, 8> next_m = esimd::max(prev_m, bmax_l2);
    const esimd::simd_mask<8> is_first = (prev_m == kNegInf);
    const esimd::simd_mask<8> grew     = (next_m > prev_m) & (~is_first);
    esimd::simd<float, 8> alpha_vec(1.0f);
    alpha_vec.merge(0.0f, is_first);
    if (grew.any()) {
        const esimd::simd<float, 8> exp_diff = esimd::exp2(prev_m - next_m);
        alpha_vec.merge(exp_diff, grew);
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const float a = alpha_vec[rr];
            if (a != 1.0f && prev_m[rr] != kNegInf) {
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    auto o2d    = o_reg[dt].template bit_cast_view<float, 8, 16>();
                    o2d.row(rr) = o2d.row(rr).read() * a;
                }
            }
        }
    }
    m_vec = next_m;

    esimd::simd<std::uint32_t, 64> p0(0u);
    esimd::simd<std::uint32_t, 64> p1(0u);
    const esimd::simd<float, 16> scale_v(kScaleLog2E);
    esimd::simd<float, 8> bsum_vec;
    if constexpr (VIsFp16) {
        auto p0_h = p0.template bit_cast_view<sycl::half, 8, 16>();
        auto p1_h = p1.template bit_cast_view<sycl::half, 8, 16>();
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const esimd::simd<float, 16> neg_nm(-next_m[rr]);
            esimd::simd<float, 16> e0 =
                esimd::exp2(esimd_lsc::fma(s0_2d.row(rr).read(), scale_v, neg_nm));
            e0.merge(0.0f, mask0);
            p0_h.row(rr) = esimd::convert<sycl::half>(e0);
            if (has_kt1) {
                esimd::simd<float, 16> e1 =
                    esimd::exp2(esimd_lsc::fma(s1_2d.row(rr).read(), scale_v, neg_nm));
                e1.merge(0.0f, mask1);
                p1_h.row(rr) = esimd::convert<sycl::half>(e1);
                bsum_vec[rr] = esimd::reduce<float>(e0 + e1, std::plus<>{});
            } else {
                bsum_vec[rr] = esimd::reduce<float>(e0, std::plus<>{});
            }
        }
    } else {
        auto p0_b = p0.template bit_cast_view<std::uint16_t, 8, 16>();
        auto p1_b = p1.template bit_cast_view<std::uint16_t, 8, 16>();
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const esimd::simd<float, 16> neg_nm(-next_m[rr]);
            esimd::simd<float, 16> e0 =
                esimd::exp2(esimd_lsc::fma(s0_2d.row(rr).read(), scale_v, neg_nm));
            e0.merge(0.0f, mask0);
            p0_b.row(rr) = esimd_f32_to_bf16_bits<16>(e0);
            if (has_kt1) {
                esimd::simd<float, 16> e1 =
                    esimd::exp2(esimd_lsc::fma(s1_2d.row(rr).read(), scale_v, neg_nm));
                e1.merge(0.0f, mask1);
                p1_b.row(rr) = esimd_f32_to_bf16_bits<16>(e1);
                bsum_vec[rr] = esimd::reduce<float>(e0 + e1, std::plus<>{});
            } else {
                bsum_vec[rr] = esimd::reduce<float>(e0, std::plus<>{});
            }
        }
    }
    z_vec = esimd_lsc::fma(z_vec, alpha_vec, bsum_vec);

    constexpr auto kPvType = VIsFp16 ? esimd_xmx::dpas_argument_type::fp16
                                     : esimd_xmx::dpas_argument_type::bf16;
    esimd_lsc::config_2d_mem_access<std::uint16_t, 16, 16, 2> cfg_v(
        v_base, 255u, surf_h_m1, pitch_m1, 0, y0);
#pragma unroll
    for (int dt2 = 0; dt2 < 4; ++dt2) {
        cfg_v.set_x(dt2 * 32);
        cfg_v.set_y(y0);
        auto v0_raw =
            esimd_lsc::lsc_load_2d<std::uint16_t, 16, 16, 2, false, true, L1H, L2H>(cfg_v);
        auto v0_u32        = v0_raw.template bit_cast_view<std::uint32_t>();
        auto v0_a          = v0_u32.template select<128, 1>(0).read();
        auto v0_b          = v0_u32.template select<128, 1>(128).read();
        o_reg[dt2 * 2 + 0] = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                             kPvType, kPvType>(o_reg[dt2 * 2 + 0], v0_a, p0);
        o_reg[dt2 * 2 + 1] = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                             kPvType, kPvType>(o_reg[dt2 * 2 + 1], v0_b, p0);
        if (has_kt1) {
            cfg_v.set_y(y1);
            auto v1_raw =
                esimd_lsc::lsc_load_2d<std::uint16_t, 16, 16, 2, false, true, L1H, L2H>(cfg_v);
            auto v1_u32        = v1_raw.template bit_cast_view<std::uint32_t>();
            auto v1_a          = v1_u32.template select<128, 1>(0).read();
            auto v1_b          = v1_u32.template select<128, 1>(128).read();
            o_reg[dt2 * 2 + 0] = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                                 kPvType, kPvType>(o_reg[dt2 * 2 + 0], v1_a, p1);
            o_reg[dt2 * 2 + 1] = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                                 kPvType, kPvType>(o_reg[dt2 * 2 + 1], v1_b, p1);
        }
    }
}

// Core Xe2 ESIMD XMX FlashAttention inner engine (M=8 per HW thread -> 0 spills in GRF-256!):
// - 1 ESIMD HW thread = 1 token x 8 Q heads (1 DPAS M=8 row tile); 2 threads/token cover all 16 Q heads.
// - StagedLive = true: sliding prefill reads compact 256B-pitch staged K(BF16)/V(FP16) with full
//   hardware 2D loads, V prefetch, and next-K prefetch (matching or beating paged global speed!).
// - Straddling past tiles (tile < past < tile + 32) split cleanly at `past` into two 100% 2D
//   hardware passes (ring history + live prefix), eliminating the slow mode0==2 fallback!
template <bool Sliding, bool Aligned64, bool StagedLive, esimd_lsc::cache_hint L1H,
          esimd_lsc::cache_hint L2H>
inline SYCL_ESIMD_FUNCTION void esimd_attend_range_m8(
    const Bf16* data, const KvStore& cache, const Bf16* staged_k, const Fp16* staged_v,
    int staged_stride, int r, int first, int past, int kv_h, int begin, int tile_begin,
    int tile_end, int end, int wg_lane, const esimd::simd<std::uint32_t, 64> (&q_reg)[8],
    esimd::simd<float, 128> (&o_reg)[8], esimd::simd<float, 8>& m_vec,
    esimd::simd<float, 8>& z_vec) noexcept {
    const std::int64_t ring_off_bytes = Sliding ? cache.offsets[r] : 0;
    const bool ring_2d_ok             = Sliding && Aligned64 && ((ring_off_bytes & 63) == 0);
    const std::uint32_t* k_ring_base  = Sliding
                                            ? reinterpret_cast<const std::uint32_t*>(
                                                  cache.k + (ring_off_bytes >> 1) +
                                                  static_cast<std::int64_t>(kv_h) * kWindow * kDim)
                                            : nullptr;
    const std::uint16_t* v_ring_base  = Sliding
                                            ? reinterpret_cast<const std::uint16_t*>(
                                                  cache.v + (ring_off_bytes >> 1) +
                                                  static_cast<std::int64_t>(kv_h) * kWindow * kDim)
                                            : nullptr;
    const std::uint32_t* k_live_base  = nullptr;
    const std::uint16_t* v_live_base  = nullptr;
    const int eff_past                = (Sliding && StagedLive) ? (past & ~(kPage - 1)) : past;
    if constexpr (Sliding) {
        if constexpr (StagedLive) {
            const std::int64_t sbase =
                (static_cast<std::int64_t>(kv_h) * staged_stride + first + r * kPage) * kDim;
            k_live_base = reinterpret_cast<const std::uint32_t*>(staged_k + sbase);
            v_live_base = reinterpret_cast<const std::uint16_t*>(staged_v + sbase);
        } else {
            k_live_base = reinterpret_cast<const std::uint32_t*>(
                data + static_cast<std::int64_t>(first) * kStride + kQDim + kv_h * kDim);
            v_live_base = reinterpret_cast<const std::uint16_t*>(
                data + static_cast<std::int64_t>(first) * kStride + kQDim + kKvDim + kv_h * kDim);
        }
    }
    constexpr std::uint32_t kLivePitchM1 =
        StagedLive ? 255u : static_cast<std::uint32_t>(kStride * 2 - 1);
    const std::uint32_t live_h_m1 =
        static_cast<std::uint32_t>((end > eff_past ? (end - eff_past) : 1) - 1);

    const std::int64_t table_base =
        Sliding ? 0 : static_cast<std::int64_t>(cache.tables[r]) * cache.pitch;

    const int eff_end = tile_end < end ? tile_end : end;
    for (int tile = tile_begin; tile < eff_end; tile += 32) {
        const bool full_block = (tile >= begin) && ((tile + 32) <= end);
        const int block_end   = (tile + 32) < end ? (tile + 32) : end;

        if constexpr (!Sliding) {
            const int page_idx           = tile >> 6;
            const int row_in_page        = tile & 63;
            const std::int64_t off_bytes = cache.offsets[table_base + page_idx];
            const int valid_rows         = end - (page_idx << 6);
            const std::uint32_t page_h_m1 =
                static_cast<std::uint32_t>((valid_rows < kPage ? valid_rows : kPage) - 1);
            const std::uint32_t* k_page_ptr = reinterpret_cast<const std::uint32_t*>(
                cache.k + (off_bytes >> 1) + static_cast<std::int64_t>(kv_h) * kPage * kDim);
            const std::uint16_t* v_page_ptr = reinterpret_cast<const std::uint16_t*>(
                cache.v + (off_bytes >> 1) + static_cast<std::int64_t>(kv_h) * kPage * kDim);

            if (Aligned64 && ((off_bytes & 63) == 0)) {
                if (full_block) {
                    const std::uint32_t* nk_ptr = nullptr;
                    std::uint32_t nk_h_m1       = 63u;
                    int nk_y                    = 0;
                    const int next_tile         = tile + 32;
                    if (next_tile < eff_end) {
                        const int np_idx        = next_tile >> 6;
                        const std::int64_t noff = cache.offsets[table_base + np_idx];
                        if ((noff & 63) == 0) {
                            const int nvalid = end - (np_idx << 6);
                            nk_h_m1 = static_cast<std::uint32_t>(
                                (nvalid < kPage ? nvalid : kPage) - 1);
                            nk_ptr = reinterpret_cast<const std::uint32_t*>(
                                cache.k + (noff >> 1) +
                                static_cast<std::int64_t>(kv_h) * kPage * kDim);
                            nk_y = next_tile & 63;
                        }
                    }
                    esimd_attend_full32_2d_m8<true, L1H, L2H>(
                        k_page_ptr, v_page_ptr, page_h_m1, 255u, row_in_page, row_in_page + 16,
                        wg_lane, q_reg, o_reg, m_vec, z_vec, nk_ptr, nk_h_m1, 255u, nk_y);
                    continue;
                }
                esimd_attend_masked_2d_m8<true, L1H, L2H>(
                    k_page_ptr, v_page_ptr, page_h_m1, 255u, row_in_page, row_in_page + 16, tile,
                    begin, block_end, q_reg, o_reg, m_vec, z_vec);
                continue;
            }
        } else if (ring_2d_ok) {
            const int next_tile = tile + 32;
            if (tile + 32 <= eff_past) {
                const int r0 = tile & (kWindow - 1);
                if (full_block) {
                    const std::uint32_t* nk_ptr = nullptr;
                    std::uint32_t nk_h_m1       = static_cast<std::uint32_t>(kWindow - 1);
                    std::uint32_t nk_pitch_m1   = 255u;
                    int nk_y                    = 0;
                    if (next_tile < eff_end) {
                        if (next_tile + 32 <= eff_past) {
                            nk_ptr = k_ring_base;
                            nk_y   = next_tile & (kWindow - 1);
                        } else if (next_tile >= eff_past) {
                            nk_ptr      = k_live_base;
                            nk_h_m1     = live_h_m1;
                            nk_pitch_m1 = kLivePitchM1;
                            nk_y        = next_tile - eff_past;
                        }
                    }
                    esimd_attend_full32_2d_m8<true, L1H, L2H>(
                        k_ring_base, v_ring_base, static_cast<std::uint32_t>(kWindow - 1), 255u, r0,
                        r0 + 16, wg_lane, q_reg, o_reg, m_vec, z_vec, nk_ptr, nk_h_m1, nk_pitch_m1,
                        nk_y);
                } else {
                    const int valid_rows = block_end - tile;
                    const std::uint32_t rh_m1 =
                        static_cast<std::uint32_t>(r0 + valid_rows - 1);
                    esimd_attend_masked_2d_m8<true, L1H, L2H>(
                        k_ring_base, v_ring_base, rh_m1, 255u, r0, r0 + 16, tile, begin, block_end,
                        q_reg, o_reg, m_vec, z_vec);
                }
                continue;
            }
            if (tile >= eff_past) {
                const int y0 = tile - eff_past;
                if (full_block) {
                    const std::uint32_t* nk_ptr =
                        (next_tile < eff_end) ? k_live_base : nullptr;
                    esimd_attend_full32_2d_m8<StagedLive, L1H, L2H>(
                        k_live_base, v_live_base, live_h_m1, kLivePitchM1, y0, y0 + 16, wg_lane,
                        q_reg, o_reg, m_vec, z_vec, nk_ptr, live_h_m1, kLivePitchM1,
                        next_tile - eff_past);
                } else {
                    const std::uint32_t lh_m1 =
                        static_cast<std::uint32_t>((block_end - eff_past) - 1);
                    esimd_attend_masked_2d_m8<StagedLive, L1H, L2H>(
                        k_live_base, v_live_base, lh_m1, kLivePitchM1, y0, y0 + 16, tile, begin,
                        block_end, q_reg, o_reg, m_vec, z_vec);
                }
                continue;
            }
            // Straddling tile (tile < eff_past < tile + 32): only reachable when !StagedLive (decode).
            const int hist_end = eff_past < block_end ? eff_past : block_end;
            if (hist_end > begin) {
                const int r0              = tile & (kWindow - 1);
                const std::uint32_t rh_m1 = static_cast<std::uint32_t>(r0 + (hist_end - tile) - 1);
                esimd_attend_masked_2d_m8<true, L1H, L2H>(
                    k_ring_base, v_ring_base, rh_m1, 255u, r0, r0 + 16, tile, begin, hist_end,
                    q_reg, o_reg, m_vec, z_vec);
            }
            if (block_end > eff_past) {
                const std::uint32_t lh_m1 = static_cast<std::uint32_t>((block_end - eff_past) - 1);
                esimd_attend_masked_2d_m8<StagedLive, L1H, L2H>(
                    k_live_base, v_live_base, lh_m1, kLivePitchM1, 0, 16, eff_past, begin,
                    block_end, q_reg, o_reg, m_vec, z_vec);
            }
            continue;
        }

        // Unaligned pointer safety fallback (!Aligned64 or unaligned page/ring offset).
        const bool has_kt1 = (tile + 16) < end;
        esimd::simd<float, 128> s0(0.0f);
        esimd::simd<float, 128> s1(0.0f);
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            auto k0 =
                esimd_load_k_tile_fallback<Sliding>(data, cache, r, first, past, kv_h, tile, end,
                                                    dt);
            if (dt == 0) {
                s0 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                     esimd_xmx::dpas_argument_type::bf16,
                                     esimd_xmx::dpas_argument_type::bf16>(k0, q_reg[0]);
            } else {
                s0 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                     esimd_xmx::dpas_argument_type::bf16,
                                     esimd_xmx::dpas_argument_type::bf16>(s0, k0, q_reg[dt]);
            }
            if (has_kt1) {
                auto k1 = esimd_load_k_tile_fallback<Sliding>(data, cache, r, first, past, kv_h,
                                                              tile + 16, end, dt);
                if (dt == 0) {
                    s1 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                         esimd_xmx::dpas_argument_type::bf16,
                                         esimd_xmx::dpas_argument_type::bf16>(k1, q_reg[0]);
                } else {
                    s1 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                         esimd_xmx::dpas_argument_type::bf16,
                                         esimd_xmx::dpas_argument_type::bf16>(s1, k1, q_reg[dt]);
                }
            }
        }
        esimd::simd<int, 16> k_idx0(tile, 1);
        const esimd::simd_mask<16> mask0 = (k_idx0 < begin) | (k_idx0 >= end);
        esimd::simd_mask<16> mask1(1);
        if (has_kt1) {
            esimd::simd<int, 16> k_idx1(tile + 16, 1);
            mask1 = (k_idx1 < begin) | (k_idx1 >= end);
        }
        auto s0_2d = s0.template bit_cast_view<float, 8, 16>();
        auto s1_2d = s1.template bit_cast_view<float, 8, 16>();
        esimd::simd<float, 8> bmax_vec;
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            esimd::simd<float, 16> r0 = s0_2d.row(rr).read();
            r0.merge(kNegInf, mask0);
            s0_2d.row(rr) = r0;
            if (has_kt1) {
                esimd::simd<float, 16> r1 = s1_2d.row(rr).read();
                r1.merge(kNegInf, mask1);
                s1_2d.row(rr) = r1;
                bmax_vec[rr]  = esimd::hmax<float>(esimd::max(r0, r1));
            } else {
                bmax_vec[rr] = esimd::hmax<float>(r0);
            }
        }
        esimd::simd<float, 8> bmax_l2 = bmax_vec * kScaleLog2E;
        bmax_l2.merge(kNegInf, bmax_vec <= kNegInf);
        const esimd::simd<float, 8> prev_m = m_vec;
        const esimd::simd<float, 8> next_m = esimd::max(prev_m, bmax_l2);
        const esimd::simd_mask<8> is_first = (prev_m == kNegInf);
        const esimd::simd_mask<8> grew     = (next_m > prev_m) & (~is_first);
        esimd::simd<float, 8> alpha_vec(1.0f);
        alpha_vec.merge(0.0f, is_first);
        if (grew.any()) {
            const esimd::simd<float, 8> exp_diff = esimd::exp2(prev_m - next_m);
            alpha_vec.merge(exp_diff, grew);
#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const float a = alpha_vec[rr];
                if (a != 1.0f && prev_m[rr] != kNegInf) {
#pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        auto o2d    = o_reg[dt].template bit_cast_view<float, 8, 16>();
                        o2d.row(rr) = o2d.row(rr).read() * a;
                    }
                }
            }
        }
        m_vec = next_m;
        esimd::simd<std::uint32_t, 64> p0(0u);
        esimd::simd<std::uint32_t, 64> p1(0u);
        const esimd::simd<float, 16> scale_v(kScaleLog2E);
        esimd::simd<float, 8> bsum_vec;
        auto p0_h = p0.template bit_cast_view<sycl::half, 8, 16>();
        auto p1_h = p1.template bit_cast_view<sycl::half, 8, 16>();
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const esimd::simd<float, 16> neg_nm(-next_m[rr]);
            esimd::simd<float, 16> e0 =
                esimd::exp2(esimd_lsc::fma(s0_2d.row(rr).read(), scale_v, neg_nm));
            e0.merge(0.0f, mask0);
            p0_h.row(rr) = esimd::convert<sycl::half>(e0);
            if (has_kt1) {
                esimd::simd<float, 16> e1 =
                    esimd::exp2(esimd_lsc::fma(s1_2d.row(rr).read(), scale_v, neg_nm));
                e1.merge(0.0f, mask1);
                p1_h.row(rr) = esimd::convert<sycl::half>(e1);
                bsum_vec[rr] = esimd::reduce<float>(e0 + e1, std::plus<>{});
            } else {
                bsum_vec[rr] = esimd::reduce<float>(e0, std::plus<>{});
            }
        }
        z_vec = esimd_lsc::fma(z_vec, alpha_vec, bsum_vec);
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            auto v0 = esimd_load_v_tile_fallback<Sliding>(data, cache, r, first, past, kv_h, tile,
                                                          end, dt);
            o_reg[dt] = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                        esimd_xmx::dpas_argument_type::fp16,
                                        esimd_xmx::dpas_argument_type::fp16>(o_reg[dt], v0, p0);
            if (has_kt1) {
                auto v1 = esimd_load_v_tile_fallback<Sliding>(data, cache, r, first, past, kv_h,
                                                              tile + 16, end, dt);
                o_reg[dt] = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                            esimd_xmx::dpas_argument_type::fp16,
                                            esimd_xmx::dpas_argument_type::fp16>(o_reg[dt], v1, p1);
            }
        }
    }
}

enum class NormPublish { None, Pending, CacheSliding, CachePaged, StagedSliding };

template <bool Rotate, NormPublish Publish, bool Aligned16>
struct NormalizeKernel {};

template <bool Sliding, bool Aligned16>
struct AttendDecodeGroupedKernel {};

template <bool Sliding, bool Aligned64, bool StagedLive, int Bq>
struct AttendPrefillKernel {};

template <bool Sliding, bool Aligned16>
struct MergeKernel {};

template <bool Sliding, bool Commit, bool Staged, bool Aligned16>
struct PublishKernel {};

// Vectorized per-token / split-token Normalize + Split-Half RoPE + KV Publish:
// - Host-precomputed InvFreqTable eliminates all GPU sycl::pow calls.
// - SLM cos/sin computed once per WG (34x fewer sincos in prefill, ~9x fewer in decode).
// - Coalesced uint4 (16B = 8 BF16/lane = 256B/SG16) loads & stores with permute_group_by_xor(8).
template <bool Rotate, NormPublish Publish, bool Aligned16>
void launch_normalize(sycl::queue& queue, Bf16* data, Batch batch, GroupedAttentionNorm norm,
                      InvFreqTable inv_freq, KvStore cache, Bf16* aux_k, Bf16* aux_v_bf16,
                      Fp16* aux_v_fp16, int staged_stride) {
    constexpr int kTotalHeads = kQueries + kHeads; // 34
    const int wgs_per_tok     = batch.n < 32 ? 4 : 1;
    const int heads_per_wg    = (kTotalHeads + wgs_per_tok - 1) / wgs_per_tok; // 9 (decode) or 34
    constexpr int kSgsPerWg   = 8;                                             // 128 threads/WG
    constexpr int kThreads    = kSgsPerWg * 16;                                // 128
    const int num_wgs         = batch.n * wgs_per_tok;

    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> cos_slm(sycl::range<1>(Rotate ? (kDim / 2) : 1), h);
        sycl::local_accessor<float, 1> sin_slm(sycl::range<1>(Rotate ? (kDim / 2) : 1), h);

        h.parallel_for<NormalizeKernel<Rotate, Publish, Aligned16>>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(num_wgs) * kThreads),
                              sycl::range<1>(kThreads)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int wg_id = static_cast<int>(item.get_group(0));
                const int col   = wg_id / wgs_per_tok;
                const int part  = wg_id - col * wgs_per_tok;
                const int r     = batch.row(col);
                const int first = batch.start(r);
                if (col - first >= batch.lengths[r]) { return; }

                const int tid = static_cast<int>(item.get_local_id(0));
                if constexpr (Rotate) {
                    if (tid < kDim / 2) {
                        const float angle = static_cast<float>(batch.pos[col]) * inv_freq.v[tid];
                        float c           = 0.0f;
                        const float s     = sycl::sincos(angle, &c);
                        cos_slm[tid]      = round_bf16(c);
                        sin_slm[tid]      = round_bf16(s);
                    }
                    sycl::group_barrier(item.get_group());
                }

                auto sg          = item.get_sub_group();
                const int sg_id  = static_cast<int>(sg.get_group_linear_id());
                const int lane   = static_cast<int>(sg.get_local_linear_id());
                const int h_beg  = part * heads_per_wg;
                const int h_end  = sycl::min(kTotalHeads, h_beg + heads_per_wg);
                const int elem0  = lane * 8;
                const int half0  = (lane & 7) * 8;
                const bool is_hi = (lane >= 8);

                // For StagedSliding, prepend the <64 historical ring rows [past & ~63 .. past) so
                // every Bc=64 attention tile stays 100% in ring or 100% in staged (0-bit chunk invariance).
                int stage_row_base = 0;
                if constexpr (Publish == NormPublish::StagedSliding) {
                    const int past       = batch.pos[first];
                    const int rem        = past & (kPage - 1);
                    const int seq_sbase  = first + r * kPage;
                    stage_row_base       = seq_sbase + rem + (col - first);
                    if (col == first && part == 0 && rem > 0) {
                        const int eff_past = past - rem;
                        for (int j = sg_id; j < rem; j += kSgsPerWg) {
                            const int hist_pos = eff_past + j;
#pragma unroll
                            for (int kv_h = 0; kv_h < kHeads; ++kv_h) {
                                const auto src_off = cache.offset<true>(r, kv_h, hist_pos) + elem0;
                                const auto dst_off =
                                    (static_cast<std::int64_t>(kv_h) * staged_stride + seq_sbase +
                                     j) *
                                        kDim +
                                    elem0;
                                if constexpr (Aligned16) {
                                    *reinterpret_cast<sycl::uint4*>(aux_k + dst_off) =
                                        *reinterpret_cast<const sycl::uint4*>(cache.k + src_off);
                                    *reinterpret_cast<sycl::uint4*>(aux_v_fp16 + dst_off) =
                                        *reinterpret_cast<const sycl::uint4*>(cache.v + src_off);
                                } else {
#pragma unroll
                                    for (int jj = 0; jj < 8; ++jj) {
                                        aux_k[dst_off + jj]      = cache.k[src_off + jj];
                                        aux_v_fp16[dst_off + jj] = cache.v[src_off + jj];
                                    }
                                }
                            }
                        }
                    }
                }

                Bf16* tok_ptr = data + static_cast<std::int64_t>(col) * kStride;
                for (int h_i = h_beg + sg_id; h_i < h_end; h_i += kSgsPerWg) {
                    Bf16* ptr = tok_ptr + h_i * kDim + elem0;
                    float x[8];
                    float sum = 0.0f;
                    if constexpr (Aligned16) {
                        const auto u16 = sycl::bit_cast<sycl::vec<std::uint16_t, 8>>(
                            *reinterpret_cast<const sycl::uint4*>(ptr));
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            x[j] = bf16_bits_to_f32(u16[j]);
                            sum  = sycl::fma(x[j], x[j], sum);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            x[j] = bf16_to_f32(ptr[j]);
                            sum  = sycl::fma(x[j], x[j], sum);
                        }
                    }
                    sum             = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
                    const float inv = sycl::rsqrt(sum / static_cast<float>(kDim) + norm.epsilon);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        x[j] = round_bf16(x[j] * inv);
                        if (h_i < kQueries) { x[j] = round_bf16(x[j] * norm.query_scale); }
                    }
                    if constexpr (Rotate) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const float peer = sycl::permute_group_by_xor(sg, x[j], 8);
                            const float cb   = cos_slm[half0 + j];
                            const float sb   = sin_slm[half0 + j];
                            const float a    = is_hi ? peer : x[j];
                            const float b    = is_hi ? x[j] : peer;
                            x[j]             = is_hi ? (round_bf16(b * cb) + round_bf16(a * sb))
                                                     : (round_bf16(a * cb) - round_bf16(b * sb));
                        }
                    }

                    if (h_i >= kQueries) {
                        const int kv_h        = h_i - kQueries;
                        std::int64_t dst_base = 0;
                        if constexpr (Publish == NormPublish::Pending) {
                            dst_base = static_cast<std::int64_t>(col) * kKvDim + kv_h * kDim;
                        } else if constexpr (Publish == NormPublish::StagedSliding) {
                            dst_base =
                                (static_cast<std::int64_t>(kv_h) * staged_stride + stage_row_base) *
                                kDim;
                        } else if constexpr (Publish == NormPublish::CacheSliding) {
                            dst_base = cache.offset<true>(r, kv_h, batch.pos[col]);
                        } else if constexpr (Publish == NormPublish::CachePaged) {
                            dst_base = cache.offset<false>(r, kv_h, batch.pos[col]);
                        }
                        if constexpr (Aligned16) {
                            sycl::vec<std::uint16_t, 8> ku, vu_bf, vu_fp;
                            const auto vin = sycl::bit_cast<sycl::vec<std::uint16_t, 8>>(
                                *reinterpret_cast<const sycl::uint4*>(ptr + kKvDim));
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                ku[j] = f32_to_bf16_bits(x[j]);
                                const std::uint16_t h16 =
                                    f32_to_fp16_bits_rne(bf16_bits_to_f32(vin[j]));
                                vu_fp[j] = h16;
                                vu_bf[j] = f32_to_bf16_bits(fp16_bits_to_f32(h16));
                            }
                            const auto ku4   = sycl::bit_cast<sycl::uint4>(ku);
                            const auto vbfu4 = sycl::bit_cast<sycl::uint4>(vu_bf);
                            const auto vfpu4 = sycl::bit_cast<sycl::uint4>(vu_fp);
                            *reinterpret_cast<sycl::uint4*>(ptr)          = ku4;
                            *reinterpret_cast<sycl::uint4*>(ptr + kKvDim) = vbfu4;
                            if constexpr (Publish == NormPublish::Pending) {
                                *reinterpret_cast<sycl::uint4*>(aux_k + dst_base + elem0)      = ku4;
                                *reinterpret_cast<sycl::uint4*>(aux_v_bf16 + dst_base + elem0) = vbfu4;
                            } else if constexpr (Publish == NormPublish::StagedSliding) {
                                *reinterpret_cast<sycl::uint4*>(aux_k + dst_base + elem0)      = ku4;
                                *reinterpret_cast<sycl::uint4*>(aux_v_fp16 + dst_base + elem0) = vfpu4;
                            } else if constexpr (Publish == NormPublish::CacheSliding ||
                                                 Publish == NormPublish::CachePaged) {
                                *reinterpret_cast<sycl::uint4*>(cache.k + dst_base + elem0) = ku4;
                                *reinterpret_cast<sycl::uint4*>(cache.v + dst_base + elem0) = vfpu4;
                            }
                        } else {
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const Bf16 k_out        = f32_to_bf16(x[j]);
                                ptr[j]                  = k_out;
                                Bf16& v_ref             = ptr[kKvDim + j];
                                const std::uint16_t h16 = f32_to_fp16_bits_rne(bf16_to_f32(v_ref));
                                const Bf16 v_out        = f32_to_bf16(fp16_bits_to_f32(h16));
                                v_ref                   = v_out;
                                if constexpr (Publish == NormPublish::Pending) {
                                    aux_k[dst_base + elem0 + j]      = k_out;
                                    aux_v_bf16[dst_base + elem0 + j] = v_out;
                                } else if constexpr (Publish == NormPublish::StagedSliding) {
                                    aux_k[dst_base + elem0 + j]      = k_out;
                                    aux_v_fp16[dst_base + elem0 + j] = sycl::bit_cast<Fp16>(h16);
                                } else if constexpr (Publish == NormPublish::CacheSliding ||
                                                     Publish == NormPublish::CachePaged) {
                                    cache.k[dst_base + elem0 + j] = k_out;
                                    cache.v[dst_base + elem0 + j] = sycl::bit_cast<Fp16>(h16);
                                }
                            }
                        }
                    } else {
                        if constexpr (Aligned16) {
                            sycl::vec<std::uint16_t, 8> qu;
#pragma unroll
                            for (int j = 0; j < 8; ++j) { qu[j] = f32_to_bf16_bits(x[j]); }
                            *reinterpret_cast<sycl::uint4*>(ptr) = sycl::bit_cast<sycl::uint4>(qu);
                        } else {
#pragma unroll
                            for (int j = 0; j < 8; ++j) { ptr[j] = f32_to_bf16(x[j]); }
                        }
                    }
                }
            });
    });
}

template <NormPublish Publish>
void dispatch_normalize(sycl::queue& queue, Bf16* data, Batch batch, GroupedAttentionNorm norm,
                        KvStore cache, Bf16* aux_k, Bf16* aux_v_bf16, Fp16* aux_v_fp16,
                        int staged_stride, bool aligned16) {
    const InvFreqTable inv_freq = make_inv_freq(norm.theta);
    if (norm.theta > 0.0f) {
        if (aligned16) {
            launch_normalize<true, Publish, true>(queue, data, batch, norm, inv_freq, cache, aux_k,
                                                  aux_v_bf16, aux_v_fp16, staged_stride);
        } else {
            launch_normalize<true, Publish, false>(queue, data, batch, norm, inv_freq, cache, aux_k,
                                                   aux_v_bf16, aux_v_fp16, staged_stride);
        }
    } else {
        if (aligned16) {
            launch_normalize<false, Publish, true>(queue, data, batch, norm, inv_freq, cache, aux_k,
                                                   aux_v_bf16, aux_v_fp16, staged_stride);
        } else {
            launch_normalize<false, Publish, false>(queue, data, batch, norm, inv_freq, cache,
                                                    aux_k, aux_v_bf16, aux_v_fp16, staged_stride);
        }
    }
}

// Unified Single- & Multi-token Split-KV Decode (width >= 1: T=1 decode & DFlash2 verify T=2..16):
// Pure Xe2 ESIMD XMX kernel (M=8 per thread -> GRF-256, 0 spills, 0 SLM, 0 barriers):
// - 2 ESIMD HW threads per token cover all 16 Q heads; wg_toks (1..8) tokens share 1 KV head &
//   1 split-KV part in 256 KiB L1 cache.
// - 0-bit batch, width (1 vs 2..16), and DecodeGraph invariance.
template <bool Sliding, bool Aligned64>
void launch_attend_decode_grouped(sycl::queue& queue, const Bf16* data, Batch batch, KvStore cache,
                                  int num_rows, int parts, float* scratch, Bf16* out) {
    constexpr int kBq      = 8;
    const int wg_toks      = batch.width < kBq ? batch.width : kBq;
    const int wg_threads   = wg_toks * 2;
    const int width_groups = (batch.width + wg_toks - 1) / wg_toks;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for<AttendDecodeGroupedKernel<Sliding, Aligned64>>(
            sycl::nd_range<3>(sycl::range<3>(static_cast<std::size_t>(num_rows * width_groups),
                                             static_cast<std::size_t>(kHeads),
                                             static_cast<std::size_t>(parts) *
                                                 static_cast<std::size_t>(wg_threads)),
                              sycl::range<3>(1, 1, static_cast<std::size_t>(wg_threads))),
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
                const int wg_idx  = static_cast<int>(item.get_group(0));
                const int r       = wg_idx / width_groups;
                const int wg      = wg_idx % width_groups;
                const int kv_h    = static_cast<int>(item.get_group(1));
                const int part    = static_cast<int>(item.get_group(2));
                const int wg_lane = static_cast<int>(item.get_local_id(2));
                const int tok_w   = wg_lane >> 1;
                const int m_half  = wg_lane & 1;

                const int row_len_cols = batch.lengths[r];
                if (row_len_cols <= 0) { return; }
                const int valid_cols = batch.width < row_len_cols ? batch.width : row_len_cols;
                const int local      = wg * wg_toks + tok_w;
                if (local >= valid_cols) { return; }

                const int active_parts =
                    esimd_decode_grouped_row_active_parts<Sliding>(batch, r, parts);
                if (part >= active_parts) { return; }

                const int first      = r * batch.width;
                const int col        = first + local;
                const int past       = batch.pos[first];
                const int pos        = batch.pos[col];
                const int end        = pos + 1;
                const int begin      = Sliding ? (end > kWindow ? (end - kWindow) : 0) : 0;
                const int align_beg  = Sliding ? (begin & ~31) : 0;
                const int tiles32    = (end - align_beg + 31) / 32;
                const int tile_begin = align_beg + 32 * (tiles32 * part / active_parts);
                const int tile_end   = align_beg + 32 * (tiles32 * (part + 1) / active_parts);

                if (tile_begin >= tile_end || tile_begin >= end) {
                    if (active_parts > 1) {
#pragma unroll
                        for (int rr = 0; rr < 8; ++rr) {
                            const int hh    = kv_h * kGroup + m_half * 8 + rr;
                            const auto base = static_cast<std::int64_t>(col) * kQueries + hh;
                            float* dest     = scratch + (base * parts + part) * kPartialStride;
                            dest[kDim]      = kNegInf;
                            dest[kDim + 1]  = 0.0f;
                        }
                    }
                    return;
                }

                esimd::simd<std::uint32_t, 64> q_reg[8];
                const Bf16* q_gmem = data + static_cast<std::int64_t>(col) * kStride +
                                     (kv_h * kGroup + m_half * 8) * kDim;
                esimd_load_q_m8<Aligned64>(q_gmem, q_reg);

                esimd::simd<float, 128> o_reg[8];
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) { o_reg[dt] = 0.0f; }
                esimd::simd<float, 8> m_vec(kNegInf);
                esimd::simd<float, 8> z_vec(0.0f);

                esimd_attend_range_m8<Sliding, Aligned64, false, esimd_lsc::cache_hint::cached,
                                      esimd_lsc::cache_hint::cached>(
                    data, cache, nullptr, nullptr, 0, r, first, past, kv_h, begin, tile_begin,
                    tile_end, end, wg_lane, q_reg, o_reg, m_vec, z_vec);

                if (active_parts == 1) {
                    esimd_write_gated_out_m8<Aligned64>(data, out, col, kv_h, m_half, o_reg, z_vec);
                    return;
                }

#pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    const int hh    = kv_h * kGroup + m_half * 8 + rr;
                    const auto base = static_cast<std::int64_t>(col) * kQueries + hh;
                    float* dest     = scratch + (base * parts + part) * kPartialStride;
#pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        const auto o_row =
                            o_reg[dt].template bit_cast_view<float, 8, 16>().row(rr).read();
                        esimd::block_store<float, 16>(
                            dest + dt * 16, o_row,
                            esimd::properties{esimd::alignment<Aligned64 ? 16 : 4>});
                    }
                    dest[kDim]     = m_vec[rr];
                    dest[kDim + 1] = z_vec[rr];
                }
            });
    });
}

// Pipelined M=8, Bc=64 branchless full-block engine on any 64B-aligned 2D K/V surface:
// - Exact 1 full paged-KV page (64 keys) per iteration -> HALF the page-table lookups & HALF the
//   online-softmax max/rescale events vs Bc=32!
// - 4-way DPAS ILP reusing q_reg[dt] 4x and overlapping K/V L1 loads with XMX DPAS (~170 GRFs, 0 spills!).
template <bool VIsFp16, esimd_lsc::cache_hint L1H, esimd_lsc::cache_hint L2H>
inline SYCL_ESIMD_FUNCTION void esimd_attend_full64_2d_m8(
    const std::uint32_t* k_base, const std::uint16_t* v_base, std::uint32_t surf_h_m1,
    std::uint32_t pitch_m1, int y0, int wg_lane,
    const esimd::simd<std::uint32_t, 64> (&q_reg)[8], esimd::simd<float, 128> (&o_reg)[8],
    esimd::simd<float, 8>& m_vec, esimd::simd<float, 8>& z_vec,
    const std::uint32_t* next_k_base, std::uint32_t next_k_h_m1, std::uint32_t next_k_pitch_m1,
    int next_k_y) noexcept {
    // Cooperative L1/L2 prefetch of this 64-key block's V while Q@K^T runs (16 threads cover 4x4 slices).
    {
        const int pf_x = (wg_lane & 3) * 32;
        const int pf_y = y0 + ((wg_lane >> 2) & 3) * 16;
        esimd_lsc::config_2d_mem_access<std::uint16_t, 16, 16, 2> cfg_vpf(
            v_base, 255u, surf_h_m1, pitch_m1, pf_x, pf_y);
        esimd_lsc::lsc_prefetch_2d<std::uint16_t, 16, 16, 2, false, false, L1H, L2H>(cfg_vpf);
    }

    // Stage 1: Overlapped 4-way Q @ K^T -> s0, s1, s2, s3 (reusing q_reg[dt] 4x).
    esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 16, 1> cfg_k(
        k_base, 255u, surf_h_m1, pitch_m1, 0, y0);
    esimd::simd<float, 128> s0, s1, s2, s3;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        cfg_k.set_x(dt * 8);
        cfg_k.set_y(y0);
        auto k0 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false, L1H, L2H>(cfg_k);
        cfg_k.set_y(y0 + 16);
        auto k1 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false, L1H, L2H>(cfg_k);
        if (dt == 0) {
            s0 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                 esimd_xmx::dpas_argument_type::bf16,
                                 esimd_xmx::dpas_argument_type::bf16>(k0, q_reg[0]);
        } else {
            s0 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                 esimd_xmx::dpas_argument_type::bf16,
                                 esimd_xmx::dpas_argument_type::bf16>(s0, k0, q_reg[dt]);
        }
        cfg_k.set_y(y0 + 32);
        auto k2 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false, L1H, L2H>(cfg_k);
        if (dt == 0) {
            s1 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                 esimd_xmx::dpas_argument_type::bf16,
                                 esimd_xmx::dpas_argument_type::bf16>(k1, q_reg[0]);
        } else {
            s1 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                 esimd_xmx::dpas_argument_type::bf16,
                                 esimd_xmx::dpas_argument_type::bf16>(s1, k1, q_reg[dt]);
        }
        cfg_k.set_y(y0 + 48);
        auto k3 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false, L1H, L2H>(cfg_k);
        if (dt == 0) {
            s2 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                 esimd_xmx::dpas_argument_type::bf16,
                                 esimd_xmx::dpas_argument_type::bf16>(k2, q_reg[0]);
            s3 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                 esimd_xmx::dpas_argument_type::bf16,
                                 esimd_xmx::dpas_argument_type::bf16>(k3, q_reg[0]);
        } else {
            s2 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                 esimd_xmx::dpas_argument_type::bf16,
                                 esimd_xmx::dpas_argument_type::bf16>(s2, k2, q_reg[dt]);
            s3 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                 esimd_xmx::dpas_argument_type::bf16,
                                 esimd_xmx::dpas_argument_type::bf16>(s3, k3, q_reg[dt]);
        }
    }

    // Stage 2: Branchless in-register Online Softmax across Bc=64 keys (half the rescalings!).
    auto s0_2d = s0.template bit_cast_view<float, 8, 16>();
    auto s1_2d = s1.template bit_cast_view<float, 8, 16>();
    auto s2_2d = s2.template bit_cast_view<float, 8, 16>();
    auto s3_2d = s3.template bit_cast_view<float, 8, 16>();
    esimd::simd<float, 8> bmax_vec;
#pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
        const auto m01 = esimd::max(s0_2d.row(rr).read(), s1_2d.row(rr).read());
        const auto m23 = esimd::max(s2_2d.row(rr).read(), s3_2d.row(rr).read());
        bmax_vec[rr]   = esimd::hmax<float>(esimd::max(m01, m23));
    }

    esimd::simd<float, 8> bmax_l2 = bmax_vec * kScaleLog2E;
    bmax_l2.merge(kNegInf, bmax_vec <= kNegInf);
    const esimd::simd<float, 8> prev_m = m_vec;
    const esimd::simd<float, 8> next_m = esimd::max(prev_m, bmax_l2);
    const esimd::simd_mask<8> is_first = (prev_m == kNegInf);
    const esimd::simd_mask<8> grew     = (next_m > prev_m) & (~is_first);
    esimd::simd<float, 8> alpha_vec(1.0f);
    alpha_vec.merge(0.0f, is_first);
    if (grew.any()) {
        const esimd::simd<float, 8> exp_diff = esimd::exp2(prev_m - next_m);
        alpha_vec.merge(exp_diff, grew);
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const float a = alpha_vec[rr];
            if (a != 1.0f && prev_m[rr] != kNegInf) {
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    auto o2d    = o_reg[dt].template bit_cast_view<float, 8, 16>();
                    o2d.row(rr) = o2d.row(rr).read() * a;
                }
            }
        }
    }
    m_vec = next_m;

    esimd::simd<std::uint32_t, 64> p0, p1, p2, p3;
    const esimd::simd<float, 32> scale_v(kScaleLog2E);
    esimd::simd<float, 8> bsum_vec;
    if constexpr (VIsFp16) {
        auto p0_h = p0.template bit_cast_view<sycl::half, 8, 16>();
        auto p1_h = p1.template bit_cast_view<sycl::half, 8, 16>();
        auto p2_h = p2.template bit_cast_view<sycl::half, 8, 16>();
        auto p3_h = p3.template bit_cast_view<sycl::half, 8, 16>();
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const esimd::simd<float, 32> neg_nm(-next_m[rr]);
            esimd::simd<float, 32> sr01;
            sr01.template select<16, 1>(0)  = s0_2d.row(rr).read();
            sr01.template select<16, 1>(16) = s1_2d.row(rr).read();
            esimd::simd<float, 32> er01     = esimd::exp2(esimd_lsc::fma(sr01, scale_v, neg_nm));
            const auto e0                   = er01.template select<16, 1>(0).read();
            const auto e1                   = er01.template select<16, 1>(16).read();
            p0_h.row(rr)                    = esimd::convert<sycl::half>(e0);
            p1_h.row(rr)                    = esimd::convert<sycl::half>(e1);

            esimd::simd<float, 32> sr23;
            sr23.template select<16, 1>(0)  = s2_2d.row(rr).read();
            sr23.template select<16, 1>(16) = s3_2d.row(rr).read();
            esimd::simd<float, 32> er23     = esimd::exp2(esimd_lsc::fma(sr23, scale_v, neg_nm));
            const auto e2                   = er23.template select<16, 1>(0).read();
            const auto e3                   = er23.template select<16, 1>(16).read();
            p2_h.row(rr)                    = esimd::convert<sycl::half>(e2);
            p3_h.row(rr)                    = esimd::convert<sycl::half>(e3);
            bsum_vec[rr] = esimd::reduce<float>((e0 + e1) + (e2 + e3), std::plus<>{});
        }
    } else {
        auto p0_b = p0.template bit_cast_view<std::uint16_t, 8, 16>();
        auto p1_b = p1.template bit_cast_view<std::uint16_t, 8, 16>();
        auto p2_b = p2.template bit_cast_view<std::uint16_t, 8, 16>();
        auto p3_b = p3.template bit_cast_view<std::uint16_t, 8, 16>();
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const esimd::simd<float, 32> neg_nm(-next_m[rr]);
            esimd::simd<float, 32> sr01;
            sr01.template select<16, 1>(0)  = s0_2d.row(rr).read();
            sr01.template select<16, 1>(16) = s1_2d.row(rr).read();
            esimd::simd<float, 32> er01     = esimd::exp2(esimd_lsc::fma(sr01, scale_v, neg_nm));
            const auto e0                   = er01.template select<16, 1>(0).read();
            const auto e1                   = er01.template select<16, 1>(16).read();
            p0_b.row(rr)                    = esimd_f32_to_bf16_bits<16>(e0);
            p1_b.row(rr)                    = esimd_f32_to_bf16_bits<16>(e1);

            esimd::simd<float, 32> sr23;
            sr23.template select<16, 1>(0)  = s2_2d.row(rr).read();
            sr23.template select<16, 1>(16) = s3_2d.row(rr).read();
            esimd::simd<float, 32> er23     = esimd::exp2(esimd_lsc::fma(sr23, scale_v, neg_nm));
            const auto e2                   = er23.template select<16, 1>(0).read();
            const auto e3                   = er23.template select<16, 1>(16).read();
            p2_b.row(rr)                    = esimd_f32_to_bf16_bits<16>(e2);
            p3_b.row(rr)                    = esimd_f32_to_bf16_bits<16>(e3);
            bsum_vec[rr] = esimd::reduce<float>((e0 + e1) + (e2 + e3), std::plus<>{});
        }
    }
    z_vec = esimd_lsc::fma(z_vec, alpha_vec, bsum_vec);

    // Cooperative prefetch of NEXT 64-key block's K while P@V runs.
    if (next_k_base != nullptr) {
        const int pf_x = (wg_lane & 3) * 16;
        const int pf_y = next_k_y + (((wg_lane >> 2) & 1) ? 32 : 0);
        esimd_lsc::config_2d_mem_access<std::uint32_t, 16, 32, 1> cfg_kpf(
            next_k_base, 255u, next_k_h_m1, next_k_pitch_m1, pf_x, pf_y);
        esimd_lsc::lsc_prefetch_2d<std::uint32_t, 16, 32, 1, false, false, L1H, L2H>(cfg_kpf);
    }

    // Stage 3: Overlapped 4-way P @ V -> o_reg[8] (hardware 2-block VNNI d16v2 loads).
    constexpr auto kPvType = VIsFp16 ? esimd_xmx::dpas_argument_type::fp16
                                     : esimd_xmx::dpas_argument_type::bf16;
    esimd_lsc::config_2d_mem_access<std::uint16_t, 16, 16, 2> cfg_v(
        v_base, 255u, surf_h_m1, pitch_m1, 0, y0);
#pragma unroll
    for (int dt2 = 0; dt2 < 4; ++dt2) {
        cfg_v.set_x(dt2 * 32);
        cfg_v.set_y(y0);
        auto v0_raw =
            esimd_lsc::lsc_load_2d<std::uint16_t, 16, 16, 2, false, true, L1H, L2H>(cfg_v);
        cfg_v.set_y(y0 + 16);
        auto v1_raw =
            esimd_lsc::lsc_load_2d<std::uint16_t, 16, 16, 2, false, true, L1H, L2H>(cfg_v);
        auto v0_u32        = v0_raw.template bit_cast_view<std::uint32_t>();
        o_reg[dt2 * 2 + 0] = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                             kPvType, kPvType>(
            o_reg[dt2 * 2 + 0], v0_u32.template select<128, 1>(0).read(), p0);
        o_reg[dt2 * 2 + 1] = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                             kPvType, kPvType>(
            o_reg[dt2 * 2 + 1], v0_u32.template select<128, 1>(128).read(), p0);
        cfg_v.set_y(y0 + 32);
        auto v2_raw =
            esimd_lsc::lsc_load_2d<std::uint16_t, 16, 16, 2, false, true, L1H, L2H>(cfg_v);
        auto v1_u32        = v1_raw.template bit_cast_view<std::uint32_t>();
        o_reg[dt2 * 2 + 0] = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                             kPvType, kPvType>(
            o_reg[dt2 * 2 + 0], v1_u32.template select<128, 1>(0).read(), p1);
        o_reg[dt2 * 2 + 1] = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                             kPvType, kPvType>(
            o_reg[dt2 * 2 + 1], v1_u32.template select<128, 1>(128).read(), p1);
        cfg_v.set_y(y0 + 48);
        auto v3_raw =
            esimd_lsc::lsc_load_2d<std::uint16_t, 16, 16, 2, false, true, L1H, L2H>(cfg_v);
        auto v2_u32        = v2_raw.template bit_cast_view<std::uint32_t>();
        o_reg[dt2 * 2 + 0] = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                             kPvType, kPvType>(
            o_reg[dt2 * 2 + 0], v2_u32.template select<128, 1>(0).read(), p2);
        o_reg[dt2 * 2 + 1] = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                             kPvType, kPvType>(
            o_reg[dt2 * 2 + 1], v2_u32.template select<128, 1>(128).read(), p2);
        auto v3_u32        = v3_raw.template bit_cast_view<std::uint32_t>();
        o_reg[dt2 * 2 + 0] = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                             kPvType, kPvType>(
            o_reg[dt2 * 2 + 0], v3_u32.template select<128, 1>(0).read(), p3);
        o_reg[dt2 * 2 + 1] = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                             kPvType, kPvType>(
            o_reg[dt2 * 2 + 1], v3_u32.template select<128, 1>(128).read(), p3);
    }
}

// Flash-GQA-16:1 Prefill (ragged single & multi-sequence):
// - Reverse-ordered Bq=8 token workgroups (16 HW threads = 2 WGs/Xe2-Core, low causal tail skew).
// - Aligned64 interior uses Bc=64 (1 full KV page/iter, half the softmax rescalings, 4-way DPAS ILP);
//   boundary/straddling/unaligned tiles delegate cleanly to esimd_attend_range_m8 (Bc=32).
template <bool Sliding, bool Aligned64, bool StagedLive>
void launch_attend_prefill(sycl::queue& queue, const Bf16* data, Batch batch, KvStore cache,
                           const Bf16* staged_k, const Fp16* staged_v, int staged_stride,
                           Bf16* out) {
    constexpr int kBq        = 8;
    constexpr int kWgThreads = kBq * 2;
    const int num_q_blocks   = (batch.n + kBq - 1) / kBq;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for<AttendPrefillKernel<Sliding, Aligned64, StagedLive, kBq>>(
            sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(kHeads),
                                             static_cast<std::size_t>(num_q_blocks) * kWgThreads),
                              sycl::range<2>(1, kWgThreads)),
            [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                constexpr auto L1H = esimd_lsc::cache_hint::cached;
                constexpr auto L2H = esimd_lsc::cache_hint::cached;

                const int kv_h     = static_cast<int>(item.get_group(0));
                const int wg_lane  = static_cast<int>(item.get_local_id(1));
                const int tok_w    = wg_lane >> 1;
                const int m_half   = wg_lane & 1;
                const int col_base = (num_q_blocks - 1 - static_cast<int>(item.get_group(1))) * kBq;
                const int col      = col_base + tok_w;
                if (col >= batch.n) { return; }

                const int r     = batch.segments ? batch.segments[col] : (col / batch.width);
                const int first = batch.cu ? batch.cu[r] : (r * batch.width);
                if (col - first >= batch.lengths[r]) { return; }

                const int past      = batch.pos[first];
                const int pos       = batch.pos[col];
                const int end       = pos + 1;
                const int begin     = Sliding ? (end > kWindow ? (end - kWindow) : 0) : 0;
                const int align_beg = Sliding ? (begin & ~31) : 0;

                esimd::simd<std::uint32_t, 64> q_reg[8];
                const Bf16* q_gmem = data + static_cast<std::int64_t>(col) * kStride +
                                     (kv_h * kGroup + m_half * 8) * kDim;
                esimd_load_q_m8<Aligned64>(q_gmem, q_reg);

                esimd::simd<float, 128> o_reg[8];
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) { o_reg[dt] = 0.0f; }
                esimd::simd<float, 8> m_vec(kNegInf);
                esimd::simd<float, 8> z_vec(0.0f);

                if constexpr (Aligned64) {
                    const std::int64_t ring_off_bytes = Sliding ? cache.offsets[r] : 0;
                    const bool ring_2d_ok             = Sliding && ((ring_off_bytes & 63) == 0);
                    const std::uint32_t* k_ring_base =
                        Sliding ? reinterpret_cast<const std::uint32_t*>(
                                      cache.k + (ring_off_bytes >> 1) +
                                      static_cast<std::int64_t>(kv_h) * kWindow * kDim)
                                : nullptr;
                    const std::uint16_t* v_ring_base =
                        Sliding ? reinterpret_cast<const std::uint16_t*>(
                                      cache.v + (ring_off_bytes >> 1) +
                                      static_cast<std::int64_t>(kv_h) * kWindow * kDim)
                                : nullptr;
                    const std::uint32_t* k_live_base = nullptr;
                    const std::uint16_t* v_live_base = nullptr;
                    const int eff_past = (Sliding && StagedLive) ? (past & ~(kPage - 1)) : past;
                    if constexpr (Sliding) {
                        if constexpr (StagedLive) {
                            const std::int64_t sbase =
                                (static_cast<std::int64_t>(kv_h) * staged_stride + first +
                                 r * kPage) *
                                kDim;
                            k_live_base = reinterpret_cast<const std::uint32_t*>(staged_k + sbase);
                            v_live_base = reinterpret_cast<const std::uint16_t*>(staged_v + sbase);
                        } else {
                            k_live_base = reinterpret_cast<const std::uint32_t*>(
                                data + static_cast<std::int64_t>(first) * kStride + kQDim +
                                kv_h * kDim);
                            v_live_base = reinterpret_cast<const std::uint16_t*>(
                                data + static_cast<std::int64_t>(first) * kStride + kQDim +
                                kKvDim + kv_h * kDim);
                        }
                    }
                    constexpr std::uint32_t kLivePitchM1 =
                        StagedLive ? 255u : static_cast<std::uint32_t>(kStride * 2 - 1);
                    const std::uint32_t live_h_m1 =
                        static_cast<std::uint32_t>((end > eff_past ? (end - eff_past) : 1) - 1);
                    const std::int64_t table_base =
                        Sliding ? 0 : static_cast<std::int64_t>(cache.tables[r]) * cache.pitch;

                    int tile = align_beg;
                    // Align up to 64-key boundary if sliding window starts at an odd 32-key tile.
                    if (tile < end && (tile & 63) != 0) {
                        const int next64 = tile + 32;
                        esimd_attend_range_m8<Sliding, true, StagedLive, L1H, L2H>(
                            data, cache, staged_k, staged_v, staged_stride, r, first, past, kv_h,
                            begin, tile, next64, end, wg_lane, q_reg, o_reg, m_vec, z_vec);
                        tile = next64;
                    }
                    // Main Bc=64 interior loop!
                    for (; tile + 64 <= end; tile += 64) {
                        const bool full64 = (tile >= begin);
                        if constexpr (!Sliding) {
                            const int page_idx           = tile >> 6;
                            const std::int64_t off_bytes = cache.offsets[table_base + page_idx];
                            if (full64 && ((off_bytes & 63) == 0)) {
                                const std::uint32_t* k_page_ptr =
                                    reinterpret_cast<const std::uint32_t*>(
                                        cache.k + (off_bytes >> 1) +
                                        static_cast<std::int64_t>(kv_h) * kPage * kDim);
                                const std::uint16_t* v_page_ptr =
                                    reinterpret_cast<const std::uint16_t*>(
                                        cache.v + (off_bytes >> 1) +
                                        static_cast<std::int64_t>(kv_h) * kPage * kDim);
                                const std::uint32_t* nk_ptr = nullptr;
                                if (tile + 128 <= end) {
                                    const std::int64_t noff =
                                        cache.offsets[table_base + page_idx + 1];
                                    if ((noff & 63) == 0) {
                                        nk_ptr = reinterpret_cast<const std::uint32_t*>(
                                            cache.k + (noff >> 1) +
                                            static_cast<std::int64_t>(kv_h) * kPage * kDim);
                                    }
                                }
                                esimd_attend_full64_2d_m8<true, L1H, L2H>(
                                    k_page_ptr, v_page_ptr, 63u, 255u, 0, wg_lane, q_reg, o_reg,
                                    m_vec, z_vec, nk_ptr, 63u, 255u, 0);
                                continue;
                            }
                        } else if (ring_2d_ok && full64) {
                            if (tile + 64 <= eff_past) {
                                const int r0                = tile & (kWindow - 1);
                                const std::uint32_t* nk_ptr = nullptr;
                                std::uint32_t nk_h_m1 = static_cast<std::uint32_t>(kWindow - 1);
                                std::uint32_t nk_pm1  = 255u;
                                int nk_y              = 0;
                                if (tile + 128 <= end) {
                                    if (tile + 128 <= eff_past) {
                                        nk_ptr = k_ring_base;
                                        nk_y   = (tile + 64) & (kWindow - 1);
                                    } else if (tile + 64 >= eff_past) {
                                        nk_ptr  = k_live_base;
                                        nk_h_m1 = live_h_m1;
                                        nk_pm1  = kLivePitchM1;
                                        nk_y    = (tile + 64) - eff_past;
                                    }
                                }
                                esimd_attend_full64_2d_m8<true, L1H, L2H>(
                                    k_ring_base, v_ring_base,
                                    static_cast<std::uint32_t>(kWindow - 1), 255u, r0, wg_lane,
                                    q_reg, o_reg, m_vec, z_vec, nk_ptr, nk_h_m1, nk_pm1, nk_y);
                                continue;
                            }
                            if (tile >= eff_past) {
                                const int y0 = tile - eff_past;
                                const std::uint32_t* nk_ptr =
                                    (tile + 128 <= end) ? k_live_base : nullptr;
                                esimd_attend_full64_2d_m8<StagedLive, L1H, L2H>(
                                    k_live_base, v_live_base, live_h_m1, kLivePitchM1, y0, wg_lane,
                                    q_reg, o_reg, m_vec, z_vec, nk_ptr, live_h_m1, kLivePitchM1,
                                    y0 + 64);
                                continue;
                            }
                        }
                        esimd_attend_range_m8<Sliding, true, StagedLive, L1H, L2H>(
                            data, cache, staged_k, staged_v, staged_stride, r, first, past, kv_h,
                            begin, tile, tile + 64, end, wg_lane, q_reg, o_reg, m_vec, z_vec);
                    }
                    // Trailing <64 causal keys.
                    if (tile < end) {
                        esimd_attend_range_m8<Sliding, true, StagedLive, L1H, L2H>(
                            data, cache, staged_k, staged_v, staged_stride, r, first, past, kv_h,
                            begin, tile, end, end, wg_lane, q_reg, o_reg, m_vec, z_vec);
                    }
                } else {
                    esimd_attend_range_m8<Sliding, false, StagedLive, L1H, L2H>(
                        data, cache, staged_k, staged_v, staged_stride, r, first, past, kv_h, begin,
                        align_beg, end, end, wg_lane, q_reg, o_reg, m_vec, z_vec);
                }

                esimd_write_gated_out_m8<Aligned64>(data, out, col, kv_h, m_half, o_reg, z_vec);
            });
    });
}

template <bool Sliding, bool Aligned16>
void launch_merge(sycl::queue& queue, const Bf16* data, Batch batch, int parts,
                  const float* scratch, Bf16* out) {
    constexpr int kSgsPerWg = 4;
    constexpr int kThreads  = kSgsPerWg * 16; // 64
    const int total_heads   = batch.n * kQueries;
    const int num_wgs       = (total_heads + kSgsPerWg - 1) / kSgsPerWg;

    queue.submit([&](sycl::handler& h) {
        h.parallel_for<MergeKernel<Sliding, Aligned16>>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(num_wgs) * kThreads),
                              sycl::range<1>(kThreads)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg        = item.get_sub_group();
                const int head = static_cast<int>(item.get_group(0)) * kSgsPerWg +
                                 static_cast<int>(sg.get_group_linear_id());
                if (head >= total_heads) { return; }

                const int col          = head / kQueries;
                const int r            = batch.row(col);
                const int first        = batch.start(r);
                const int row_len_cols = batch.lengths[r];
                if (col - first >= row_len_cols) { return; }

                const int active_parts =
                    decode_grouped_row_active_parts<Sliding>(batch, r, parts);
                if (active_parts <= 1) { return; }

                const int lane = static_cast<int>(sg.get_local_linear_id());
                const float* src =
                    scratch + static_cast<std::int64_t>(head) * parts * kPartialStride;

                float m    = kNegInf;
                float p_m0 = kNegInf;
                if (active_parts <= 16) {
                    p_m0 = (lane < active_parts) ? src[lane * kPartialStride + kDim] : kNegInf;
                    m    = sycl::reduce_over_group(sg, p_m0, sycl::maximum<float>());
                } else {
                    for (int i = lane; i < active_parts; i += 16) {
                        m = sycl::fmax(m, src[i * kPartialStride + kDim]);
                    }
                    m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
                }

                float z_lane = 0.0f;
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int base = 0; base < active_parts; base += 16) {
                    const int idx   = base + lane;
                    const float p_m = (base == 0 && active_parts <= 16)
                                          ? p_m0
                                          : ((idx < active_parts) ? src[idx * kPartialStride + kDim]
                                                                  : kNegInf);
                    const float a   = (p_m > kNegInf && m > kNegInf)
                                          ? sycl::native::exp2(p_m - m)
                                          : 0.0f;
                    if (a != 0.0f) {
                        z_lane = sycl::fma(a, src[idx * kPartialStride + kDim + 1], z_lane);
                    }
                    const int chunk = sycl::min(16, active_parts - base);
                    for (int k = 0; k < chunk; ++k) {
                        const float w = sycl::select_from_group(sg, a, k);
                        if (w != 0.0f) {
                            const float* p_src = src + (base + k) * kPartialStride + lane * 8;
                            if constexpr (Aligned16) {
                                const sycl::float4 v0 = *reinterpret_cast<const sycl::float4*>(p_src);
                                const sycl::float4 v1 =
                                    *reinterpret_cast<const sycl::float4*>(p_src + 4);
                                acc[0] = sycl::fma(w, v0.x(), acc[0]);
                                acc[1] = sycl::fma(w, v0.y(), acc[1]);
                                acc[2] = sycl::fma(w, v0.z(), acc[2]);
                                acc[3] = sycl::fma(w, v0.w(), acc[3]);
                                acc[4] = sycl::fma(w, v1.x(), acc[4]);
                                acc[5] = sycl::fma(w, v1.y(), acc[5]);
                                acc[6] = sycl::fma(w, v1.z(), acc[6]);
                                acc[7] = sycl::fma(w, v1.w(), acc[7]);
                            } else {
#pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    acc[j] = sycl::fma(w, p_src[j], acc[j]);
                                }
                            }
                        }
                    }
                }

                const float z     = sycl::reduce_over_group(sg, z_lane, sycl::plus<float>());
                const float inv_z = z > 0.0f ? (1.0f / z) : 0.0f;
                const Bf16* g_ptr = data + static_cast<std::int64_t>(col) * kStride + kGateOff +
                                    (head % kQueries) * kDim + lane * 8;
                Bf16* out_ptr = out + static_cast<std::int64_t>(head) * kDim + lane * 8;
                if constexpr (Aligned16) {
                    const auto gu = sycl::bit_cast<sycl::vec<std::uint16_t, 8>>(
                        *reinterpret_cast<const sycl::uint4*>(g_ptr));
                    sycl::vec<std::uint16_t, 8> ou;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        ou[j] = sycl::bit_cast<std::uint16_t>(
                            gated_bf16(acc[j] * inv_z, sycl::bit_cast<Bf16>(gu[j])));
                    }
                    *reinterpret_cast<sycl::uint4*>(out_ptr) = sycl::bit_cast<sycl::uint4>(ou);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        out_ptr[j] = gated_bf16(acc[j] * inv_z, g_ptr[j]);
                    }
                }
            });
    });
}

template <bool Sliding, bool Commit, bool Staged, bool Aligned16>
void launch_publish(sycl::queue& queue, const Bf16* data, Batch batch, KvStore cache,
                    const Bf16* keys, const Bf16* values_bf16, const Fp16* values_fp16,
                    int staged_stride) {
    constexpr int kThreads = kHeads * 16; // 32 threads = 2 SG16s = 1 token (8 elems/lane)
    queue.submit([&](sycl::handler& h) {
        h.parallel_for<PublishKernel<Sliding, Commit, Staged, Aligned16>>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(batch.n) * kThreads),
                              sycl::range<1>(kThreads)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int col   = static_cast<int>(item.get_group(0));
                const int tid   = static_cast<int>(item.get_local_id(0));
                const int kv_h  = tid >> 4; // 0..1
                const int lane  = tid & 15; // 0..15
                const int r     = batch.row(col);
                const int first = batch.start(r);
                const int local = col - first;
                if (local >= batch.lengths[r]) { return; }
                if constexpr (Sliding) {
                    if (local + kWindow < batch.lengths[r]) { return; }
                }
                const int elem_off = lane * 8;
                const auto off     = cache.offset<Sliding>(r, kv_h, batch.pos[col]) + elem_off;
                if constexpr (Staged) {
                    const int rem   = batch.pos[first] & (kPage - 1);
                    const auto base = (static_cast<std::int64_t>(kv_h) * staged_stride + col +
                                       r * kPage + rem) *
                                          kDim +
                                      elem_off;
                    if constexpr (Aligned16) {
                        *reinterpret_cast<sycl::uint4*>(cache.k + off) =
                            *reinterpret_cast<const sycl::uint4*>(keys + base);
                        *reinterpret_cast<sycl::uint4*>(cache.v + off) =
                            *reinterpret_cast<const sycl::uint4*>(values_fp16 + base);
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            cache.k[off + i] = keys[base + i];
                            cache.v[off + i] = values_fp16[base + i];
                        }
                    }
                    return;
                }
                const Bf16* src_k = nullptr;
                const Bf16* src_v = nullptr;
                if constexpr (Commit) {
                    const auto base =
                        static_cast<std::int64_t>(col) * kKvDim + kv_h * kDim + elem_off;
                    src_k = keys + base;
                    src_v = values_bf16 + base;
                } else {
                    const auto base = static_cast<std::int64_t>(col) * kStride + kQDim +
                                      kv_h * kDim + elem_off;
                    src_k = data + base;
                    src_v = data + base + kKvDim;
                }
                if constexpr (Aligned16) {
                    *reinterpret_cast<sycl::uint4*>(cache.k + off) =
                        *reinterpret_cast<const sycl::uint4*>(src_k);
                    *reinterpret_cast<sycl::uint4*>(cache.v + off) =
                        bf16x8_to_fp16x8_rne_u4(*reinterpret_cast<const sycl::uint4*>(src_v));
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        cache.k[off + i] = src_k[i];
                        cache.v[off + i] =
                            sycl::bit_cast<Fp16>(f32_to_fp16_bits_rne(bf16_to_f32(src_v[i])));
                    }
                }
            });
    });
}

KvStore make_ring(const CyclicKVCacheLayerView& c, int num_rows, Device device) {
    if (c.capacity != kWindow || c.padded_capacity != kWindow || c.head_dim != kDim ||
        c.num_kv_heads != kHeads || c.storage != KvCacheStorage::BFloat16 ||
        c.k.records.byte_offsets.data != c.v.records.byte_offsets.data ||
        c.k.records.byte_offsets.ne[0] != num_rows) {
        throw std::invalid_argument("grouped_attention: invalid ring");
    }
    op::state_field(c.k, DType::BF16, {kDim, kWindow, kHeads}, 4, kName, "keys", device);
    op::state_field(c.v, DType::FP16, {kDim, kWindow, kHeads}, 4, kName, "values", device);
    return {op::state_field_base<Bf16>(c.k), op::state_field_base<Fp16>(c.v),
            static_cast<const std::int64_t*>(c.k.records.byte_offsets.data), nullptr, 0};
}

int batch_rows(const GroupedAttentionBatch& b) {
    return b.ragged ? b.ragged->num_seqs() : b.valid_columns.ne[0];
}

Batch check_batch(const GroupedAttentionBatch& b, int n, Device device) {
    const int r = batch_rows(b);
    if (r <= 0 || b.width <= 0 ||
        (b.ragged ? b.ragged->total_tokens() != n : static_cast<std::int64_t>(b.width) * r != n)) {
        throw std::invalid_argument("grouped_attention: row extents differ");
    }
    const auto i32 = [&](const Tensor& t, int count) {
        op::tensor(t, DType::I32, {count}, 4, kName, "batch metadata", device);
        return static_cast<const int*>(t.data);
    };
    return {i32(b.positions, n),
            i32(b.ragged ? b.ragged->seq_lengths : b.valid_columns, r),
            b.ragged ? i32(b.ragged->cu_seqlens, r + 1) : nullptr,
            b.ragged ? i32(b.ragged->token_to_seq, n) : nullptr,
            b.width,
            n};
}

void check_pending(const Tensor& k, const Tensor& v, int width, int num_rows, Device device) {
    if (width < 1 || width > 16) {
        throw std::invalid_argument("grouped_attention: invalid width");
    }
    op::tensor(k, DType::BF16, {kDim, kHeads, width, num_rows}, 4, kName, "pending keys", device);
    op::tensor(v, DType::BF16, {kDim, kHeads, width, num_rows}, 4, kName, "pending values", device);
    op::disjoint(op::range(k, kName), op::range(v, kName), kName);
}

template <bool Sliding>
void run_grouped(Tensor& x, const GroupedAttentionBatch& b, GroupedAttentionNorm norm,
                 KvStore cache, Tensor& y, MemoryArena& workspace, CudaExecutionView execution,
                 Tensor pk = {}, Tensor pv = {}) {
    const auto device = execution.device();
    auto& queue       = sycl_detail::queue_from(execution);
    const int n       = x.ne[1];
    const int parts   = b.ragged ? 1 : (Sliding ? kSlidingDecodeParts : kGlobalDecodeParts);
    const auto batch  = check_batch(b, n, device);
    op::tensor(x, DType::BF16, {kStride, n}, 4, kName, "QKVG", device);
    op::tensor(y, DType::BF16, {kQDim, n}, 4, kName, "output", device);
    op::disjoint(op::range(x, kName), op::range(y, kName), kName);
    if (!(norm.epsilon > 0.0f && norm.query_scale > 0.0f && norm.theta >= 0.0f) ||
        !std::isfinite(norm.epsilon) || !std::isfinite(norm.query_scale) ||
        !std::isfinite(norm.theta)) {
        throw std::invalid_argument("grouped_attention: invalid norm or rotation");
    }
    if (pk.data || pv.data) {
        if (b.ragged) { throw std::invalid_argument("grouped_attention: cannot defer prefill"); }
        check_pending(pk, pv, b.width, batch_rows(b), device);
    }

    auto scope = workspace.scope();
    const std::size_t scratch_bytes =
        parts == 1 ? 0
                   : static_cast<std::size_t>(n) * kQueries * parts * kPartialStride * sizeof(float);
    auto* scratch =
        parts == 1 ? nullptr : static_cast<float*>(workspace.alloc_bytes(scratch_bytes).data);

    // For sliding prefill, stage compact 256B-pitch [kDim, n + num_seqs * 64, kHeads] K(BF16) &
    // V(FP16) whenever the caller's arena has spare capacity (always true in model prefill).
    // Prepending each sequence's <64 ring prefix rows aligns the live boundary to 64 keys so
    // Bc=64 tiles never split at `past`, giving 0-bit chunk invariance at full 2D HW speed.
    const int num_seqs        = batch_rows(b);
    const int staged_stride   = n + num_seqs * kPage;
    const std::size_t stage_plane_bytes =
        static_cast<std::size_t>(kHeads) * staged_stride * kDim * sizeof(std::uint16_t);
    const bool use_staged_kv =
        Sliding && b.ragged &&
        (workspace.capacity() >= workspace.used() + 2 * stage_plane_bytes + 512);
    Bf16* staged_k = nullptr;
    Fp16* staged_v = nullptr;
    if (use_staged_kv) {
        staged_k = static_cast<Bf16*>(workspace.alloc_bytes(stage_plane_bytes, 256).data);
        staged_v = static_cast<Fp16*>(workspace.alloc_bytes(stage_plane_bytes, 256).data);
    }

    auto* projected = static_cast<Bf16*>(x.data);
    auto* output    = static_cast<Bf16*>(y.data);

    const std::uintptr_t ptr_bits =
        reinterpret_cast<std::uintptr_t>(projected) | reinterpret_cast<std::uintptr_t>(output) |
        reinterpret_cast<std::uintptr_t>(scratch) | reinterpret_cast<std::uintptr_t>(cache.k) |
        reinterpret_cast<std::uintptr_t>(cache.v) | reinterpret_cast<std::uintptr_t>(pk.data) |
        reinterpret_cast<std::uintptr_t>(pv.data) | reinterpret_cast<std::uintptr_t>(staged_k) |
        reinterpret_cast<std::uintptr_t>(staged_v);
    const bool aligned16 = (ptr_bits & 15U) == 0;
    const bool aligned64 = (ptr_bits & 63U) == 0;

    // Fuse KV publish into normalize whenever hazard-free:
    // - Global paged: live positions are strictly >= past, while attend reads cache only for < past.
    // - Sliding deferred (DFlash2 verify): writes only disjoint pending_k/pending_v buffers.
    // - Sliding single-token decode (width == 1): live slot (past & 2047) never aliases history
    //   [max(0, past - 2047), past - 1].
    // - Sliding prefill with arena headroom: stages compact K(BF16) & V(FP16) with 64-key-aligned
    //   ring prefix during normalize, then copies trailing window in post-attend publish.
    bool published_in_norm = false;
    if constexpr (!Sliding) {
        dispatch_normalize<NormPublish::CachePaged>(queue, projected, batch, norm, cache, nullptr,
                                                    nullptr, nullptr, 0, aligned16);
        published_in_norm = true;
    } else if (pk.data) {
        dispatch_normalize<NormPublish::Pending>(queue, projected, batch, norm, cache,
                                                 static_cast<Bf16*>(pk.data),
                                                 static_cast<Bf16*>(pv.data), nullptr, 0, aligned16);
        published_in_norm = true;
    } else if (!b.ragged && b.width == 1) {
        dispatch_normalize<NormPublish::CacheSliding>(queue, projected, batch, norm, cache, nullptr,
                                                      nullptr, nullptr, 0, aligned16);
        published_in_norm = true;
    } else if (use_staged_kv) {
        dispatch_normalize<NormPublish::StagedSliding>(queue, projected, batch, norm, cache,
                                                       staged_k, nullptr, staged_v, staged_stride,
                                                       aligned16);
    } else {
        dispatch_normalize<NormPublish::None>(queue, projected, batch, norm, cache, nullptr,
                                              nullptr, nullptr, 0, aligned16);
    }

    if (parts > 1) {
        if (aligned64) {
            launch_attend_decode_grouped<Sliding, true>(queue, projected, batch, cache, num_seqs,
                                                        parts, scratch, output);
        } else {
            launch_attend_decode_grouped<Sliding, false>(queue, projected, batch, cache, num_seqs,
                                                         parts, scratch, output);
        }
        if (aligned16) {
            launch_merge<Sliding, true>(queue, projected, batch, parts, scratch, output);
        } else {
            launch_merge<Sliding, false>(queue, projected, batch, parts, scratch, output);
        }
    } else {
        if (use_staged_kv) {
            if (aligned64) {
                launch_attend_prefill<Sliding, true, true>(queue, projected, batch, cache, staged_k,
                                                           staged_v, staged_stride, output);
            } else {
                launch_attend_prefill<Sliding, false, true>(queue, projected, batch, cache,
                                                            staged_k, staged_v, staged_stride,
                                                            output);
            }
        } else {
            // Unstaged sliding prefill routes through the unified per-key FP16 Bc=32 path so
            // ring and live keys never split tiles at `past` or mix BF16/FP16 P@V.
            if (aligned64 && !Sliding) {
                launch_attend_prefill<Sliding, true, false>(queue, projected, batch, cache, nullptr,
                                                            nullptr, 0, output);
            } else {
                launch_attend_prefill<Sliding, false, false>(queue, projected, batch, cache,
                                                             nullptr, nullptr, 0, output);
            }
        }
    }

    if (!published_in_norm) {
        if (use_staged_kv) {
            if (aligned16) {
                launch_publish<Sliding, false, true, true>(queue, projected, batch, cache, staged_k,
                                                           nullptr, staged_v, staged_stride);
            } else {
                launch_publish<Sliding, false, true, false>(queue, projected, batch, cache,
                                                            staged_k, nullptr, staged_v,
                                                            staged_stride);
            }
        } else {
            if (aligned16) {
                launch_publish<Sliding, false, false, true>(queue, projected, batch, cache, nullptr,
                                                            nullptr, nullptr, 0);
            } else {
                launch_publish<Sliding, false, false, false>(queue, projected, batch, cache,
                                                             nullptr, nullptr, nullptr, 0);
            }
        }
    }
}

} // namespace

std::size_t grouped_attention_decode_workspace_bytes(int n) {
    if (n < 1 || n > 128) {
        throw std::invalid_argument("grouped_attention: invalid decode columns");
    }
    return static_cast<std::size_t>(n) * kQueries * kMaxDecodeParts * kPartialStride * sizeof(float);
}

void grouped_paged_attention(Tensor& projected, const GroupedAttentionBatch& batch,
                             GroupedAttentionNorm norm, const PagedKVBatchLayerView& cache,
                             const Tensor& tables, Tensor& out, MemoryArena& workspace,
                             CudaExecutionView execution) {
    const auto& k       = cache.k_pages;
    const auto& v       = cache.v_pages;
    const auto& offsets = k.records.page_offsets;
    if (cache.storage != KvCacheStorage::BFloat16 || cache.num_kv_heads != kHeads ||
        cache.head_dim != kDim || k.records.page_tokens != kPage) {
        throw std::invalid_argument("grouped_attention: invalid paged storage");
    }
    const auto device = execution.device();
    op::paged_plane(k, DType::BF16, {kDim, kPage, kHeads}, 4, kName, "keys", device);
    op::paged_plane(v, DType::FP16, {kDim, kPage, kHeads}, 4, kName, "values", device);
    op::same_paged_records(k, v, kName, "KV pages");
    op::tensor(tables, DType::I32, {batch_rows(batch)}, 4, kName, "table rows", device);
    const auto base = [](const PagedPlaneView& p) {
        return reinterpret_cast<Bf16*>(static_cast<std::byte*>(p.records.storage.data) +
                                       p.plane.tensor.region.offset);
    };
    run_grouped<false>(projected, batch, norm,
                       {base(k), reinterpret_cast<Fp16*>(base(v)),
                        static_cast<const std::int64_t*>(offsets.data),
                        static_cast<const int*>(tables.data), offsets.ne[0]},
                       out, workspace, execution);
}

void grouped_sliding_attention(Tensor& projected, const GroupedAttentionBatch& batch,
                               GroupedAttentionNorm norm, const CyclicKVCacheLayerView& cache,
                               Tensor& out, MemoryArena& workspace, CudaExecutionView execution,
                               Tensor pending_k, Tensor pending_v) {
    run_grouped<true>(projected, batch, norm, make_ring(cache, batch_rows(batch), execution.device()),
                      out, workspace, execution, pending_k, pending_v);
}

void commit_sliding_kv(const Tensor& k, const Tensor& v, const Tensor& positions,
                       const Tensor& counts, const CyclicKVCacheLayerView& cache,
                       CudaExecutionView execution) {
    const int width = k.ne[2];
    const int n     = k.ne[3];
    check_pending(k, v, width, n, execution.device());
    const auto batch = check_batch({positions, counts, width, nullptr}, n * width,
                                   execution.device());
    const auto dest  = make_ring(cache, n, execution.device());
    const auto* k_p  = static_cast<const Bf16*>(k.data);
    const auto* v_p  = static_cast<const Bf16*>(v.data);
    const bool aligned16 =
        (((reinterpret_cast<std::uintptr_t>(k_p) | reinterpret_cast<std::uintptr_t>(v_p) |
           reinterpret_cast<std::uintptr_t>(dest.k) | reinterpret_cast<std::uintptr_t>(dest.v)) &
          15U) == 0);
    if (aligned16) {
        launch_publish<true, true, false, true>(sycl_detail::queue_from(execution), nullptr, batch,
                                                dest, k_p, v_p, nullptr, 0);
    } else {
        launch_publish<true, true, false, false>(sycl_detail::queue_from(execution), nullptr, batch,
                                                 dest, k_p, v_p, nullptr, 0);
    }
}

} // namespace ninfer::ops
