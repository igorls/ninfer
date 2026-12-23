#include "ninfer/ops/softmax_attention.h"

#include "core/layout.h"
#include "core/sycl_interop.h"
#include "ops/softmax_attention/kernels/noncausal/operands.h"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

using Bf16 = sycl::ext::oneapi::bfloat16;
namespace sycl_mat  = sycl::ext::oneapi::experimental::matrix;
namespace intel_mat = sycl::ext::intel::experimental::matrix;
namespace oneapi_ex = sycl::ext::oneapi::experimental;
namespace intel_ex  = sycl::ext::intel::experimental;
namespace esimd     = sycl::ext::intel::esimd;
namespace esimd_xmx = sycl::ext::intel::esimd::xmx;
namespace esimd_lsc = sycl::ext::intel::experimental::esimd;

constexpr std::int32_t kTileBr = 64;
constexpr std::int32_t kTileBc = 64;
constexpr float kLog2E         = 1.4426950408889634074f;
constexpr float kNegInf        = -std::numeric_limits<float>::infinity();

template <typename KernelFn>
struct Sg16Grf256Kernel {
    KernelFn fn;
    auto get(oneapi_ex::properties_tag) const {
        return oneapi_ex::properties{oneapi_ex::sub_group_size<16>, intel_ex::grf_size<256>};
    }
    template <typename Item>
    void operator()(Item item) const {
        fn(item);
    }
};
template <typename KernelFn>
Sg16Grf256Kernel(KernelFn) -> Sg16Grf256Kernel<KernelFn>;

struct alignas(16) NoncausalTile {
    std::int32_t q0;
    std::int32_t begin;
    std::int32_t end;
    std::int32_t reserved;
};
static_assert(sizeof(NoncausalTile) == 16);

std::int32_t scratch_tiles(std::int32_t tokens, std::int32_t segments) {
    if (segments == 1) { return 0; }
    const std::int64_t tiles =
        (static_cast<std::int64_t>(tokens) + kTileBr - 1) / kTileBr + segments - 1LL;
    if (tiles > std::numeric_limits<std::int32_t>::max()) {
        throw std::overflow_error("packed_softmax_attention: descriptor tile count exceeds int32");
    }
    return static_cast<std::int32_t>(tiles);
}

template <class Allocator>
Tensor allocate_workspace(Allocator& allocator, std::int32_t tokens, std::int32_t segments) {
    const std::int32_t tiles = scratch_tiles(tokens, segments);
    return tiles == 0 ? Tensor{} : allocator.alloc(DType::I32, {4, tiles});
}

inline std::uint16_t f32_to_bf16_bits(float value) noexcept {
    std::uint32_t u = sycl::bit_cast<std::uint32_t>(value);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}

inline Bf16 f32_to_bf16_fast(float value) noexcept {
    std::uint32_t u = sycl::bit_cast<std::uint32_t>(value);
    u += 0x7fffu + ((u >> 16) & 1u);
    return sycl::bit_cast<Bf16>(static_cast<std::uint16_t>(u >> 16));
}

inline Bf16 f32_to_bf16(float value) noexcept {
    return sycl::bit_cast<Bf16>(f32_to_bf16_bits(value));
}

inline float bf16_to_f32(Bf16 value) noexcept {
    return sycl::bit_cast<float>(static_cast<std::uint32_t>(sycl::bit_cast<std::uint16_t>(value))
                                 << 16);
}

struct PrepareTilesKernel {};

template <int D, int PaddedD, bool Aligned16, bool Compensate>
struct NoncausalFlashKernel {};

template <int D, bool Compensate>
struct NoncausalEsimdKernel {};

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

void launch_prepare_tiles(sycl::queue& q, const std::int32_t* cu_seqlens, std::int32_t segments,
                          NoncausalTile* tiles, std::int32_t max_tiles, std::int32_t tokens) {
    constexpr int kThreads = 256;
    q.submit([&](sycl::handler& h) {
        h.parallel_for<PrepareTilesKernel>(
            sycl::nd_range<1>(sycl::range<1>(kThreads), sycl::range<1>(kThreads)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int tid = static_cast<int>(item.get_local_id(0));
                for (int tile = tid; tile < max_tiles; tile += kThreads) {
                    tiles[tile] = {-1, 0, 0, 0};
                }
                sycl::group_barrier(item.get_group());
                for (int seg = tid; seg < segments; seg += kThreads) {
                    const int begin = cu_seqlens[seg];
                    const int end   = cu_seqlens[seg + 1];
                    if (begin < 0 || end <= begin || end > tokens) { continue; }
                    int next = begin / kTileBr + seg;
                    for (int q0 = begin; q0 < end && next < max_tiles; q0 += kTileBr) {
                        tiles[next++] = {q0, begin, end, 0};
                    }
                }
            });
    });
}

// High-throughput Xe2 XMX FlashAttention for bidirectional Vision attention (D in {64, 72, 96}):
// - Br=64, Bc=64, 8 SG16s/WG (128 threads/WG), M=8 query rows per SG16 -> 4 WGs/Xe2-Core in
//   256-GRF mode, compact 12 KiB pure local_accessor<Bf16, 1> SLM (zero generic pointer casts!).
// - Q[8, PaddedD] stays permanently resident in GRF across all key blocks.
// - K[64, PaddedD] stages via coalesced uint4 loads into 64B-aligned VNNI layout (ext_intel_packed).
// - Full D=64/96 tiles load Q and V directly from global memory via Xe2 hardware 2D Block Load.
template <int D, int PaddedD, bool Aligned16, bool Compensate>
void launch_noncausal_flash(sycl::queue& queue, const Tensor& q, const Tensor& k, const Tensor& v,
                            const NoncausalTile* tiles, std::int32_t uniform_segment_length,
                            std::int32_t query_tiles, Tensor& out) {
    static_assert(D == 64 || D == 72 || D == 96);
    static_assert(PaddedD % 16 == 0 && PaddedD >= D);
    constexpr int kBr           = kTileBr; // 64 = 8 SG16s x 8 rows/SG
    constexpr int kBc           = kTileBc; // 64 = 4 sub-tiles of 16 keys
    constexpr int kSgs          = kBr / 8; // 8 SG16s
    constexpr int kThreads      = kSgs * 16; // 128 threads
    constexpr int kDTiles       = PaddedD / 16; // 4 (D=64), 5 (D=72), 6 (D=96)
    constexpr int kKTiles       = kBc / 16;     // 4
    constexpr int kKVnniStride  = 2 * kBc;      // 128 BF16s (256B, 64B-aligned for LSC block load!)
    constexpr int kVVnniStride  = 2 * PaddedD;
    constexpr bool kDirect2D    = Aligned16 && (D == PaddedD);
    constexpr float kScaleLog2E =
        (D == 64 ? 0.125f : D == 96 ? 0.10206207261596575f : 0.11785113019775792073f) * kLog2E;

    const auto* q_ptr          = static_cast<const Bf16*>(q.data);
    const auto* k_ptr          = static_cast<const Bf16*>(k.data);
    const auto* v_ptr          = static_cast<const Bf16*>(v.data);
    auto* out_ptr              = static_cast<Bf16*>(out.data);
    const std::int32_t tokens  = q.ne[2];
    const std::int32_t heads   = q.ne[1];
    const std::int64_t q_sh    = q.nb[1] / 2;
    const std::int64_t q_st    = q.nb[2] / 2;
    const std::int64_t k_sh    = k.nb[1] / 2;
    const std::int64_t k_st    = k.nb[2] / 2;
    const std::int64_t v_sh    = v.nb[1] / 2;
    const std::int64_t v_st    = v.nb[2] / 2;

    queue.submit([&](sycl::handler& h) {
        sycl::local_accessor<Bf16, 1> kv_slm(sycl::range<1>(kBc * PaddedD), h);
        sycl::local_accessor<Bf16, 1> p_slm(
            sycl::range<1>(kSgs * (Compensate ? 2 : 1) * 8 * 16), h);

        h.parallel_for<NoncausalFlashKernel<D, PaddedD, Aligned16, Compensate>>(
            sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(heads),
                                             static_cast<std::size_t>(query_tiles) * kThreads),
                              sycl::range<2>(1, kThreads)),
            Sg16Grf256Kernel{[=](sycl::nd_item<2> item) {
                const int head     = static_cast<int>(item.get_group(0));
                const int tile_idx = static_cast<int>(item.get_group(1));
                const int tid      = static_cast<int>(item.get_local_id(1));
                auto sg            = item.get_sub_group();
                const int sg_id    = static_cast<int>(sg.get_group_linear_id());
                const int lane     = static_cast<int>(sg.get_local_linear_id());

                NoncausalTile tile;
                if (tiles != nullptr) {
                    tile = tiles[tile_idx];
                } else if (uniform_segment_length > 0) {
                    const int tiles_per_seg = (uniform_segment_length + kBr - 1) / kBr;
                    const int seg           = tile_idx / tiles_per_seg;
                    const int local_tile    = tile_idx - seg * tiles_per_seg;
                    const int begin         = seg * uniform_segment_length;
                    tile = {begin + local_tile * kBr, begin, begin + uniform_segment_length, 0};
                } else {
                    tile = {tile_idx * kBr, 0, tokens, 0};
                }
                if (tile.q0 < 0 || tile.q0 >= tile.end) { return; }

                auto kv_slm_ptr = kv_slm.template get_multi_ptr<sycl::access::decorated::no>();
                auto p_slm_ptr  = p_slm.template get_multi_ptr<sycl::access::decorated::no>() +
                                 sg_id * (Compensate ? 256 : 128);
                const Bf16 zero = sycl::bit_cast<Bf16>(static_cast<std::uint16_t>(0));

                auto stage_k_vnni = [&](int key0) {
                    if constexpr (Aligned16 && (D % 8 == 0)) {
                        constexpr int kVecs       = D / 8; // 8 (D=64), 9 (D=72), 12 (D=96)
                        constexpr int kTotalPairs = PaddedD / 2;
                        for (int kr = sg_id; kr < kBc; kr += kSgs) {
                            const bool in_r = (key0 + kr) < tile.end;
                            const Bf16* src =
                                k_ptr +
                                static_cast<std::int64_t>(in_r ? (key0 + kr) : key0) * k_st +
                                static_cast<std::int64_t>(head) * k_sh;
                            if (lane < kVecs) {
                                const sycl::uint4 vec =
                                    in_r ? *reinterpret_cast<const sycl::uint4*>(src + lane * 8)
                                         : sycl::uint4(0u);
                                const auto u16 = sycl::bit_cast<sycl::vec<std::uint16_t, 8>>(vec);
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const int p = lane * 4 + j;
                                    kv_slm_ptr[p * kKVnniStride + 2 * kr + 0] =
                                        sycl::bit_cast<Bf16>(u16[2 * j + 0]);
                                    kv_slm_ptr[p * kKVnniStride + 2 * kr + 1] =
                                        sycl::bit_cast<Bf16>(u16[2 * j + 1]);
                                }
                            } else if (lane * 4 < kTotalPairs) {
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const int p = lane * 4 + j;
                                    if (p < kTotalPairs) {
                                        kv_slm_ptr[p * kKVnniStride + 2 * kr + 0] = zero;
                                        kv_slm_ptr[p * kKVnniStride + 2 * kr + 1] = zero;
                                    }
                                }
                            }
                        }
                    } else {
                        constexpr int kPairs = PaddedD / 2;
                        const int total      = kBc * kPairs;
                        for (int idx = tid; idx < total; idx += kThreads) {
                            const int kr  = idx / kPairs;
                            const int p   = idx % kPairs;
                            const int d0  = 2 * p;
                            const bool ok = (key0 + kr) < tile.end && (d0 + 1) < D;
                            if (ok) {
                                const Bf16* src =
                                    k_ptr + static_cast<std::int64_t>(key0 + kr) * k_st +
                                    static_cast<std::int64_t>(head) * k_sh + d0;
                                kv_slm_ptr[p * kKVnniStride + 2 * kr + 0] = src[0];
                                kv_slm_ptr[p * kKVnniStride + 2 * kr + 1] = src[1];
                            } else {
                                kv_slm_ptr[p * kKVnniStride + 2 * kr + 0] = zero;
                                kv_slm_ptr[p * kKVnniStride + 2 * kr + 1] = zero;
                            }
                        }
                    }
                };

                auto stage_v_vnni = [&](int key0) {
                    constexpr int kHalfBc = kBc / 2;
                    const int total       = kHalfBc * PaddedD;
                    for (int idx = tid; idx < total; idx += kThreads) {
                        const int p  = idx / PaddedD;
                        const int d  = idx % PaddedD;
                        const int r0 = key0 + 2 * p;
                        const int r1 = r0 + 1;
                        const Bf16 v0 =
                            (r0 < tile.end && d < D)
                                ? v_ptr[static_cast<std::int64_t>(r0) * v_st +
                                        static_cast<std::int64_t>(head) * v_sh + d]
                                : zero;
                        const Bf16 v1 =
                            (r1 < tile.end && d < D)
                                ? v_ptr[static_cast<std::int64_t>(r1) * v_st +
                                        static_cast<std::int64_t>(head) * v_sh + d]
                                : zero;
                        kv_slm_ptr[p * kVVnniStride + 2 * d + 0] = v0;
                        kv_slm_ptr[p * kVVnniStride + 2 * d + 1] = v1;
                    }
                };

                const int sg_q0 = tile.q0 + sg_id * 8;

                // Keep Q permanently resident in 256-GRF registers (16-24 GRFs).
                sycl_mat::joint_matrix<sycl::sub_group, Bf16, sycl_mat::use::a, 8, 16,
                                       sycl_mat::layout::row_major>
                    q_frag[kDTiles];

                const bool q_direct = kDirect2D && (tile.q0 + kBr <= tile.end);
                if (q_direct) {
                    auto q_gptr =
                        sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(
                            q_ptr + static_cast<std::int64_t>(sg_q0) * q_st +
                            static_cast<std::int64_t>(head) * q_sh);
#pragma unroll
                    for (int dt = 0; dt < kDTiles; ++dt) {
                        sycl_mat::joint_matrix_load(sg, q_frag[dt], q_gptr + dt * 16,
                                                    static_cast<std::size_t>(q_st));
                    }
                } else {
                    const int total = kBr * PaddedD;
                    for (int idx = tid; idx < total; idx += kThreads) {
                        const int r = idx / PaddedD;
                        const int d = idx % PaddedD;
                        kv_slm_ptr[idx] =
                            (tile.q0 + r < tile.end && d < D)
                                ? q_ptr[static_cast<std::int64_t>(tile.q0 + r) * q_st +
                                        static_cast<std::int64_t>(head) * q_sh + d]
                                : zero;
                    }
                    sycl::group_barrier(item.get_group());
#pragma unroll
                    for (int dt = 0; dt < kDTiles; ++dt) {
                        sycl_mat::joint_matrix_load(
                            sg, q_frag[dt], kv_slm_ptr + (sg_id * 8) * PaddedD + dt * 16, PaddedD);
                    }
                    sycl::group_barrier(item.get_group());
                }

                sycl_mat::joint_matrix<sycl::sub_group, float, sycl_mat::use::accumulator, 8, 16,
                                       sycl_mat::layout::dynamic>
                    acc[kDTiles];
#pragma unroll
                for (int dt = 0; dt < kDTiles; ++dt) {
                    sycl_mat::joint_matrix_fill(sg, acc[dt], 0.0f);
                }

                float m[8];
                float z[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    m[r] = kNegInf;
                    z[r] = 0.0f;
                }

                const int key_blocks = (tile.end - tile.begin + kBc - 1) / kBc;

                for (int kb = 0; kb < key_blocks; ++kb) {
                    const int key0      = tile.begin + kb * kBc;
                    const bool full_k   = (key0 + kBc <= tile.end);
                    const bool direct_v = kDirect2D && full_k;

                    // 1. Stage K[64, PaddedD] into 64B-aligned VNNI SLM & compute Q@K^T.
                    stage_k_vnni(key0);
                    sycl::group_barrier(item.get_group());

                    sycl_mat::joint_matrix<sycl::sub_group, float, sycl_mat::use::accumulator, 8,
                                           16, sycl_mat::layout::dynamic>
                        scores[kKTiles];
#pragma unroll
                    for (int kt = 0; kt < kKTiles; ++kt) {
                        sycl_mat::joint_matrix_fill(sg, scores[kt], 0.0f);
                    }

#pragma unroll
                    for (int dt = 0; dt < kDTiles; ++dt) {
#pragma unroll
                        for (int kt = 0; kt < kKTiles; ++kt) {
                            sycl_mat::joint_matrix<sycl::sub_group, Bf16, sycl_mat::use::b, 16, 16,
                                                   sycl_mat::layout::ext_intel_packed>
                                k_frag;
                            sycl_mat::joint_matrix_load(
                                sg, k_frag, kv_slm_ptr + (dt * 8) * kKVnniStride + kt * 32,
                                kKVnniStride);
                            sycl_mat::joint_matrix_mad(sg, scores[kt], q_frag[dt], k_frag,
                                                       scores[kt]);
                        }
                    }

                    // 2. Online softmax over 64 keys.
                    const bool full_tile = (sg_q0 + 8 <= tile.end) && full_k;
                    float local_max[8];
#pragma unroll
                    for (int r = 0; r < 8; ++r) { local_max[r] = kNegInf; }

#pragma unroll
                    for (int kt = 0; kt < kKTiles; ++kt) {
                        const int k_base = key0 + kt * 16;
                        intel_mat::joint_matrix_apply(
                            sg, scores[kt], [&](float& x, std::size_t r, std::size_t c) {
                                const int ri = static_cast<int>(r);
                                const int ci = static_cast<int>(c);
                                float val    = x;
                                if (!full_tile) {
                                    if (sg_q0 + ri >= tile.end || k_base + ci >= tile.end) {
                                        val = kNegInf;
                                    }
                                }
                                x             = val;
                                local_max[ri] = sycl::fmax(local_max[ri], val);
                            });
                    }

                    float rescale[8];
                    float m_l2[8];
                    bool any_rescale = false;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float bmax =
                            sycl::reduce_over_group(sg, local_max[r], sycl::maximum<float>());
                        const float prev    = m[r];
                        const float next_m  = sycl::fmax(prev, bmax);
                        const float next_l2 = next_m * kScaleLog2E;
                        float alpha         = 1.0f;
                        if (prev == kNegInf) {
                            alpha = 0.0f;
                        } else if (next_m > prev) {
                            alpha = sycl::native::exp2(sycl::fma(prev, kScaleLog2E, -next_l2));
                        }
                        m[r]        = next_m;
                        m_l2[r]     = next_l2;
                        rescale[r]  = alpha;
                        any_rescale = any_rescale || (alpha != 1.0f);
                    }
                    if (any_rescale) {
#pragma unroll
                        for (int dt = 0; dt < kDTiles; ++dt) {
                            intel_mat::joint_matrix_apply(
                                sg, acc[dt], [&](float& x, std::size_t r, std::size_t) {
                                    x *= rescale[r];
                                });
                        }
                    }

                    // 3. Stage V into VNNI SLM only when direct global 2D block load is not used.
                    if (!direct_v) {
                        sycl::group_barrier(item.get_group());
                        stage_v_vnni(key0);
                        sycl::group_barrier(item.get_group());
                    }

                    auto v_gptr =
                        sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(
                            v_ptr + static_cast<std::int64_t>(key0) * v_st +
                            static_cast<std::int64_t>(head) * v_sh);

                    float local_sum[8];
#pragma unroll
                    for (int r = 0; r < 8; ++r) { local_sum[r] = 0.0f; }

                    // 4. P@V across 4 K-tiles of 16.
#pragma unroll
                    for (int kt = 0; kt < kKTiles; ++kt) {
                        intel_mat::joint_matrix_apply(
                            sg, scores[kt], [&](float& x, std::size_t r, std::size_t c) {
                                const float p =
                                    (x > kNegInf)
                                        ? sycl::native::exp2(sycl::fma(x, kScaleLog2E, -m_l2[r]))
                                        : 0.0f;
                                local_sum[r] += p;
                                const Bf16 p_hi       = f32_to_bf16_fast(p);
                                p_slm_ptr[r * 16 + c] = p_hi;
                                if constexpr (Compensate) {
                                    p_slm_ptr[128 + r * 16 + c] =
                                        f32_to_bf16_fast(p - bf16_to_f32(p_hi));
                                }
                            });
                        sycl::group_barrier(sg);

                        sycl_mat::joint_matrix<sycl::sub_group, Bf16, sycl_mat::use::a, 8, 16,
                                               sycl_mat::layout::row_major>
                            p_frag;
                        sycl_mat::joint_matrix_load(sg, p_frag, p_slm_ptr, 16);

                        sycl_mat::joint_matrix<sycl::sub_group, Bf16, sycl_mat::use::a, 8, 16,
                                               sycl_mat::layout::row_major>
                            p_lo_frag;
                        if constexpr (Compensate) {
                            sycl_mat::joint_matrix_load(sg, p_lo_frag, p_slm_ptr + 128, 16);
                        }

                        if (direct_v) {
#pragma unroll
                            for (int dt = 0; dt < kDTiles; ++dt) {
                                sycl_mat::joint_matrix<sycl::sub_group, Bf16, sycl_mat::use::b, 16,
                                                       16, sycl_mat::layout::row_major>
                                    v_frag;
                                sycl_mat::joint_matrix_load(
                                    sg, v_frag,
                                    v_gptr + static_cast<std::int64_t>(kt * 16) * v_st + dt * 16,
                                    static_cast<std::size_t>(v_st));
                                sycl_mat::joint_matrix_mad(sg, acc[dt], p_frag, v_frag, acc[dt]);
                                if constexpr (Compensate) {
                                    sycl_mat::joint_matrix_mad(sg, acc[dt], p_lo_frag, v_frag,
                                                               acc[dt]);
                                }
                            }
                        } else {
#pragma unroll
                            for (int dt = 0; dt < kDTiles; ++dt) {
                                sycl_mat::joint_matrix<sycl::sub_group, Bf16, sycl_mat::use::b, 16,
                                                       16, sycl_mat::layout::ext_intel_packed>
                                    v_frag;
                                sycl_mat::joint_matrix_load(
                                    sg, v_frag, kv_slm_ptr + (kt * 8) * kVVnniStride + dt * 32,
                                    kVVnniStride);
                                sycl_mat::joint_matrix_mad(sg, acc[dt], p_frag, v_frag, acc[dt]);
                                if constexpr (Compensate) {
                                    sycl_mat::joint_matrix_mad(sg, acc[dt], p_lo_frag, v_frag,
                                                               acc[dt]);
                                }
                            }
                        }
                    }

#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float bsum =
                            sycl::reduce_over_group(sg, local_sum[r], sycl::plus<float>());
                        z[r] = sycl::fma(z[r], rescale[r], bsum);
                    }

                    if (kb + 1 < key_blocks) { sycl::group_barrier(item.get_group()); }
                }

                float inv_z[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) { inv_z[r] = z[r] > 0.0f ? (1.0f / z[r]) : 0.0f; }
#pragma unroll
                for (int dt = 0; dt < kDTiles; ++dt) {
                    intel_mat::joint_matrix_apply(
                        sg, acc[dt], [&](float& x, std::size_t r, std::size_t c) {
                            const int q_idx = sg_q0 + static_cast<int>(r);
                            const int d_idx = dt * 16 + static_cast<int>(c);
                            if (q_idx < tile.end && d_idx < D) {
                                const std::int64_t offset =
                                    (static_cast<std::int64_t>(q_idx) * heads + head) * D + d_idx;
                                out_ptr[offset] = f32_to_bf16(x * inv_z[r]);
                            }
                        });
                }
            }});
    });
}

// Pure Xe2 ESIMD XMX FlashAttention for bidirectional Vision attention (D in {64, 96}, 64B-aligned):
// - Zero SLM, zero workgroup barriers, zero register spills (~152 GRFs in auto large GRF-256).
// - Br=64 = 8 ESIMD HW threads/WG (M=8 query rows/thread), Bc=64 interior (half the softmax
//   rescalings & 4-way DPAS ILP with overlapped K/V loads; T=576 is 9 exact full64 blocks!).
// - Compensate=true (D=64, H=12) evaluates p_hi + p_lo purely in registers (0 SLM!).
template <int D, bool Compensate>
void launch_noncausal_esimd(sycl::queue& queue, const Tensor& q, const Tensor& k, const Tensor& v,
                            const NoncausalTile* tiles, std::int32_t uniform_segment_length,
                            std::int32_t query_tiles, Tensor& out) {
    static_assert(D == 64 || D == 96);
    constexpr int kBr            = kTileBr; // 64
    constexpr int kWgThreads     = kBr / 8; // 8 HW threads/WG (M=8 rows/thread)
    constexpr int kDTiles        = D / 16;  // 4 (D=64), 6 (D=96)
    constexpr int kDTiles2       = kDTiles / 2;
    constexpr std::uint32_t kWm1 = static_cast<std::uint32_t>(D * 2 - 1);
    constexpr float kScaleLog2E  = (D == 64 ? 0.125f : 0.10206207261596575f) * kLog2E;

    const auto* q_ptr         = static_cast<const Bf16*>(q.data);
    const auto* k_ptr         = static_cast<const Bf16*>(k.data);
    const auto* v_ptr         = static_cast<const Bf16*>(v.data);
    auto* out_ptr             = static_cast<std::uint16_t*>(out.data);
    const std::int32_t tokens = q.ne[2];
    const std::int32_t heads  = q.ne[1];
    const std::int64_t q_sh   = q.nb[1] / 2;
    const std::int64_t k_sh   = k.nb[1] / 2;
    const std::int64_t v_sh   = v.nb[1] / 2;
    const std::uint32_t q_pm1 = static_cast<std::uint32_t>(q.nb[2] - 1);
    const std::uint32_t k_pm1 = static_cast<std::uint32_t>(k.nb[2] - 1);
    const std::uint32_t v_pm1 = static_cast<std::uint32_t>(v.nb[2] - 1);

    queue.submit([&](sycl::handler& h) {
        h.parallel_for<NoncausalEsimdKernel<D, Compensate>>(
            sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(heads),
                                             static_cast<std::size_t>(query_tiles) * kWgThreads),
                              sycl::range<2>(1, kWgThreads)),
            [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                constexpr auto L1H = esimd_lsc::cache_hint::cached;
                constexpr auto L2H = esimd_lsc::cache_hint::cached;

                const int head     = static_cast<int>(item.get_group(0));
                const int tile_idx = static_cast<int>(item.get_group(1));
                const int tid      = static_cast<int>(item.get_local_id(1));

                NoncausalTile tile;
                if (tiles != nullptr) {
                    tile = tiles[tile_idx];
                } else if (uniform_segment_length > 0) {
                    const int tiles_per_seg = (uniform_segment_length + kBr - 1) / kBr;
                    const int seg           = tile_idx / tiles_per_seg;
                    const int local_tile    = tile_idx - seg * tiles_per_seg;
                    const int begin         = seg * uniform_segment_length;
                    tile = {begin + local_tile * kBr, begin, begin + uniform_segment_length, 0};
                } else {
                    tile = {tile_idx * kBr, 0, tokens, 0};
                }
                const int sg_q0 = tile.q0 + tid * 8;
                if (tile.q0 < 0 || sg_q0 >= tile.end) { return; }

                const std::uint32_t h_m1 = static_cast<std::uint32_t>(tile.end - 1);
                const std::uint32_t* q_base = reinterpret_cast<const std::uint32_t*>(
                    q_ptr + static_cast<std::int64_t>(head) * q_sh);
                const std::uint32_t* k_base = reinterpret_cast<const std::uint32_t*>(
                    k_ptr + static_cast<std::int64_t>(head) * k_sh);
                const std::uint16_t* v_base = reinterpret_cast<const std::uint16_t*>(
                    v_ptr + static_cast<std::int64_t>(head) * v_sh);

                // Load Q[8, D] directly into GRF via 2-block 2D loads.
                esimd::simd<std::uint32_t, 64> q_reg[kDTiles];
                esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 8, 2> cfg_q(
                    q_base, kWm1, h_m1, q_pm1, 0, sg_q0);
#pragma unroll
                for (int dt2 = 0; dt2 < kDTiles2; ++dt2) {
                    cfg_q.set_x(dt2 * 16);
                    auto qr =
                        esimd_lsc::lsc_load_2d<std::uint32_t, 8, 8, 2, false, false, L1H, L2H>(
                            cfg_q);
                    q_reg[dt2 * 2 + 0] = qr.template select<64, 1>(0).read();
                    q_reg[dt2 * 2 + 1] = qr.template select<64, 1>(64).read();
                }

                esimd::simd<float, 128> o_reg[kDTiles];
#pragma unroll
                for (int dt = 0; dt < kDTiles; ++dt) { o_reg[dt] = 0.0f; }
                esimd::simd<float, 8> m_vec(kNegInf);
                esimd::simd<float, 8> z_vec(0.0f);

                int key0 = tile.begin;
                // Main Bc=64 branchless interior loop (for Compensate=false: D=96 H=16 & D=64 H=16).
                if constexpr (!Compensate) {
                    for (; key0 + 64 <= tile.end; key0 += 64) {
                        // Cooperative V prefetch while Q@K^T runs.
                        {
                            const int pf_x = (tid % kDTiles2) * 32;
                            const int pf_y = key0 + (tid & 3) * 16;
                            esimd_lsc::config_2d_mem_access<std::uint16_t, 16, 16, 2> cfg_vpf(
                                v_base, kWm1, h_m1, v_pm1, pf_x, pf_y);
                            esimd_lsc::lsc_prefetch_2d<std::uint16_t, 16, 16, 2, false, false, L1H,
                                                       L2H>(cfg_vpf);
                        }

                        // Stage 1: Overlapped 4-way Q @ K^T -> s0, s1, s2, s3.
                        esimd::simd<float, 128> s0, s1, s2, s3;
                        esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 16, 1> cfg_k(
                            k_base, kWm1, h_m1, k_pm1, 0, key0);
#pragma unroll
                        for (int dt = 0; dt < kDTiles; ++dt) {
                            cfg_k.set_x(dt * 8);
                            cfg_k.set_y(key0);
                            auto k0 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false,
                                                             L1H, L2H>(cfg_k);
                            cfg_k.set_y(key0 + 16);
                            auto k1 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false,
                                                             L1H, L2H>(cfg_k);
                            if (dt == 0) {
                                s0 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                                     esimd_xmx::dpas_argument_type::bf16,
                                                     esimd_xmx::dpas_argument_type::bf16>(k0,
                                                                                          q_reg[0]);
                            } else {
                                s0 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t,
                                                     std::uint32_t,
                                                     esimd_xmx::dpas_argument_type::bf16,
                                                     esimd_xmx::dpas_argument_type::bf16>(
                                    s0, k0, q_reg[dt]);
                            }
                            cfg_k.set_y(key0 + 32);
                            auto k2 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false,
                                                             L1H, L2H>(cfg_k);
                            if (dt == 0) {
                                s1 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                                     esimd_xmx::dpas_argument_type::bf16,
                                                     esimd_xmx::dpas_argument_type::bf16>(k1,
                                                                                          q_reg[0]);
                            } else {
                                s1 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t,
                                                     std::uint32_t,
                                                     esimd_xmx::dpas_argument_type::bf16,
                                                     esimd_xmx::dpas_argument_type::bf16>(
                                    s1, k1, q_reg[dt]);
                            }
                            cfg_k.set_y(key0 + 48);
                            auto k3 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false,
                                                             L1H, L2H>(cfg_k);
                            if (dt == 0) {
                                s2 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                                     esimd_xmx::dpas_argument_type::bf16,
                                                     esimd_xmx::dpas_argument_type::bf16>(k2,
                                                                                          q_reg[0]);
                                s3 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                                     esimd_xmx::dpas_argument_type::bf16,
                                                     esimd_xmx::dpas_argument_type::bf16>(k3,
                                                                                          q_reg[0]);
                            } else {
                                s2 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t,
                                                     std::uint32_t,
                                                     esimd_xmx::dpas_argument_type::bf16,
                                                     esimd_xmx::dpas_argument_type::bf16>(
                                    s2, k2, q_reg[dt]);
                                s3 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t,
                                                     std::uint32_t,
                                                     esimd_xmx::dpas_argument_type::bf16,
                                                     esimd_xmx::dpas_argument_type::bf16>(
                                    s3, k3, q_reg[dt]);
                            }
                        }

                        // Stage 2: Online Softmax across Bc=64 keys.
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
                                    for (int dt = 0; dt < kDTiles; ++dt) {
                                        auto o2d = o_reg[dt].template bit_cast_view<float, 8, 16>();
                                        o2d.row(rr) = o2d.row(rr).read() * a;
                                    }
                                }
                            }
                        }
                        m_vec = next_m;

                        esimd::simd<std::uint32_t, 64> p0, p1, p2, p3;
                        auto p0_b = p0.template bit_cast_view<std::uint16_t, 8, 16>();
                        auto p1_b = p1.template bit_cast_view<std::uint16_t, 8, 16>();
                        auto p2_b = p2.template bit_cast_view<std::uint16_t, 8, 16>();
                        auto p3_b = p3.template bit_cast_view<std::uint16_t, 8, 16>();
                        const esimd::simd<float, 32> scale_v32(kScaleLog2E);
                        esimd::simd<float, 8> bsum_vec;
#pragma unroll
                        for (int rr = 0; rr < 8; ++rr) {
                            const esimd::simd<float, 32> neg_nm(-next_m[rr]);
                            esimd::simd<float, 32> sr01;
                            sr01.template select<16, 1>(0)  = s0_2d.row(rr).read();
                            sr01.template select<16, 1>(16) = s1_2d.row(rr).read();
                            esimd::simd<float, 32> er01 =
                                esimd::exp2(esimd_lsc::fma(sr01, scale_v32, neg_nm));
                            const auto e0 = er01.template select<16, 1>(0).read();
                            const auto e1 = er01.template select<16, 1>(16).read();
                            p0_b.row(rr)  = esimd_f32_to_bf16_bits<16>(e0);
                            p1_b.row(rr)  = esimd_f32_to_bf16_bits<16>(e1);

                            esimd::simd<float, 32> sr23;
                            sr23.template select<16, 1>(0)  = s2_2d.row(rr).read();
                            sr23.template select<16, 1>(16) = s3_2d.row(rr).read();
                            esimd::simd<float, 32> er23 =
                                esimd::exp2(esimd_lsc::fma(sr23, scale_v32, neg_nm));
                            const auto e2 = er23.template select<16, 1>(0).read();
                            const auto e3 = er23.template select<16, 1>(16).read();
                            p2_b.row(rr)  = esimd_f32_to_bf16_bits<16>(e2);
                            p3_b.row(rr)  = esimd_f32_to_bf16_bits<16>(e3);
                            bsum_vec[rr]  = esimd::reduce<float>((e0 + e1) + (e2 + e3), std::plus<>{});
                        }
                        z_vec = esimd_lsc::fma(z_vec, alpha_vec, bsum_vec);

                        // Cooperative prefetch of NEXT 64-key K block while P@V runs.
                        if (key0 + 64 < tile.end) {
                            const int pf_x = (tid % kDTiles2) * 16;
                            const int pf_y = key0 + 64 + ((tid >= kDTiles2) ? 32 : 0);
                            esimd_lsc::config_2d_mem_access<std::uint32_t, 16, 32, 1> cfg_kpf(
                                k_base, kWm1, h_m1, k_pm1, pf_x, pf_y);
                            esimd_lsc::lsc_prefetch_2d<std::uint32_t, 16, 32, 1, false, false, L1H,
                                                       L2H>(cfg_kpf);
                        }

                        // Stage 3: Overlapped 4-way P @ V (2-block VNNI BF16 loads).
                        esimd_lsc::config_2d_mem_access<std::uint16_t, 16, 16, 2> cfg_v(
                            v_base, kWm1, h_m1, v_pm1, 0, key0);
#pragma unroll
                        for (int dt2 = 0; dt2 < kDTiles2; ++dt2) {
                            cfg_v.set_x(dt2 * 32);
                            cfg_v.set_y(key0);
                            auto v0_raw = esimd_lsc::lsc_load_2d<std::uint16_t, 16, 16, 2, false,
                                                                 true, L1H, L2H>(cfg_v);
                            cfg_v.set_y(key0 + 16);
                            auto v1_raw = esimd_lsc::lsc_load_2d<std::uint16_t, 16, 16, 2, false,
                                                                 true, L1H, L2H>(cfg_v);
                            auto v0_u32 = v0_raw.template bit_cast_view<std::uint32_t>();
                            o_reg[dt2 * 2 + 0] =
                                esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                                esimd_xmx::dpas_argument_type::bf16,
                                                esimd_xmx::dpas_argument_type::bf16>(
                                    o_reg[dt2 * 2 + 0], v0_u32.template select<128, 1>(0).read(),
                                    p0);
                            o_reg[dt2 * 2 + 1] =
                                esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                                esimd_xmx::dpas_argument_type::bf16,
                                                esimd_xmx::dpas_argument_type::bf16>(
                                    o_reg[dt2 * 2 + 1], v0_u32.template select<128, 1>(128).read(),
                                    p0);
                            cfg_v.set_y(key0 + 32);
                            auto v2_raw = esimd_lsc::lsc_load_2d<std::uint16_t, 16, 16, 2, false,
                                                                 true, L1H, L2H>(cfg_v);
                            auto v1_u32 = v1_raw.template bit_cast_view<std::uint32_t>();
                            o_reg[dt2 * 2 + 0] =
                                esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                                esimd_xmx::dpas_argument_type::bf16,
                                                esimd_xmx::dpas_argument_type::bf16>(
                                    o_reg[dt2 * 2 + 0], v1_u32.template select<128, 1>(0).read(),
                                    p1);
                            o_reg[dt2 * 2 + 1] =
                                esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                                esimd_xmx::dpas_argument_type::bf16,
                                                esimd_xmx::dpas_argument_type::bf16>(
                                    o_reg[dt2 * 2 + 1], v1_u32.template select<128, 1>(128).read(),
                                    p1);
                            cfg_v.set_y(key0 + 48);
                            auto v3_raw = esimd_lsc::lsc_load_2d<std::uint16_t, 16, 16, 2, false,
                                                                 true, L1H, L2H>(cfg_v);
                            auto v2_u32 = v2_raw.template bit_cast_view<std::uint32_t>();
                            o_reg[dt2 * 2 + 0] =
                                esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                                esimd_xmx::dpas_argument_type::bf16,
                                                esimd_xmx::dpas_argument_type::bf16>(
                                    o_reg[dt2 * 2 + 0], v2_u32.template select<128, 1>(0).read(),
                                    p2);
                            o_reg[dt2 * 2 + 1] =
                                esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                                esimd_xmx::dpas_argument_type::bf16,
                                                esimd_xmx::dpas_argument_type::bf16>(
                                    o_reg[dt2 * 2 + 1], v2_u32.template select<128, 1>(128).read(),
                                    p2);
                            auto v3_u32 = v3_raw.template bit_cast_view<std::uint32_t>();
                            o_reg[dt2 * 2 + 0] =
                                esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                                esimd_xmx::dpas_argument_type::bf16,
                                                esimd_xmx::dpas_argument_type::bf16>(
                                    o_reg[dt2 * 2 + 0], v3_u32.template select<128, 1>(0).read(),
                                    p3);
                            o_reg[dt2 * 2 + 1] =
                                esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                                esimd_xmx::dpas_argument_type::bf16,
                                                esimd_xmx::dpas_argument_type::bf16>(
                                    o_reg[dt2 * 2 + 1], v3_u32.template select<128, 1>(128).read(),
                                    p3);
                        }
                    }
                }

                // Trailing <64 keys (and all blocks for Compensate=true D=64 H=12) in Bc=16 steps.
                for (; key0 < tile.end; key0 += 16) {
                    const bool full_k = (key0 + 16) <= tile.end;
                    esimd::simd<float, 128> s0(0.0f);
                    esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 16, 1> cfg_k(
                        k_base, kWm1, h_m1, k_pm1, 0, key0);
#pragma unroll
                    for (int dt = 0; dt < kDTiles; ++dt) {
                        cfg_k.set_x(dt * 8);
                        auto kt =
                            esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false, L1H, L2H>(
                                cfg_k);
                        if (dt == 0) {
                            s0 = esimd_xmx::dpas<8, 8, float, std::uint32_t, std::uint32_t,
                                                 esimd_xmx::dpas_argument_type::bf16,
                                                 esimd_xmx::dpas_argument_type::bf16>(kt, q_reg[0]);
                        } else {
                            s0 = esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                                 esimd_xmx::dpas_argument_type::bf16,
                                                 esimd_xmx::dpas_argument_type::bf16>(s0, kt,
                                                                                      q_reg[dt]);
                        }
                    }
                    esimd::simd_mask<16> mask(0);
                    if (!full_k) {
                        esimd::simd<int, 16> k_idx(key0, 1);
                        mask = (k_idx >= tile.end);
                    }
                    auto s0_2d = s0.template bit_cast_view<float, 8, 16>();
                    esimd::simd<float, 8> bmax_vec;
#pragma unroll
                    for (int rr = 0; rr < 8; ++rr) {
                        esimd::simd<float, 16> r = s0_2d.row(rr).read();
                        if (!full_k) {
                            r.merge(kNegInf, mask);
                            s0_2d.row(rr) = r;
                        }
                        bmax_vec[rr] = esimd::hmax<float>(r);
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
                                for (int dt = 0; dt < kDTiles; ++dt) {
                                    auto o2d    = o_reg[dt].template bit_cast_view<float, 8, 16>();
                                    o2d.row(rr) = o2d.row(rr).read() * a;
                                }
                            }
                        }
                    }
                    m_vec = next_m;

                    esimd::simd<std::uint32_t, 64> p0(0u), p0_lo(0u);
                    auto p0_b    = p0.template bit_cast_view<std::uint16_t, 8, 16>();
                    auto p0_lo_b = p0_lo.template bit_cast_view<std::uint16_t, 8, 16>();
                    const esimd::simd<float, 16> scale_v16(kScaleLog2E);
                    esimd::simd<float, 8> bsum_vec;
#pragma unroll
                    for (int rr = 0; rr < 8; ++rr) {
                        esimd::simd<float, 16> e = esimd::exp2(esimd_lsc::fma(
                            s0_2d.row(rr).read(), scale_v16, esimd::simd<float, 16>(-next_m[rr])));
                        if (!full_k) { e.merge(0.0f, mask); }
                        const auto b = esimd_f32_to_bf16_bits<16>(e);
                        p0_b.row(rr) = b;
                        if constexpr (Compensate) {
                            p0_lo_b.row(rr) =
                                esimd_f32_to_bf16_bits<16>(e - esimd_bf16_bits_to_f32<16>(b));
                        }
                        bsum_vec[rr] = esimd::reduce<float>(e, std::plus<>{});
                    }
                    z_vec = esimd_lsc::fma(z_vec, alpha_vec, bsum_vec);

                    esimd_lsc::config_2d_mem_access<std::uint16_t, 16, 16, 2> cfg_v(
                        v_base, kWm1, h_m1, v_pm1, 0, key0);
#pragma unroll
                    for (int dt2 = 0; dt2 < kDTiles2; ++dt2) {
                        cfg_v.set_x(dt2 * 32);
                        auto v_raw =
                            esimd_lsc::lsc_load_2d<std::uint16_t, 16, 16, 2, false, true, L1H, L2H>(
                                cfg_v);
                        auto v_u32 = v_raw.template bit_cast_view<std::uint32_t>();
                        auto v_a   = v_u32.template select<128, 1>(0).read();
                        auto v_b   = v_u32.template select<128, 1>(128).read();
                        o_reg[dt2 * 2 + 0] =
                            esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                            esimd_xmx::dpas_argument_type::bf16,
                                            esimd_xmx::dpas_argument_type::bf16>(
                                o_reg[dt2 * 2 + 0], v_a, p0);
                        o_reg[dt2 * 2 + 1] =
                            esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                            esimd_xmx::dpas_argument_type::bf16,
                                            esimd_xmx::dpas_argument_type::bf16>(
                                o_reg[dt2 * 2 + 1], v_b, p0);
                        if constexpr (Compensate) {
                            o_reg[dt2 * 2 + 0] =
                                esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                                esimd_xmx::dpas_argument_type::bf16,
                                                esimd_xmx::dpas_argument_type::bf16>(
                                    o_reg[dt2 * 2 + 0], v_a, p0_lo);
                            o_reg[dt2 * 2 + 1] =
                                esimd_xmx::dpas<8, 8, float, float, std::uint32_t, std::uint32_t,
                                                esimd_xmx::dpas_argument_type::bf16,
                                                esimd_xmx::dpas_argument_type::bf16>(
                                    o_reg[dt2 * 2 + 1], v_b, p0_lo);
                        }
                    }
                }

                // Epilogue: normalize by 1/z and coalesced 32B block stores to contiguous out.
#pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    const int q_idx = sg_q0 + rr;
                    if (q_idx < tile.end) {
                        const float zv     = z_vec[rr];
                        const float inv_z  = zv > 0.0f ? (1.0f / zv) : 0.0f;
                        std::uint16_t* dst = out_ptr +
                            (static_cast<std::int64_t>(q_idx) * heads + head) * D;
#pragma unroll
                        for (int dt = 0; dt < kDTiles; ++dt) {
                            const auto row_f =
                                o_reg[dt].template bit_cast_view<float, 8, 16>().row(rr).read();
                            const auto row_b = esimd_f32_to_bf16_bits<16>(row_f * inv_z);
                            esimd::block_store<std::uint16_t, 16>(
                                dst + dt * 16, row_b, esimd::properties{esimd::alignment<32>});
                        }
                    }
                }
            });
    });
}

template <int D, int PaddedD>
void dispatch_noncausal(sycl::queue& queue, const Tensor& q, const Tensor& k, const Tensor& v,
                        const NoncausalTile* tiles, std::int32_t uniform_segment_length,
                        std::int32_t query_tiles, Tensor& out) {
    const std::uintptr_t align_mask =
        reinterpret_cast<std::uintptr_t>(q.data) | reinterpret_cast<std::uintptr_t>(k.data) |
        reinterpret_cast<std::uintptr_t>(v.data) | static_cast<std::uintptr_t>(q.nb[2]) |
        static_cast<std::uintptr_t>(k.nb[2]) | static_cast<std::uintptr_t>(v.nb[2]);
    const bool aligned16  = (align_mask & 15U) == 0;
    const bool aligned64  = ((align_mask | reinterpret_cast<std::uintptr_t>(out.data)) & 63U) == 0;
    const bool compensate = (D == 64 && q.ne[1] == 12);
    if constexpr (D == 64 || D == 96) {
        if (aligned64) {
            if (compensate) {
                launch_noncausal_esimd<D, true>(queue, q, k, v, tiles, uniform_segment_length,
                                                query_tiles, out);
            } else {
                launch_noncausal_esimd<D, false>(queue, q, k, v, tiles, uniform_segment_length,
                                                 query_tiles, out);
            }
            return;
        }
    }
    if (aligned16) {
        if (compensate) {
            launch_noncausal_flash<D, PaddedD, true, true>(
                queue, q, k, v, tiles, uniform_segment_length, query_tiles, out);
        } else {
            launch_noncausal_flash<D, PaddedD, true, false>(
                queue, q, k, v, tiles, uniform_segment_length, query_tiles, out);
        }
    } else {
        if (compensate) {
            launch_noncausal_flash<D, PaddedD, false, true>(
                queue, q, k, v, tiles, uniform_segment_length, query_tiles, out);
        } else {
            launch_noncausal_flash<D, PaddedD, false, false>(
                queue, q, k, v, tiles, uniform_segment_length, query_tiles, out);
        }
    }
}

void launch_noncausal(sycl::queue& queue, const Tensor& q, const Tensor& k, const Tensor& v,
                      const NoncausalTile* tiles, std::int32_t uniform_segment_length,
                      std::int32_t query_tiles, Tensor& out) {
    switch (q.ne[0]) {
    case 64:
        dispatch_noncausal<64, 64>(queue, q, k, v, tiles, uniform_segment_length, query_tiles, out);
        return;
    case 72:
        dispatch_noncausal<72, 80>(queue, q, k, v, tiles, uniform_segment_length, query_tiles, out);
        return;
    case 96:
        dispatch_noncausal<96, 96>(queue, q, k, v, tiles, uniform_segment_length, query_tiles, out);
        return;
    default:
        throw std::invalid_argument("packed_softmax_attention: unsupported head_dim");
    }
}

} // namespace

void softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                       AttentionHeadGeometry geometry, float scale, MemoryArena& workspace,
                       Tensor& out, CudaExecutionView execution) {
    const std::int32_t tokens = detail::noncausal::validate_qkv(
        q, k, v, out, geometry, scale, "softmax_attention", execution.device());
    common::operand::device(workspace.device(), execution.device(), "attention", "workspace");
    const std::int32_t tiles = (tokens + kTileBr - 1) / kTileBr;
    launch_noncausal(sycl_detail::queue_from(execution), q, k, v, nullptr, 0, tiles, out);
}

std::size_t packed_softmax_attention_workspace_capacity_bytes(AttentionHeadGeometry geometry,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens,
                                                              std::int32_t min_segments,
                                                              std::int32_t max_segments) {
    detail::noncausal::require_geometry(geometry, "packed_softmax_attention workspace");
    if (min_tokens <= 0 || max_tokens < min_tokens || min_segments <= 0 ||
        max_segments < min_segments || min_segments > max_tokens) {
        throw std::invalid_argument(
            "packed_softmax_attention workspace: invalid execution envelope");
    }
    const std::int32_t segments = std::min(max_segments, max_tokens);
    WorkspaceLayoutBuilder layout;
    (void)allocate_workspace(layout, max_tokens, segments);
    return layout.peak_bytes(1);
}

void packed_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              AttentionHeadGeometry geometry, float scale, const Tensor& cu_seqlens,
                              MemoryArena& workspace, Tensor& out, CudaExecutionView execution) {
    const std::int32_t tokens = detail::noncausal::validate_qkv(
        q, k, v, out, geometry, scale, "packed_softmax_attention", execution.device());
    common::operand::device(cu_seqlens.device, execution.device(), "packed attention", "segments");
    common::operand::device(workspace.device(), execution.device(), "packed attention",
                            "workspace");
    const std::int32_t segments = cu_seqlens.ne[0] - 1;
    if (cu_seqlens.dtype != DType::I32 || segments <= 0 || segments > tokens ||
        cu_seqlens.ne[1] != 1 || cu_seqlens.ne[2] != 1 || cu_seqlens.ne[3] != 1 ||
        !cu_seqlens.is_contiguous() || cu_seqlens.data == nullptr) {
        throw std::invalid_argument(
            "packed_softmax_attention: cu_seqlens must be contiguous I32 [S+1]");
    }
    auto& queue        = sycl_detail::queue_from(execution);
    auto scratch_scope = workspace.scope();
    Tensor tiles       = allocate_workspace(workspace, tokens, segments);
    if (tiles.data == nullptr) {
        const std::int32_t count = (tokens + kTileBr - 1) / kTileBr;
        launch_noncausal(queue, q, k, v, nullptr, 0, count, out);
        return;
    }
    const std::int32_t count = tiles.ne[1];
    auto* tile_ptr           = static_cast<NoncausalTile*>(tiles.data);
    launch_prepare_tiles(queue, static_cast<const std::int32_t*>(cu_seqlens.data), segments,
                         tile_ptr, count, tokens);
    launch_noncausal(queue, q, k, v, tile_ptr, 0, count, out);
}

void packed_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              AttentionHeadGeometry geometry, float scale,
                              std::int32_t segment_length, Tensor& out,
                              CudaExecutionView execution) {
    const std::int32_t tokens = detail::noncausal::validate_qkv(
        q, k, v, out, geometry, scale, "packed_softmax_attention", execution.device());
    if (segment_length <= 0 || tokens % segment_length != 0) {
        throw std::invalid_argument(
            "packed_softmax_attention: segment_length must be positive and divide tokens");
    }
    const std::int32_t segments      = tokens / segment_length;
    const std::int32_t tiles_per_seg = (segment_length + kTileBr - 1) / kTileBr;
    const std::int32_t count         = segments * tiles_per_seg;
    launch_noncausal(sycl_detail::queue_from(execution), q, k, v, nullptr,
                     segments == 1 ? 0 : segment_length, count, out);
}

} // namespace ninfer::ops
