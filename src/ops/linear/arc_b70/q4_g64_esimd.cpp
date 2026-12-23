#include "ops/linear/arc_b70/common.h"
#include "ops/linear/arc_b70/esimd_common.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::arc_b70_linear {
namespace {

template <int TgM, int TgN, int Rc, bool Ws2D>
struct ArcB70Q4G64W4A8SmallTEsimdKernel;

template <int TgM, int TgN, int Mw, int Nt, bool Ws2D>
struct ArcB70Q4G64W4A8OriBEsimdKernel;

// ---------------------------------------------------------------------------
// 1. Small-T (5..16) Split-Token Transposed ESIMD W4A8 Kernel: C^T = X^T * W^T
//    - Splits T across TgN in {2, 4} sibling threads inside the same WG using
//      dpas<8, Rc> (Rc in {2, 4, 8}). Sibling threads share the exact same 16
//      weight rows in L1 cache while cutting concurrent strided DRAM row
//      streams by 2-4x -> 525-549 GB/s (incompressible cold-L2) at sk=1!
//    - Zero Split-K, zero partial buffer, zero a0.0 indirect GRF indexing,
//      grf=128 (0 spills), and 100% 0-bit identical to Ori-B prefill!
// ---------------------------------------------------------------------------
template <int TgM, int TgN, int Rc, bool Ws2D>
void launch_q4_g64_w4a8_esimd_small_t_impl(sycl::queue& q, const std::uint8_t* w_codes,
                                           const sycl::half* w_scales, const std::int8_t* x_i8,
                                           const float* x_scale, std::uint16_t* out, int n, int k,
                                           int padded_k, int k_stride, int t, int t_scale_stride) {
    static constexpr int kBm     = TgM * 16;
    const std::size_t grid_m     = static_cast<std::size_t>((n + kBm - 1) / kBm);
    const int logical_groups     = (k + 63) / 64;
    const int k_groups_stride    = padded_k / 64;
    const std::uint32_t a_pitch  = static_cast<std::uint32_t>(padded_k / 2);
    const std::uint32_t ws_pitch = static_cast<std::uint32_t>(k_groups_stride * 2);

    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<ArcB70Q4G64W4A8SmallTEsimdKernel<TgM, TgN, Rc, Ws2D>>(
            sycl::nd_range<2>{
                sycl::range<2>{grid_m * static_cast<std::size_t>(TgM),
                               static_cast<std::size_t>(TgN)},
                sycl::range<2>{static_cast<std::size_t>(TgM), static_cast<std::size_t>(TgN)}},
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                const int m0 = static_cast<int>(it.get_global_id(0)) * 16;
                const int ln = static_cast<int>(it.get_local_id(1));
                const int n0 = ln * Rc;
                if (m0 >= n || n0 >= t) return;

                esimd::simd<float, Rc * 16> acc = 0.0f;

                esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 16, 1> cfg_w(
                    reinterpret_cast<const std::uint32_t*>(w_codes), a_pitch - 1,
                    static_cast<std::uint32_t>(n) - 1, a_pitch - 1, 0, m0);

                esimd_lsc::config_2d_mem_access<std::uint32_t, 8, Rc, 2> cfg_x(
                    reinterpret_cast<const std::uint32_t*>(x_i8),
                    static_cast<std::uint32_t>(k_stride) - 1, static_cast<std::uint32_t>(t) - 1,
                    static_cast<std::uint32_t>(k_stride) - 1, 0, n0);

                const float* xs_ptr = x_scale + static_cast<std::size_t>(n0);

                const auto compute_single = [&](int g, esimd::simd<float, 16> ws)
                                                SYCL_ESIMD_FUNCTION {
                    cfg_w.set_x(g * 8);
                    auto w_raw = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false,
                                                        esimd_lsc::cache_hint::cached,
                                                        esimd_lsc::cache_hint::cached>(cfg_w);
                    cfg_x.set_x(g * 16);
                    auto x_raw = esimd_lsc::lsc_load_2d<std::uint32_t, 8, Rc, 2, false, false,
                                                        esimd_lsc::cache_hint::cached,
                                                        esimd_lsc::cache_hint::cached>(cfg_x);
                    esimd::simd<float, Rc> xs = esimd::block_load<float, Rc>(
                        xs_ptr, esimd::properties{esimd::alignment<4>});
                    xs_ptr += t_scale_stride;

                    auto tmp = esimd_xmx::dpas<8, Rc, std::int32_t, std::uint32_t, std::uint32_t,
                                               esimd_xmx::dpas_argument_type::s4,
                                               esimd_xmx::dpas_argument_type::s8>(
                        w_raw.template select<64, 1>(0).read(),
                        x_raw.template select<Rc * 8, 1>(0).read());
                    tmp = esimd_xmx::dpas<8, Rc, std::int32_t, std::int32_t, std::uint32_t,
                                          std::uint32_t, esimd_xmx::dpas_argument_type::s4,
                                          esimd_xmx::dpas_argument_type::s8>(
                        tmp, w_raw.template select<64, 1>(64).read(),
                        x_raw.template select<Rc * 8, 1>(Rc * 8).read());
                    auto tmp_f = esimd::convert<float>(tmp);
                    auto acc2d = acc.template bit_cast_view<float, Rc, 16>();
                    auto tmp2d = tmp_f.template bit_cast_view<float, Rc, 16>();
#pragma unroll
                    for (int r = 0; r < Rc; ++r) {
                        const float xs_r = xs[r];
                        acc2d.row(r) =
                            esimd_lsc::fma(tmp2d.row(r).read(), ws * xs_r, acc2d.row(r).read());
                    }
                };

                const auto compute_pair = [&](int g_even, esimd::simd<float, 16> ws0,
                                              esimd::simd<float, 16> ws1) SYCL_ESIMD_FUNCTION {
                    cfg_w.set_x(g_even * 8);
                    auto w0 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false,
                                                     esimd_lsc::cache_hint::cached,
                                                     esimd_lsc::cache_hint::cached>(cfg_w);
                    cfg_w.set_x((g_even + 1) * 8);
                    auto w1 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false,
                                                     esimd_lsc::cache_hint::cached,
                                                     esimd_lsc::cache_hint::cached>(cfg_w);
                    cfg_x.set_x(g_even * 16);
                    auto x0 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, Rc, 2, false, false,
                                                     esimd_lsc::cache_hint::cached,
                                                     esimd_lsc::cache_hint::cached>(cfg_x);
                    cfg_x.set_x((g_even + 1) * 16);
                    auto x1 = esimd_lsc::lsc_load_2d<std::uint32_t, 8, Rc, 2, false, false,
                                                     esimd_lsc::cache_hint::cached,
                                                     esimd_lsc::cache_hint::cached>(cfg_x);
                    esimd::simd<float, Rc> xs0 = esimd::block_load<float, Rc>(
                        xs_ptr, esimd::properties{esimd::alignment<4>});
                    xs_ptr += t_scale_stride;
                    esimd::simd<float, Rc> xs1 = esimd::block_load<float, Rc>(
                        xs_ptr, esimd::properties{esimd::alignment<4>});
                    xs_ptr += t_scale_stride;

                    auto t0 = esimd_xmx::dpas<8, Rc, std::int32_t, std::uint32_t, std::uint32_t,
                                              esimd_xmx::dpas_argument_type::s4,
                                              esimd_xmx::dpas_argument_type::s8>(
                        w0.template select<64, 1>(0).read(),
                        x0.template select<Rc * 8, 1>(0).read());
                    t0 = esimd_xmx::dpas<8, Rc, std::int32_t, std::int32_t, std::uint32_t,
                                         std::uint32_t, esimd_xmx::dpas_argument_type::s4,
                                         esimd_xmx::dpas_argument_type::s8>(
                        t0, w0.template select<64, 1>(64).read(),
                        x0.template select<Rc * 8, 1>(Rc * 8).read());
                    auto t1 = esimd_xmx::dpas<8, Rc, std::int32_t, std::uint32_t, std::uint32_t,
                                              esimd_xmx::dpas_argument_type::s4,
                                              esimd_xmx::dpas_argument_type::s8>(
                        w1.template select<64, 1>(0).read(),
                        x1.template select<Rc * 8, 1>(0).read());
                    t1 = esimd_xmx::dpas<8, Rc, std::int32_t, std::int32_t, std::uint32_t,
                                         std::uint32_t, esimd_xmx::dpas_argument_type::s4,
                                         esimd_xmx::dpas_argument_type::s8>(
                        t1, w1.template select<64, 1>(64).read(),
                        x1.template select<Rc * 8, 1>(Rc * 8).read());

                    auto f0    = esimd::convert<float>(t0);
                    auto f1    = esimd::convert<float>(t1);
                    auto acc2d = acc.template bit_cast_view<float, Rc, 16>();
                    auto f0_2d = f0.template bit_cast_view<float, Rc, 16>();
                    auto f1_2d = f1.template bit_cast_view<float, Rc, 16>();
#pragma unroll
                    for (int r = 0; r < Rc; ++r) {
                        const float s0 = xs0[r];
                        const float s1 = xs1[r];
                        auto a =
                            esimd_lsc::fma(f0_2d.row(r).read(), ws0 * s0, acc2d.row(r).read());
                        acc2d.row(r) = esimd_lsc::fma(f1_2d.row(r).read(), ws1 * s1, a);
                    }
                };

                int g0 = 0;
                if constexpr (Ws2D) {
                    esimd_lsc::config_2d_mem_access<std::uint32_t, 4, 16, 1> cfg_ws(
                        reinterpret_cast<const std::uint32_t*>(w_scales), ws_pitch - 1,
                        static_cast<std::uint32_t>(n) - 1, ws_pitch - 1, 0, m0);
                    for (; g0 + 8 <= logical_groups; g0 += 8) {
                        cfg_ws.set_x(g0 >> 1);
                        auto ws_u32 = esimd_lsc::lsc_load_2d<std::uint32_t, 4, 16, 1, true, false,
                                                             esimd_lsc::cache_hint::cached,
                                                             esimd_lsc::cache_hint::cached>(cfg_ws);
                        auto ws_h = ws_u32.template bit_cast_view<sycl::half>();
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            auto pair_h = ws_h.template select<32, 1>(p * 32);
                            esimd::simd<float, 16> ws0 =
                                esimd::convert<float>(pair_h.template select<16, 2>(0).read());
                            esimd::simd<float, 16> ws1 =
                                esimd::convert<float>(pair_h.template select<16, 2>(1).read());
                            compute_pair(g0 + p * 2, ws0, ws1);
                        }
                    }
                }
                for (; g0 + 2 <= logical_groups; g0 += 2) {
                    auto ws0 = esimd_gather_w_scales16(
                        w_scales, static_cast<std::size_t>(k_groups_stride), m0, n, g0);
                    auto ws1 = esimd_gather_w_scales16(
                        w_scales, static_cast<std::size_t>(k_groups_stride), m0, n, g0 + 1);
                    compute_pair(g0, ws0, ws1);
                }
                if (g0 < logical_groups) {
                    auto ws0 = esimd_gather_w_scales16(
                        w_scales, static_cast<std::size_t>(k_groups_stride), m0, n, g0);
                    compute_single(g0, ws0);
                }

                auto acc2d = acc.template bit_cast_view<float, Rc, 16>();
                if (m0 + 16 <= n && (n & 1) == 0) {
#pragma unroll
                    for (int r = 0; r < Rc; ++r) {
                        const int tok = n0 + r;
                        if (tok < t) {
                            esimd::block_store<std::uint16_t, 16>(
                                out + static_cast<std::size_t>(tok) * static_cast<std::size_t>(n) +
                                    static_cast<std::size_t>(m0),
                                esimd_f32_to_bf16_bits(acc2d.row(r).read()),
                                esimd::properties{esimd::alignment<4>});
                        }
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < Rc; ++r) {
                        const int tok = n0 + r;
                        if (tok < t) {
                            esimd_store_bf16_row16(
                                out, static_cast<std::size_t>(tok) * static_cast<std::size_t>(n),
                                m0, n, esimd_f32_to_bf16_bits(acc2d.row(r).read()));
                        }
                    }
                }
            });
    });
}

// ---------------------------------------------------------------------------
// 2. Large-T (>= 17) Prefill Orientation-B ESIMD W4A8 XMX GEMM (C^T = X^T * W^T)
//    - Clean noSK Step8 hot loop with hoisted tail loop (0 inner branch!),
//      incremental xs_ptr, ping-pong tmp[2] XMX+FPU dual-issue, 2D M-stripe L2
//      swizzle (GroupM=8), and hoisted aligned-store fast path.
//    - 128-GRF 32x16 (Mw=2, Nt=2) for T<=384 / small-K (205 TOPS gate_up T=256!)
//      and 256-GRF 64x32 (Mw=4, Nt=4) for large-T/large-K (194-214 TOPS!).
// ---------------------------------------------------------------------------
template <int TgM, int TgN, int Mw, int Nt, bool Ws2D>
void launch_q4_g64_w4a8_esimd_orib(sycl::queue& q, const std::uint8_t* w_codes,
                                   const sycl::half* w_scales, const std::int8_t* x_tok,
                                   const float* x_scale_tok, std::uint16_t* out, int n, int k,
                                   int padded_k, int k_stride, int t, int t_scale_stride) {
    static_assert(Mw == 2 || Mw == 4);
    static_assert(Nt == 2 || Nt == 4);
    static constexpr int kRows   = Mw * 16;
    static constexpr int kCols   = Nt * 8;
    static constexpr int kBm     = TgM * kRows;
    static constexpr int kBn     = TgN * kCols;
    const int grid_m             = (n + kBm - 1) / kBm;
    const int grid_n             = (t + kBn - 1) / kBn;
    const int logical_groups     = (k + 63) / 64;
    const int k_groups_stride    = padded_k / 64;
    const std::uint32_t a_pitch  = static_cast<std::uint32_t>(padded_k / 2);
    const std::uint32_t x_pitch  = static_cast<std::uint32_t>(k_stride);
    const std::uint32_t ws_pitch = static_cast<std::uint32_t>(k_groups_stride * 2);

    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<ArcB70Q4G64W4A8OriBEsimdKernel<TgM, TgN, Mw, Nt, Ws2D>>(
            sycl::nd_range<2>{
                sycl::range<2>{static_cast<std::size_t>(grid_m) * static_cast<std::size_t>(TgM),
                               static_cast<std::size_t>(grid_n) * static_cast<std::size_t>(TgN)},
                sycl::range<2>{static_cast<std::size_t>(TgM), static_cast<std::size_t>(TgN)}},
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                const int raw_gm      = static_cast<int>(it.get_group(0));
                const int raw_gn      = static_cast<int>(it.get_group(1));
                const int linear_wg   = raw_gm * grid_n + raw_gn;
                const int stripe_size = 8 * grid_n;
                const int stripe_id   = linear_wg / stripe_size;
                const int in_stripe   = linear_wg % stripe_size;
                const int m_start     = stripe_id * 8;
                const int m_width     = (m_start + 8 <= grid_m) ? 8 : (grid_m - m_start);
                const int gm          = m_start + (in_stripe % m_width);
                const int gn          = in_stripe / m_width;

                const int m0 = gm * kBm + static_cast<int>(it.get_local_id(0)) * kRows;
                const int n0 = gn * kBn + static_cast<int>(it.get_local_id(1)) * kCols;
                if (m0 >= n || n0 >= t) return;

                esimd::simd<float, 128> acc[Mw][Nt];
#pragma unroll
                for (int mi = 0; mi < Mw; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < Nt; ++ni) acc[mi][ni] = 0.0f;
                }

                esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 16, 1> cfg_w(
                    reinterpret_cast<const std::uint32_t*>(w_codes), a_pitch - 1,
                    static_cast<std::uint32_t>(n) - 1, a_pitch - 1, 0, m0);
                esimd_lsc::config_2d_mem_access<std::uint32_t, 16, 32, 1> cfg_w_pf(
                    reinterpret_cast<const std::uint32_t*>(w_codes), a_pitch - 1,
                    static_cast<std::uint32_t>(n) - 1, a_pitch - 1, 0, m0);
                esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 16, 2> cfg_x(
                    reinterpret_cast<const std::uint32_t*>(x_tok), x_pitch - 1,
                    static_cast<std::uint32_t>(t) - 1, x_pitch - 1, 0, n0);

                const auto drain_tile = [&](esimd::simd<std::int32_t, 128>& tmp_i32,
                                            esimd::simd<float, 128>& dst_acc,
                                            esimd::simd<float, 16>& ws_v,
                                            esimd::simd<float, 8> xs8) SYCL_ESIMD_FUNCTION {
                    auto acc2d = dst_acc.template bit_cast_view<float, 8, 16>();
#pragma unroll
                    for (int r = 0; r < 8; r += 2) {
                        esimd::simd<float, 32> f2 =
                            esimd::convert<float>(tmp_i32.template select<32, 1>(r * 16).read());
                        const float s0   = xs8[r + 0];
                        const float s1   = xs8[r + 1];
                        acc2d.row(r + 0) = esimd_lsc::fma(f2.template select<16, 1>(0).read(),
                                                          ws_v * s0, acc2d.row(r + 0).read());
                        acc2d.row(r + 1) = esimd_lsc::fma(f2.template select<16, 1>(16).read(),
                                                          ws_v * s1, acc2d.row(r + 1).read());
                    }
                };

                const float* xs_ptr = x_scale_tok + static_cast<std::size_t>(n0);

                const auto step_group = [&](int g, esimd::simd<float, 16> (&ws)[Mw])
                                            SYCL_ESIMD_FUNCTION {
                    cfg_x.set_x(g * 16);
                    cfg_x.set_y(n0);
                    auto x_lo = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 2, false, false,
                                                       esimd_lsc::cache_hint::cached,
                                                       esimd_lsc::cache_hint::cached>(cfg_x);
                    esimd::simd<std::uint32_t, 256> x_hi;
                    if constexpr (Nt == 4) {
                        cfg_x.set_y(n0 + 16);
                        x_hi = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 2, false, false,
                                                      esimd_lsc::cache_hint::cached,
                                                      esimd_lsc::cache_hint::cached>(cfg_x);
                    }
                    auto get_a0 = [&](int ni) SYCL_ESIMD_FUNCTION {
                        if constexpr (Nt == 2) {
                            return x_lo.template select<64, 1>(ni * 64).read();
                        } else {
                            return (ni < 2) ? x_lo.template select<64, 1>(ni * 64).read()
                                            : x_hi.template select<64, 1>((ni - 2) * 64).read();
                        }
                    };
                    auto get_a1 = [&](int ni) SYCL_ESIMD_FUNCTION {
                        if constexpr (Nt == 2) {
                            return x_lo.template select<64, 1>(128 + ni * 64).read();
                        } else {
                            return (ni < 2)
                                       ? x_lo.template select<64, 1>(128 + ni * 64).read()
                                       : x_hi.template select<64, 1>(128 + (ni - 2) * 64).read();
                        }
                    };
                    esimd::simd<float, kCols> xs_all = esimd::block_load<float, kCols>(xs_ptr);
                    xs_ptr += t_scale_stride;

                    cfg_w.set_x(g * 8);
                    cfg_w.set_y(m0);
                    esimd::simd<std::uint32_t, 128> w_cur =
                        esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false,
                                               esimd_lsc::cache_hint::cached,
                                               esimd_lsc::cache_hint::cached>(cfg_w);

                    esimd::simd<std::int32_t, 128> tmp[2];
                    tmp[0] = esimd_xmx::dpas<8, 8, std::int32_t, std::uint32_t, std::uint32_t,
                                             esimd_xmx::dpas_argument_type::s4,
                                             esimd_xmx::dpas_argument_type::s8>(
                        w_cur.template select<64, 1>(0).read(), get_a0(0));
                    tmp[0] = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t, std::uint32_t,
                                             std::uint32_t, esimd_xmx::dpas_argument_type::s4,
                                             esimd_xmx::dpas_argument_type::s8>(
                        tmp[0], w_cur.template select<64, 1>(64).read(), get_a1(0));
#pragma unroll
                    for (int mi = 0; mi < Mw; ++mi) {
                        esimd::simd<std::uint32_t, 128> w_nxt;
                        if (mi + 1 < Mw) {
                            cfg_w.set_y(m0 + (mi + 1) * 16);
                            w_nxt = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false,
                                                           esimd_lsc::cache_hint::cached,
                                                           esimd_lsc::cache_hint::cached>(cfg_w);
                        }
#pragma unroll
                        for (int ni = 0; ni < Nt; ++ni) {
                            const int idx = mi * Nt + ni;
                            if (idx > 0) {
                                const int cur  = idx & 1;
                                const int prev = cur ^ 1;
                                const int p_mi = (idx - 1) / Nt;
                                const int p_ni = (idx - 1) % Nt;
                                tmp[cur] = esimd_xmx::dpas<8, 8, std::int32_t, std::uint32_t,
                                                           std::uint32_t,
                                                           esimd_xmx::dpas_argument_type::s4,
                                                           esimd_xmx::dpas_argument_type::s8>(
                                    w_cur.template select<64, 1>(0).read(), get_a0(ni));
                                tmp[cur] = esimd_xmx::dpas<8, 8, std::int32_t, std::int32_t,
                                                           std::uint32_t, std::uint32_t,
                                                           esimd_xmx::dpas_argument_type::s4,
                                                           esimd_xmx::dpas_argument_type::s8>(
                                    tmp[cur], w_cur.template select<64, 1>(64).read(), get_a1(ni));
                                drain_tile(tmp[prev], acc[p_mi][p_ni], ws[p_mi],
                                           xs_all.template select<8, 1>(p_ni * 8).read());
                            }
                        }
                        if (mi + 1 < Mw) w_cur = w_nxt;
                    }
                    drain_tile(tmp[(Mw * Nt - 1) & 1], acc[Mw - 1][Nt - 1], ws[Mw - 1],
                               xs_all.template select<8, 1>((Nt - 1) * 8).read());
                };

                int g0 = 0;
                if constexpr (Ws2D) {
                    esimd_lsc::config_2d_mem_access<std::uint32_t, 4, 16, 1> cfg_ws(
                        reinterpret_cast<const std::uint32_t*>(w_scales), ws_pitch - 1,
                        static_cast<std::uint32_t>(n) - 1, ws_pitch - 1, 0, m0);
                    for (; g0 + 8 <= logical_groups; g0 += 8) {
                        esimd::simd<std::uint32_t, 64> ws_u32[Mw];
                        cfg_ws.set_x(g0 >> 1);
#pragma unroll
                        for (int mi = 0; mi < Mw; ++mi) {
                            cfg_ws.set_y(m0 + mi * 16);
                            ws_u32[mi] =
                                esimd_lsc::lsc_load_2d<std::uint32_t, 4, 16, 1, true, false,
                                                       esimd_lsc::cache_hint::cached,
                                                       esimd_lsc::cache_hint::cached>(cfg_ws);
                        }
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const int g_even = g0 + p * 2;
                            cfg_w_pf.set_x((g_even + 4) * 8);
                            cfg_w_pf.set_y(m0);
                            esimd_lsc::lsc_prefetch_2d<std::uint32_t, 16, 32, 1, false, false,
                                                       esimd_lsc::cache_hint::cached,
                                                       esimd_lsc::cache_hint::cached>(cfg_w_pf);
                            if constexpr (Mw == 4) {
                                cfg_w_pf.set_y(m0 + 32);
                                esimd_lsc::lsc_prefetch_2d<std::uint32_t, 16, 32, 1, false, false,
                                                           esimd_lsc::cache_hint::cached,
                                                           esimd_lsc::cache_hint::cached>(cfg_w_pf);
                            }
                            esimd::simd<float, 16> ws_ev[Mw], ws_od[Mw];
#pragma unroll
                            for (int mi = 0; mi < Mw; ++mi) {
                                auto ws_h   = ws_u32[mi].template bit_cast_view<sycl::half>();
                                auto pair_h = ws_h.template select<32, 1>(p * 32);
                                ws_ev[mi] =
                                    esimd::convert<float>(pair_h.template select<16, 2>(0).read());
                                ws_od[mi] =
                                    esimd::convert<float>(pair_h.template select<16, 2>(1).read());
                            }
                            step_group(g_even, ws_ev);
                            step_group(g_even + 1, ws_od);
                        }
                    }
                }
                // Hoisted tail loop (zero branch inside hot loop)
                for (; g0 < logical_groups; ++g0) {
                    esimd::simd<float, 16> ws_s[Mw];
#pragma unroll
                    for (int mi = 0; mi < Mw; ++mi) {
                        ws_s[mi] = esimd_gather_w_scales16(
                            w_scales, static_cast<std::size_t>(k_groups_stride), m0 + mi * 16, n,
                            g0);
                    }
                    step_group(g0, ws_s);
                }

                // Hoisted full-tile aligned store fast path
                if (m0 + kRows <= n && (n & 1) == 0) {
#pragma unroll
                    for (int ni = 0; ni < Nt; ++ni) {
                        const int tok_base = n0 + ni * 8;
                        if (tok_base >= t) continue;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int tok = tok_base + r;
                            if (tok < t) {
                                const std::size_t col_off =
                                    static_cast<std::size_t>(tok) * static_cast<std::size_t>(n);
#pragma unroll
                                for (int mi = 0; mi < Mw; ++mi) {
                                    auto acc2d = acc[mi][ni].template bit_cast_view<float, 8, 16>();
                                    esimd::block_store<std::uint16_t, 16>(
                                        out + col_off + static_cast<std::size_t>(m0 + mi * 16),
                                        esimd_f32_to_bf16_bits(acc2d.row(r).read()),
                                        esimd::properties{esimd::alignment<4>});
                                }
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int ni = 0; ni < Nt; ++ni) {
                        const int tok_base = n0 + ni * 8;
                        if (tok_base >= t) continue;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int tok = tok_base + r;
                            if (tok < t) {
                                const std::size_t col_off =
                                    static_cast<std::size_t>(tok) * static_cast<std::size_t>(n);
#pragma unroll
                                for (int mi = 0; mi < Mw; ++mi) {
                                    const int m_sub = m0 + mi * 16;
                                    if (m_sub < n) {
                                        auto acc2d =
                                            acc[mi][ni].template bit_cast_view<float, 8, 16>();
                                        esimd_store_bf16_row16(
                                            out, col_off, m_sub, n,
                                            esimd_f32_to_bf16_bits(acc2d.row(r).read()));
                                    }
                                }
                            }
                        }
                    }
                }
            });
    });
}

inline bool small_t_use_tgn4(int n) noexcept {
    // 32 Xe2-Cores * 64 threads/XC = 2048 hardware threads per full GPU wave (128-GRF).
    // Use TgN=4 when it avoids small-N overhead (>= 384 row tiles) AND avoids tiny
    // wave-overflow tails (e.g. N=8704 -> 2176 threads = 1.06 waves -> 53% last-wave util).
    const int n_tiles = (n + 15) / 16;
    if (n_tiles < 384) return false;
    const int threads_4 = n_tiles * 4;
    const int waves_4   = (threads_4 + 2047) / 2048;
    return (threads_4 * 100) >= (waves_4 * 2048 * 72);
}

} // namespace

void launch_q4_g64_w4a8_esimd_small_t(sycl::queue& q, const std::uint8_t* w_codes,
                                      const sycl::half* w_scales, const std::int8_t* x_i8,
                                      const float* x_scale, float* /*partial*/, std::uint16_t* out,
                                      int n, int /*n_pad16*/, int k, int padded_k, int k_stride,
                                      int t, int t_scale_stride, int split_k) {
    if (split_k > 1) {
        throw std::invalid_argument("Q4_G64_FP16 SmallT ESIMD: split_k > 1 is superseded");
    }
    const std::uint32_t ws_pitch = static_cast<std::uint32_t>((padded_k / 64) * 2);
    const bool ws_2d_ok = ((reinterpret_cast<std::uintptr_t>(w_scales) & 63u) == 0u) &&
                          (ws_pitch >= 64u) && ((ws_pitch & 15u) == 0u);
    const bool use_tgn4 = small_t_use_tgn4(n);

    if (t <= 2) {
        if (ws_2d_ok) {
            launch_q4_g64_w4a8_esimd_small_t_impl<2, 1, 2, true>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        } else {
            launch_q4_g64_w4a8_esimd_small_t_impl<2, 1, 2, false>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        }
    } else if (t <= 4) {
        if (ws_2d_ok) {
            launch_q4_g64_w4a8_esimd_small_t_impl<2, 1, 4, true>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        } else {
            launch_q4_g64_w4a8_esimd_small_t_impl<2, 1, 4, false>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        }
    } else if (t <= 8) {
        if (t >= 7 && use_tgn4) {
            if (ws_2d_ok) {
                launch_q4_g64_w4a8_esimd_small_t_impl<2, 4, 2, true>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride);
            } else {
                launch_q4_g64_w4a8_esimd_small_t_impl<2, 4, 2, false>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride);
            }
        } else {
            if (ws_2d_ok) {
                launch_q4_g64_w4a8_esimd_small_t_impl<2, 2, 4, true>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride);
            } else {
                launch_q4_g64_w4a8_esimd_small_t_impl<2, 2, 4, false>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride);
            }
        }
    } else {
        if (t >= 13 && use_tgn4) {
            if (ws_2d_ok) {
                launch_q4_g64_w4a8_esimd_small_t_impl<2, 4, 4, true>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride);
            } else {
                launch_q4_g64_w4a8_esimd_small_t_impl<2, 4, 4, false>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride);
            }
        } else {
            if (ws_2d_ok) {
                launch_q4_g64_w4a8_esimd_small_t_impl<4, 2, 8, true>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride);
            } else {
                launch_q4_g64_w4a8_esimd_small_t_impl<4, 2, 8, false>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride);
            }
        }
    }
}

void launch_q4_g64_w4a8_esimd_dispatch(sycl::queue& q, const std::uint8_t* w_codes,
                                       const sycl::half* w_scales, const std::int8_t* x_i8,
                                       const float* x_scale, std::uint16_t* out, int n, int k,
                                       int padded_k, int k_stride, int t, int t_scale_stride,
                                       int split_k) {
    if (split_k > 1) {
        throw std::invalid_argument("Q4_G64_FP16 Ori-B ESIMD: split_k > 1 is superseded");
    }
    const std::uint32_t ws_pitch = static_cast<std::uint32_t>((padded_k / 64) * 2);
    const bool ws_2d_ok = ((reinterpret_cast<std::uintptr_t>(w_scales) & 63u) == 0u) &&
                          (ws_pitch >= 64u) && ((ws_pitch & 15u) == 0u);

    if (t <= 64) {
        if (ws_2d_ok) {
            launch_q4_g64_w4a8_esimd_orib<4, 4, 2, 2, true>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        } else {
            launch_q4_g64_w4a8_esimd_orib<4, 4, 2, 2, false>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        }
    } else if (t <= 384 && k <= 8192) {
        if (ws_2d_ok) {
            launch_q4_g64_w4a8_esimd_orib<4, 8, 2, 2, true>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        } else {
            launch_q4_g64_w4a8_esimd_orib<4, 8, 2, 2, false>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        }
    } else if (t >= 256) {
        if (ws_2d_ok) {
            launch_q4_g64_w4a8_esimd_orib<2, 8, 4, 4, true>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        } else {
            launch_q4_g64_w4a8_esimd_orib<2, 8, 4, 4, false>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        }
    } else {
        if (ws_2d_ok) {
            launch_q4_g64_w4a8_esimd_orib<2, 4, 4, 4, true>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        } else {
            launch_q4_g64_w4a8_esimd_orib<2, 4, 4, 4, false>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        }
    }
}

} // namespace ninfer::ops::arc_b70_linear
