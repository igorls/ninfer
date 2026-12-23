#include "ops/linear/arc_b70/common.h"
#include "ops/linear/arc_b70/esimd_common.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::arc_b70_linear {
namespace {

template <int TgM, int TgN, int Rc, bool Ws2D>
struct ArcB70Q8G32W8A8SmallTEsimdKernel;

template <int TgM, int TgN, int Mw, int Nt, bool Ws2D>
struct ArcB70Q8G32W8A8OriBEsimdKernel;

// ---------------------------------------------------------------------------
// 1. Small-T (5..16) Split-Token Transposed ESIMD W8A8 Kernel: C^T = X^T * W^T
//    - Splits T across TgN in {2, 4} sibling threads inside the same WG using
//      dpas<8, Rc> (Rc in {2, 4, 8}). Sibling threads share the exact same 16
//      weight rows in L1 cache while cutting concurrent strided DRAM row
//      streams by 2-4x -> 568 GB/s on output_head, 549 GB/s on df2/gate_up!
//    - Zero Split-K, zero partial buffer, zero a0.0 indirect GRF indexing,
//      grf=128 (0 spills), and 100% 0-bit identical to Ori-B prefill!
// ---------------------------------------------------------------------------
template <int TgM, int TgN, int Rc, bool Ws2D>
void launch_q8_g32_w8a8_esimd_small_t_impl(sycl::queue& q, const std::int8_t* w_codes,
                                           const sycl::half* w_scales, const std::int8_t* x_i8,
                                           const float* x_scale, std::uint16_t* out, int n, int k,
                                           int padded_k, int k_stride, int t, int t_scale_stride) {
    static constexpr int kBm     = TgM * 16;
    const std::size_t grid_m     = static_cast<std::size_t>((n + kBm - 1) / kBm);
    const int logical_groups     = (k + 31) / 32;
    const int k_groups_stride    = padded_k / 32;
    const std::uint32_t a_pitch  = static_cast<std::uint32_t>(padded_k);
    const std::uint32_t ws_pitch = static_cast<std::uint32_t>(k_groups_stride * 2);

    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<ArcB70Q8G32W8A8SmallTEsimdKernel<TgM, TgN, Rc, Ws2D>>(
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

                esimd_lsc::config_2d_mem_access<std::uint32_t, 8, Rc, 2> cfg_x2(
                    reinterpret_cast<const std::uint32_t*>(x_i8),
                    static_cast<std::uint32_t>(k_stride) - 1, static_cast<std::uint32_t>(t) - 1,
                    static_cast<std::uint32_t>(k_stride) - 1, 0, n0);

                esimd_lsc::config_2d_mem_access<std::uint32_t, 8, Rc, 1> cfg_x1(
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
                    cfg_x1.set_x(g * 8);
                    auto a_x = esimd_lsc::lsc_load_2d<std::uint32_t, 8, Rc, 1, false, false,
                                                      esimd_lsc::cache_hint::cached,
                                                      esimd_lsc::cache_hint::cached>(cfg_x1);
                    esimd::simd<float, Rc> xs = esimd::block_load<float, Rc>(
                        xs_ptr, esimd::properties{esimd::alignment<4>});
                    xs_ptr += t_scale_stride;

                    auto tmp = esimd_xmx::dpas<8, Rc, std::int32_t, std::uint32_t, std::uint32_t,
                                               esimd_xmx::dpas_argument_type::s8,
                                               esimd_xmx::dpas_argument_type::s8>(w_raw, a_x);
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
                    cfg_x2.set_x(g_even * 8);
                    auto xp = esimd_lsc::lsc_load_2d<std::uint32_t, 8, Rc, 2, false, false,
                                                     esimd_lsc::cache_hint::cached,
                                                     esimd_lsc::cache_hint::cached>(cfg_x2);
                    esimd::simd<float, Rc> xs0 = esimd::block_load<float, Rc>(
                        xs_ptr, esimd::properties{esimd::alignment<4>});
                    xs_ptr += t_scale_stride;
                    esimd::simd<float, Rc> xs1 = esimd::block_load<float, Rc>(
                        xs_ptr, esimd::properties{esimd::alignment<4>});
                    xs_ptr += t_scale_stride;

                    auto t0 = esimd_xmx::dpas<8, Rc, std::int32_t, std::uint32_t, std::uint32_t,
                                              esimd_xmx::dpas_argument_type::s8,
                                              esimd_xmx::dpas_argument_type::s8>(
                        w0, xp.template select<Rc * 8, 1>(0).read());
                    auto t1 = esimd_xmx::dpas<8, Rc, std::int32_t, std::uint32_t, std::uint32_t,
                                              esimd_xmx::dpas_argument_type::s8,
                                              esimd_xmx::dpas_argument_type::s8>(
                        w1, xp.template select<Rc * 8, 1>(Rc * 8).read());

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
// 2. Large-T (>= 17) Prefill Orientation-B ESIMD W8A8 XMX GEMM (C^T = X^T * W^T)
//    - Continuous software-pipelined W + XMX + FPU across all 2*Mw strips
//      (zero mi-boundary bubbles, zero empty drain slots, compact Step2 loop,
//      incremental xs_ptr, hoisted aligned-store fast path, 0 spills).
//    - 128-GRF 32x16 (Mw=2, Nt=2) for Vision & small-N/small-K (+32-45%!)
//      and 256-GRF 64x32 (Mw=4, Nt=4) for output_head & df2/feat_proj (+29-44%!).
// ---------------------------------------------------------------------------
template <int TgM, int TgN, int Mw, int Nt, bool Ws2D>
void launch_q8_g32_w8a8_esimd_orib(sycl::queue& q, const std::int8_t* w_codes,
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
    const int logical_groups     = (k + 31) / 32;
    const int k_groups_stride    = padded_k / 32;
    const std::uint32_t a_pitch  = static_cast<std::uint32_t>(padded_k);
    const std::uint32_t x_pitch  = static_cast<std::uint32_t>(k_stride);
    const std::uint32_t ws_pitch = static_cast<std::uint32_t>(k_groups_stride * 2);

    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<ArcB70Q8G32W8A8OriBEsimdKernel<TgM, TgN, Mw, Nt, Ws2D>>(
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

                esimd_lsc::config_2d_mem_access<std::uint32_t, 1, 16, 1> cfg_ws1(
                    reinterpret_cast<const std::uint32_t*>(w_scales), ws_pitch - 1,
                    static_cast<std::uint32_t>(n) - 1, ws_pitch - 1, 0, m0);

                int g_even = 0;
                for (; g_even + 2 <= logical_groups; g_even += 2) {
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
                    cfg_x.set_x(g_even * 8);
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
                    auto get_a = [&](int grp_off, int ni) SYCL_ESIMD_FUNCTION {
                        if constexpr (Nt == 2) {
                            return x_lo.template select<64, 1>(grp_off * 128 + ni * 64).read();
                        } else {
                            return (ni < 2)
                                       ? x_lo.template select<64, 1>(grp_off * 128 + ni * 64).read()
                                       : x_hi.template select<64, 1>(grp_off * 128 + (ni - 2) * 64)
                                             .read();
                        }
                    };
                    esimd::simd<float, kCols> xs_e = esimd::block_load<float, kCols>(xs_ptr);
                    xs_ptr += t_scale_stride;
                    esimd::simd<float, kCols> xs_o = esimd::block_load<float, kCols>(xs_ptr);
                    xs_ptr += t_scale_stride;

                    esimd::simd<float, 16> ws_e[Mw], ws_o[Mw];
                    if constexpr (Ws2D) {
                        cfg_ws1.set_x(g_even >> 1);
#pragma unroll
                        for (int mi = 0; mi < Mw; ++mi) {
                            cfg_ws1.set_y(m0 + mi * 16);
                            auto pair_u32 =
                                esimd_lsc::lsc_load_2d<std::uint32_t, 1, 16, 1, true, false,
                                                       esimd_lsc::cache_hint::cached,
                                                       esimd_lsc::cache_hint::cached>(cfg_ws1);
                            auto pair_h = pair_u32.template bit_cast_view<sycl::half>();
                            ws_e[mi] =
                                esimd::convert<float>(pair_h.template select<16, 2>(0).read());
                            ws_o[mi] =
                                esimd::convert<float>(pair_h.template select<16, 2>(1).read());
                        }
                    } else {
#pragma unroll
                        for (int mi = 0; mi < Mw; ++mi) {
                            ws_e[mi] = esimd_gather_w_scales16(
                                w_scales, static_cast<std::size_t>(k_groups_stride), m0 + mi * 16,
                                n, g_even);
                            ws_o[mi] = esimd_gather_w_scales16(
                                w_scales, static_cast<std::size_t>(k_groups_stride), m0 + mi * 16,
                                n, g_even + 1);
                        }
                    }

                    // Continuous software-pipelined W + XMX + FPU across all 2*Mw strips!
                    cfg_w.set_y(m0);
                    cfg_w.set_x(g_even * 8);
                    esimd::simd<std::uint32_t, 128> w_cur =
                        esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false,
                                               esimd_lsc::cache_hint::cached,
                                               esimd_lsc::cache_hint::cached>(cfg_w);

                    esimd::simd<std::int32_t, 128> tmp[2];
                    tmp[0] = esimd_xmx::dpas<8, 8, std::int32_t, std::uint32_t, std::uint32_t,
                                             esimd_xmx::dpas_argument_type::s8,
                                             esimd_xmx::dpas_argument_type::s8>(w_cur, get_a(0, 0));

#pragma unroll
                    for (int s = 0; s < 2 * Mw; ++s) {
                        const int odd = s & 1;
                        esimd::simd<std::uint32_t, 128> w_nxt;
                        if (s + 1 < 2 * Mw) {
                            const int n_mi  = (s + 1) >> 1;
                            const int n_odd = (s + 1) & 1;
                            cfg_w.set_y(m0 + n_mi * 16);
                            cfg_w.set_x((g_even + n_odd) * 8);
                            w_nxt = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false,
                                                           esimd_lsc::cache_hint::cached,
                                                           esimd_lsc::cache_hint::cached>(cfg_w);
                        }
#pragma unroll
                        for (int ni = 0; ni < Nt; ++ni) {
                            const int idx = s * Nt + ni;
                            if (idx > 0) {
                                const int cur   = idx & 1;
                                const int prev  = cur ^ 1;
                                const int p_s   = (idx - 1) / Nt;
                                const int p_mi  = p_s >> 1;
                                const int p_odd = p_s & 1;
                                const int p_ni  = (idx - 1) % Nt;
                                tmp[cur] = esimd_xmx::dpas<8, 8, std::int32_t, std::uint32_t,
                                                           std::uint32_t,
                                                           esimd_xmx::dpas_argument_type::s8,
                                                           esimd_xmx::dpas_argument_type::s8>(
                                    w_cur, get_a(odd, ni));
                                drain_tile(
                                    tmp[prev], acc[p_mi][p_ni], p_odd ? ws_o[p_mi] : ws_e[p_mi],
                                    (p_odd ? xs_o : xs_e).template select<8, 1>(p_ni * 8).read());
                            }
                        }
                        if (s + 1 < 2 * Mw) w_cur = w_nxt;
                    }
                    drain_tile(tmp[(2 * Mw * Nt - 1) & 1], acc[Mw - 1][Nt - 1], ws_o[Mw - 1],
                               xs_o.template select<8, 1>((Nt - 1) * 8).read());
                }

                // Odd tail group (when logical_groups is odd, e.g. K = 32, 96, 160, ...)
                if (g_even < logical_groups) {
                    cfg_x.set_x(g_even * 8);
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
                    esimd::simd<float, kCols> xs_all = esimd::block_load<float, kCols>(xs_ptr);
                    cfg_w.set_x(g_even * 8);
#pragma unroll
                    for (int mi = 0; mi < Mw; ++mi) {
                        auto ws_m = esimd_gather_w_scales16(
                            w_scales, static_cast<std::size_t>(k_groups_stride), m0 + mi * 16, n,
                            g_even);
                        cfg_w.set_y(m0 + mi * 16);
                        auto w_g = esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false,
                                                          esimd_lsc::cache_hint::cached,
                                                          esimd_lsc::cache_hint::cached>(cfg_w);
#pragma unroll
                        for (int ni = 0; ni < Nt; ++ni) {
                            auto tmp = esimd_xmx::dpas<8, 8, std::int32_t, std::uint32_t,
                                                       std::uint32_t,
                                                       esimd_xmx::dpas_argument_type::s8,
                                                       esimd_xmx::dpas_argument_type::s8>(
                                w_g, get_a0(ni));
                            drain_tile(tmp, acc[mi][ni], ws_m,
                                       xs_all.template select<8, 1>(ni * 8).read());
                        }
                    }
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

inline bool q8_small_t_use_tgn4(int n) noexcept {
    const int n_tiles = (n + 15) / 16;
    if (n_tiles < 384) return false;
    const int threads_4 = n_tiles * 4;
    const int waves_4   = (threads_4 + 2047) / 2048;
    return (threads_4 * 100) >= (waves_4 * 2048 * 72);
}

} // namespace

void launch_q8_g32_w8a8_esimd_small_t(sycl::queue& q, const std::int8_t* w_codes,
                                      const sycl::half* w_scales, const std::int8_t* x_i8,
                                      const float* x_scale, float* /*partial*/, std::uint16_t* out,
                                      int n, int /*n_pad16*/, int k, int padded_k, int k_stride,
                                      int t, int t_scale_stride, int split_k) {
    if (split_k > 1) {
        throw std::invalid_argument("Q8_G32_FP16 SmallT ESIMD: split_k > 1 is superseded");
    }
    const std::uint32_t ws_pitch = static_cast<std::uint32_t>((padded_k / 32) * 2);
    const bool ws_2d_ok = ((reinterpret_cast<std::uintptr_t>(w_scales) & 63u) == 0u) &&
                          (ws_pitch >= 64u) && ((ws_pitch & 15u) == 0u);
    const bool use_tgn4 = q8_small_t_use_tgn4(n);

    if (t <= 2) {
        if (ws_2d_ok) {
            launch_q8_g32_w8a8_esimd_small_t_impl<2, 1, 2, true>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        } else {
            launch_q8_g32_w8a8_esimd_small_t_impl<2, 1, 2, false>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        }
    } else if (t <= 4) {
        if (ws_2d_ok) {
            launch_q8_g32_w8a8_esimd_small_t_impl<2, 1, 4, true>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        } else {
            launch_q8_g32_w8a8_esimd_small_t_impl<2, 1, 4, false>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        }
    } else if (t <= 8) {
        if (t >= 7 && use_tgn4) {
            if (ws_2d_ok) {
                launch_q8_g32_w8a8_esimd_small_t_impl<2, 4, 2, true>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride);
            } else {
                launch_q8_g32_w8a8_esimd_small_t_impl<2, 4, 2, false>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride);
            }
        } else {
            if (ws_2d_ok) {
                launch_q8_g32_w8a8_esimd_small_t_impl<2, 2, 4, true>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride);
            } else {
                launch_q8_g32_w8a8_esimd_small_t_impl<2, 2, 4, false>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride);
            }
        }
    } else {
        if (t >= 13 && use_tgn4) {
            if (ws_2d_ok) {
                launch_q8_g32_w8a8_esimd_small_t_impl<2, 4, 4, true>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride);
            } else {
                launch_q8_g32_w8a8_esimd_small_t_impl<2, 4, 4, false>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride);
            }
        } else {
            if (ws_2d_ok) {
                launch_q8_g32_w8a8_esimd_small_t_impl<4, 2, 8, true>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride);
            } else {
                launch_q8_g32_w8a8_esimd_small_t_impl<4, 2, 8, false>(
                    q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                    t_scale_stride);
            }
        }
    }
}

void launch_q8_g32_w8a8_esimd_dispatch(sycl::queue& q, const std::int8_t* w_codes,
                                       const sycl::half* w_scales, const std::int8_t* x_i8,
                                       const float* x_scale, std::uint16_t* out, int n, int k,
                                       int padded_k, int k_stride, int t, int t_scale_stride,
                                       int split_k) {
    if (split_k > 1) {
        throw std::invalid_argument("Q8_G32_FP16 Ori-B ESIMD: split_k > 1 is superseded");
    }
    const std::uint32_t ws_pitch = static_cast<std::uint32_t>((padded_k / 32) * 2);
    const bool ws_2d_ok = ((reinterpret_cast<std::uintptr_t>(w_scales) & 63u) == 0u) &&
                          (ws_pitch >= 64u) && ((ws_pitch & 15u) == 0u);

    if (t <= 64 || (n <= 1536 && t <= 1024)) {
        if (ws_2d_ok) {
            launch_q8_g32_w8a8_esimd_orib<2, 4, 2, 2, true>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        } else {
            launch_q8_g32_w8a8_esimd_orib<2, 4, 2, 2, false>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        }
    } else if ((n <= 2048 || k <= 4096) && t <= 1024) {
        if (ws_2d_ok) {
            launch_q8_g32_w8a8_esimd_orib<4, 8, 2, 2, true>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        } else {
            launch_q8_g32_w8a8_esimd_orib<4, 8, 2, 2, false>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        }
    } else if (t >= 256) {
        if (ws_2d_ok) {
            launch_q8_g32_w8a8_esimd_orib<2, 8, 4, 4, true>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        } else {
            launch_q8_g32_w8a8_esimd_orib<2, 8, 4, 4, false>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        }
    } else {
        if (ws_2d_ok) {
            launch_q8_g32_w8a8_esimd_orib<2, 4, 4, 4, true>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        } else {
            launch_q8_g32_w8a8_esimd_orib<2, 4, 4, 4, false>(
                q, w_codes, w_scales, x_i8, x_scale, out, n, k, padded_k, k_stride, t,
                t_scale_stride);
        }
    }
}

} // namespace ninfer::ops::arc_b70_linear
