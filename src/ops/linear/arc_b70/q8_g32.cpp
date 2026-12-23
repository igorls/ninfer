#include "ops/linear/arc_b70/common.h"

#include "ops/common/host/operands.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::arc_b70_linear {
namespace {

template <int Bm, int Bn, int SgM, int SgN>
struct ArcB70Q8G32W8A8SyclKernel;

template <int Bm, int Bn, int SgM, int SgN>
struct ArcB70Q8G32W8A8SlmSyclKernel;

template <int Bm, int Bn, int SgM, int SgN>
struct ArcB70Q8G32W8A16XmxKernel;

template <int Bm, int Bn, int SgM, int SgN>
struct ArcB70Q8G32W8A16SlmKernel;

void validate_q8_g32_weight_core(const Weight& w, const Tensor& out, const char* name) {
    namespace op = common::operand;
    if (w.qtype != QType::Q8_G32_FP16 || w.layout != QuantLayout::RowSplit ||
        w.scale_dtype != DType::FP16 || w.group != 32 || w.group_size != 32 || w.ndim != 2 ||
        w.n <= 0 || w.k <= 0 || w.shape[0] != w.n || w.shape[1] != w.k || w.shape[2] != 1 ||
        w.shape[3] != 1 || w.padded_shape[0] != w.n || w.padded_shape[1] < w.k ||
        (w.padded_shape[1] % 128) != 0 || w.padded_shape[2] != 1 || w.padded_shape[3] != 1 ||
        w.qhigh != nullptr || w.high_plane_bytes != 0 || w.payload == nullptr ||
        !op::aligned(w.qdata, 16) || !op::aligned(w.scales, 4)) {
        throw std::invalid_argument("Q8_G32_FP16 linear: invalid RowSplit weight");
    }
    const std::uint64_t padded_k     = static_cast<std::uint64_t>(w.padded_shape[1]);
    const std::uint64_t groups_row   = padded_k / 32ULL;
    const std::uint64_t codes_bytes  = static_cast<std::uint64_t>(w.n) * padded_k;
    const std::uint64_t scales_bytes = static_cast<std::uint64_t>(w.n) * groups_row * 2ULL;
    const auto backing               = op::range(w.payload, w.payload_bytes, name);
    const auto codes                 = op::range(w.qdata, codes_bytes, name);
    const auto scales                = op::range(w.scales, scales_bytes, name);
    if (codes.begin < backing.begin || codes.end > backing.end || scales.begin < backing.begin ||
        scales.end > backing.end || op::overlaps(codes, scales)) {
        throw std::invalid_argument("Q8_G32_FP16 linear: weight planes exceed backing");
    }
    const auto out_range = op::range(out, name);
    op::disjoint(out_range, backing, name);
}

void validate_q8_g32_weight(const Weight& w, const Tensor& x, const Tensor& out) {
    namespace op        = common::operand;
    constexpr auto name = "Q8_G32_FP16 linear";
    validate_q8_g32_weight_core(w, out, name);
    op::disjoint(op::range(out, name), op::range(x, name), name);
}

// ---------------------------------------------------------------------------
// 2. SYCL joint_matrix W8A8 XMX GEMM (Direct-Global A & B -> up to 56 TOPS @ T > 64)
//    Requires n % 8 == 0; non-8-multiple N uses the SLM variant below.
// ---------------------------------------------------------------------------
template <int Bm, int Bn, int SgM, int SgN>
void launch_q8_g32_w8a8_sycl(sycl::queue& q, const std::int8_t* w_codes,
                             const sycl::half* w_scales, const std::int8_t* x_i8,
                             const float* x_scale, std::uint16_t* out, int n, int k, int padded_k,
                             int t, int t_stride, int split_k) {
    static constexpr int kNumSgs    = SgM * SgN;
    static constexpr int kWgThreads = kNumSgs * kSubGroupSize;
    static constexpr int kMt        = (Bm / SgM) / 8;
    static constexpr int kNt        = (Bn / SgN) / 16;
    const std::size_t grid_m        = static_cast<std::size_t>((n + Bm - 1) / Bm);
    const std::size_t grid_n        = static_cast<std::size_t>((t + Bn - 1) / Bn);
    const int logical_groups        = (k + 31) / 32;
    const int k_groups_stride       = padded_k / 32;
    const bool vec_scales =
        ((k_groups_stride & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(w_scales) & 15u) == 0u);
    std::int8_t* w_nc = const_cast<std::int8_t*>(w_codes);
    std::int8_t* x_nc = const_cast<std::int8_t*>(x_i8);

    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<ArcB70Q8G32W8A8SyclKernel<Bm, Bn, SgM, SgN>>(
            sycl::nd_range<2>{
                sycl::range<2>{grid_m * static_cast<std::size_t>(kWgThreads), grid_n},
                sycl::range<2>{static_cast<std::size_t>(kWgThreads), std::size_t{1}}},
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg         = it.get_sub_group();
                const int tid   = static_cast<int>(it.get_local_id(0));
                const int sg_id = tid >> 4;
                const int lane  = tid & 15;
                const int m0    = static_cast<int>(it.get_group(0)) * Bm + (sg_id / SgN) * (kMt * 8);
                const int n0    = static_cast<int>(it.get_group(1)) * Bn + (sg_id % SgN) * (kNt * 16);
                if (m0 >= n || n0 >= t) return;

                auto a_ptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                      sycl::access::decorated::no>(w_nc);
                auto b_ptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                      sycl::access::decorated::no>(x_nc);

                float acc[kMt][kNt][8];
                float part[kMt][kNt][8];
#pragma unroll
                for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            acc[mi][ni][r]  = 0.0f;
                            part[mi][ni][r] = 0.0f;
                        }
                    }
                }

                const int ws_row =
                    (lane < kMt * 8 && m0 + lane < n) ? (m0 + lane) : std::min(m0, n - 1);

                const auto step_group = [&](int g, float ws_lane, float (&dst)[kMt][kNt][8]) {
                    const int kk = g * 32;
                    static_assert(kMt >= 1 && kMt <= 2 && kNt >= 1 && kNt <= 2);
                    using MatI8B =
                        sycl_matrix::joint_matrix<sycl::sub_group, std::int8_t, sycl_matrix::use::b,
                                                  32, 16, sycl_matrix::layout::row_major>;
                    MatI8B b0, b1;
                    float xs0 = 0.0f, xs1 = 0.0f;
                    if (n0 < t) {
                        sycl_matrix::joint_matrix_load(
                            sg, b0,
                            b_ptr +
                                static_cast<std::size_t>(kk) * static_cast<std::size_t>(t_stride) +
                                static_cast<std::size_t>(n0),
                            static_cast<std::size_t>(t_stride));
                        xs0 = x_scale[static_cast<std::size_t>(g) *
                                          static_cast<std::size_t>(t_stride) +
                                      static_cast<std::size_t>(n0 + lane)];
                    }
                    if constexpr (kNt > 1) {
                        if (n0 + 16 < t) {
                            sycl_matrix::joint_matrix_load(
                                sg, b1,
                                b_ptr +
                                    static_cast<std::size_t>(kk) *
                                        static_cast<std::size_t>(t_stride) +
                                    static_cast<std::size_t>(n0 + 16),
                                static_cast<std::size_t>(t_stride));
                            xs1 = x_scale[static_cast<std::size_t>(g) *
                                              static_cast<std::size_t>(t_stride) +
                                          static_cast<std::size_t>(n0 + 16 + lane)];
                        }
                    }
#pragma unroll
                    for (int mi = 0; mi < kMt; ++mi) {
                        if (m0 + mi * 8 >= n) continue;
                        sycl_matrix::joint_matrix<sycl::sub_group, std::int8_t, sycl_matrix::use::a,
                                                  8, 32, sycl_matrix::layout::row_major>
                            sub_a;
                        sycl_matrix::joint_matrix_load(
                            sg, sub_a,
                            a_ptr +
                                static_cast<std::size_t>(m0 + mi * 8) *
                                    static_cast<std::size_t>(padded_k) +
                                static_cast<std::size_t>(kk),
                            static_cast<std::size_t>(padded_k));
                        if (n0 < t) {
                            sycl_matrix::joint_matrix<sycl::sub_group, std::int32_t,
                                                      sycl_matrix::use::accumulator, 8, 16>
                                tmp_c;
                            sycl_matrix::joint_matrix_fill(sg, tmp_c, 0);
                            sycl_matrix::joint_matrix_mad(sg, tmp_c, sub_a, b0, tmp_c);
                            auto wi = sycl::ext::oneapi::detail::get_wi_data(sg, tmp_c);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const float ws_r = sycl::select_from_group(
                                    sg, ws_lane, static_cast<std::uint32_t>(mi * 8 + r));
                                dst[mi][0][r] = sycl::fma(
                                    static_cast<float>(static_cast<std::int32_t>(wi[r])),
                                    ws_r * xs0, dst[mi][0][r]);
                            }
                        }
                        if constexpr (kNt > 1) {
                            if (n0 + 16 < t) {
                                sycl_matrix::joint_matrix<sycl::sub_group, std::int32_t,
                                                          sycl_matrix::use::accumulator, 8, 16>
                                    tmp_c;
                                sycl_matrix::joint_matrix_fill(sg, tmp_c, 0);
                                sycl_matrix::joint_matrix_mad(sg, tmp_c, sub_a, b1, tmp_c);
                                auto wi = sycl::ext::oneapi::detail::get_wi_data(sg, tmp_c);
#pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const float ws_r = sycl::select_from_group(
                                        sg, ws_lane, static_cast<std::uint32_t>(mi * 8 + r));
                                    dst[mi][1][r] = sycl::fma(
                                        static_cast<float>(static_cast<std::int32_t>(wi[r])),
                                        ws_r * xs1, dst[mi][1][r]);
                                }
                            }
                        }
                    }
                };

                const auto run_range = [&](int g_begin, int g_end, float (&dst)[kMt][kNt][8]) {
                    int g0 = g_begin;
                    if (vec_scales) {
                        for (; g0 < g_end && (g0 & 7) != 0; ++g0) {
                            const float ws_val = static_cast<float>(
                                w_scales[static_cast<std::size_t>(ws_row) *
                                             static_cast<std::size_t>(k_groups_stride) +
                                         static_cast<std::size_t>(g0)]);
                            step_group(g0, ws_val, dst);
                        }
                        for (; g0 + 8 <= g_end; g0 += 8) {
                            const auto ws_u4 = *reinterpret_cast<const sycl::uint4*>(
                                w_scales +
                                static_cast<std::size_t>(ws_row) *
                                    static_cast<std::size_t>(k_groups_stride) +
                                static_cast<std::size_t>(g0));
                            const sycl::half2 h0 = sycl::bit_cast<sycl::half2>(ws_u4.x());
                            const sycl::half2 h1 = sycl::bit_cast<sycl::half2>(ws_u4.y());
                            const sycl::half2 h2 = sycl::bit_cast<sycl::half2>(ws_u4.z());
                            const sycl::half2 h3 = sycl::bit_cast<sycl::half2>(ws_u4.w());
                            const float ws8[8]   = {
                                static_cast<float>(h0.x()), static_cast<float>(h0.y()),
                                static_cast<float>(h1.x()), static_cast<float>(h1.y()),
                                static_cast<float>(h2.x()), static_cast<float>(h2.y()),
                                static_cast<float>(h3.x()), static_cast<float>(h3.y())};
#pragma unroll
                            for (int dg = 0; dg < 8; ++dg) { step_group(g0 + dg, ws8[dg], dst); }
                        }
                    }
                    for (; g0 < g_end; ++g0) {
                        const float ws_val = static_cast<float>(
                            w_scales[static_cast<std::size_t>(ws_row) *
                                         static_cast<std::size_t>(k_groups_stride) +
                                     static_cast<std::size_t>(g0)]);
                        step_group(g0, ws_val, dst);
                    }
                };

                if (split_k <= 1) {
                    run_range(0, logical_groups, acc);
                } else {
                    for (int s = 0; s < split_k; ++s) {
                        int g_begin = 0;
                        int g_end   = 0;
                        split_k_group_range(logical_groups, split_k, s, g_begin, g_end);
                        float part[kMt][kNt][8];
#pragma unroll
                        for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                            for (int ni = 0; ni < kNt; ++ni) {
#pragma unroll
                                for (int r = 0; r < 8; ++r) part[mi][ni][r] = 0.0f;
                            }
                        }
                        run_range(g_begin, g_end, part);
#pragma unroll
                        for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                            for (int ni = 0; ni < kNt; ++ni) {
#pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    acc[mi][ni][r] = (s == 0) ? part[mi][ni][r]
                                                              : (acc[mi][ni][r] + part[mi][ni][r]);
                                }
                            }
                        }
                    }
                }

#pragma unroll
                for (int mi = 0; mi < kMt; ++mi) {
                    if (m0 + mi * 8 >= n) continue;
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
                        const int out_col = n0 + ni * 16 + lane;
                        if (out_col < t) {
                            const std::size_t col_off =
                                static_cast<std::size_t>(out_col) * static_cast<std::size_t>(n);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                out[col_off + static_cast<std::size_t>(m0 + mi * 8 + r)] =
                                    f32_to_bf16_bits(acc[mi][ni][r]);
                            }
                        }
                    }
                }
            });
    });
}

// General SLM-staged W8A8 SYCL fallback (handles arbitrary n % 8 != 0 when ESIMD is unavailable).
template <int Bm, int Bn, int SgM, int SgN>
void launch_q8_g32_w8a8_slm_sycl(sycl::queue& q, const std::int8_t* w_codes,
                                 const sycl::half* w_scales, const std::int8_t* x_i8,
                                 const float* x_scale, std::uint16_t* out, int n, int k,
                                 int padded_k, int t, int t_stride, int split_k) {
    static constexpr int kNumSgs      = SgM * SgN;
    static constexpr int kWgThreads   = kNumSgs * kSubGroupSize;
    static constexpr int kMt          = (Bm / SgM) / 8;
    static constexpr int kNt          = (Bn / SgN) / 16;
    static constexpr int kStrideI8    = 48; // 32 + 16B pad
    static constexpr int kStrideVec   = 3;
    const std::size_t grid_m          = static_cast<std::size_t>((n + Bm - 1) / Bm);
    const std::size_t grid_n          = static_cast<std::size_t>((t + Bn - 1) / Bn);
    const int logical_groups          = (k + 31) / 32;
    const int k_groups_stride         = padded_k / 32;
    std::int8_t* x_nc                 = const_cast<std::int8_t*>(x_i8);

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::uint4, 1> a_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * Bm * kStrideVec)}, cgh);
        cgh.parallel_for<ArcB70Q8G32W8A8SlmSyclKernel<Bm, Bn, SgM, SgN>>(
            sycl::nd_range<2>{
                sycl::range<2>{grid_m * static_cast<std::size_t>(kWgThreads), grid_n},
                sycl::range<2>{static_cast<std::size_t>(kWgThreads), std::size_t{1}}},
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                auto wg          = it.get_group();
                auto sg          = it.get_sub_group();
                const int tid    = static_cast<int>(it.get_local_id(0));
                const int sg_id  = tid >> 4;
                const int lane   = tid & 15;
                const int wg_m0  = static_cast<int>(it.get_group(0)) * Bm;
                const int sg_m_o = (sg_id / SgN) * (kMt * 8);
                const int m0     = wg_m0 + sg_m_o;
                const int n0     = static_cast<int>(it.get_group(1)) * Bn + (sg_id % SgN) * (kNt * 16);

                auto a_base = local_u4_as_i8_ptr(a_slm);
                auto b_ptr  = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                       sycl::access::decorated::no>(x_nc);

                float acc[kMt][kNt][8];
                float part[kMt][kNt][8];
#pragma unroll
                for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            acc[mi][ni][r]  = 0.0f;
                            part[mi][ni][r] = 0.0f;
                        }
                    }
                }

                const auto load_a_slot = [&](int g, int slot) {
                    const std::size_t sbase = static_cast<std::size_t>(slot * Bm * kStrideVec);
                    for (int task = tid; task < Bm * 2; task += kWgThreads) {
                        const int lr  = task >> 1;
                        const int sub = task & 1;
                        const int row = wg_m0 + lr;
                        if (row < n) {
                            a_slm[sbase + static_cast<std::size_t>(lr * kStrideVec + sub)] =
                                *reinterpret_cast<const sycl::uint4*>(
                                    w_codes + static_cast<std::size_t>(row) *
                                                  static_cast<std::size_t>(padded_k) +
                                    static_cast<std::size_t>(g * 32 + sub * 16));
                        } else {
                            a_slm[sbase + static_cast<std::size_t>(lr * kStrideVec + sub)] =
                                sycl::uint4(0u);
                        }
                    }
                };

                load_a_slot(0, 0);
                sycl::group_barrier(wg);

                int cur_s     = 0;
                int cur_begin = 0;
                int cur_end   = logical_groups;
                if (split_k > 1) {
                    split_k_group_range(logical_groups, split_k, 0, cur_begin, cur_end);
                }

                for (int g = 0; g < logical_groups; ++g) {
                    const int cur = g & 1;
                    const int nxt = cur ^ 1;
                    if (g + 1 < logical_groups) load_a_slot(g + 1, nxt);

                    const int kk = g * 32;
                    auto a_cur   = a_base + cur * (Bm * kStrideI8);
                    static_assert(kNt == 1);
                    sycl_matrix::joint_matrix<sycl::sub_group, std::int8_t, sycl_matrix::use::b, 32,
                                              16, sycl_matrix::layout::row_major>
                        sub_b;
                    float xs0 = 0.0f;
                    if (n0 < t) {
                        sycl_matrix::joint_matrix_load(
                            sg, sub_b,
                            b_ptr +
                                static_cast<std::size_t>(kk) * static_cast<std::size_t>(t_stride) +
                                static_cast<std::size_t>(n0),
                            static_cast<std::size_t>(t_stride));
                        xs0 = x_scale[static_cast<std::size_t>(g) *
                                          static_cast<std::size_t>(t_stride) +
                                      static_cast<std::size_t>(n0 + lane)];
                    }
                    const int ws_row =
                        (lane < kMt * 8 && m0 + lane < n) ? (m0 + lane) : std::min(m0, n - 1);
                    const float ws_lane =
                        (m0 + lane < n)
                            ? static_cast<float>(
                                  w_scales[static_cast<std::size_t>(ws_row) *
                                               static_cast<std::size_t>(k_groups_stride) +
                                           static_cast<std::size_t>(g)])
                            : 0.0f;

#pragma unroll
                    for (int mi = 0; mi < kMt; ++mi) {
                        if (n0 < t) {
                            sycl_matrix::joint_matrix<sycl::sub_group, std::int8_t,
                                                      sycl_matrix::use::a, 8, 32,
                                                      sycl_matrix::layout::row_major>
                                sub_a;
                            sycl_matrix::joint_matrix_load(
                                sg, sub_a, a_cur + (sg_m_o + mi * 8) * kStrideI8, kStrideI8);
                            sycl_matrix::joint_matrix<sycl::sub_group, std::int32_t,
                                                      sycl_matrix::use::accumulator, 8, 16>
                                tmp_c;
                            sycl_matrix::joint_matrix_fill(sg, tmp_c, 0);
                            sycl_matrix::joint_matrix_mad(sg, tmp_c, sub_a, sub_b, tmp_c);
                            auto wi = sycl::ext::oneapi::detail::get_wi_data(sg, tmp_c);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const float ws_r = sycl::select_from_group(
                                    sg, ws_lane, static_cast<std::uint32_t>(mi * 8 + r));
                                const float prod_a =
                                    static_cast<float>(static_cast<std::int32_t>(wi[r]));
                                if (split_k > 1) {
                                    part[mi][0][r] = sycl::fma(prod_a, ws_r * xs0, part[mi][0][r]);
                                } else {
                                    acc[mi][0][r] = sycl::fma(prod_a, ws_r * xs0, acc[mi][0][r]);
                                }
                            }
                        }
                    }
                    if (split_k > 1 && g + 1 == cur_end) {
#pragma unroll
                        for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                acc[mi][0][r] =
                                    (cur_s == 0) ? part[mi][0][r] : (acc[mi][0][r] + part[mi][0][r]);
                                part[mi][0][r] = 0.0f;
                            }
                        }
                        ++cur_s;
                        if (cur_s < split_k) {
                            split_k_group_range(logical_groups, split_k, cur_s, cur_begin, cur_end);
                        }
                    }
                    if (g + 1 < logical_groups) sycl::group_barrier(wg);
                }

#pragma unroll
                for (int mi = 0; mi < kMt; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < kNt; ++ni) {
                        const int out_col = n0 + ni * 16 + lane;
                        if (out_col < t) {
                            const std::size_t col_off =
                                static_cast<std::size_t>(out_col) * static_cast<std::size_t>(n);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const int out_row = m0 + mi * 8 + r;
                                if (out_row < n) {
                                    out[col_off + static_cast<std::size_t>(out_row)] =
                                        f32_to_bf16_bits(acc[mi][ni][r]);
                                }
                            }
                        }
                    }
                }
            });
    });
}

// ---------------------------------------------------------------------------
// 4. W8A16 BF16 XMX GEMM (A16Only large T) + zero-workspace SLM variant
// ---------------------------------------------------------------------------
template <int Bm, int Bn, int SgM, int SgN>
void launch_q8_g32_w8a16_xmx(sycl::queue& q, const std::int8_t* w_codes,
                             const sycl::half* w_scales, const bf16* x_rm, std::uint16_t* out,
                             int n, int k, int padded_k, int t, int t_stride) {
    static constexpr int kNumSgs     = SgM * SgN;
    static constexpr int kWgThreads  = kNumSgs * kSubGroupSize;
    static constexpr int kMt         = (Bm / SgM) / 8;
    static constexpr int kNt         = (Bn / SgN) / 16;
    static constexpr int kStrideBf16 = 72; // 64 (2 G32 groups) + 8 pad
    static constexpr int kStrideVec  = 9;
    const std::size_t grid_m         = static_cast<std::size_t>((n + Bm - 1) / Bm);
    const std::size_t grid_n         = static_cast<std::size_t>((t + Bn - 1) / Bn);
    const int k_tiles                = (k + 63) / 64;
    const int logical_groups         = (k + 31) / 32;
    const int k_groups_stride        = padded_k / 32;
    bf16* x_nc                       = const_cast<bf16*>(x_rm);

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::uint4, 1> a_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * Bm * kStrideVec)}, cgh);
        cgh.parallel_for<ArcB70Q8G32W8A16XmxKernel<Bm, Bn, SgM, SgN>>(
            sycl::nd_range<2>{
                sycl::range<2>{grid_m * static_cast<std::size_t>(kWgThreads), grid_n},
                sycl::range<2>{static_cast<std::size_t>(kWgThreads), std::size_t{1}}},
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                auto wg          = it.get_group();
                auto sg          = it.get_sub_group();
                const int tid    = static_cast<int>(it.get_local_id(0));
                const int sg_id  = tid >> 4;
                const int lane   = tid & 15;
                const int wg_m0  = static_cast<int>(it.get_group(0)) * Bm;
                const int sg_m_o = (sg_id / SgN) * (kMt * 8);
                const int m0     = wg_m0 + sg_m_o;
                const int n0     = static_cast<int>(it.get_group(1)) * Bn + (sg_id % SgN) * (kNt * 16);

                auto a_base = local_u4_as_bf16_ptr(a_slm);
                auto b_ptr  = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                       sycl::access::decorated::no>(x_nc);

                static_assert(kMt >= 1 && kMt <= 2 && kNt >= 1 && kNt <= 2);
                using MatA = sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::a,
                                                       8, 16, sycl_matrix::layout::row_major>;
                using MatB = sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::b,
                                                       16, 16, sycl_matrix::layout::row_major>;
                using MatC = sycl_matrix::joint_matrix<sycl::sub_group, float,
                                                       sycl_matrix::use::accumulator, 8, 16>;

                MatC c00, c01, c10, c11;
                sycl_matrix::joint_matrix_fill(sg, c00, 0.0f);
                if constexpr (kNt > 1) sycl_matrix::joint_matrix_fill(sg, c01, 0.0f);
                if constexpr (kMt > 1) sycl_matrix::joint_matrix_fill(sg, c10, 0.0f);
                if constexpr (kMt > 1 && kNt > 1) sycl_matrix::joint_matrix_fill(sg, c11, 0.0f);

                const auto load_a_slot = [&](int kt, int slot) {
                    const std::size_t sbase = static_cast<std::size_t>(slot * Bm * kStrideVec);
                    for (int task = tid; task < Bm * 8; task += kWgThreads) {
                        const int lr   = task >> 3;
                        const int widx = task & 7; // 8 int8 elements -> 1 uint4 BF16x8
                        const int row  = wg_m0 + lr;
                        const int g32  = kt * 2 + (widx >> 2);
                        if (row < n && g32 < logical_groups) {
                            const auto raw2 = *reinterpret_cast<const sycl::uint2*>(
                                w_codes +
                                static_cast<std::size_t>(row) * static_cast<std::size_t>(padded_k) +
                                static_cast<std::size_t>(kt * 64 + widx * 8));
                            const float sc = static_cast<float>(
                                w_scales[static_cast<std::size_t>(row) *
                                             static_cast<std::size_t>(k_groups_stride) +
                                         static_cast<std::size_t>(g32)]);
                            a_slm[sbase + static_cast<std::size_t>(lr * kStrideVec + widx)] =
                                dequant_s8_u2_to_bf16x8_u4(raw2, sc);
                        } else {
                            a_slm[sbase + static_cast<std::size_t>(lr * kStrideVec + widx)] =
                                sycl::uint4(0u);
                        }
                    }
                };

                load_a_slot(0, 0);
                sycl::group_barrier(wg);

                const int col0 = (n0 < t) ? n0 : 0;
                const int col1 = (n0 + 16 < t) ? (n0 + 16) : 0;

                for (int kt = 0; kt < k_tiles; ++kt) {
                    const int cur = kt & 1;
                    const int nxt = cur ^ 1;
                    if (kt + 1 < k_tiles) load_a_slot(kt + 1, nxt);

                    const int kk0 = kt * 64;
                    auto a_cur    = a_base + cur * (Bm * kStrideBf16);
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        MatA a0, a1;
                        MatB b0, b1;
                        sycl_matrix::joint_matrix_load(
                            sg, a0, a_cur + sg_m_o * kStrideBf16 + sub * 16, kStrideBf16);
                        if constexpr (kMt > 1) {
                            sycl_matrix::joint_matrix_load(
                                sg, a1, a_cur + (sg_m_o + 8) * kStrideBf16 + sub * 16, kStrideBf16);
                        }
                        sycl_matrix::joint_matrix_load(
                            sg, b0,
                            b_ptr +
                                static_cast<std::size_t>(kk0 + sub * 16) *
                                    static_cast<std::size_t>(t_stride) +
                                static_cast<std::size_t>(col0),
                            static_cast<std::size_t>(t_stride));
                        if constexpr (kNt > 1) {
                            sycl_matrix::joint_matrix_load(
                                sg, b1,
                                b_ptr +
                                    static_cast<std::size_t>(kk0 + sub * 16) *
                                        static_cast<std::size_t>(t_stride) +
                                    static_cast<std::size_t>(col1),
                                static_cast<std::size_t>(t_stride));
                        }
                        sycl_matrix::joint_matrix_mad(sg, c00, a0, b0, c00);
                        if constexpr (kNt > 1) sycl_matrix::joint_matrix_mad(sg, c01, a0, b1, c01);
                        if constexpr (kMt > 1) {
                            sycl_matrix::joint_matrix_mad(sg, c10, a1, b0, c10);
                            if constexpr (kNt > 1) {
                                sycl_matrix::joint_matrix_mad(sg, c11, a1, b1, c11);
                            }
                        }
                    }
                    if (kt + 1 < k_tiles) sycl::group_barrier(wg);
                }

                store_bf16_acc_tile(sg, c00, out, n, t, m0, n0, lane);
                if constexpr (kNt > 1) store_bf16_acc_tile(sg, c01, out, n, t, m0, n0 + 16, lane);
                if constexpr (kMt > 1) store_bf16_acc_tile(sg, c10, out, n, t, m0 + 8, n0, lane);
                if constexpr (kMt > 1 && kNt > 1) {
                    store_bf16_acc_tile(sg, c11, out, n, t, m0 + 8, n0 + 16, lane);
                }
            });
    });
}

template <int Bm, int Bn, int SgM, int SgN>
void launch_q8_g32_w8a16_slm(sycl::queue& q, const std::int8_t* w_codes,
                             const sycl::half* w_scales, const std::uint16_t* x, std::uint16_t* out,
                             int n, int k, int padded_k, int t) {
    static constexpr int kNumSgs     = SgM * SgN;
    static constexpr int kWgThreads  = kNumSgs * kSubGroupSize;
    static constexpr int kMt         = (Bm / SgM) / 8;
    static constexpr int kNt         = (Bn / SgN) / 16;
    static constexpr int kBk         = 64;
    static constexpr int kBkVec      = 8;
    static constexpr int kStrideBf16 = 72;
    static constexpr int kStrideVec  = 9;
    const std::size_t grid_m         = static_cast<std::size_t>((n + Bm - 1) / Bm);
    const std::size_t grid_n         = static_cast<std::size_t>((t + Bn - 1) / Bn);
    const int k_tiles                = (k + 63) / 64;
    const int logical_groups         = (k + 31) / 32;
    const int k_groups_stride        = padded_k / 32;

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::uint4, 1> a_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * Bm * kStrideVec)}, cgh);
        sycl::local_accessor<sycl::uint4, 1> b_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * Bn * kBkVec)}, cgh);
        cgh.parallel_for<ArcB70Q8G32W8A16SlmKernel<Bm, Bn, SgM, SgN>>(
            sycl::nd_range<2>{
                sycl::range<2>{grid_m * static_cast<std::size_t>(kWgThreads), grid_n},
                sycl::range<2>{static_cast<std::size_t>(kWgThreads), std::size_t{1}}},
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                auto wg          = it.get_group();
                auto sg          = it.get_sub_group();
                const int tid    = static_cast<int>(it.get_local_id(0));
                const int sg_id  = tid >> 4;
                const int lane   = tid & 15;
                const int wg_m0  = static_cast<int>(it.get_group(0)) * Bm;
                const int wg_n0  = static_cast<int>(it.get_group(1)) * Bn;
                const int sg_m_o = (sg_id / SgN) * (kMt * 8);
                const int sg_n_o = (sg_id % SgN) * (kNt * 16);
                const int m0     = wg_m0 + sg_m_o;
                const int n0     = wg_n0 + sg_n_o;

                auto a_base = local_u4_as_bf16_ptr(a_slm);
                auto b_base = local_u4_as_bf16_ptr(b_slm);

                static_assert(kMt >= 1 && kMt <= 2 && kNt >= 1 && kNt <= 2);
                using MatA = sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::a,
                                                       8, 16, sycl_matrix::layout::row_major>;
                using MatB = sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::b,
                                                       16, 16, sycl_matrix::layout::row_major>;
                using MatC = sycl_matrix::joint_matrix<sycl::sub_group, float,
                                                       sycl_matrix::use::accumulator, 8, 16>;

                MatC c00, c01, c10, c11;
                sycl_matrix::joint_matrix_fill(sg, c00, 0.0f);
                if constexpr (kNt > 1) sycl_matrix::joint_matrix_fill(sg, c01, 0.0f);
                if constexpr (kMt > 1) sycl_matrix::joint_matrix_fill(sg, c10, 0.0f);
                if constexpr (kMt > 1 && kNt > 1) sycl_matrix::joint_matrix_fill(sg, c11, 0.0f);

                const auto load_slot = [&](int kt, int slot) {
                    const std::size_t abase = static_cast<std::size_t>(slot * Bm * kStrideVec);
                    for (int task = tid; task < Bm * 8; task += kWgThreads) {
                        const int lr   = task >> 3;
                        const int widx = task & 7;
                        const int row  = wg_m0 + lr;
                        const int g32  = kt * 2 + (widx >> 2);
                        if (row < n && g32 < logical_groups) {
                            const auto raw2 = *reinterpret_cast<const sycl::uint2*>(
                                w_codes +
                                static_cast<std::size_t>(row) * static_cast<std::size_t>(padded_k) +
                                static_cast<std::size_t>(kt * 64 + widx * 8));
                            const float sc = static_cast<float>(
                                w_scales[static_cast<std::size_t>(row) *
                                             static_cast<std::size_t>(k_groups_stride) +
                                         static_cast<std::size_t>(g32)]);
                            a_slm[abase + static_cast<std::size_t>(lr * kStrideVec + widx)] =
                                dequant_s8_u2_to_bf16x8_u4(raw2, sc);
                        } else {
                            a_slm[abase + static_cast<std::size_t>(lr * kStrideVec + widx)] =
                                sycl::uint4(0u);
                        }
                    }
                    const std::size_t bbase = static_cast<std::size_t>(slot * Bn * kBkVec);
                    const int k0            = kt * kBk;
                    for (int task = tid; task < Bn * kBkVec; task += kWgThreads) {
                        const int col_l = task >> 3;
                        const int kvec  = task & 7;
                        const int col_g = wg_n0 + col_l;
                        const int kk    = k0 + kvec * 8;
                        if (col_g < t && kk + 8 <= k && ((k & 7) == 0)) {
                            b_slm[bbase + static_cast<std::size_t>(task)] =
                                *reinterpret_cast<const sycl::uint4*>(
                                    x + static_cast<std::size_t>(col_g) * static_cast<std::size_t>(k) +
                                    static_cast<std::size_t>(kk));
                        } else if (col_g < t) {
                            std::uint16_t tmp[8];
                            const std::size_t col_off =
                                static_cast<std::size_t>(col_g) * static_cast<std::size_t>(k);
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                tmp[j] = (kk + j < k) ? x[col_off + kk + j] : 0u;
                            }
                            b_slm[bbase + static_cast<std::size_t>(task)] =
                                sycl::uint4(static_cast<std::uint32_t>(tmp[0]) |
                                                (static_cast<std::uint32_t>(tmp[1]) << 16),
                                            static_cast<std::uint32_t>(tmp[2]) |
                                                (static_cast<std::uint32_t>(tmp[3]) << 16),
                                            static_cast<std::uint32_t>(tmp[4]) |
                                                (static_cast<std::uint32_t>(tmp[5]) << 16),
                                            static_cast<std::uint32_t>(tmp[6]) |
                                                (static_cast<std::uint32_t>(tmp[7]) << 16));
                        } else {
                            b_slm[bbase + static_cast<std::size_t>(task)] = sycl::uint4(0u);
                        }
                    }
                };

                load_slot(0, 0);
                sycl::group_barrier(wg);

                for (int kt = 0; kt < k_tiles; ++kt) {
                    const int cur = kt & 1;
                    const int nxt = cur ^ 1;
                    if (kt + 1 < k_tiles) load_slot(kt + 1, nxt);

                    auto a_cur = a_base + cur * (Bm * kStrideBf16);
                    auto b_cur = b_base + cur * (Bn * kBk);
                    using MatBCol =
                        sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::b, 16,
                                                  16, sycl_matrix::layout::col_major>;
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        MatA a0, a1;
                        MatBCol b0, b1;
                        sycl_matrix::joint_matrix_load(
                            sg, a0, a_cur + sg_m_o * kStrideBf16 + sub * 16, kStrideBf16);
                        if constexpr (kMt > 1) {
                            sycl_matrix::joint_matrix_load(
                                sg, a1, a_cur + (sg_m_o + 8) * kStrideBf16 + sub * 16, kStrideBf16);
                        }
                        sycl_matrix::joint_matrix_load(sg, b0, b_cur + sg_n_o * kBk + sub * 16,
                                                       kBk);
                        sycl_matrix::joint_matrix_mad(sg, c00, a0, b0, c00);
                        if constexpr (kMt > 1) sycl_matrix::joint_matrix_mad(sg, c10, a1, b0, c10);
                        if constexpr (kNt > 1) {
                            sycl_matrix::joint_matrix_load(
                                sg, b1, b_cur + (sg_n_o + 16) * kBk + sub * 16, kBk);
                            sycl_matrix::joint_matrix_mad(sg, c01, a0, b1, c01);
                            if constexpr (kMt > 1) {
                                sycl_matrix::joint_matrix_mad(sg, c11, a1, b1, c11);
                            }
                        }
                    }
                    if (kt + 1 < k_tiles) sycl::group_barrier(wg);
                }

                store_bf16_acc_tile(sg, c00, out, n, t, m0, n0, lane);
                if constexpr (kNt > 1) store_bf16_acc_tile(sg, c01, out, n, t, m0, n0 + 16, lane);
                if constexpr (kMt > 1) store_bf16_acc_tile(sg, c10, out, n, t, m0 + 8, n0, lane);
                if constexpr (kMt > 1 && kNt > 1) {
                    store_bf16_acc_tile(sg, c11, out, n, t, m0 + 8, n0 + 16, lane);
                }
            });
    });
}

template <bool FusedSwiGLU>
void run_q8_a8_chunk(sycl::queue& q, const std::int8_t* w_codes, const sycl::half* w_scales,
                     const std::uint16_t* x_ptr, std::uint16_t* out_ptr, int n, int k, int padded_k,
                     int t, MemoryArena* workspace) {
    if (workspace == nullptr) {
        throw std::invalid_argument("Q8_G32_FP16 AllowA8 linear requires caller workspace");
    }
    const int logical_groups = (k + 31) / 32;
    const int k_pad32        = logical_groups * 32;
    const int split_k        = select_esimd_split_k(n, k, 32);
    const bool esimd_ok =
        ((reinterpret_cast<std::uintptr_t>(w_codes) & 63u) == 0u) && (padded_k >= 64);

    auto scope = workspace->scope();
    if (t <= 16 && esimd_ok) {
        const int k_stride       = small_t_k_stride(k);
        const int t_scale_stride = small_t_scale_stride(t);
        const int n_pad16        = align_up_int(n, 16);
        const std::size_t i8_bytes =
            align_up_size(static_cast<std::size_t>(t) * static_cast<std::size_t>(k_stride), 256);
        const std::size_t sc_bytes = align_up_size(
            static_cast<std::size_t>(logical_groups) * static_cast<std::size_t>(t_scale_stride) *
                sizeof(float),
            256);
        auto* x_i8    = static_cast<std::int8_t*>(workspace->alloc_bytes(i8_bytes, 256).data);
        auto* x_scale = static_cast<float*>(workspace->alloc_bytes(sc_bytes, 256).data);
        float* partial = nullptr;
        if (split_k > 1) {
            const std::size_t part_bytes =
                align_up_size(static_cast<std::size_t>(split_k) * static_cast<std::size_t>(t) *
                                  static_cast<std::size_t>(n_pad16) * sizeof(float),
                              256);
            partial = static_cast<float*>(workspace->alloc_bytes(part_bytes, 256).data);
        }

        if constexpr (FusedSwiGLU) {
            launch_fused_swiglu_quant_x_to_i8_tokmajor<32>(q, x_ptr, x_i8, x_scale, k, k_stride, t,
                                                           t_scale_stride);
        } else {
            launch_quant_x_bf16_to_i8_tokmajor<32>(q, x_ptr, x_i8, x_scale, k, k_stride, t,
                                                   t_scale_stride);
        }
        launch_q8_g32_w8a8_esimd_small_t(q, w_codes, w_scales, x_i8, x_scale, partial, out_ptr, n,
                                         n_pad16, k, padded_k, k_stride, t, t_scale_stride,
                                         split_k);
        if (split_k > 1) {
            launch_split_k_reduce_f32_to_bf16(q, partial, out_ptr, n, n_pad16, t, split_k);
        }
        return;
    }

    if (esimd_ok && t > 16) {
        const int k_stride = small_t_k_stride(k);
        const int ts       = padded_t_stride(t);
        const std::size_t i8_bytes =
            align_up_size(static_cast<std::size_t>(t) * static_cast<std::size_t>(k_stride), 256);
        const std::size_t sc_bytes = align_up_size(
            static_cast<std::size_t>(logical_groups) * static_cast<std::size_t>(ts) * sizeof(float),
            256);
        auto* x_i8    = static_cast<std::int8_t*>(workspace->alloc_bytes(i8_bytes, 256).data);
        auto* x_scale = static_cast<float*>(workspace->alloc_bytes(sc_bytes, 256).data);
        if constexpr (FusedSwiGLU) {
            launch_fused_swiglu_quant_x_to_i8_tokmajor<32>(q, x_ptr, x_i8, x_scale, k, k_stride, t,
                                                           ts);
        } else {
            launch_quant_x_bf16_to_i8_tokmajor<32>(q, x_ptr, x_i8, x_scale, k, k_stride, t, ts);
        }
        launch_q8_g32_w8a8_esimd_dispatch(q, w_codes, w_scales, x_i8, x_scale, out_ptr, n, k,
                                          padded_k, k_stride, t, ts, split_k);
        return;
    }

    const int ts = padded_t_stride(t);
    const std::size_t i8_bytes =
        align_up_size(static_cast<std::size_t>(k_pad32) * static_cast<std::size_t>(ts), 256);
    const std::size_t sc_bytes = align_up_size(
        static_cast<std::size_t>(logical_groups) * static_cast<std::size_t>(ts) * sizeof(float),
        256);
    auto* x_i8    = static_cast<std::int8_t*>(workspace->alloc_bytes(i8_bytes, 256).data);
    auto* x_scale = static_cast<float*>(workspace->alloc_bytes(sc_bytes, 256).data);

    if constexpr (FusedSwiGLU) {
        launch_fused_swiglu_quant_x_to_i8<32>(q, x_ptr, x_i8, x_scale, k, t, ts);
    } else {
        launch_quant_x_bf16_to_i8<32>(q, x_ptr, x_i8, x_scale, k, t, ts);
    }

    if ((n % 8) == 0) {
        if (t <= 16) {
            launch_q8_g32_w8a8_sycl<64, 16, 8, 1>(q, w_codes, w_scales, x_i8, x_scale, out_ptr, n,
                                                  k, padded_k, t, ts, split_k);
        } else if (t <= 64) {
            launch_q8_g32_w8a8_sycl<64, 64, 4, 4>(q, w_codes, w_scales, x_i8, x_scale, out_ptr, n,
                                                  k, padded_k, t, ts, split_k);
        } else {
            launch_q8_g32_w8a8_sycl<64, 128, 4, 4>(q, w_codes, w_scales, x_i8, x_scale, out_ptr, n,
                                                   k, padded_k, t, ts, split_k);
        }
    } else {
        launch_q8_g32_w8a8_slm_sycl<64, 64, 4, 4>(q, w_codes, w_scales, x_i8, x_scale, out_ptr, n, k,
                                                  padded_k, t, ts, split_k);
    }
}

void run_q8_chunk(sycl::queue& q, const std::int8_t* w_codes, const sycl::half* w_scales,
                  const std::uint16_t* x_ptr, std::uint16_t* out_ptr, int n, int k, int padded_k,
                  int t, LinearPolicy policy, MemoryArena* workspace) {
    if (allows_a8(policy)) {
        run_q8_a8_chunk<false>(q, w_codes, w_scales, x_ptr, out_ptr, n, k, padded_k, t, workspace);
        return;
    }

    const int k_pad64 = align_up_int(k, 64);
    const int ts      = padded_t_stride(t);

    // A16Only (all T >= 1, 0-bit width-invariant across workspace and SLM convenience routes)
    if (workspace != nullptr) {
        auto scope = workspace->scope();
        const std::size_t xrm_bytes = align_up_size(
            static_cast<std::size_t>(k_pad64) * static_cast<std::size_t>(ts) * sizeof(bf16), 256);
        auto* x_rm = static_cast<bf16*>(workspace->alloc_bytes(xrm_bytes, 256).data);
        launch_transpose_x_bf16(q, x_ptr, x_rm, k, k_pad64, t, ts);
        if (t <= 16) {
            launch_q8_g32_w8a16_xmx<64, 16, 8, 1>(q, w_codes, w_scales, x_rm, out_ptr, n, k,
                                                  padded_k, t, ts);
        } else if (t <= 128) {
            launch_q8_g32_w8a16_xmx<64, 64, 4, 4>(q, w_codes, w_scales, x_rm, out_ptr, n, k,
                                                  padded_k, t, ts);
        } else {
            launch_q8_g32_w8a16_xmx<32, 256, 2, 8>(q, w_codes, w_scales, x_rm, out_ptr, n, k,
                                                   padded_k, t, ts);
        }
        return;
    }

    if (t <= 16) {
        launch_q8_g32_w8a16_slm<64, 16, 4, 1>(q, w_codes, w_scales, x_ptr, out_ptr, n, k, padded_k,
                                              t);
    } else {
        launch_q8_g32_w8a16_slm<64, 64, 4, 4>(q, w_codes, w_scales, x_ptr, out_ptr, n, k, padded_k,
                                              t);
    }
}

} // namespace

std::size_t q8_g32_workspace_bytes(int n, int k, LinearPolicy policy, int min_tokens,
                                   int max_tokens) {
    if (n <= 0 || k <= 0 || min_tokens <= 0 || max_tokens < min_tokens ||
        !valid_linear_policy(policy)) {
        throw std::invalid_argument("Q8_G32_FP16 linear workspace: invalid arguments");
    }
    const int logical_groups = (k + 31) / 32;
    const int k_pad32        = logical_groups * 32;
    if (allows_a8(policy)) {
        std::size_t peak = 0;
        if (min_tokens <= 16 || max_tokens > kMaxScratchTokens) {
            const int t_sk     = std::min(max_tokens, 16);
            const int split_k  = select_esimd_split_k(n, k, 32);
            const int k_stride = small_t_k_stride(k);
            const int t_sc     = small_t_scale_stride(t_sk);
            const int n_pad16  = align_up_int(n, 16);
            std::size_t esimd_small =
                align_up_size(static_cast<std::size_t>(t_sk) * static_cast<std::size_t>(k_stride),
                              256) +
                align_up_size(static_cast<std::size_t>(logical_groups) *
                                  static_cast<std::size_t>(t_sc) * sizeof(float),
                              256) +
                256;
            if (split_k > 1) {
                esimd_small += align_up_size(static_cast<std::size_t>(split_k) *
                                                 static_cast<std::size_t>(t_sk) *
                                                 static_cast<std::size_t>(n_pad16) * sizeof(float),
                                             256);
            }
            const std::size_t sycl_small =
                align_up_size(static_cast<std::size_t>(k_pad32) * 64u, 256) +
                align_up_size(static_cast<std::size_t>(logical_groups) * 64u * sizeof(float), 256) +
                256;
            peak = std::max(esimd_small, sycl_small);
        }
        if (max_tokens > 16) {
            const int capped_t = std::min(max_tokens, kMaxScratchTokens);
            const int ts       = padded_t_stride(capped_t);
            const int k_stride = small_t_k_stride(k);
            const std::size_t i8_req = std::max(
                align_up_size(static_cast<std::size_t>(k_pad32) * static_cast<std::size_t>(ts), 256),
                align_up_size(static_cast<std::size_t>(capped_t) * static_cast<std::size_t>(k_stride),
                              256));
            const std::size_t req_large =
                i8_req +
                align_up_size(static_cast<std::size_t>(logical_groups) *
                                  static_cast<std::size_t>(ts) * sizeof(float),
                              256) +
                256;
            peak = std::max(peak, req_large);
        }
        return peak;
    }
    const int capped_t = std::min(max_tokens, kMaxScratchTokens);
    const int ts       = padded_t_stride(capped_t);
    const int k_pad64  = align_up_int(k, 64);
    return align_up_size(
               static_cast<std::size_t>(k_pad64) * static_cast<std::size_t>(ts) * sizeof(bf16), 256) +
           256;
}

void q8_g32_dispatch_fused_swiglu(const Tensor& gate_up, const Weight& w, Tensor& out,
                                  MemoryArena& workspace, CudaExecutionView execution) {
    validate_q8_g32_weight_core(w, out, "Q8_G32_FP16 packed_swiglu_linear");
    sycl::queue& q       = sycl_detail::queue_from(execution);
    const auto* w_codes  = static_cast<const std::int8_t*>(w.qdata);
    const auto* w_scales = static_cast<const sycl::half*>(w.scales);
    const auto* gu_base  = static_cast<const std::uint16_t*>(gate_up.data);
    auto* out_base       = static_cast<std::uint16_t*>(out.data);
    run_q8_a8_chunk<true>(q, w_codes, w_scales, gu_base, out_base, w.n, w.k, w.padded_shape[1],
                          out.ne[1], &workspace);
}

void q8_g32_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                     MemoryArena* workspace, CudaExecutionView execution) {
    validate_q8_g32_weight(w, x, out);
    sycl::queue& q       = sycl_detail::queue_from(execution);
    const auto* w_codes  = static_cast<const std::int8_t*>(w.qdata);
    const auto* w_scales = static_cast<const sycl::half*>(w.scales);
    const auto* x_base   = static_cast<const std::uint16_t*>(x.data);
    auto* out_base       = static_cast<std::uint16_t*>(out.data);
    const int n          = w.n;
    const int k          = w.k;
    const int padded_k   = w.padded_shape[1];
    const int total_t    = x.ne[1];

    if (total_t <= kMaxScratchTokens) {
        run_q8_chunk(q, w_codes, w_scales, x_base, out_base, n, k, padded_k, total_t, policy,
                     workspace);
        return;
    }
    for (int col = 0; col < total_t;) {
        const int chunk = next_token_chunk(total_t - col, kMaxScratchTokens);
        run_q8_chunk(q, w_codes, w_scales,
                     x_base + static_cast<std::size_t>(col) * static_cast<std::size_t>(k),
                     out_base + static_cast<std::size_t>(col) * static_cast<std::size_t>(n), n, k,
                     padded_k, chunk, policy, workspace);
        col += chunk;
    }
}

} // namespace ninfer::ops::arc_b70_linear
