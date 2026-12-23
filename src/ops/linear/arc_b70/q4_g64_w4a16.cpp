#include "ops/linear/arc_b70/common.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::arc_b70_linear {
namespace {

template <int Bm, int Bn, int SgM, int SgN>
struct ArcB70Q4G64W4A16XmxKernel;

template <int Bm, int Bn, int SgM, int SgN>
struct ArcB70Q4G64W4A16SlmKernel;

template <int Bm, int Bn, int SgM, int SgN>
void launch_q4_g64_w4a16_xmx(sycl::queue& q, const std::uint8_t* w_codes,
                             const sycl::half* w_scales, const bf16* x_rm, std::uint16_t* out,
                             int n, int k, int padded_k, int t, int t_stride) {
    static constexpr int kNumSgs      = SgM * SgN;
    static constexpr int kWgThreads   = kNumSgs * kSubGroupSize;
    static constexpr int kMt          = (Bm / SgM) / 8;
    static constexpr int kNt          = (Bn / SgN) / 16;
    static_assert(kMt >= 1 && kMt <= 2 && kNt >= 1 && kNt <= 2);
    static constexpr int kStrideBf16  = 72;
    static constexpr int kStrideVec   = 9;
    const std::size_t grid_m          = static_cast<std::size_t>((n + Bm - 1) / Bm);
    const std::size_t grid_n          = static_cast<std::size_t>((t + Bn - 1) / Bn);
    const int logical_groups          = (k + 63) / 64;
    const int k_groups_stride         = padded_k / 64;
    const std::size_t code_row_stride = static_cast<std::size_t>(padded_k / 2);
    bf16* x_nc                        = const_cast<bf16*>(x_rm);

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::uint4, 1> a_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * Bm * kStrideVec)}, cgh);
        cgh.parallel_for<ArcB70Q4G64W4A16XmxKernel<Bm, Bn, SgM, SgN>>(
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

                const auto load_a_slot = [&](int g, int slot) {
                    const std::size_t sbase = static_cast<std::size_t>(slot * Bm * kStrideVec);
                    for (int task = tid; task < Bm * 8; task += kWgThreads) {
                        const int lr   = task >> 3;
                        const int widx = task & 7;
                        const int row  = wg_m0 + lr;
                        if (row < n) {
                            const std::uint32_t raw = *reinterpret_cast<const std::uint32_t*>(
                                w_codes + static_cast<std::size_t>(row) * code_row_stride +
                                static_cast<std::size_t>(g * 32 + widx * 4));
                            const float sc = static_cast<float>(
                                w_scales[static_cast<std::size_t>(row) *
                                             static_cast<std::size_t>(k_groups_stride) +
                                         static_cast<std::size_t>(g)]);
                            a_slm[sbase + static_cast<std::size_t>(lr * kStrideVec + widx)] =
                                dequant_s4_u32_to_bf16x8_u4(raw, sc);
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

                for (int g = 0; g < logical_groups; ++g) {
                    const int cur = g & 1;
                    const int nxt = cur ^ 1;
                    if (g + 1 < logical_groups) load_a_slot(g + 1, nxt);

                    const int kk0 = g * 64;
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
                    if (g + 1 < logical_groups) sycl::group_barrier(wg);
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
void launch_q4_g64_w4a16_slm(sycl::queue& q, const std::uint8_t* w_codes,
                             const sycl::half* w_scales, const std::uint16_t* x, std::uint16_t* out,
                             int n, int k, int padded_k, int t) {
    static constexpr int kNumSgs      = SgM * SgN;
    static constexpr int kWgThreads   = kNumSgs * kSubGroupSize;
    static constexpr int kMt          = (Bm / SgM) / 8;
    static constexpr int kNt          = (Bn / SgN) / 16;
    static_assert(kMt >= 1 && kMt <= 2 && kNt >= 1 && kNt <= 2);
    static constexpr int kBk          = 64;
    static constexpr int kBkVec       = 8;
    static constexpr int kStrideBf16  = 72;
    static constexpr int kStrideVec   = 9;
    const std::size_t grid_m          = static_cast<std::size_t>((n + Bm - 1) / Bm);
    const std::size_t grid_n          = static_cast<std::size_t>((t + Bn - 1) / Bn);
    const int logical_groups          = (k + 63) / 64;
    const int k_groups_stride         = padded_k / 64;
    const std::size_t code_row_stride = static_cast<std::size_t>(padded_k / 2);

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::uint4, 1> a_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * Bm * kStrideVec)}, cgh);
        sycl::local_accessor<sycl::uint4, 1> b_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * Bn * kBkVec)}, cgh);
        cgh.parallel_for<ArcB70Q4G64W4A16SlmKernel<Bm, Bn, SgM, SgN>>(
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

                using MatA = sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::a,
                                                       8, 16, sycl_matrix::layout::row_major>;
                using MatB = sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::b,
                                                       16, 16, sycl_matrix::layout::col_major>;
                using MatC = sycl_matrix::joint_matrix<sycl::sub_group, float,
                                                       sycl_matrix::use::accumulator, 8, 16>;

                MatC c00, c01, c10, c11;
                sycl_matrix::joint_matrix_fill(sg, c00, 0.0f);
                if constexpr (kNt > 1) sycl_matrix::joint_matrix_fill(sg, c01, 0.0f);
                if constexpr (kMt > 1) sycl_matrix::joint_matrix_fill(sg, c10, 0.0f);
                if constexpr (kMt > 1 && kNt > 1) sycl_matrix::joint_matrix_fill(sg, c11, 0.0f);

                const auto load_slot = [&](int g, int slot) {
                    const std::size_t abase = static_cast<std::size_t>(slot * Bm * kStrideVec);
                    for (int task = tid; task < Bm * 8; task += kWgThreads) {
                        const int lr   = task >> 3;
                        const int widx = task & 7;
                        const int row  = wg_m0 + lr;
                        if (row < n) {
                            const std::uint32_t raw = *reinterpret_cast<const std::uint32_t*>(
                                w_codes + static_cast<std::size_t>(row) * code_row_stride +
                                static_cast<std::size_t>(g * 32 + widx * 4));
                            const float sc = static_cast<float>(
                                w_scales[static_cast<std::size_t>(row) *
                                             static_cast<std::size_t>(k_groups_stride) +
                                         static_cast<std::size_t>(g)]);
                            a_slm[abase + static_cast<std::size_t>(lr * kStrideVec + widx)] =
                                dequant_s4_u32_to_bf16x8_u4(raw, sc);
                        } else {
                            a_slm[abase + static_cast<std::size_t>(lr * kStrideVec + widx)] =
                                sycl::uint4(0u);
                        }
                    }
                    const std::size_t bbase = static_cast<std::size_t>(slot * Bn * kBkVec);
                    const int k0            = g * kBk;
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

                for (int g = 0; g < logical_groups; ++g) {
                    const int cur = g & 1;
                    const int nxt = cur ^ 1;
                    if (g + 1 < logical_groups) load_slot(g + 1, nxt);

                    auto a_cur = a_base + cur * (Bm * kStrideBf16);
                    auto b_cur = b_base + cur * (Bn * kBk);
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
                    if (g + 1 < logical_groups) sycl::group_barrier(wg);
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

} // namespace

void launch_q4_g64_w4a16_xmx_dispatch(sycl::queue& q, const std::uint8_t* w_codes,
                                      const sycl::half* w_scales, const bf16* x_rm,
                                      std::uint16_t* out, int n, int k, int padded_k, int t,
                                      int t_stride) {
    if (t <= 16) {
        launch_q4_g64_w4a16_xmx<64, 16, 8, 1>(q, w_codes, w_scales, x_rm, out, n, k, padded_k, t,
                                              t_stride);
    } else if (t <= 128) {
        launch_q4_g64_w4a16_xmx<64, 64, 4, 4>(q, w_codes, w_scales, x_rm, out, n, k, padded_k, t,
                                              t_stride);
    } else {
        launch_q4_g64_w4a16_xmx<32, 256, 2, 8>(q, w_codes, w_scales, x_rm, out, n, k, padded_k, t,
                                               t_stride);
    }
}

void launch_q4_g64_w4a16_slm_dispatch(sycl::queue& q, const std::uint8_t* w_codes,
                                      const sycl::half* w_scales, const std::uint16_t* x,
                                      std::uint16_t* out, int n, int k, int padded_k, int t) {
    if (t <= 16) {
        launch_q4_g64_w4a16_slm<64, 16, 4, 1>(q, w_codes, w_scales, x, out, n, k, padded_k, t);
    } else {
        launch_q4_g64_w4a16_slm<64, 64, 4, 4>(q, w_codes, w_scales, x, out, n, k, padded_k, t);
    }
}

} // namespace ninfer::ops::arc_b70_linear
