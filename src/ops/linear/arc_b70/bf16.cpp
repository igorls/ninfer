#include "ops/linear/arc_b70/common.h"

#include "ops/common/host/operands.h"
#include "ops/linear/common/operands.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::arc_b70_linear {
namespace {

struct ArcB70Bf16DpasGemvKernel;

template <int Bm, int Bn, int SgM, int SgN>
struct ArcB70Bf16DirectXmxGemmKernel;

template <int Bm, int Bn, int SgM, int SgN>
struct ArcB70Bf16SlmXmxGemmKernel;

// ---------------------------------------------------------------------------
// 1. DPAS GEMV (T in [1, 16], zero workspace, requires n % 32 == 0 && k % 64 == 0)
// ---------------------------------------------------------------------------
void launch_bf16_dpas_gemv(sycl::queue& q, const bf16* w, const std::uint16_t* x,
                           std::uint16_t* out, int n, int k, int t) {
    static constexpr int kSgsPerWg  = 4;
    static constexpr int kWgThreads = kSgsPerWg * kSubGroupSize; // 64
    static constexpr int kRowsPerWg = kSgsPerWg * 8;             // 32
    static constexpr int kBk        = 64;
    static constexpr int kBn        = 16;
    static constexpr int kBkVec     = kBk / 8;                   // 8 uint4s per 64 BF16s
    const std::size_t num_wgs       = static_cast<std::size_t>(n / kRowsPerWg);
    const int k_tiles               = k / kBk;
    bf16* w_nc                      = const_cast<bf16*>(w);

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::uint4, 1> b_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * kBn * kBkVec)}, cgh);
        sycl::local_accessor<float, 1> c_slm(
            sycl::range<1>{static_cast<std::size_t>(kSgsPerWg * 8 * kBn)}, cgh);

        cgh.parallel_for<ArcB70Bf16DpasGemvKernel>(
            sycl::nd_range<1>{num_wgs * static_cast<std::size_t>(kWgThreads),
                              static_cast<std::size_t>(kWgThreads)},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto wg          = it.get_group();
                auto sg          = it.get_sub_group();
                const int tid    = static_cast<int>(it.get_local_linear_id());
                const int sg_id  = tid >> 4;
                const int lane   = tid & 15;
                const int sg_row =
                    static_cast<int>(it.get_group_linear_id()) * kRowsPerWg + sg_id * 8;

                auto w_gptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                       sycl::access::decorated::no>(w_nc);
                auto b_base_ptr = local_u4_as_bf16_ptr(b_slm);
                auto c_sg_ptr   = c_slm.get_multi_ptr<sycl::access::decorated::no>() + sg_id * 128;

                const auto load_b_tile = [&](int kt, int slot) {
                    const int k0             = kt * kBk;
                    const std::size_t b_base = static_cast<std::size_t>(slot * (kBn * kBkVec));
                    for (int task = tid; task < kBn * kBkVec; task += kWgThreads) {
                        const int col  = task >> 3;
                        const int kvec = task & 7;
                        if (col < t) {
                            b_slm[b_base + static_cast<std::size_t>(task)] =
                                *reinterpret_cast<const sycl::uint4*>(
                                    x + static_cast<std::size_t>(col) * static_cast<std::size_t>(k) +
                                    static_cast<std::size_t>(k0 + kvec * 8));
                        } else {
                            b_slm[b_base + static_cast<std::size_t>(task)] = sycl::uint4(0u);
                        }
                    }
                };

                sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::a, 8, 16,
                                          sycl_matrix::layout::row_major>
                    sub_a;
                sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::b, 16, 16,
                                          sycl_matrix::layout::col_major>
                    sub_b;
                sycl_matrix::joint_matrix<sycl::sub_group, float, sycl_matrix::use::accumulator, 8,
                                          16>
                    sub_c;
                sycl_matrix::joint_matrix_fill(sg, sub_c, 0.0f);

                load_b_tile(0, 0);
                sycl::group_barrier(wg);

                const std::size_t sg_row_elem =
                    static_cast<std::size_t>(sg_row) * static_cast<std::size_t>(k);
                const std::size_t stride_k = static_cast<std::size_t>(k);

                for (int kt = 0; kt < k_tiles; ++kt) {
                    const int cur        = kt & 1;
                    const int nxt        = cur ^ 1;
                    const std::size_t k0 = static_cast<std::size_t>(kt * kBk);

                    if (kt + 1 < k_tiles) { load_b_tile(kt + 1, nxt); }

                    auto b_cur_ptr = b_base_ptr + cur * (kBn * kBk);
#pragma unroll
                    for (int kk = 0; kk < kBk; kk += 16) {
                        sycl_matrix::joint_matrix_load(
                            sg, sub_a, w_gptr + sg_row_elem + k0 + static_cast<std::size_t>(kk),
                            stride_k);
                        sycl_matrix::joint_matrix_load(sg, sub_b, b_cur_ptr + kk, kBk);
                        sycl_matrix::joint_matrix_mad(sg, sub_c, sub_a, sub_b, sub_c);
                    }

                    if (kt + 1 < k_tiles) { sycl::group_barrier(wg); }
                }

                sycl_matrix::joint_matrix_store(sg, sub_c, c_sg_ptr, kBn,
                                                sycl_matrix::layout::row_major);
                sycl::group_barrier(sg);

                const int m_out         = lane & 7;
                const int t_start       = lane >> 3;
                const int out_row       = sg_row + m_out;
                const std::size_t c_off = static_cast<std::size_t>(sg_id * 128 + m_out * kBn);
                for (int col = t_start; col < t; col += 2) {
                    out[static_cast<std::size_t>(col) * static_cast<std::size_t>(n) +
                        static_cast<std::size_t>(out_row)] =
                        f32_to_bf16_bits(c_slm[c_off + static_cast<std::size_t>(col)]);
                }
            });
    });
}

// ---------------------------------------------------------------------------
// 3. Direct-Global BF16 XMX GEMM (T >= 17, 67.5+ TFLOPS, requires n % 8 == 0 && k % 16 == 0)
// ---------------------------------------------------------------------------
template <int Bm, int Bn, int SgM, int SgN>
void launch_bf16_direct_xmx_gemm(sycl::queue& q, const bf16* w, const bf16* x_rm,
                                 std::uint16_t* out, int n, int k, int t, int t_stride) {
    static constexpr int kNumSgs    = SgM * SgN;
    static constexpr int kWgThreads = kNumSgs * kSubGroupSize;
    static constexpr int kMt        = (Bm / SgM) / 8;
    static constexpr int kNt        = (Bn / SgN) / 16;
    const std::size_t grid_m        = static_cast<std::size_t>((n + Bm - 1) / Bm);
    const std::size_t grid_n        = static_cast<std::size_t>((t + Bn - 1) / Bn);
    bf16* w_nc                      = const_cast<bf16*>(w);
    bf16* x_nc                      = const_cast<bf16*>(x_rm);

    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<ArcB70Bf16DirectXmxGemmKernel<Bm, Bn, SgM, SgN>>(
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

                static_assert(kMt >= 1 && kMt <= 4 && kNt >= 1 && kNt <= 2);
                using MatA = sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::a,
                                                       8, 16, sycl_matrix::layout::row_major>;
                using MatB = sycl_matrix::joint_matrix<sycl::sub_group, bf16, sycl_matrix::use::b,
                                                       16, 16, sycl_matrix::layout::row_major>;
                using MatC = sycl_matrix::joint_matrix<sycl::sub_group, float,
                                                       sycl_matrix::use::accumulator, 8, 16>;

                MatC c00, c01, c10, c11, c20, c21, c30, c31;
                sycl_matrix::joint_matrix_fill(sg, c00, 0.0f);
                if constexpr (kNt > 1) sycl_matrix::joint_matrix_fill(sg, c01, 0.0f);
                if constexpr (kMt > 1) sycl_matrix::joint_matrix_fill(sg, c10, 0.0f);
                if constexpr (kMt > 1 && kNt > 1) sycl_matrix::joint_matrix_fill(sg, c11, 0.0f);
                if constexpr (kMt > 2) sycl_matrix::joint_matrix_fill(sg, c20, 0.0f);
                if constexpr (kMt > 2 && kNt > 1) sycl_matrix::joint_matrix_fill(sg, c21, 0.0f);
                if constexpr (kMt > 3) sycl_matrix::joint_matrix_fill(sg, c30, 0.0f);
                if constexpr (kMt > 3 && kNt > 1) sycl_matrix::joint_matrix_fill(sg, c31, 0.0f);

                const int r0 = m0;
                const int r1 = std::min(m0 + 8, n - 8);
                const int r2 = std::min(m0 + 16, n - 8);
                const int r3 = std::min(m0 + 24, n - 8);

                for (int kk = 0; kk < k; kk += 16) {
                    MatA a0, a1, a2, a3;
                    MatB b0, b1;
                    sycl_matrix::joint_matrix_load(
                        sg, a0,
                        a_ptr + static_cast<std::size_t>(r0) * static_cast<std::size_t>(k) +
                            static_cast<std::size_t>(kk),
                        static_cast<std::size_t>(k));
                    if constexpr (kMt > 1) {
                        sycl_matrix::joint_matrix_load(
                            sg, a1,
                            a_ptr + static_cast<std::size_t>(r1) * static_cast<std::size_t>(k) +
                                static_cast<std::size_t>(kk),
                            static_cast<std::size_t>(k));
                    }
                    if constexpr (kMt > 2) {
                        sycl_matrix::joint_matrix_load(
                            sg, a2,
                            a_ptr + static_cast<std::size_t>(r2) * static_cast<std::size_t>(k) +
                                static_cast<std::size_t>(kk),
                            static_cast<std::size_t>(k));
                    }
                    if constexpr (kMt > 3) {
                        sycl_matrix::joint_matrix_load(
                            sg, a3,
                            a_ptr + static_cast<std::size_t>(r3) * static_cast<std::size_t>(k) +
                                static_cast<std::size_t>(kk),
                            static_cast<std::size_t>(k));
                    }
                    sycl_matrix::joint_matrix_load(
                        sg, b0,
                        b_ptr +
                            static_cast<std::size_t>(kk) * static_cast<std::size_t>(t_stride) +
                            static_cast<std::size_t>(n0),
                        static_cast<std::size_t>(t_stride));
                    if constexpr (kNt > 1) {
                        sycl_matrix::joint_matrix_load(
                            sg, b1,
                            b_ptr +
                                static_cast<std::size_t>(kk) * static_cast<std::size_t>(t_stride) +
                                static_cast<std::size_t>(n0 + 16),
                            static_cast<std::size_t>(t_stride));
                    }
                    sycl_matrix::joint_matrix_mad(sg, c00, a0, b0, c00);
                    if constexpr (kNt > 1) sycl_matrix::joint_matrix_mad(sg, c01, a0, b1, c01);
                    if constexpr (kMt > 1) {
                        sycl_matrix::joint_matrix_mad(sg, c10, a1, b0, c10);
                        if constexpr (kNt > 1) sycl_matrix::joint_matrix_mad(sg, c11, a1, b1, c11);
                    }
                    if constexpr (kMt > 2) {
                        sycl_matrix::joint_matrix_mad(sg, c20, a2, b0, c20);
                        if constexpr (kNt > 1) sycl_matrix::joint_matrix_mad(sg, c21, a2, b1, c21);
                    }
                    if constexpr (kMt > 3) {
                        sycl_matrix::joint_matrix_mad(sg, c30, a3, b0, c30);
                        if constexpr (kNt > 1) sycl_matrix::joint_matrix_mad(sg, c31, a3, b1, c31);
                    }
                }

                store_bf16_acc_tile(sg, c00, out, n, t, m0, n0, lane);
                if constexpr (kNt > 1) store_bf16_acc_tile(sg, c01, out, n, t, m0, n0 + 16, lane);
                if constexpr (kMt > 1) store_bf16_acc_tile(sg, c10, out, n, t, m0 + 8, n0, lane);
                if constexpr (kMt > 1 && kNt > 1) {
                    store_bf16_acc_tile(sg, c11, out, n, t, m0 + 8, n0 + 16, lane);
                }
                if constexpr (kMt > 2) store_bf16_acc_tile(sg, c20, out, n, t, m0 + 16, n0, lane);
                if constexpr (kMt > 2 && kNt > 1) {
                    store_bf16_acc_tile(sg, c21, out, n, t, m0 + 16, n0 + 16, lane);
                }
                if constexpr (kMt > 3) store_bf16_acc_tile(sg, c30, out, n, t, m0 + 24, n0, lane);
                if constexpr (kMt > 3 && kNt > 1) {
                    store_bf16_acc_tile(sg, c31, out, n, t, m0 + 24, n0 + 16, lane);
                }
            });
    });
}

// ---------------------------------------------------------------------------
// 4. General Double-Buffered SLM BF16 XMX GEMM (zero workspace, handles ANY N, K, T)
//    Used for Vision patch [1536, 1176] (K % 16 == 8), odd N/K, and 4-arg no-workspace calls.
// ---------------------------------------------------------------------------
template <int Bm, int Bn, int SgM, int SgN>
void launch_bf16_slm_xmx_gemm(sycl::queue& q, const bf16* w, const std::uint16_t* x,
                              std::uint16_t* out, int n, int k, int t) {
    static constexpr int kBk           = 64;
    static constexpr int kBkVec        = kBk / 8;
    static constexpr int kNumSgs       = SgM * SgN;
    static constexpr int kWgThreads    = kNumSgs * kSubGroupSize;
    static constexpr int kMt           = (Bm / SgM) / 8;
    static constexpr int kNt           = (Bn / SgN) / 16;
    static constexpr int kATasks       = Bm * kBkVec;
    static constexpr int kATasksPerThr = kATasks / kWgThreads;
    static constexpr int kBTasks       = Bn * kBkVec;
    static constexpr int kBTasksPerThr = kBTasks / kWgThreads;
    static_assert(kATasks % kWgThreads == 0 && kBTasks % kWgThreads == 0);

    const std::size_t grid_m = static_cast<std::size_t>((n + Bm - 1) / Bm);
    const std::size_t grid_n = static_cast<std::size_t>((t + Bn - 1) / Bn);
    const int k_tiles        = (k + kBk - 1) / kBk;
    const auto* w_bits       = reinterpret_cast<const std::uint16_t*>(w);

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::uint4, 1> a_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * Bm * kBkVec)}, cgh);
        sycl::local_accessor<sycl::uint4, 1> b_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * Bn * kBkVec)}, cgh);

        cgh.parallel_for<ArcB70Bf16SlmXmxGemmKernel<Bm, Bn, SgM, SgN>>(
            sycl::nd_range<2>{
                sycl::range<2>{grid_m * static_cast<std::size_t>(kWgThreads), grid_n},
                sycl::range<2>{static_cast<std::size_t>(kWgThreads), std::size_t{1}}},
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                auto wg         = it.get_group();
                auto sg         = it.get_sub_group();
                const int tid   = static_cast<int>(it.get_local_id(0));
                const int sg_id = tid >> 4;
                const int lane  = tid & 15;
                const int sg_m  = sg_id / SgN;
                const int sg_n  = sg_id % SgN;
                const int m0    = static_cast<int>(it.get_group(0)) * Bm;
                const int n0    = static_cast<int>(it.get_group(1)) * Bn;
                const int sg_m0 = sg_m * (kMt * 8);
                const int sg_n0 = sg_n * (kNt * 16);

                auto a_base_ptr      = local_u4_as_bf16_ptr(a_slm);
                auto b_base_ptr      = local_u4_as_bf16_ptr(b_slm);
                const bool k_align8  = (k & 7) == 0;

                const auto load_vec8 = [&](const std::uint16_t* src, std::size_t base_off, int kk) {
                    if (k_align8 && kk + 8 <= k) {
                        return *reinterpret_cast<const sycl::uint4*>(src + base_off +
                                                                     static_cast<std::size_t>(kk));
                    }
                    std::uint16_t tmp[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        tmp[j] = (kk + j < k) ? src[base_off + static_cast<std::size_t>(kk + j)] : 0u;
                    }
                    return sycl::uint4(
                        static_cast<std::uint32_t>(tmp[0]) | (static_cast<std::uint32_t>(tmp[1]) << 16),
                        static_cast<std::uint32_t>(tmp[2]) | (static_cast<std::uint32_t>(tmp[3]) << 16),
                        static_cast<std::uint32_t>(tmp[4]) | (static_cast<std::uint32_t>(tmp[5]) << 16),
                        static_cast<std::uint32_t>(tmp[6]) | (static_cast<std::uint32_t>(tmp[7]) << 16));
                };

                const auto load_a = [&](int kt, int slot) {
                    const int k0              = kt * kBk;
                    const std::size_t a_vbase = static_cast<std::size_t>(slot * (Bm * kBkVec));
#pragma unroll
                    for (int idx = 0; idx < kATasksPerThr; ++idx) {
                        const int task    = tid + idx * kWgThreads;
                        const int local_r = task >> 3;
                        const int kvec    = task & 7;
                        const int row     = m0 + local_r;
                        if (row < n) {
                            a_slm[a_vbase + static_cast<std::size_t>(task)] =
                                load_vec8(w_bits,
                                          static_cast<std::size_t>(row) * static_cast<std::size_t>(k),
                                          k0 + kvec * 8);
                        } else {
                            a_slm[a_vbase + static_cast<std::size_t>(task)] = sycl::uint4(0u);
                        }
                    }
                };

                const auto load_b = [&](int kt, int slot) {
                    const int k0              = kt * kBk;
                    const std::size_t b_vbase = static_cast<std::size_t>(slot * (Bn * kBkVec));
#pragma unroll
                    for (int idx = 0; idx < kBTasksPerThr; ++idx) {
                        const int task      = tid + idx * kWgThreads;
                        const int col_local = task >> 3;
                        const int kvec      = task & 7;
                        const int col_g     = n0 + col_local;
                        if (col_g < t) {
                            b_slm[b_vbase + static_cast<std::size_t>(task)] =
                                load_vec8(x,
                                          static_cast<std::size_t>(col_g) * static_cast<std::size_t>(k),
                                          k0 + kvec * 8);
                        } else {
                            b_slm[b_vbase + static_cast<std::size_t>(task)] = sycl::uint4(0u);
                        }
                    }
                };

                static_assert(kMt >= 1 && kMt <= 2 && kNt >= 1 && kNt <= 2);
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

                load_a(0, 0);
                load_b(0, 0);
                sycl::group_barrier(wg);

                for (int kt = 0; kt < k_tiles; ++kt) {
                    const int cur = kt & 1;
                    const int nxt = cur ^ 1;
                    if (kt + 1 < k_tiles) {
                        load_a(kt + 1, nxt);
                        load_b(kt + 1, nxt);
                    }

                    auto a_cur = a_base_ptr + cur * (Bm * kBk);
                    auto b_cur = b_base_ptr + cur * (Bn * kBk);
#pragma unroll
                    for (int kk = 0; kk < kBk; kk += 16) {
                        MatA a0, a1;
                        MatB b0, b1;
                        sycl_matrix::joint_matrix_load(sg, a0, a_cur + sg_m0 * kBk + kk, kBk);
                        if constexpr (kMt > 1) {
                            sycl_matrix::joint_matrix_load(sg, a1, a_cur + (sg_m0 + 8) * kBk + kk,
                                                           kBk);
                        }
                        sycl_matrix::joint_matrix_load(sg, b0, b_cur + sg_n0 * kBk + kk, kBk);
                        sycl_matrix::joint_matrix_mad(sg, c00, a0, b0, c00);
                        if constexpr (kMt > 1) sycl_matrix::joint_matrix_mad(sg, c10, a1, b0, c10);
                        if constexpr (kNt > 1) {
                            sycl_matrix::joint_matrix_load(sg, b1, b_cur + (sg_n0 + 16) * kBk + kk,
                                                           kBk);
                            sycl_matrix::joint_matrix_mad(sg, c01, a0, b1, c01);
                            if constexpr (kMt > 1) {
                                sycl_matrix::joint_matrix_mad(sg, c11, a1, b1, c11);
                            }
                        }
                    }

                    if (kt + 1 < k_tiles) { sycl::group_barrier(wg); }
                }

                store_bf16_acc_tile(sg, c00, out, n, t, m0 + sg_m0, n0 + sg_n0, lane);
                if constexpr (kNt > 1) {
                    store_bf16_acc_tile(sg, c01, out, n, t, m0 + sg_m0, n0 + sg_n0 + 16, lane);
                }
                if constexpr (kMt > 1) {
                    store_bf16_acc_tile(sg, c10, out, n, t, m0 + sg_m0 + 8, n0 + sg_n0, lane);
                }
                if constexpr (kMt > 1 && kNt > 1) {
                    store_bf16_acc_tile(sg, c11, out, n, t, m0 + sg_m0 + 8, n0 + sg_n0 + 16, lane);
                }
            });
    });
}

void run_bf16_chunk(sycl::queue& q, const bf16* w_ptr, const std::uint16_t* x_ptr,
                    std::uint16_t* out_ptr, int n, int k, int t, MemoryArena* workspace) {
    if (t <= 16) {
        if ((n % 32) == 0 && (k % 64) == 0) {
            launch_bf16_dpas_gemv(q, w_ptr, x_ptr, out_ptr, n, k, t);
        } else {
            launch_bf16_slm_xmx_gemm<64, 16, 4, 1>(q, w_ptr, x_ptr, out_ptr, n, k, t);
        }
        return;
    }

    if (workspace != nullptr && (n % 8) == 0 && (k % 16) == 0) {
        auto scope  = workspace->scope();
        const int ts = padded_t_stride(t);
        const std::size_t xrm_bytes =
            align_up_size(static_cast<std::size_t>(k) * static_cast<std::size_t>(ts) * sizeof(bf16),
                          256);
        auto* x_rm = static_cast<bf16*>(workspace->alloc_bytes(xrm_bytes, 256).data);
        launch_transpose_x_bf16(q, x_ptr, x_rm, k, k, t, ts);
        if (n < 128) {
            launch_bf16_direct_xmx_gemm<64, 64, 4, 4>(q, w_ptr, x_rm, out_ptr, n, k, t, ts);
        } else if (t <= 64) {
            launch_bf16_direct_xmx_gemm<128, 64, 4, 4>(q, w_ptr, x_rm, out_ptr, n, k, t, ts);
        } else {
            launch_bf16_direct_xmx_gemm<128, 128, 4, 4>(q, w_ptr, x_rm, out_ptr, n, k, t, ts);
        }
        return;
    }

    launch_bf16_slm_xmx_gemm<64, 64, 4, 2>(q, w_ptr, x_ptr, out_ptr, n, k, t);
}

} // namespace

std::size_t bf16_workspace_bytes(int n, int k, LinearPolicy policy, int min_tokens,
                                 int max_tokens) {
    if (n <= 0 || k <= 0 || min_tokens <= 0 || max_tokens < min_tokens ||
        !valid_linear_policy(policy)) {
        throw std::invalid_argument("BF16 linear workspace: invalid arguments");
    }
    if (max_tokens <= 16 || (n % 8) != 0 || (k % 16) != 0) return 0;
    const int capped_t = std::min(max_tokens, kMaxScratchTokens);
    const int ts       = padded_t_stride(capped_t);
    return align_up_size(static_cast<std::size_t>(k) * static_cast<std::size_t>(ts) * sizeof(bf16),
                         256) +
           256;
}

void bf16_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                   MemoryArena* workspace, CudaExecutionView execution) {
    (void)policy;
    detail::validate_bf16_projection(x, w, {&out, 1}, nullptr, execution, "BF16 linear");
    sycl::queue& q      = sycl_detail::queue_from(execution);
    const auto* w_ptr   = static_cast<const bf16*>(w.qdata);
    const auto* x_base  = static_cast<const std::uint16_t*>(x.data);
    auto* out_base      = static_cast<std::uint16_t*>(out.data);
    const int n         = w.n;
    const int k         = w.k;
    const int total_t   = x.ne[1];

    if (total_t <= kMaxScratchTokens) {
        run_bf16_chunk(q, w_ptr, x_base, out_base, n, k, total_t, workspace);
        return;
    }
    for (int col = 0; col < total_t;) {
        const int chunk = next_token_chunk(total_t - col, kMaxScratchTokens);
        run_bf16_chunk(q, w_ptr,
                       x_base + static_cast<std::size_t>(col) * static_cast<std::size_t>(k),
                       out_base + static_cast<std::size_t>(col) * static_cast<std::size_t>(n), n, k,
                       chunk, workspace);
        col += chunk;
    }
}

} // namespace ninfer::ops::arc_b70_linear
