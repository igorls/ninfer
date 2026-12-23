#include "ops/linear/arc_b70/common.h"

#include "ops/common/host/operands.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::arc_b70_linear {
namespace {

struct ArcB70Nvfp4DpasGemvKernel;

template <int Bm, int Bn, int SgM, int SgN>
struct ArcB70Nvfp4SlmXmxGemmKernel;

template <int Bm, int Bn, int SgM, int SgN>
struct ArcB70Mxfp8SlmXmxGemmKernel;

inline sycl::uint4 dequant_mxfp8_u2_to_bf16x8_u4(sycl::uint2 words, float scale) noexcept {
    const std::uint32_t w0 = words.x();
    const std::uint32_t w1 = words.y();
    const float v0         = decode_e4m3fn_f32(static_cast<std::uint8_t>(w0 & 0xffu)) * scale;
    const float v1         = decode_e4m3fn_f32(static_cast<std::uint8_t>((w0 >> 8) & 0xffu)) * scale;
    const float v2         = decode_e4m3fn_f32(static_cast<std::uint8_t>((w0 >> 16) & 0xffu)) * scale;
    const float v3         = decode_e4m3fn_f32(static_cast<std::uint8_t>((w0 >> 24) & 0xffu)) * scale;
    const float v4         = decode_e4m3fn_f32(static_cast<std::uint8_t>(w1 & 0xffu)) * scale;
    const float v5         = decode_e4m3fn_f32(static_cast<std::uint8_t>((w1 >> 8) & 0xffu)) * scale;
    const float v6         = decode_e4m3fn_f32(static_cast<std::uint8_t>((w1 >> 16) & 0xffu)) * scale;
    const float v7         = decode_e4m3fn_f32(static_cast<std::uint8_t>((w1 >> 24) & 0xffu)) * scale;
    return sycl::uint4(pack_rne_bf16x2(v0, v1), pack_rne_bf16x2(v2, v3), pack_rne_bf16x2(v4, v5),
                       pack_rne_bf16x2(v6, v7));
}

// ---------------------------------------------------------------------------
// 1. NVFP4_MUL DPAS-GEMV (T <= 16, zero workspace, 0-bit identical with SLM XMX GEMM)
// ---------------------------------------------------------------------------
void launch_nvfp4_dpas_gemv(sycl::queue& q, const std::uint8_t* w_codes,
                            const std::uint8_t* w_scales, float weight_scale,
                            const std::uint16_t* x, std::uint16_t* out, int n, int k, int t) {
    static constexpr int kSgsPerWg  = 4;
    static constexpr int kWgThreads = kSgsPerWg * kSubGroupSize; // 64
    static constexpr int kRowsPerWg = kSgsPerWg * 8;             // 32
    static constexpr int kBk        = 64;
    static constexpr int kBn        = 16;
    static constexpr int kBkVec     = kBk / 8;                   // 8 uint4s per 64 BF16s
    const std::size_t num_wgs       = static_cast<std::size_t>(n / kRowsPerWg);
    const int k_tiles               = k / kBk;

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::uint4, 1> b_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * kBn * kBkVec)}, cgh);
        sycl::local_accessor<sycl::uint4, 1> a_slm(
            sycl::range<1>{static_cast<std::size_t>(kSgsPerWg * 8 * kBkVec)}, cgh);
        sycl::local_accessor<float, 1> c_slm(
            sycl::range<1>{static_cast<std::size_t>(kSgsPerWg * 8 * kBn)}, cgh);

        cgh.parallel_for<ArcB70Nvfp4DpasGemvKernel>(
            sycl::nd_range<1>{num_wgs * static_cast<std::size_t>(kWgThreads),
                              static_cast<std::size_t>(kWgThreads)},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto wg          = it.get_group();
                auto sg          = it.get_sub_group();
                const int tid    = static_cast<int>(it.get_local_linear_id());
                const int sg_id  = tid >> 4;
                const int lane   = tid & 15;
                const int wg_row = static_cast<int>(it.get_group_linear_id()) * kRowsPerWg;
                const int sg_row = wg_row + sg_id * 8;

                auto b_base_ptr = local_u4_as_bf16_ptr(b_slm);
                auto a_sg_ptr   = local_u4_as_bf16_ptr(a_slm) + sg_id * (8 * kBk);
                auto c_sg_ptr   = c_slm.get_multi_ptr<sycl::access::decorated::no>() +
                                  sg_id * (8 * kBn);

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

                const int local_r = lane >> 1;
                const int half    = lane & 1;
                const int my_row  = sg_row + local_r;
                const std::size_t my_code_row =
                    static_cast<std::size_t>(my_row) * static_cast<std::size_t>(k / 2);

                load_b_tile(0, 0);
                sycl::group_barrier(wg);

                for (int kt = 0; kt < k_tiles; ++kt) {
                    const int cur = kt & 1;
                    const int nxt = cur ^ 1;
                    const int k0  = kt * kBk;

                    const auto c4 = *reinterpret_cast<const sycl::uint4*>(
                        w_codes + my_code_row + static_cast<std::size_t>(k0 / 2) +
                        static_cast<std::size_t>(half * 16));
                    std::uint32_t sw = 0u;
                    if (half == 0) {
                        sw = *reinterpret_cast<const std::uint32_t*>(
                            w_scales + nvfp4_scale_byte_offset(my_row, k0 / 16, k));
                    }
                    sw = sycl::select_from_group(sg, sw, static_cast<std::uint32_t>(lane & ~1));
                    const float s0 = decode_e4m3fn_f32(
                        static_cast<std::uint8_t>((sw >> (half ? 16 : 0)) & 0xffu));
                    const float s1 = decode_e4m3fn_f32(
                        static_cast<std::uint8_t>((sw >> (half ? 24 : 8)) & 0xffu));

                    const std::size_t a_voff = static_cast<std::size_t>(
                        sg_id * (8 * kBkVec) + local_r * kBkVec + half * 4);
                    a_slm[a_voff + 0] = dequant_e2m1_u32_to_bf16x8_u4(c4.x(), s0);
                    a_slm[a_voff + 1] = dequant_e2m1_u32_to_bf16x8_u4(c4.y(), s0);
                    a_slm[a_voff + 2] = dequant_e2m1_u32_to_bf16x8_u4(c4.z(), s1);
                    a_slm[a_voff + 3] = dequant_e2m1_u32_to_bf16x8_u4(c4.w(), s1);
                    sycl::group_barrier(sg);

                    if (kt + 1 < k_tiles) { load_b_tile(kt + 1, nxt); }

                    auto b_cur_ptr = b_base_ptr + cur * (kBn * kBk);
#pragma unroll
                    for (int kk = 0; kk < kBk; kk += 16) {
                        sycl_matrix::joint_matrix_load(sg, sub_a, a_sg_ptr + kk, kBk);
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
                const std::size_t c_off = static_cast<std::size_t>(sg_id * (8 * kBn) + m_out * kBn);
                for (int col = t_start; col < t; col += 2) {
                    out[static_cast<std::size_t>(col) * static_cast<std::size_t>(n) +
                        static_cast<std::size_t>(out_row)] =
                        f32_to_bf16_bits(c_slm[c_off + static_cast<std::size_t>(col)] *
                                         weight_scale);
                }
            });
    });
}

// ---------------------------------------------------------------------------
// 2. NVFP4_MUL Double-Buffered SLM Dequant -> BF16 XMX GEMM (T > 16, zero workspace)
// ---------------------------------------------------------------------------
template <int Bm, int Bn, int SgM, int SgN>
void launch_nvfp4_slm_xmx_gemm(sycl::queue& q, const std::uint8_t* w_codes,
                               const std::uint8_t* w_scales, float weight_scale,
                               const std::uint16_t* x, std::uint16_t* out, int n, int k, int t) {
    static constexpr int kBk           = 64;
    static constexpr int kBkVec        = kBk / 8;
    static constexpr int kNumSgs       = SgM * SgN;
    static constexpr int kWgThreads    = kNumSgs * kSubGroupSize;
    static constexpr int kMt           = (Bm / SgM) / 8;
    static constexpr int kNt           = (Bn / SgN) / 16;
    static constexpr int kATasks       = Bm * 2;
    static constexpr int kATasksPerThr = kATasks / kWgThreads;
    static constexpr int kBTasks       = Bn * kBkVec;
    static constexpr int kBTasksPerThr = kBTasks / kWgThreads;
    static_assert(kATasks % kWgThreads == 0 && kBTasks % kWgThreads == 0);

    const std::size_t grid_m = static_cast<std::size_t>(n / Bm);
    const std::size_t grid_n = static_cast<std::size_t>((t + Bn - 1) / Bn);
    const int k_tiles        = k / kBk;

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::uint4, 1> a_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * Bm * kBkVec)}, cgh);
        sycl::local_accessor<sycl::uint4, 1> b_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * Bn * kBkVec)}, cgh);

        cgh.parallel_for<ArcB70Nvfp4SlmXmxGemmKernel<Bm, Bn, SgM, SgN>>(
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

                auto a_base_ptr = local_u4_as_bf16_ptr(a_slm);
                auto b_base_ptr = local_u4_as_bf16_ptr(b_slm);

                struct PrefetchA {
                    sycl::uint4 c4;
                    std::uint32_t sw;
                    int local_r;
                    int half;
                };
                struct PrefetchB {
                    sycl::uint4 v;
                    int task;
                };

                const auto fetch_a = [&](int kt, PrefetchA (&buf)[kATasksPerThr]) {
                    const int k0 = kt * kBk;
#pragma unroll
                    for (int idx = 0; idx < kATasksPerThr; ++idx) {
                        const int task    = tid + idx * kWgThreads;
                        const int local_r = task >> 1;
                        const int half    = task & 1;
                        const int row     = m0 + local_r;
                        buf[idx].local_r  = local_r;
                        buf[idx].half     = half;
                        buf[idx].c4       = *reinterpret_cast<const sycl::uint4*>(
                            w_codes + static_cast<std::size_t>(row) * static_cast<std::size_t>(k / 2) +
                            static_cast<std::size_t>(k0 / 2 + half * 16));
                        buf[idx].sw = *reinterpret_cast<const std::uint32_t*>(
                            w_scales + nvfp4_scale_byte_offset(row, k0 / 16, k));
                    }
                };

                const auto store_a = [&](int slot, const PrefetchA (&buf)[kATasksPerThr]) {
                    const std::size_t a_vbase = static_cast<std::size_t>(slot * (Bm * kBkVec));
#pragma unroll
                    for (int idx = 0; idx < kATasksPerThr; ++idx) {
                        const int half = buf[idx].half;
                        const float s0 = decode_e4m3fn_f32(
                            static_cast<std::uint8_t>((buf[idx].sw >> (half ? 16 : 0)) & 0xffu));
                        const float s1 = decode_e4m3fn_f32(
                            static_cast<std::uint8_t>((buf[idx].sw >> (half ? 24 : 8)) & 0xffu));
                        const std::size_t dst_voff =
                            a_vbase + static_cast<std::size_t>(buf[idx].local_r * kBkVec + half * 4);
                        a_slm[dst_voff + 0] = dequant_e2m1_u32_to_bf16x8_u4(buf[idx].c4.x(), s0);
                        a_slm[dst_voff + 1] = dequant_e2m1_u32_to_bf16x8_u4(buf[idx].c4.y(), s0);
                        a_slm[dst_voff + 2] = dequant_e2m1_u32_to_bf16x8_u4(buf[idx].c4.z(), s1);
                        a_slm[dst_voff + 3] = dequant_e2m1_u32_to_bf16x8_u4(buf[idx].c4.w(), s1);
                    }
                };

                const auto fetch_b = [&](int kt, PrefetchB (&buf)[kBTasksPerThr]) {
                    const int k0 = kt * kBk;
#pragma unroll
                    for (int idx = 0; idx < kBTasksPerThr; ++idx) {
                        const int task      = tid + idx * kWgThreads;
                        const int col_local = task >> 3;
                        const int kvec      = task & 7;
                        const int col_g     = n0 + col_local;
                        buf[idx].task       = task;
                        if (col_g < t) {
                            buf[idx].v = *reinterpret_cast<const sycl::uint4*>(
                                x + static_cast<std::size_t>(col_g) * static_cast<std::size_t>(k) +
                                static_cast<std::size_t>(k0 + kvec * 8));
                        } else {
                            buf[idx].v = sycl::uint4(0u);
                        }
                    }
                };

                const auto store_b = [&](int slot, const PrefetchB (&buf)[kBTasksPerThr]) {
                    const std::size_t b_vbase = static_cast<std::size_t>(slot * (Bn * kBkVec));
#pragma unroll
                    for (int idx = 0; idx < kBTasksPerThr; ++idx) {
                        b_slm[b_vbase + static_cast<std::size_t>(buf[idx].task)] = buf[idx].v;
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

                {
                    PrefetchA pa[kATasksPerThr];
                    PrefetchB pb[kBTasksPerThr];
                    fetch_a(0, pa);
                    fetch_b(0, pb);
                    store_a(0, pa);
                    store_b(0, pb);
                }
                sycl::group_barrier(wg);

                for (int kt = 0; kt < k_tiles; ++kt) {
                    const int cur = kt & 1;
                    const int nxt = cur ^ 1;
                    PrefetchA pa_next[kATasksPerThr];
                    PrefetchB pb_next[kBTasksPerThr];

                    if (kt + 1 < k_tiles) { fetch_a(kt + 1, pa_next); }
                    auto a_cur = a_base_ptr + cur * (Bm * kBk);
                    auto b_cur = b_base_ptr + cur * (Bn * kBk);
#pragma unroll
                    for (int kk = 0; kk < 32; kk += 16) {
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

                    if (kt + 1 < k_tiles) {
                        fetch_b(kt + 1, pb_next);
                        store_a(nxt, pa_next);
                    }
#pragma unroll
                    for (int kk = 32; kk < 64; kk += 16) {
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

                    if (kt + 1 < k_tiles) {
                        store_b(nxt, pb_next);
                        sycl::group_barrier(wg);
                    }
                }

                store_bf16_acc_tile_scaled(sg, c00, out, n, t, m0 + sg_m0, n0 + sg_n0, lane,
                                           weight_scale);
                if constexpr (kNt > 1) {
                    store_bf16_acc_tile_scaled(sg, c01, out, n, t, m0 + sg_m0, n0 + sg_n0 + 16,
                                               lane, weight_scale);
                }
                if constexpr (kMt > 1) {
                    store_bf16_acc_tile_scaled(sg, c10, out, n, t, m0 + sg_m0 + 8, n0 + sg_n0, lane,
                                               weight_scale);
                }
                if constexpr (kMt > 1 && kNt > 1) {
                    store_bf16_acc_tile_scaled(sg, c11, out, n, t, m0 + sg_m0 + 8, n0 + sg_n0 + 16,
                                               lane, weight_scale);
                }
            });
    });
}

// ---------------------------------------------------------------------------
// 3. MXFP8 (RowGroupScale G=32, E4M3FN + UE8M0) SLM Dequant -> BF16 XMX GEMM
//    Zero workspace, 0-bit col-0 invariant across ALL T >= 1, handles ANY N > 0, K % 32 == 0.
// ---------------------------------------------------------------------------
template <int Bm, int Bn, int SgM, int SgN>
void launch_mxfp8_slm_xmx_gemm(sycl::queue& q, const std::uint8_t* w_codes,
                               const std::uint8_t* w_scales, const std::uint16_t* x,
                               std::uint16_t* out, int n, int k, int t) {
    static constexpr int kBk        = 64;
    static constexpr int kBkVec     = kBk / 8; // 8 uint4s per 64 BF16s
    static constexpr int kNumSgs    = SgM * SgN;
    static constexpr int kWgThreads = kNumSgs * kSubGroupSize;
    static constexpr int kMt        = (Bm / SgM) / 8;
    static constexpr int kNt        = (Bn / SgN) / 16;
    const std::size_t grid_m        = static_cast<std::size_t>((n + Bm - 1) / Bm);
    const std::size_t grid_n        = static_cast<std::size_t>((t + Bn - 1) / Bn);
    const int k_groups              = k / 32;
    const int k_tiles               = (k + kBk - 1) / kBk;

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::uint4, 1> a_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * Bm * kBkVec)}, cgh);
        sycl::local_accessor<sycl::uint4, 1> b_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * Bn * kBkVec)}, cgh);

        cgh.parallel_for<ArcB70Mxfp8SlmXmxGemmKernel<Bm, Bn, SgM, SgN>>(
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

                auto a_base_ptr = local_u4_as_bf16_ptr(a_slm);
                auto b_base_ptr = local_u4_as_bf16_ptr(b_slm);

                const auto load_slot = [&](int kt, int slot) {
                    const std::size_t a_vbase = static_cast<std::size_t>(slot * (Bm * kBkVec));
                    for (int task = tid; task < Bm * kBkVec; task += kWgThreads) {
                        const int local_r = task >> 3;
                        const int widx    = task & 7;
                        const int row     = m0 + local_r;
                        const int g32     = kt * 2 + (widx >> 2);
                        if (row < n && g32 < k_groups) {
                            const auto raw2 = *reinterpret_cast<const sycl::uint2*>(
                                w_codes +
                                static_cast<std::size_t>(row) * static_cast<std::size_t>(k) +
                                static_cast<std::size_t>(kt * kBk + widx * 8));
                            const float sc = decode_ue8m0_f32(
                                w_scales[static_cast<std::size_t>(row) *
                                             static_cast<std::size_t>(k_groups) +
                                         static_cast<std::size_t>(g32)]);
                            a_slm[a_vbase + static_cast<std::size_t>(task)] =
                                dequant_mxfp8_u2_to_bf16x8_u4(raw2, sc);
                        } else {
                            a_slm[a_vbase + static_cast<std::size_t>(task)] = sycl::uint4(0u);
                        }
                    }

                    const std::size_t b_vbase = static_cast<std::size_t>(slot * (Bn * kBkVec));
                    const int k0              = kt * kBk;
                    for (int task = tid; task < Bn * kBkVec; task += kWgThreads) {
                        const int col_local = task >> 3;
                        const int kvec      = task & 7;
                        const int col_g     = n0 + col_local;
                        const int kk        = k0 + kvec * 8;
                        if (col_g < t && kk < k) {
                            b_slm[b_vbase + static_cast<std::size_t>(task)] =
                                *reinterpret_cast<const sycl::uint4*>(
                                    x + static_cast<std::size_t>(col_g) * static_cast<std::size_t>(k) +
                                    static_cast<std::size_t>(kk));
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

                load_slot(0, 0);
                sycl::group_barrier(wg);

                for (int kt = 0; kt < k_tiles; ++kt) {
                    const int cur = kt & 1;
                    const int nxt = cur ^ 1;
                    if (kt + 1 < k_tiles) { load_slot(kt + 1, nxt); }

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

} // namespace

std::size_t nvfp4_mul_workspace_bytes(int n, int k, LinearPolicy policy, int min_tokens,
                                      int max_tokens) {
    if (n <= 0 || k <= 0 || (n % 128) != 0 || (k % 64) != 0 || min_tokens <= 0 ||
        max_tokens < min_tokens || !valid_linear_policy(policy)) {
        throw std::invalid_argument("NVFP4_MUL linear workspace: invalid arguments");
    }
    return 0;
}

void nvfp4_mul_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                        MemoryArena* workspace, CudaExecutionView execution) {
    (void)policy;
    (void)workspace;
    namespace op        = common::operand;
    constexpr auto name = "NVFP4_MUL linear";
    (void)common::validate_nvfp4_mul_weight(w, name);
    const auto out_range = op::range(out, name);
    op::disjoint(out_range, op::range(x, name), name);
    op::disjoint(out_range, op::range(w.payload, w.payload_bytes, name), name);

    sycl::queue& q       = sycl_detail::queue_from(execution);
    const auto* w_codes  = static_cast<const std::uint8_t*>(w.qdata);
    const auto* w_scales = static_cast<const std::uint8_t*>(w.scales);
    const auto* x_ptr    = static_cast<const std::uint16_t*>(x.data);
    auto* out_ptr        = static_cast<std::uint16_t*>(out.data);
    const int n          = w.n;
    const int k          = w.k;
    const int t          = x.ne[1];

    if (t <= 16) {
        launch_nvfp4_dpas_gemv(q, w_codes, w_scales, w.weight_scale, x_ptr, out_ptr, n, k, t);
    } else {
        launch_nvfp4_slm_xmx_gemm<64, 64, 4, 2>(q, w_codes, w_scales, w.weight_scale, x_ptr,
                                                out_ptr, n, k, t);
    }
}

std::size_t mxfp8_workspace_bytes(int n, int k, LinearPolicy policy, int min_tokens,
                                  int max_tokens) {
    if (n <= 0 || k <= 0 || (k % 32) != 0 || min_tokens <= 0 || max_tokens < min_tokens ||
        !valid_linear_policy(policy)) {
        throw std::invalid_argument("MXFP8 linear workspace: invalid arguments");
    }
    return 0;
}

void mxfp8_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                    MemoryArena* workspace, CudaExecutionView execution) {
    (void)policy;
    (void)workspace;
    namespace op        = common::operand;
    constexpr auto name = "MXFP8 linear";
    (void)common::validate_mxfp8_weight(w, name);
    const auto out_range = op::range(out, name);
    op::disjoint(out_range, op::range(x, name), name);
    op::disjoint(out_range, op::range(w.payload, w.payload_bytes, name), name);

    sycl::queue& q       = sycl_detail::queue_from(execution);
    const auto* w_codes  = static_cast<const std::uint8_t*>(w.qdata);
    const auto* w_scales = static_cast<const std::uint8_t*>(w.scales);
    const auto* x_ptr    = static_cast<const std::uint16_t*>(x.data);
    auto* out_ptr        = static_cast<std::uint16_t*>(out.data);
    const int n          = w.n;
    const int k          = w.k;
    const int t          = x.ne[1];

    if (t <= 16) {
        launch_mxfp8_slm_xmx_gemm<64, 16, 4, 1>(q, w_codes, w_scales, x_ptr, out_ptr, n, k, t);
    } else {
        launch_mxfp8_slm_xmx_gemm<64, 64, 4, 4>(q, w_codes, w_scales, x_ptr, out_ptr, n, k, t);
    }
}

} // namespace ninfer::ops::arc_b70_linear
