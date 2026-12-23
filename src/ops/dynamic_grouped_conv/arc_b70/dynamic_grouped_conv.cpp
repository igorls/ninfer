#include "ninfer/ops/dynamic_grouped_conv.h"

#include "core/device.h"
#include "core/layout.h"
#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

using bf16 = sycl::ext::oneapi::bfloat16;
namespace sycl_matrix = sycl::ext::oneapi::experimental::matrix;
namespace esimd       = sycl::ext::intel::esimd;
namespace esimd_xmx   = sycl::ext::intel::esimd::xmx;
namespace esimd_lsc   = sycl::ext::intel::experimental::esimd;

constexpr int kSubGroupSize = 16;
constexpr int kGroupWidth   = 16;
constexpr int kTaps         = 2;
constexpr int kSides        = 2;
constexpr const char* kPrepareOp = "rmsnorm_dynamic_grouped_conv_prepare";
constexpr const char* kFinishOp  = "dynamic_grouped_conv_finish_add";

inline float bf16_bits_to_f32(std::uint16_t bits) noexcept {
    return sycl::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

inline std::uint16_t f32_to_bf16_bits(float value) noexcept {
    const std::uint32_t u = sycl::bit_cast<std::uint32_t>(value);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<std::uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline void unpack_u4_bf16(sycl::uint4 packed, float (&out)[8]) noexcept {
    const std::uint32_t w[4] = {packed.x(), packed.y(), packed.z(), packed.w()};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i]     = bf16_bits_to_f32(static_cast<std::uint16_t>(w[i] & 0xffffu));
        out[2 * i + 1] = bf16_bits_to_f32(static_cast<std::uint16_t>(w[i] >> 16));
    }
}

inline sycl::uint4 pack_u4_bf16(const float (&vals)[8]) noexcept {
    std::uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t lo = f32_to_bf16_bits(vals[2 * i]);
        const std::uint32_t hi = f32_to_bf16_bits(vals[2 * i + 1]);
        w[i]                   = lo | (hi << 16);
    }
    return sycl::uint4(w[0], w[1], w[2], w[3]);
}

void validate_interval(int min_width, int max_width, int min_batch, int max_batch, const char* op) {
    if (min_width < 2 || max_width > 16 || min_width > max_width || min_batch < 1 ||
        min_batch > max_batch ||
        static_cast<std::int64_t>(max_width) * max_batch > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(std::string(op) + ": invalid W/B interval");
    }
}

void validate_hidden(int hidden) {
    if (hidden != 2048 && hidden != 4096 && hidden != 5120 && hidden != 6656) {
        throw std::invalid_argument("dynamic grouped conv prepare: unsupported hidden size");
    }
}

void require_tensor16(const Tensor& tensor, DType dtype, std::int32_t d0, std::int32_t d1,
                      std::int32_t d2, std::int32_t d3, const char* op, const char* label,
                      Device device) {
    common::operand::device(tensor.device, device, op, label);
    if (tensor.dtype != dtype || tensor.ne[0] != d0 || tensor.ne[1] != d1 || tensor.ne[2] != d2 ||
        tensor.ne[3] != d3 || !tensor.is_contiguous() ||
        !common::operand::aligned(tensor.data, 16)) {
        throw std::invalid_argument(std::string(op) + ": invalid " + label);
    }
}

int select_k_splits(int columns) noexcept {
    if (columns <= 16) return 8;
    if (columns <= 32) return 4;
    if (columns <= 64) return 2;
    return 1;
}

struct PrepareWorkspace {
    Tensor normalized;
    Tensor inverse;
    Tensor coeffs;
    int k_splits = 1;
};

template <class Arena>
PrepareWorkspace allocate_prepare_workspace(Arena& arena, int hidden, int width, int batch) {
    const int columns    = width * batch;
    const int coeff_rows = 4 * (hidden / kGroupWidth);
    const int k_splits   = select_k_splits(columns);
    return {
        arena.alloc(DType::BF16, {hidden, columns}, 256),
        arena.alloc(DType::FP32, {columns}, 256),
        arena.alloc(DType::FP32, {coeff_rows, columns, k_splits}, 256),
        k_splits,
    };
}

template <int Hidden>
struct ConvPrepareRmsNormKernel;

template <int Hidden, int SgsPerWg>
struct ConvPrepareProjXmxKernel;

template <int Hidden>
struct ConvPrepareProjEsimdKernel;

template <int Hidden>
struct ConvPrepareApplyKernel;

struct ConvFinishAddKernel;

template <int Hidden>
void launch_prepare_rmsnorm(const Tensor& residual, const Tensor& norm_weight, float eps,
                            Tensor& normalized, Tensor& inverse, int columns, sycl::queue& q) {
    static constexpr int kWgThreads = 256;
    static constexpr int kSgs       = kWgThreads / kSubGroupSize;
    static constexpr int kVectors   = Hidden / 8;
    static constexpr int kMaxIters  = (kVectors + kWgThreads - 1) / kWgThreads;

    const auto* res_p = static_cast<const sycl::uint4*>(residual.data);
    const auto* w_p   = static_cast<const sycl::uint4*>(norm_weight.data);
    auto* norm_p      = static_cast<sycl::uint4*>(normalized.data);
    auto* inv_p       = static_cast<float*>(inverse.data);

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> sg_sums(sycl::range<1>{kSgs}, cgh);

        cgh.parallel_for<ConvPrepareRmsNormKernel<Hidden>>(
            sycl::nd_range<1>{static_cast<std::size_t>(columns) * kWgThreads, kWgThreads},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                auto wg          = it.get_group();
                auto sg          = it.get_sub_group();
                const int col    = static_cast<int>(it.get_group_linear_id());
                const int tid    = static_cast<int>(it.get_local_linear_id());
                const int sg_id  = tid >> 4;
                const int lane   = tid & 15;

                const sycl::uint4* row_in = res_p + static_cast<std::size_t>(col) * kVectors;
                sycl::uint4* row_out      = norm_p + static_cast<std::size_t>(col) * kVectors;

                sycl::uint4 x_raw[kMaxIters];
                sycl::uint4 w_raw[kMaxIters];
                float local_sum = 0.0f;
#pragma unroll
                for (int iter = 0; iter < kMaxIters; ++iter) {
                    const int vec = tid + iter * kWgThreads;
                    if (vec < kVectors) {
                        const sycl::uint4 xv = row_in[vec];
                        const sycl::uint4 wv = w_p[vec];
                        x_raw[iter]          = xv;
                        w_raw[iter]          = wv;
                        float xf[8];
                        unpack_u4_bf16(xv, xf);
#pragma unroll
                        for (int j = 0; j < 8; ++j) { local_sum = sycl::fma(xf[j], xf[j], local_sum); }
                    }
                }

                const float sg_sum = sycl::reduce_over_group(sg, local_sum, sycl::plus<float>());
                if (lane == 0) { sg_sums[sg_id] = sg_sum; }
                sycl::group_barrier(wg);

                const float total = sycl::reduce_over_group(sg, sg_sums[lane], sycl::plus<float>());
                const float inv =
                    sycl::rsqrt(total * (1.0f / static_cast<float>(Hidden)) + eps);
                if (tid == 0) { inv_p[col] = inv; }

#pragma unroll
                for (int iter = 0; iter < kMaxIters; ++iter) {
                    const int vec = tid + iter * kWgThreads;
                    if (vec < kVectors) {
                        float xf[8], wf[8], yf[8];
                        unpack_u4_bf16(x_raw[iter], xf);
                        unpack_u4_bf16(w_raw[iter], wf);
#pragma unroll
                        for (int j = 0; j < 8; ++j) { yf[j] = xf[j] * inv * wf[j]; }
                        row_out[vec] = pack_u4_bf16(yf);
                    }
                }
            });
    });
}

template <int Hidden, int SgsPerWg>
void launch_prepare_proj_xmx(const Tensor& normalized, const Weight& weight, Tensor& coeffs,
                             int columns, int k_splits, sycl::queue& q) {
    static constexpr int kCoeffRows = 4 * (Hidden / kGroupWidth);
    static constexpr int kRowsPerWg = SgsPerWg * 8;
    static constexpr int kWgThreads = SgsPerWg * kSubGroupSize;
    static constexpr int kBk        = 64;
    static constexpr int kBkVec     = kBk / 8;
    static constexpr int kBn        = 16;
    static constexpr int kTotalKTiles = Hidden / kBk;
    static_assert(kCoeffRows % kRowsPerWg == 0);
    static_assert(Hidden % kBk == 0);
    static_assert(kTotalKTiles % 8 == 0);

    const int row_wgs        = kCoeffRows / kRowsPerWg;
    const int col_wgs        = (columns + kBn - 1) / kBn;
    const int tiles_per_split = kTotalKTiles / k_splits;

    const auto* w_ptr = static_cast<const bf16*>(weight.qdata);
    const auto* x_ptr = static_cast<const std::uint16_t*>(normalized.data);
    auto* c_ptr       = static_cast<float*>(coeffs.data);

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::uint4, 1> b_slm(
            sycl::range<1>{static_cast<std::size_t>(2 * kBn * kBkVec)}, cgh);
        sycl::local_accessor<float, 1> c_slm(
            sycl::range<1>{static_cast<std::size_t>(SgsPerWg * 8 * kBn)}, cgh);

        cgh.parallel_for<ConvPrepareProjXmxKernel<Hidden, SgsPerWg>>(
            sycl::nd_range<3>{
                sycl::range<3>{static_cast<std::size_t>(col_wgs),
                               static_cast<std::size_t>(k_splits),
                               static_cast<std::size_t>(row_wgs) * kWgThreads},
                sycl::range<3>{1, 1, static_cast<std::size_t>(kWgThreads)}},
            [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                auto wg          = it.get_group();
                auto sg          = it.get_sub_group();
                const int col_wg = static_cast<int>(it.get_group(0));
                const int sp     = static_cast<int>(it.get_group(1));
                const int row_wg = static_cast<int>(it.get_group(2));
                const int tid    = static_cast<int>(it.get_local_id(2));
                const int sg_id  = tid >> 4;
                const int lane   = tid & 15;

                const int col_base   = col_wg * kBn;
                const int sg_row     = row_wg * kRowsPerWg + sg_id * 8;
                const int kt_begin   = sp * tiles_per_split;
                const int kt_end     = kt_begin + tiles_per_split;

                auto w_gptr = sycl::address_space_cast<
                    sycl::access::address_space::global_space,
                    sycl::access::decorated::no>(w_ptr);
                auto b_base_ptr = sycl::address_space_cast<
                    sycl::access::address_space::local_space,
                    sycl::access::decorated::no>(
                    reinterpret_cast<bf16*>(
                        b_slm.template get_multi_ptr<sycl::access::decorated::no>().get()));
                auto c_sg_ptr =
                    c_slm.template get_multi_ptr<sycl::access::decorated::no>() + sg_id * 128;

                const auto load_b_tile = [&](int kt, int slot) {
                    const int k0             = kt * kBk;
                    const std::size_t b_base = static_cast<std::size_t>(slot * (kBn * kBkVec));
                    for (int task = tid; task < kBn * kBkVec; task += kWgThreads) {
                        const int col  = task >> 3;
                        const int kvec = task & 7;
                        const int gcol = col_base + col;
                        if (gcol < columns) {
                            b_slm[b_base + static_cast<std::size_t>(task)] =
                                *reinterpret_cast<const sycl::uint4*>(
                                    x_ptr + static_cast<std::size_t>(gcol) * Hidden +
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

                load_b_tile(kt_begin, 0);
                sycl::group_barrier(wg);

                const std::size_t sg_row_elem = static_cast<std::size_t>(sg_row) * Hidden;
                for (int kt = kt_begin; kt < kt_end; ++kt) {
                    const int cur        = (kt - kt_begin) & 1;
                    const int nxt        = cur ^ 1;
                    const std::size_t k0 = static_cast<std::size_t>(kt * kBk);

                    if (kt + 1 < kt_end) { load_b_tile(kt + 1, nxt); }

                    auto b_cur_ptr = b_base_ptr + cur * (kBn * kBk);
#pragma unroll
                    for (int kk = 0; kk < kBk; kk += 16) {
                        sycl_matrix::joint_matrix_load(
                            sg, sub_a, w_gptr + sg_row_elem + k0 + static_cast<std::size_t>(kk),
                            static_cast<std::size_t>(Hidden));
                        sycl_matrix::joint_matrix_load(sg, sub_b, b_cur_ptr + kk, kBk);
                        sycl_matrix::joint_matrix_mad(sg, sub_c, sub_a, sub_b, sub_c);
                    }

                    if (kt + 1 < kt_end) { sycl::group_barrier(wg); }
                }

                sycl_matrix::joint_matrix_store(sg, sub_c, c_sg_ptr, kBn,
                                                sycl_matrix::layout::row_major);
                sycl::group_barrier(sg);

                const int m_out         = lane & 7;
                const int t_start       = lane >> 3;
                const int out_row       = sg_row + m_out;
                const int valid_cols    = sycl::min(kBn, columns - col_base);
                const std::size_t c_off = static_cast<std::size_t>(sg_id * 128 + m_out * kBn);
                const std::size_t sp_base =
                    static_cast<std::size_t>(sp) * static_cast<std::size_t>(columns) * kCoeffRows;
                for (int col = t_start; col < valid_cols; col += 2) {
                    c_ptr[sp_base + static_cast<std::size_t>(col_base + col) * kCoeffRows +
                          static_cast<std::size_t>(out_row)] =
                        c_slm[c_off + static_cast<std::size_t>(col)];
                }
            });
    });
}

template <int Hidden>
void launch_prepare_apply(const Tensor& residual, const Tensor& norm_weight, const Tensor& inverse,
                          const Tensor& base_kernel, const Tensor& coeffs, Tensor& prepared,
                          Tensor& finish_delta, int width, int batch, int k_splits, sycl::queue& q) {
    static constexpr int kGroups    = Hidden / kGroupWidth;
    static constexpr int kCoeffRows = 4 * kGroups;
    static constexpr int kSgsPerWg  = 8; // 52 WGs at H=6656 B=1 -> full 32-core occupancy
    static constexpr int kWgThreads = kSgsPerWg * kSubGroupSize; // 128
    static_assert(kGroups % kSgsPerWg == 0);

    const int columns = width * batch;
    const std::size_t split_stride =
        static_cast<std::size_t>(columns) * static_cast<std::size_t>(kCoeffRows);
    const std::size_t total_groups =
        static_cast<std::size_t>(kGroups) * static_cast<std::size_t>(batch);

    const auto* res_p   = static_cast<const std::uint16_t*>(residual.data);
    const auto* nw_p    = static_cast<const std::uint16_t*>(norm_weight.data);
    const auto* inv_p   = static_cast<const float*>(inverse.data);
    const auto* base_p  = static_cast<const std::uint16_t*>(base_kernel.data);
    const auto* coeff_p = static_cast<const float*>(coeffs.data);
    auto* prep_p        = static_cast<std::uint16_t*>(prepared.data);
    auto* fin_p         = static_cast<std::uint16_t*>(finish_delta.data);

    // Exact SG16 match: 1 sub-group (16 lanes) owns 1 group of 16 channels across pos = 0..W-1.
    // Lanes 0..3 reduce d0, d1, df0, df1 across k_splits in parallel & broadcast via subgroup shuffle.
    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<ConvPrepareApplyKernel<Hidden>>(
            sycl::nd_range<1>{total_groups * kSubGroupSize, kWgThreads},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                auto sg                 = it.get_sub_group();
                const std::size_t gid   = it.get_global_linear_id();
                const std::size_t sg_id = gid >> 4;
                const int lane          = static_cast<int>(gid & 15u);

                const int b     = static_cast<int>(sg_id / kGroups);
                const int group = static_cast<int>(sg_id - static_cast<std::size_t>(b) * kGroups);
                const int h     = group * kGroupWidth + lane;

                const float gain  = bf16_bits_to_f32(nw_p[h]);
                const float base0 = bf16_bits_to_f32(base_p[h]);
                const float base1 = bf16_bits_to_f32(base_p[Hidden + h]);

                float prev_n = 0.0f;
                for (int pos = 0; pos < width; ++pos) {
                    const std::size_t col = static_cast<std::size_t>(b) * width + pos;
                    const std::size_t idx = col * Hidden + h;
                    const float inv       = inv_p[col];
                    const float curr_n    = bf16_bits_to_f32(res_p[idx]) * inv * gain;

                    const std::size_t cbase = col * kCoeffRows + group;
                    float coeff_sum         = 0.0f;
                    if (lane < 4) {
                        const std::size_t c_lane = cbase + static_cast<std::size_t>(lane) * kGroups;
                        for (int sp = 0; sp < k_splits; ++sp) {
                            coeff_sum += coeff_p[static_cast<std::size_t>(sp) * split_stride + c_lane];
                        }
                        if (lane >= 2) {
                            fin_p[(col * 2 + (lane - 2)) * kGroups + group] =
                                f32_to_bf16_bits(coeff_sum);
                        }
                    }
                    const float d0 = sycl::select_from_group(sg, coeff_sum, 0);
                    const float d1 = sycl::select_from_group(sg, coeff_sum, 1);

                    float val = (base0 + d0) * curr_n;
                    if (pos > 0) { val = sycl::fma(base1 + d1, prev_n, val); }
                    prep_p[idx] = f32_to_bf16_bits(val);
                    prev_n      = curr_n;
                }
            });
    });
}

// High-bandwidth Xe2 ESIMD 256B-burst linear block_load + dpas<8,4> BF16 XMX projection
// (0 SLM, 0 barriers, 0 spills):
// - 1 ESIMD HW thread computes M=4 W rows (dpas<8,4>) x 16 cols; 8 threads/WG = 32 rows/WG.
// - Live state = acc (4 GRF) + w_a[8] (16 GRF) + x (8 GRF) -> ~36 GRFs (128-GRF mode, max occupancy!).
// - Linear block_load<uint32_t, 64> fetches 256B contiguous (128 BF16s = 4 consecutive cache lines!)
//   per DRAM row with HALF the concurrent DRAM row streams per thread -> maximizes GDDR6 row-buffer BW!
template <int Hidden>
void launch_prepare_proj_esimd(const Tensor& normalized, const Weight& weight, Tensor& coeffs,
                               int columns, int k_splits, sycl::queue& q) {
    static constexpr int kCoeffRows              = 4 * (Hidden / kGroupWidth);
    static constexpr int kRowsPerThr             = 4;
    static constexpr int kWgThreads              = 8;
    static constexpr int kRowsPerWg              = kWgThreads * kRowsPerThr; // 32
    static constexpr int kBk                     = 64;
    static constexpr int kBn                     = 16;
    static constexpr int kTotalKTiles            = Hidden / kBk;
    static constexpr std::size_t kRowU32Stride   = static_cast<std::size_t>(Hidden >> 1);
    static constexpr std::uint32_t kWidthBytesM1 = static_cast<std::uint32_t>(Hidden * 2 - 1);
    static_assert(kCoeffRows % kRowsPerWg == 0);
    static_assert(Hidden % kBk == 0);
    static_assert(kTotalKTiles % 8 == 0);

    const int row_wgs         = kCoeffRows / kRowsPerWg;
    const int col_wgs         = (columns + kBn - 1) / kBn;
    const int tiles_per_split = kTotalKTiles / k_splits;

    const auto* w_ptr = reinterpret_cast<const std::uint32_t*>(weight.qdata);
    const auto* x_ptr = reinterpret_cast<const std::uint32_t*>(normalized.data);
    auto* c_ptr       = static_cast<float*>(coeffs.data);

    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<ConvPrepareProjEsimdKernel<Hidden>>(
            sycl::nd_range<3>{
                sycl::range<3>{static_cast<std::size_t>(col_wgs),
                               static_cast<std::size_t>(k_splits),
                               static_cast<std::size_t>(row_wgs) * kWgThreads},
                sycl::range<3>{1, 1, static_cast<std::size_t>(kWgThreads)}},
            [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
                constexpr auto L1H = esimd_lsc::cache_hint::cached;
                constexpr auto L2H = esimd_lsc::cache_hint::cached;

                const int col_wg     = static_cast<int>(it.get_group(0));
                const int sp         = static_cast<int>(it.get_group(1));
                const int row_wg     = static_cast<int>(it.get_group(2));
                const int tid        = static_cast<int>(it.get_local_id(2));
                const int col_base   = col_wg * kBn;
                const int thread_row = row_wg * kRowsPerWg + tid * kRowsPerThr;
                const int k_begin    = sp * tiles_per_split * kBk;
                const int k_end      = k_begin + tiles_per_split * kBk;

                esimd::simd<float, 64> acc(0.0f);

                esimd_lsc::config_2d_mem_access<std::uint32_t, 8, 16, 1> cfg_x(
                    x_ptr, kWidthBytesM1, static_cast<std::uint32_t>(columns - 1), kWidthBytesM1,
                    k_begin >> 1, col_base);

                const std::uint32_t* w_base =
                    w_ptr + static_cast<std::size_t>(thread_row) * kRowU32Stride;

                int k0 = k_begin;
                for (; k0 + 128 <= k_end; k0 += 128) {
                    const int x_u32 = k0 >> 1;
                    esimd::simd<std::uint32_t, 32> w_a[8];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        auto row64 = esimd::block_load<std::uint32_t, 64>(
                            w_base + static_cast<std::size_t>(r) * kRowU32Stride + x_u32,
                            esimd::properties{esimd::alignment<16>});
#pragma unroll
                        for (int sub = 0; sub < 8; ++sub) {
                            w_a[sub].template select<8, 1>(r * 8) =
                                row64.template select<8, 1>(sub * 8).read();
                        }
                    }
#pragma unroll
                    for (int sub = 0; sub < 8; ++sub) {
                        cfg_x.set_x(x_u32 + sub * 8);
                        auto x_t =
                            esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false, L1H, L2H>(
                                cfg_x);
                        acc = esimd_xmx::dpas<8, 4, float, float, std::uint32_t, std::uint32_t,
                                              esimd_xmx::dpas_argument_type::bf16,
                                              esimd_xmx::dpas_argument_type::bf16>(acc, x_t,
                                                                                   w_a[sub]);
                    }
                }
                if (k0 < k_end) {
                    const int x_u32 = k0 >> 1;
                    esimd::simd<std::uint32_t, 32> w_a[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        auto row32 = esimd::block_load<std::uint32_t, 32>(
                            w_base + static_cast<std::size_t>(r) * kRowU32Stride + x_u32,
                            esimd::properties{esimd::alignment<16>});
#pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            w_a[sub].template select<8, 1>(r * 8) =
                                row32.template select<8, 1>(sub * 8).read();
                        }
                    }
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        cfg_x.set_x(x_u32 + sub * 8);
                        auto x_t =
                            esimd_lsc::lsc_load_2d<std::uint32_t, 8, 16, 1, true, false, L1H, L2H>(
                                cfg_x);
                        acc = esimd_xmx::dpas<8, 4, float, float, std::uint32_t, std::uint32_t,
                                              esimd_xmx::dpas_argument_type::bf16,
                                              esimd_xmx::dpas_argument_type::bf16>(acc, x_t,
                                                                                   w_a[sub]);
                    }
                }

                const std::size_t sp_base =
                    static_cast<std::size_t>(sp) * static_cast<std::size_t>(columns) * kCoeffRows;
                auto a_2d = acc.template bit_cast_view<float, 4, 16>();
#pragma unroll
                for (int c = 0; c < 16; ++c) {
                    const int gcol = col_base + c;
                    if (gcol < columns) {
                        esimd::simd<float, 4> out_col = a_2d.column(c).read();
                        esimd::block_store<float, 4>(
                            c_ptr + sp_base + static_cast<std::size_t>(gcol) * kCoeffRows +
                                thread_row,
                            out_col, esimd::properties{esimd::alignment<16>});
                    }
                }
            });
    });
}

template <int Hidden>
void dispatch_prepare(const Tensor& residual, const Tensor& norm_weight, float eps,
                      const Tensor& base_kernel, const Weight& projection, Tensor& prepared,
                      Tensor& finish_delta, PrepareWorkspace& ws, sycl::queue& q) {
    const int width   = residual.ne[1];
    const int batch   = residual.ne[2];
    const int columns = width * batch;
    launch_prepare_rmsnorm<Hidden>(residual, norm_weight, eps, ws.normalized, ws.inverse, columns,
                                   q);
    const bool aligned64 = (((reinterpret_cast<std::uintptr_t>(projection.qdata) |
                              reinterpret_cast<std::uintptr_t>(ws.normalized.data)) &
                             63U) == 0);
    if (aligned64) {
        launch_prepare_proj_esimd<Hidden>(ws.normalized, projection, ws.coeffs, columns,
                                          ws.k_splits, q);
    } else if constexpr (Hidden == 2048) {
        launch_prepare_proj_xmx<Hidden, 2>(ws.normalized, projection, ws.coeffs, columns,
                                           ws.k_splits, q);
    } else {
        launch_prepare_proj_xmx<Hidden, 4>(ws.normalized, projection, ws.coeffs, columns,
                                           ws.k_splits, q);
    }
    launch_prepare_apply<Hidden>(residual, norm_weight, ws.inverse, base_kernel, ws.coeffs,
                                 prepared, finish_delta, width, batch, ws.k_splits, q);
}

} // namespace

std::size_t rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(
    std::int32_t hidden, std::int32_t min_width, std::int32_t max_width,
    std::int32_t min_batch_size, std::int32_t max_batch_size) {
    validate_interval(min_width, max_width, min_batch_size, max_batch_size, kPrepareOp);
    validate_hidden(hidden);
    auto probe = [&](int w, int b) {
        WorkspaceLayoutBuilder layout;
        (void)allocate_prepare_workspace(layout, hidden, w, b);
        return layout.peak_bytes(1);
    };
    std::size_t peak = probe(max_width, max_batch_size);
    // Split-K steps down at column thresholds 16, 32, 64; probe the largest feasible (w, b) at
    // or below each threshold so interval capacity matches max observed peak exactly.
    for (int limit : {16, 32, 64}) {
        for (int w = min_width; w <= max_width; ++w) {
            const int b = std::min(max_batch_size, limit / w);
            if (b >= min_batch_size) { peak = std::max(peak, probe(w, b)); }
        }
    }
    return peak;
}

void rmsnorm_dynamic_grouped_conv_prepare(const Tensor& residual, const Tensor& norm_weight,
                                          float eps, const Tensor& base_kernel,
                                          const Weight& kernel_projection_weight, Tensor& prepared,
                                          Tensor& finish_delta, MemoryArena& workspace,
                                          CudaExecutionView execution) {
    const int hidden     = residual.ne[0];
    const int width      = residual.ne[1];
    const int batch_size = residual.ne[2];
    validate_hidden(hidden);
    if (!(eps > 0.0f) || !std::isfinite(eps)) {
        throw std::invalid_argument(
            "dynamic grouped conv prepare: eps must be positive and finite");
    }
    validate_interval(width, width, batch_size, batch_size, kPrepareOp);
    const int groups     = hidden / kGroupWidth;
    const int coeff_rows = groups * kTaps * kSides;

    require_tensor16(residual, DType::BF16, hidden, width, batch_size, 1, kPrepareOp, "residual",
                     execution.device());
    require_tensor16(norm_weight, DType::BF16, hidden, 1, 1, 1, kPrepareOp, "norm_weight",
                     execution.device());
    require_tensor16(base_kernel, DType::BF16, hidden, kTaps, kSides, 1, kPrepareOp, "base_kernel",
                     execution.device());
    require_tensor16(prepared, DType::BF16, hidden, width, batch_size, 1, kPrepareOp, "prepared",
                     execution.device());
    require_tensor16(finish_delta, DType::BF16, groups, kTaps, width, batch_size, kPrepareOp,
                     "finish_delta", execution.device());
    common::operand::device(kernel_projection_weight.device, execution.device(), kPrepareOp,
                            "weight");
    common::operand::device(workspace.device(), execution.device(), kPrepareOp, "workspace");

    const std::uint64_t weight_bytes =
        static_cast<std::uint64_t>(coeff_rows) * hidden * sizeof(std::uint16_t);
    if (kernel_projection_weight.qtype != QType::BF16 ||
        kernel_projection_weight.layout != QuantLayout::Contiguous ||
        kernel_projection_weight.payload_bytes < weight_bytes ||
        kernel_projection_weight.high_plane_bytes != 0 || kernel_projection_weight.ndim != 2 ||
        kernel_projection_weight.n != coeff_rows || kernel_projection_weight.k != hidden ||
        kernel_projection_weight.shape[0] != coeff_rows ||
        kernel_projection_weight.shape[1] != hidden ||
        kernel_projection_weight.padded_shape[0] != coeff_rows ||
        kernel_projection_weight.padded_shape[1] != hidden ||
        kernel_projection_weight.qhigh != nullptr || kernel_projection_weight.scales != nullptr ||
        kernel_projection_weight.group_size != 0 || kernel_projection_weight.group != 0 ||
        !common::operand::aligned(kernel_projection_weight.qdata, 16)) {
        throw std::invalid_argument(
            "dynamic grouped conv prepare: invalid kernel_projection_weight");
    }

    const std::array<common::operand::Range, 7> ranges{{
        common::operand::range(residual.data, residual.bytes(), kPrepareOp),
        common::operand::range(norm_weight.data, norm_weight.bytes(), kPrepareOp),
        common::operand::range(base_kernel.data, base_kernel.bytes(), kPrepareOp),
        common::operand::range(kernel_projection_weight.qdata, static_cast<std::size_t>(weight_bytes),
                               kPrepareOp),
        common::operand::range(prepared.data, prepared.bytes(), kPrepareOp),
        common::operand::range(finish_delta.data, finish_delta.bytes(), kPrepareOp),
        common::operand::range(workspace.storage().data, workspace.capacity(), kPrepareOp),
    }};
    common::operand::disjoint(ranges, kPrepareOp);

    auto scope = workspace.scope();
    auto ws    = allocate_prepare_workspace(workspace, hidden, width, batch_size);
    auto& q    = sycl_detail::queue_from(execution);
    switch (hidden) {
    case 2048:
        dispatch_prepare<2048>(residual, norm_weight, eps, base_kernel, kernel_projection_weight,
                               prepared, finish_delta, ws, q);
        break;
    case 4096:
        dispatch_prepare<4096>(residual, norm_weight, eps, base_kernel, kernel_projection_weight,
                               prepared, finish_delta, ws, q);
        break;
    case 5120:
        dispatch_prepare<5120>(residual, norm_weight, eps, base_kernel, kernel_projection_weight,
                               prepared, finish_delta, ws, q);
        break;
    case 6656:
        dispatch_prepare<6656>(residual, norm_weight, eps, base_kernel, kernel_projection_weight,
                               prepared, finish_delta, ws, q);
        break;
    default:
        throw std::invalid_argument("dynamic grouped conv prepare: unsupported hidden size");
    }
}

void dynamic_grouped_conv_finish_add(const Tensor& projected, const Tensor& base_kernel,
                                     const Tensor& finish_delta, Tensor& residual,
                                     CudaExecutionView execution) {
    constexpr int kHidden    = 6656;
    constexpr int kGroups    = kHidden / kGroupWidth; // 416
    constexpr int kSgsPerWg  = 8;                     // 52 WGs at B=1 -> full 32-core occupancy
    constexpr int kWgThreads = kSgsPerWg * kSubGroupSize; // 128
    static_assert(kGroups % kSgsPerWg == 0);

    const int width = projected.ne[1];
    const int batch = projected.ne[2];
    if (width < 2 || width > 16 || batch < 1 || batch > std::numeric_limits<int>::max() / width) {
        throw std::invalid_argument("dynamic_grouped_conv_finish_add: invalid geometry");
    }
    const auto check = [&](const Tensor& x, std::initializer_list<int> shape, const char* name) {
        common::operand::tensor(x, DType::BF16, shape, 16, kFinishOp, name, execution.device());
        return common::operand::range(x, kFinishOp);
    };
    const std::array ranges{
        check(projected, {kHidden, width, batch}, "projected"),
        check(base_kernel, {kHidden, 2, 2}, "base_kernel"),
        check(finish_delta, {kGroups, 2, width, batch}, "finish_delta"),
        check(residual, {kHidden, width, batch}, "residual"),
    };
    common::operand::disjoint(ranges, kFinishOp);

    auto& q              = sycl_detail::queue_from(execution);
    const auto* proj_p   = static_cast<const std::uint16_t*>(projected.data);
    const auto* base_p   = static_cast<const std::uint16_t*>(base_kernel.data);
    const auto* delta_p  = static_cast<const std::uint16_t*>(finish_delta.data);
    auto* res_p          = static_cast<std::uint16_t*>(residual.data);

    const std::size_t total_groups =
        static_cast<std::size_t>(kGroups) * static_cast<std::size_t>(batch);

    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<ConvFinishAddKernel>(
            sycl::nd_range<1>{total_groups * kSubGroupSize, kWgThreads},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                const std::size_t gid   = it.get_global_linear_id();
                const std::size_t sg_id = gid >> 4;
                const int lane          = static_cast<int>(gid & 15u);

                const int b     = static_cast<int>(sg_id / kGroups);
                const int group = static_cast<int>(sg_id - static_cast<std::size_t>(b) * kGroups);
                const int h     = group * kGroupWidth + lane;

                const float base0 = bf16_bits_to_f32(base_p[2 * kHidden + h]);
                const float base1 = bf16_bits_to_f32(base_p[3 * kHidden + h]);

                float prev_proj = 0.0f;
                for (int pos = 0; pos < width; ++pos) {
                    const std::size_t col   = static_cast<std::size_t>(b) * width + pos;
                    const std::size_t idx   = col * kHidden + h;
                    const std::size_t dbase = col * 2 * kGroups + group;

                    const float curr_proj = bf16_bits_to_f32(proj_p[idx]);
                    const float d0        = bf16_bits_to_f32(delta_p[dbase]);
                    float value =
                        sycl::fma(base0 + d0, curr_proj, bf16_bits_to_f32(res_p[idx]));
                    if (pos > 0) {
                        const float d1 = bf16_bits_to_f32(delta_p[dbase + kGroups]);
                        value          = sycl::fma(base1 + d1, prev_proj, value);
                    }
                    res_p[idx] = f32_to_bf16_bits(value);
                    prev_proj  = curr_proj;
                }
            });
    });
}

} // namespace ninfer::ops
