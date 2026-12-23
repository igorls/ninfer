#include "ninfer/ops/residual_add_rmsnorm.h"

#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/math.h"
#include "ops/normalization/arc_b70/rmsnorm_common.h"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>

namespace ninfer::ops {
namespace {

namespace nrm       = arc_b70::norm;
namespace esimd     = sycl::ext::intel::esimd;
namespace esimd_lsc = sycl::ext::intel::experimental::esimd;

template <int N>
inline SYCL_ESIMD_FUNCTION esimd::simd<float, N> esimd_bf16_to_f32_n(
    esimd::simd<std::uint16_t, N> bits) noexcept {
    esimd::simd<std::uint32_t, N> u = esimd::convert<std::uint32_t>(bits) << 16;
    return u.template bit_cast_view<float>().read();
}

template <int N>
inline SYCL_ESIMD_FUNCTION esimd::simd<std::uint16_t, N> esimd_f32_to_bf16_n(
    esimd::simd<float, N> v) noexcept {
    esimd::simd<std::uint32_t, N> u       = v.template bit_cast_view<std::uint32_t>().read();
    esimd::simd_mask<N> is_nan            = (u & 0x7fffffffu) > 0x7f800000u;
    esimd::simd<std::uint32_t, N> rounded = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    esimd::simd<std::uint32_t, N> qnan    = (u >> 16) | 0x0040u;
    rounded.merge(qnan, is_nan);
    return esimd::convert<std::uint16_t>(rounded);
}

inline SYCL_ESIMD_FUNCTION esimd::simd<std::int8_t, 32> esimd_nonfin_q32_n(
    esimd::simd<std::uint16_t, 32> w, esimd::simd_mask<32> nf,
    esimd::simd_mask<32> is_nan) noexcept {
    esimd::simd<std::int8_t, 32> q(0);
    esimd::simd_mask<32> is_inf = nf & (!is_nan);
    esimd::simd_mask<32> neg    = (w & 0x8000u) != 0u;
    q.merge(static_cast<std::int8_t>(127), is_inf & (!neg));
    q.merge(static_cast<std::int8_t>(-127), is_inf & neg);
    q.merge(static_cast<std::int8_t>(1), is_nan);
    return q;
}

inline SYCL_ESIMD_FUNCTION esimd::simd<std::int8_t, 64> esimd_quant64_n(
    esimd::simd<std::uint16_t, 32> w0, esimd::simd<std::uint16_t, 32> w1, float& sx_out) noexcept {
    esimd::simd_mask<32> nf0 = (w0 & 0x7f80u) == 0x7f80u;
    esimd::simd_mask<32> nf1 = (w1 & 0x7f80u) == 0x7f80u;
    esimd::simd<std::int8_t, 64> q_out;
    if ((nf0 | nf1).any()) {
        esimd::simd_mask<32> nan0 = nf0 & ((w0 & 0x007fu) != 0u);
        esimd::simd_mask<32> nan1 = nf1 & ((w1 & 0x007fu) != 0u);
        q_out.template select<32, 1>(0)  = esimd_nonfin_q32_n(w0, nf0, nan0);
        q_out.template select<32, 1>(32) = esimd_nonfin_q32_n(w1, nf1, nan1);
        sx_out = (nan0 | nan1).any() ? sycl::bit_cast<float>(0x7fc00000u)
                                     : sycl::bit_cast<float>(0x7f800000u);
        return q_out;
    }
    auto v0                   = esimd_bf16_to_f32_n<32>(w0);
    auto v1                   = esimd_bf16_to_f32_n<32>(w1);
    const float amax          = esimd::hmax<float>(esimd::max<float>(esimd::abs(v0), esimd::abs(v1)));
    sx_out                    = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_s         = (amax > 0.0f) ? esimd::div_ieee(127.0f, amax) : 0.0f;
    esimd::simd<float, 32> s0 = v0 * inv_s;
    esimd::simd<float, 32> s1 = v1 * inv_s;
    q_out.template select<32, 1>(0) =
        esimd::convert<std::int8_t>(esimd::clamp(esimd::rnde<float>(s0), -127.0f, 127.0f));
    q_out.template select<32, 1>(32) =
        esimd::convert<std::int8_t>(esimd::clamp(esimd::rnde<float>(s1), -127.0f, 127.0f));
    return q_out;
}

template <bool PostUnitOffset, bool NextUnitOffset>
struct ArcB70PostRmsNormResAddRmsNormQuant64K;

template <bool UnitOffset>
struct ArcB70RmsNormQuant64K;

template <bool PostUnitOffset, bool NextUnitOffset>
void launch_post_norm_quant64_6656_impl(sycl::queue& q, const std::uint16_t* res,
                                        const std::uint16_t* br, const std::uint16_t* pw,
                                        float post_eps, const std::uint16_t* nw, float next_eps,
                                        std::uint16_t* rout, std::int8_t* x_i8, float* x_scale,
                                        int cols, int k_stride, int t_scale_stride) {
    static constexpr int kD           = 6656;
    static constexpr int kWgThreads   = 26;
    static constexpr int kGPerThr     = 4;
    static constexpr std::uint32_t kP = 32u;
    static_assert(kWgThreads * kGPerThr * 64 == kD);

    q.submit([&](sycl::handler& h) {
        h.parallel_for<ArcB70PostRmsNormResAddRmsNormQuant64K<PostUnitOffset, NextUnitOffset>>(
            sycl::nd_range<1>{static_cast<std::size_t>(cols) * kWgThreads, kWgThreads},
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                esimd::slm_init<2u * kP * sizeof(float)>();
                const int col          = static_cast<int>(it.get_group(0));
                const int tid          = static_cast<int>(it.get_local_id(0));
                const std::size_t base = static_cast<std::size_t>(col) * kD;
                const std::size_t i8_b = static_cast<std::size_t>(col) * static_cast<std::size_t>(k_stride);
                const int g_base       = tid * kGPerThr;

                esimd::simd<std::uint16_t, 64> reg[kGPerThr];
                esimd::simd<float, 32> sum1_v(0.0f);
#pragma unroll
                for (int c = 0; c < kGPerThr; ++c) {
                    const int off = (g_base + c) * 64;
                    auto raw      = esimd_lsc::lsc_block_load<
                        std::uint32_t, 32, esimd_lsc::lsc_data_size::default_size,
                        esimd_lsc::cache_hint::cached, esimd_lsc::cache_hint::cached>(
                        reinterpret_cast<const std::uint32_t*>(br + base + off));
                    reg[c]  = raw.template bit_cast_view<std::uint16_t>().read();
                    auto f0 = esimd_bf16_to_f32_n<32>(reg[c].template select<32, 1>(0).read());
                    auto f1 = esimd_bf16_to_f32_n<32>(reg[c].template select<32, 1>(32).read());
                    sum1_v  = esimd_lsc::fma(f0, f0, sum1_v);
                    sum1_v  = esimd_lsc::fma(f1, f1, sum1_v);
                }
                const float s1 = esimd::reduce<float>(sum1_v, std::plus<>{});
                esimd::slm_scalar_store<float>(static_cast<std::uint32_t>(tid * 4), s1);
                if (tid < static_cast<int>(kP) - kWgThreads) {
                    esimd::slm_scalar_store<float>(
                        static_cast<std::uint32_t>((kWgThreads + tid) * 4), 0.0f);
                }
                esimd::barrier();
                const float tot1 = esimd::reduce<float>(esimd::slm_block_load<float, 32>(0), std::plus<>{});
                const float inv1 =
                    esimd::div_ieee(1.0f, esimd::sqrt_ieee(esimd::div_ieee(tot1, float(kD)) + post_eps));

                esimd::simd<float, 32> sum2_v(0.0f);
#pragma unroll
                for (int c = 0; c < kGPerThr; ++c) {
                    const int off = (g_base + c) * 64;
                    auto res_raw  = esimd_lsc::lsc_block_load<
                        std::uint32_t, 32, esimd_lsc::lsc_data_size::default_size,
                        esimd_lsc::cache_hint::cached, esimd_lsc::cache_hint::cached>(
                        reinterpret_cast<const std::uint32_t*>(res + base + off));
                    auto pw_raw = esimd_lsc::lsc_block_load<
                        std::uint32_t, 32, esimd_lsc::lsc_data_size::default_size,
                        esimd_lsc::cache_hint::cached, esimd_lsc::cache_hint::cached>(
                        reinterpret_cast<const std::uint32_t*>(pw + off));
                    auto res16 = res_raw.template bit_cast_view<std::uint16_t>();
                    auto pw16  = pw_raw.template bit_cast_view<std::uint16_t>();

                    auto b0 = esimd_bf16_to_f32_n<32>(reg[c].template select<32, 1>(0).read());
                    auto b1 = esimd_bf16_to_f32_n<32>(reg[c].template select<32, 1>(32).read());
                    auto p0 = esimd_bf16_to_f32_n<32>(pw16.template select<32, 1>(0).read());
                    auto p1 = esimd_bf16_to_f32_n<32>(pw16.template select<32, 1>(32).read());
                    auto g0 = PostUnitOffset ? (1.0f + p0) : p0;
                    auto g1 = PostUnitOffset ? (1.0f + p1) : p1;
                    auto n0 = esimd_bf16_to_f32_n<32>(esimd_f32_to_bf16_n<32>((b0 * inv1) * g0));
                    auto n1 = esimd_bf16_to_f32_n<32>(esimd_f32_to_bf16_n<32>((b1 * inv1) * g1));
                    auto r0 = esimd_bf16_to_f32_n<32>(res16.template select<32, 1>(0).read());
                    auto r1 = esimd_bf16_to_f32_n<32>(res16.template select<32, 1>(32).read());
                    auto rn0 = esimd_f32_to_bf16_n<32>(r0 + n0);
                    auto rn1 = esimd_f32_to_bf16_n<32>(r1 + n1);
                    reg[c].template select<32, 1>(0)  = rn0;
                    reg[c].template select<32, 1>(32) = rn1;
                    esimd_lsc::lsc_block_store<std::uint32_t, 32,
                                               esimd_lsc::lsc_data_size::default_size,
                                               esimd_lsc::cache_hint::write_back,
                                               esimd_lsc::cache_hint::write_back>(
                        reinterpret_cast<std::uint32_t*>(rout + base + off),
                        reg[c].template bit_cast_view<std::uint32_t>().read());
                    auto rf0 = esimd_bf16_to_f32_n<32>(rn0);
                    auto rf1 = esimd_bf16_to_f32_n<32>(rn1);
                    sum2_v   = esimd_lsc::fma(rf0, rf0, sum2_v);
                    sum2_v   = esimd_lsc::fma(rf1, rf1, sum2_v);
                }
                const float s2 = esimd::reduce<float>(sum2_v, std::plus<>{});
                esimd::slm_scalar_store<float>(static_cast<std::uint32_t>((kP + tid) * 4), s2);
                if (tid < static_cast<int>(kP) - kWgThreads) {
                    esimd::slm_scalar_store<float>(
                        static_cast<std::uint32_t>((kP + kWgThreads + tid) * 4), 0.0f);
                }
                esimd::barrier();
                const float tot2 =
                    esimd::reduce<float>(esimd::slm_block_load<float, 32>(kP * 4), std::plus<>{});
                const float inv2 =
                    esimd::div_ieee(1.0f, esimd::sqrt_ieee(esimd::div_ieee(tot2, float(kD)) + next_eps));

#pragma unroll
                for (int c = 0; c < kGPerThr; ++c) {
                    const int g   = g_base + c;
                    const int off = g * 64;
                    auto nw_raw   = esimd_lsc::lsc_block_load<
                        std::uint32_t, 32, esimd_lsc::lsc_data_size::default_size,
                        esimd_lsc::cache_hint::cached, esimd_lsc::cache_hint::cached>(
                        reinterpret_cast<const std::uint32_t*>(nw + off));
                    auto nw16 = nw_raw.template bit_cast_view<std::uint16_t>();
                    auto r0   = esimd_bf16_to_f32_n<32>(reg[c].template select<32, 1>(0).read());
                    auto r1   = esimd_bf16_to_f32_n<32>(reg[c].template select<32, 1>(32).read());
                    auto w0   = esimd_bf16_to_f32_n<32>(nw16.template select<32, 1>(0).read());
                    auto w1   = esimd_bf16_to_f32_n<32>(nw16.template select<32, 1>(32).read());
                    auto g0   = NextUnitOffset ? (1.0f + w0) : w0;
                    auto g1   = NextUnitOffset ? (1.0f + w1) : w1;
                    auto o0   = esimd_f32_to_bf16_n<32>((r0 * inv2) * g0);
                    auto o1   = esimd_f32_to_bf16_n<32>((r1 * inv2) * g1);

                    float sx = 0.0f;
                    auto q64 = esimd_quant64_n(o0, o1, sx);
                    esimd_lsc::lsc_block_store<std::uint32_t, 16,
                                               esimd_lsc::lsc_data_size::default_size,
                                               esimd_lsc::cache_hint::write_back,
                                               esimd_lsc::cache_hint::write_back>(
                        reinterpret_cast<std::uint32_t*>(x_i8 + i8_b + off),
                        q64.template bit_cast_view<std::uint32_t>().read());
                    x_scale[static_cast<std::size_t>(g) * static_cast<std::size_t>(t_scale_stride) +
                            static_cast<std::size_t>(col)] = sx;
                    if (col == 0 && cols < t_scale_stride) {
                        for (int p = cols; p < t_scale_stride; ++p) {
                            x_scale[static_cast<std::size_t>(g) *
                                        static_cast<std::size_t>(t_scale_stride) +
                                    static_cast<std::size_t>(p)] = 0.0f;
                        }
                    }
                }
            });
    });
}

template <bool UnitOffset>
void launch_rmsnorm_quant64_6656_impl(sycl::queue& q, const std::uint16_t* x,
                                      const std::uint16_t* weight, float eps, std::int8_t* x_i8,
                                      float* x_scale, int cols, int k_stride, int t_scale_stride) {
    static constexpr int kD           = 6656;
    static constexpr int kWgThreads   = 26;
    static constexpr int kGPerThr     = 4;
    static constexpr std::uint32_t kP = 32u;
    static_assert(kWgThreads * kGPerThr * 64 == kD);

    q.submit([&](sycl::handler& h) {
        h.parallel_for<ArcB70RmsNormQuant64K<UnitOffset>>(
            sycl::nd_range<1>{static_cast<std::size_t>(cols) * kWgThreads, kWgThreads},
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                esimd::slm_init<kP * sizeof(float)>();
                const int col          = static_cast<int>(it.get_group(0));
                const int tid          = static_cast<int>(it.get_local_id(0));
                const std::size_t base = static_cast<std::size_t>(col) * kD;
                const std::size_t i8_b = static_cast<std::size_t>(col) * static_cast<std::size_t>(k_stride);
                const int g_base       = tid * kGPerThr;

                esimd::simd<std::uint16_t, 64> reg[kGPerThr];
                esimd::simd<float, 32> sum_v(0.0f);
#pragma unroll
                for (int c = 0; c < kGPerThr; ++c) {
                    const int off = (g_base + c) * 64;
                    auto raw      = esimd_lsc::lsc_block_load<
                        std::uint32_t, 32, esimd_lsc::lsc_data_size::default_size,
                        esimd_lsc::cache_hint::cached, esimd_lsc::cache_hint::cached>(
                        reinterpret_cast<const std::uint32_t*>(x + base + off));
                    reg[c]  = raw.template bit_cast_view<std::uint16_t>().read();
                    auto f0 = esimd_bf16_to_f32_n<32>(reg[c].template select<32, 1>(0).read());
                    auto f1 = esimd_bf16_to_f32_n<32>(reg[c].template select<32, 1>(32).read());
                    sum_v   = esimd_lsc::fma(f0, f0, sum_v);
                    sum_v   = esimd_lsc::fma(f1, f1, sum_v);
                }
                const float s1 = esimd::reduce<float>(sum_v, std::plus<>{});
                esimd::slm_scalar_store<float>(static_cast<std::uint32_t>(tid * 4), s1);
                if (tid < static_cast<int>(kP) - kWgThreads) {
                    esimd::slm_scalar_store<float>(
                        static_cast<std::uint32_t>((kWgThreads + tid) * 4), 0.0f);
                }
                esimd::barrier();
                const float tot = esimd::reduce<float>(esimd::slm_block_load<float, 32>(0), std::plus<>{});
                const float inv =
                    esimd::div_ieee(1.0f, esimd::sqrt_ieee(esimd::div_ieee(tot, float(kD)) + eps));

#pragma unroll
                for (int c = 0; c < kGPerThr; ++c) {
                    const int g   = g_base + c;
                    const int off = g * 64;
                    auto w_raw    = esimd_lsc::lsc_block_load<
                        std::uint32_t, 32, esimd_lsc::lsc_data_size::default_size,
                        esimd_lsc::cache_hint::cached, esimd_lsc::cache_hint::cached>(
                        reinterpret_cast<const std::uint32_t*>(weight + off));
                    auto w16 = w_raw.template bit_cast_view<std::uint16_t>();
                    auto x0  = esimd_bf16_to_f32_n<32>(reg[c].template select<32, 1>(0).read());
                    auto x1  = esimd_bf16_to_f32_n<32>(reg[c].template select<32, 1>(32).read());
                    auto w0  = esimd_bf16_to_f32_n<32>(w16.template select<32, 1>(0).read());
                    auto w1  = esimd_bf16_to_f32_n<32>(w16.template select<32, 1>(32).read());
                    auto g0  = UnitOffset ? (1.0f + w0) : w0;
                    auto g1  = UnitOffset ? (1.0f + w1) : w1;
                    auto o0  = esimd_f32_to_bf16_n<32>((x0 * inv) * g0);
                    auto o1  = esimd_f32_to_bf16_n<32>((x1 * inv) * g1);

                    float sx = 0.0f;
                    auto q64 = esimd_quant64_n(o0, o1, sx);
                    esimd_lsc::lsc_block_store<std::uint32_t, 16,
                                               esimd_lsc::lsc_data_size::default_size,
                                               esimd_lsc::cache_hint::write_back,
                                               esimd_lsc::cache_hint::write_back>(
                        reinterpret_cast<std::uint32_t*>(x_i8 + i8_b + off),
                        q64.template bit_cast_view<std::uint32_t>().read());
                    x_scale[static_cast<std::size_t>(g) * static_cast<std::size_t>(t_scale_stride) +
                            static_cast<std::size_t>(col)] = sx;
                    if (col == 0 && cols < t_scale_stride) {
                        for (int p = cols; p < t_scale_stride; ++p) {
                            x_scale[static_cast<std::size_t>(g) *
                                        static_cast<std::size_t>(t_scale_stride) +
                                    static_cast<std::size_t>(p)] = 0.0f;
                        }
                    }
                }
            });
    });
}

// Fused post-norm (with BF16 intermediate rounding), residual add, and chained next norm.
// Shares the EXACT same reduction & epilogue helpers from rmsnorm_common.h as ops::rmsnorm(),
// guaranteeing 0-bit exact equality with ops::rmsnorm() + ops::residual_add() + ops::rmsnorm().
template <bool PostUnitOffset, bool NextUnitOffset>
void launch_post_rounded_chained(const Tensor& residual, const Tensor& branch,
                                 const Tensor& post_weight, const Tensor& next_weight,
                                 float post_eps, float next_eps, Tensor& residual_out,
                                 Tensor& normalized_out, std::int32_t d, std::int32_t columns,
                                 bool aligned16, sycl::queue& q) {
    // 1) SG16-per-row vectorized path for D <= 512, D % 8 == 0, 16B aligned (matches rmsnorm!).
    if (aligned16 && (d % 8) == 0 && d <= nrm::kSg16MaxVecWidth) {
        const std::int32_t vecs           = d / 8;
        constexpr std::size_t kWg         = 256;
        constexpr std::int64_t kRowsPerWg = 16;
        const std::size_t groups =
            static_cast<std::size_t>(common::div_up(static_cast<std::int64_t>(columns), kRowsPerWg));
        const auto* res_u4 = static_cast<const sycl::uint4*>(residual.data);
        const auto* br_u4  = static_cast<const sycl::uint4*>(branch.data);
        const auto* pw_u4  = static_cast<const sycl::uint4*>(post_weight.data);
        const auto* nw_u4  = static_cast<const sycl::uint4*>(next_weight.data);
        auto* rout_u4      = static_cast<sycl::uint4*>(residual_out.data);
        auto* nout_u4      = static_cast<sycl::uint4*>(normalized_out.data);

        q.parallel_for(
            sycl::nd_range<1>(groups * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg                   = item.get_sub_group();
                const std::uint32_t sg_id = sg.get_group_linear_id();
                const std::uint32_t lane  = sg.get_local_linear_id();
                const std::int64_t row =
                    static_cast<std::int64_t>(item.get_group(0)) * kRowsPerWg + sg_id;
                if (row >= columns) { return; }

                const std::int64_t base = row * vecs;
                const std::int32_t v0   = static_cast<std::int32_t>(lane);
                const std::int32_t v1   = v0 + 16;
                const std::int32_t v2   = v0 + 32;
                const std::int32_t v3   = v0 + 48;
                sycl::uint4 r0{}, r1{}, r2{}, r3{};
                float sum1 = 0.0f;
                if (v0 < vecs) { r0 = br_u4[base + v0]; sum1 = nrm::sum_sq_u4(r0, sum1); }
                if (v1 < vecs) { r1 = br_u4[base + v1]; sum1 = nrm::sum_sq_u4(r1, sum1); }
                if (v2 < vecs) { r2 = br_u4[base + v2]; sum1 = nrm::sum_sq_u4(r2, sum1); }
                if (v3 < vecs) { r3 = br_u4[base + v3]; sum1 = nrm::sum_sq_u4(r3, sum1); }
                const float inv1 = nrm::reduce_sg16_inv_rms(sg, sum1, d, post_eps);

                float sum2 = 0.0f;
                if (v0 < vecs) {
                    const sycl::uint4 n0 = nrm::apply_rmsnorm_u4<PostUnitOffset>(r0, pw_u4[v0], inv1);
                    r0 = nrm::add_bf16x8_bits(res_u4[base + v0], n0);
                    rout_u4[base + v0] = r0;
                    sum2 = nrm::sum_sq_u4(r0, sum2);
                }
                if (v1 < vecs) {
                    const sycl::uint4 n1 = nrm::apply_rmsnorm_u4<PostUnitOffset>(r1, pw_u4[v1], inv1);
                    r1 = nrm::add_bf16x8_bits(res_u4[base + v1], n1);
                    rout_u4[base + v1] = r1;
                    sum2 = nrm::sum_sq_u4(r1, sum2);
                }
                if (v2 < vecs) {
                    const sycl::uint4 n2 = nrm::apply_rmsnorm_u4<PostUnitOffset>(r2, pw_u4[v2], inv1);
                    r2 = nrm::add_bf16x8_bits(res_u4[base + v2], n2);
                    rout_u4[base + v2] = r2;
                    sum2 = nrm::sum_sq_u4(r2, sum2);
                }
                if (v3 < vecs) {
                    const sycl::uint4 n3 = nrm::apply_rmsnorm_u4<PostUnitOffset>(r3, pw_u4[v3], inv1);
                    r3 = nrm::add_bf16x8_bits(res_u4[base + v3], n3);
                    rout_u4[base + v3] = r3;
                    sum2 = nrm::sum_sq_u4(r3, sum2);
                }
                const float inv2 = nrm::reduce_sg16_inv_rms(sg, sum2, d, next_eps);

                if (v0 < vecs) { nout_u4[base + v0] = nrm::apply_rmsnorm_u4<NextUnitOffset>(r0, nw_u4[v0], inv2); }
                if (v1 < vecs) { nout_u4[base + v1] = nrm::apply_rmsnorm_u4<NextUnitOffset>(r1, nw_u4[v1], inv2); }
                if (v2 < vecs) { nout_u4[base + v2] = nrm::apply_rmsnorm_u4<NextUnitOffset>(r2, nw_u4[v2], inv2); }
                if (v3 < vecs) { nout_u4[base + v3] = nrm::apply_rmsnorm_u4<NextUnitOffset>(r3, nw_u4[v3], inv2); }
            });
        return;
    }

    // 2) WG256-per-row vectorized path for D > 512, D % 8 == 0, 16B aligned (Muse Glimmer D=6656!).
    if (aligned16 && (d % 8) == 0) {
        const std::int32_t vecs   = d / 8;
        constexpr std::size_t kWg = 256;
        const auto* res_u4        = static_cast<const sycl::uint4*>(residual.data);
        const auto* br_u4         = static_cast<const sycl::uint4*>(branch.data);
        const auto* pw_u4         = static_cast<const sycl::uint4*>(post_weight.data);
        const auto* nw_u4         = static_cast<const sycl::uint4*>(next_weight.data);
        auto* rout_u4             = static_cast<sycl::uint4*>(residual_out.data);
        auto* nout_u4             = static_cast<sycl::uint4*>(normalized_out.data);

        if (d <= nrm::kRegCacheMaxD) {
            q.submit([&](sycl::handler& h) {
                // Separate 16-float scratch slots per reduction avoid a third barrier.
                sycl::local_accessor<float, 1> smem(sycl::range<1>(32), h);
                h.parallel_for(
                    sycl::nd_range<1>(static_cast<std::size_t>(columns) * kWg, kWg),
                    [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                        const std::int64_t col  = static_cast<std::int64_t>(item.get_group(0));
                        const std::int32_t tid  = static_cast<std::int32_t>(item.get_local_id(0));
                        const std::int64_t base = col * vecs;
                        float* smem_ptr = smem.get_multi_ptr<sycl::access::decorated::no>().get();

                        const std::int32_t v0 = tid;
                        const std::int32_t v1 = tid + 256;
                        const std::int32_t v2 = tid + 512;
                        const std::int32_t v3 = tid + 768;
                        sycl::uint4 r0{}, r1{}, r2{}, r3{};
                        float sum1 = 0.0f;
                        if (v0 < vecs) { r0 = br_u4[base + v0]; sum1 = nrm::sum_sq_u4(r0, sum1); }
                        if (v1 < vecs) { r1 = br_u4[base + v1]; sum1 = nrm::sum_sq_u4(r1, sum1); }
                        if (v2 < vecs) { r2 = br_u4[base + v2]; sum1 = nrm::sum_sq_u4(r2, sum1); }
                        if (v3 < vecs) { r3 = br_u4[base + v3]; sum1 = nrm::sum_sq_u4(r3, sum1); }
                        const float inv1 = nrm::reduce_wg256_inv_rms(item, smem_ptr, sum1, d, post_eps);

                        float sum2 = 0.0f;
                        if (v0 < vecs) {
                            const sycl::uint4 n0 = nrm::apply_rmsnorm_u4<PostUnitOffset>(r0, pw_u4[v0], inv1);
                            r0 = nrm::add_bf16x8_bits(res_u4[base + v0], n0);
                            rout_u4[base + v0] = r0;
                            sum2 = nrm::sum_sq_u4(r0, sum2);
                        }
                        if (v1 < vecs) {
                            const sycl::uint4 n1 = nrm::apply_rmsnorm_u4<PostUnitOffset>(r1, pw_u4[v1], inv1);
                            r1 = nrm::add_bf16x8_bits(res_u4[base + v1], n1);
                            rout_u4[base + v1] = r1;
                            sum2 = nrm::sum_sq_u4(r1, sum2);
                        }
                        if (v2 < vecs) {
                            const sycl::uint4 n2 = nrm::apply_rmsnorm_u4<PostUnitOffset>(r2, pw_u4[v2], inv1);
                            r2 = nrm::add_bf16x8_bits(res_u4[base + v2], n2);
                            rout_u4[base + v2] = r2;
                            sum2 = nrm::sum_sq_u4(r2, sum2);
                        }
                        if (v3 < vecs) {
                            const sycl::uint4 n3 = nrm::apply_rmsnorm_u4<PostUnitOffset>(r3, pw_u4[v3], inv1);
                            r3 = nrm::add_bf16x8_bits(res_u4[base + v3], n3);
                            rout_u4[base + v3] = r3;
                            sum2 = nrm::sum_sq_u4(r3, sum2);
                        }
                        const float inv2 =
                            nrm::reduce_wg256_inv_rms(item, smem_ptr + 16, sum2, d, next_eps);

                        if (v0 < vecs) { nout_u4[base + v0] = nrm::apply_rmsnorm_u4<NextUnitOffset>(r0, nw_u4[v0], inv2); }
                        if (v1 < vecs) { nout_u4[base + v1] = nrm::apply_rmsnorm_u4<NextUnitOffset>(r1, nw_u4[v1], inv2); }
                        if (v2 < vecs) { nout_u4[base + v2] = nrm::apply_rmsnorm_u4<NextUnitOffset>(r2, nw_u4[v2], inv2); }
                        if (v3 < vecs) { nout_u4[base + v3] = nrm::apply_rmsnorm_u4<NextUnitOffset>(r3, nw_u4[v3], inv2); }
                    });
            });
            return;
        }

        // Streaming vectorized path for D > 8192.
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smem(sycl::range<1>(32), h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<std::size_t>(columns) * kWg, kWg),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::int64_t col  = static_cast<std::int64_t>(item.get_group(0));
                    const std::int32_t tid  = static_cast<std::int32_t>(item.get_local_id(0));
                    const std::int64_t base = col * vecs;
                    float* smem_ptr = smem.get_multi_ptr<sycl::access::decorated::no>().get();

                    float sum1 = 0.0f;
                    for (std::int32_t v = tid; v < vecs; v += 256) {
                        sum1 = nrm::sum_sq_u4(br_u4[base + v], sum1);
                    }
                    const float inv1 = nrm::reduce_wg256_inv_rms(item, smem_ptr, sum1, d, post_eps);

                    float sum2 = 0.0f;
                    for (std::int32_t v = tid; v < vecs; v += 256) {
                        const sycl::uint4 norm1 =
                            nrm::apply_rmsnorm_u4<PostUnitOffset>(br_u4[base + v], pw_u4[v], inv1);
                        const sycl::uint4 r_new = nrm::add_bf16x8_bits(res_u4[base + v], norm1);
                        rout_u4[base + v]       = r_new;
                        sum2                    = nrm::sum_sq_u4(r_new, sum2);
                    }
                    const float inv2 =
                        nrm::reduce_wg256_inv_rms(item, smem_ptr + 16, sum2, d, next_eps);

                    for (std::int32_t v = tid; v < vecs; v += 256) {
                        nout_u4[base + v] =
                            nrm::apply_rmsnorm_u4<NextUnitOffset>(rout_u4[base + v], nw_u4[v], inv2);
                    }
                });
        });
        return;
    }

    // 3) Scalar WG256-per-row fallback (exact parity with scalar rmsnorm!).
    constexpr std::size_t kWg = 256;
    const auto* res_u16       = static_cast<const std::uint16_t*>(residual.data);
    const auto* br_u16        = static_cast<const std::uint16_t*>(branch.data);
    const auto* pw_u16        = static_cast<const std::uint16_t*>(post_weight.data);
    const auto* nw_u16        = static_cast<const std::uint16_t*>(next_weight.data);
    auto* rout_u16            = static_cast<std::uint16_t*>(residual_out.data);
    auto* nout_u16            = static_cast<std::uint16_t*>(normalized_out.data);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(32), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(columns) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int64_t col  = static_cast<std::int64_t>(item.get_group(0));
                const std::int32_t tid  = static_cast<std::int32_t>(item.get_local_id(0));
                const std::int64_t base = col * d;
                float* smem_ptr = smem.get_multi_ptr<sycl::access::decorated::no>().get();

                float sum1 = 0.0f;
                for (std::int32_t i = tid; i < d; i += 256) {
                    const float v = nrm::bf16_bits_to_f32(br_u16[base + i]);
                    sum1          = sycl::fma(v, v, sum1);
                }
                const float inv1 = nrm::reduce_wg256_inv_rms(item, smem_ptr, sum1, d, post_eps);

                float sum2 = 0.0f;
                for (std::int32_t i = tid; i < d; i += 256) {
                    const std::uint16_t norm1 =
                        nrm::apply_rmsnorm_scalar<PostUnitOffset>(br_u16[base + i], pw_u16[i], inv1);
                    const std::uint16_t r_new = nrm::f32_to_bf16_rn_bits(
                        nrm::bf16_bits_to_f32(res_u16[base + i]) + nrm::bf16_bits_to_f32(norm1));
                    rout_u16[base + i] = r_new;
                    const float rf     = nrm::bf16_bits_to_f32(r_new);
                    sum2               = sycl::fma(rf, rf, sum2);
                }
                const float inv2 =
                    nrm::reduce_wg256_inv_rms(item, smem_ptr + 16, sum2, d, next_eps);

                for (std::int32_t i = tid; i < d; i += 256) {
                    nout_u16[base + i] =
                        nrm::apply_rmsnorm_scalar<NextUnitOffset>(rout_u16[base + i], nw_u16[i], inv2);
                }
            });
    });
}

template <bool HasNextNorm>
void launch_post_direct(const Tensor& residual, const Tensor& branch, const Tensor& post_weight,
                        const Tensor* next_weight, float epsilon, float output_scale,
                        Tensor& residual_out, Tensor* normalized_out, std::int32_t d,
                        std::int32_t columns, bool aligned16, sycl::queue& q) {
    if (aligned16 && (d % 8) == 0 && d <= nrm::kSg16MaxVecWidth) {
        const std::int32_t vecs           = d / 8;
        constexpr std::size_t kWg         = 256;
        constexpr std::int64_t kRowsPerWg = 16;
        const std::size_t groups =
            static_cast<std::size_t>(common::div_up(static_cast<std::int64_t>(columns), kRowsPerWg));
        const auto* res_u4 = static_cast<const sycl::uint4*>(residual.data);
        const auto* br_u4  = static_cast<const sycl::uint4*>(branch.data);
        const auto* pw_u4  = static_cast<const sycl::uint4*>(post_weight.data);
        const auto* nw_u4  = next_weight ? static_cast<const sycl::uint4*>(next_weight->data) : nullptr;
        auto* rout_u4      = static_cast<sycl::uint4*>(residual_out.data);
        auto* nout_u4      = normalized_out ? static_cast<sycl::uint4*>(normalized_out->data) : nullptr;

        q.parallel_for(
            sycl::nd_range<1>(groups * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg                   = item.get_sub_group();
                const std::uint32_t sg_id = sg.get_group_linear_id();
                const std::uint32_t lane  = sg.get_local_linear_id();
                const std::int64_t row =
                    static_cast<std::int64_t>(item.get_group(0)) * kRowsPerWg + sg_id;
                if (row >= columns) { return; }

                const std::int64_t base = row * vecs;
                const std::int32_t v0   = static_cast<std::int32_t>(lane);
                const std::int32_t v1   = v0 + 16;
                const std::int32_t v2   = v0 + 32;
                const std::int32_t v3   = v0 + 48;
                sycl::uint4 r0{}, r1{}, r2{}, r3{};
                float b_sq = 0.0f;
                if (v0 < vecs) { r0 = br_u4[base + v0]; b_sq = nrm::sum_sq_u4(r0, b_sq); }
                if (v1 < vecs) { r1 = br_u4[base + v1]; b_sq = nrm::sum_sq_u4(r1, b_sq); }
                if (v2 < vecs) { r2 = br_u4[base + v2]; b_sq = nrm::sum_sq_u4(r2, b_sq); }
                if (v3 < vecs) { r3 = br_u4[base + v3]; b_sq = nrm::sum_sq_u4(r3, b_sq); }
                const float inv_b = nrm::reduce_sg16_inv_rms(sg, b_sq, d, epsilon);

                const auto apply_direct = [&](std::int32_t v, sycl::uint4& reg_v, float& sq_acc) {
                    float bf[8], rf[8], wf[8], of[8];
                    nrm::unpack_bf16x8(reg_v, bf);
                    nrm::unpack_bf16x8(res_u4[base + v], rf);
                    nrm::unpack_bf16x8(pw_u4[v], wf);
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        of[k] = (rf[k] + bf[k] * inv_b * wf[k]) * output_scale;
                    }
                    const sycl::uint4 r_new = nrm::pack_bf16x8_rn(of);
                    rout_u4[base + v]       = r_new;
                    if constexpr (HasNextNorm) {
                        reg_v  = r_new;
                        sq_acc = nrm::sum_sq_u4(r_new, sq_acc);
                    }
                };
                float r_sq = 0.0f;
                if (v0 < vecs) { apply_direct(v0, r0, r_sq); }
                if (v1 < vecs) { apply_direct(v1, r1, r_sq); }
                if (v2 < vecs) { apply_direct(v2, r2, r_sq); }
                if (v3 < vecs) { apply_direct(v3, r3, r_sq); }

                if constexpr (HasNextNorm) {
                    const float inv_r = nrm::reduce_sg16_inv_rms(sg, r_sq, d, epsilon);
                    if (v0 < vecs) { nout_u4[base + v0] = nrm::apply_rmsnorm_u4<false>(r0, nw_u4[v0], inv_r); }
                    if (v1 < vecs) { nout_u4[base + v1] = nrm::apply_rmsnorm_u4<false>(r1, nw_u4[v1], inv_r); }
                    if (v2 < vecs) { nout_u4[base + v2] = nrm::apply_rmsnorm_u4<false>(r2, nw_u4[v2], inv_r); }
                    if (v3 < vecs) { nout_u4[base + v3] = nrm::apply_rmsnorm_u4<false>(r3, nw_u4[v3], inv_r); }
                }
            });
        return;
    }

    constexpr std::size_t kWg = 256;
    const auto* res_u16       = static_cast<const std::uint16_t*>(residual.data);
    const auto* br_u16        = static_cast<const std::uint16_t*>(branch.data);
    const auto* pw_u16        = static_cast<const std::uint16_t*>(post_weight.data);
    const auto* nw_u16 = next_weight ? static_cast<const std::uint16_t*>(next_weight->data) : nullptr;
    auto* rout_u16     = static_cast<std::uint16_t*>(residual_out.data);
    auto* nout_u16     = normalized_out ? static_cast<std::uint16_t*>(normalized_out->data) : nullptr;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(32), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(columns) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int64_t col  = static_cast<std::int64_t>(item.get_group(0));
                const std::int32_t tid  = static_cast<std::int32_t>(item.get_local_id(0));
                const std::int64_t base = col * d;
                float* smem_ptr = smem.get_multi_ptr<sycl::access::decorated::no>().get();

                float b_sq = 0.0f;
                for (std::int32_t i = tid; i < d; i += 256) {
                    const float bv = nrm::bf16_bits_to_f32(br_u16[base + i]);
                    b_sq           = sycl::fma(bv, bv, b_sq);
                }
                const float inv_b = nrm::reduce_wg256_inv_rms(item, smem_ptr, b_sq, d, epsilon);

                float r_sq = 0.0f;
                for (std::int32_t i = tid; i < d; i += 256) {
                    const float bv = nrm::bf16_bits_to_f32(br_u16[base + i]);
                    const float pw = nrm::bf16_bits_to_f32(pw_u16[i]);
                    const float rv = nrm::bf16_bits_to_f32(res_u16[base + i]);
                    const std::uint16_t r_bf16 =
                        nrm::f32_to_bf16_rn_bits((rv + bv * inv_b * pw) * output_scale);
                    rout_u16[base + i] = r_bf16;
                    if constexpr (HasNextNorm) {
                        const float rf = nrm::bf16_bits_to_f32(r_bf16);
                        r_sq           = sycl::fma(rf, rf, r_sq);
                    }
                }

                if constexpr (HasNextNorm) {
                    const float inv_r =
                        nrm::reduce_wg256_inv_rms(item, smem_ptr + 16, r_sq, d, epsilon);
                    for (std::int32_t i = tid; i < d; i += 256) {
                        nout_u16[base + i] =
                            nrm::apply_rmsnorm_scalar<false>(rout_u16[base + i], nw_u16[i], inv_r);
                    }
                }
            });
    });
}

} // namespace

void residual_add_rmsnorm(const Tensor& residual, const Tensor& branch, const Tensor& weight,
                          float epsilon, Tensor& residual_out, Tensor& normalized_out,
                          CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "residual_add_rmsnorm";
    const int d = residual.ne[0], m = residual.ne[1];
    if (d <= 0 || m < 0 || !(epsilon > 0.0f) || !std::isfinite(epsilon)) {
        throw std::invalid_argument("residual_add_rmsnorm: invalid extent or epsilon");
    }
    std::uintptr_t alignment = 0;
    for (const auto* t : std::array<const Tensor*, 5>{&residual, &branch, &weight, &residual_out,
                                                      &normalized_out}) {
        const int columns = t == &weight ? 1 : m;
        operand::dtype(*t, DType::BF16, op, "operand must be BF16");
        operand::shape(*t, {d, columns, 1, 1}, op, "operand");
        if (m) {
            operand::tensor(*t, DType::BF16, {d, columns}, 2, op, "operand", execution.device());
        }
        alignment |= reinterpret_cast<std::uintptr_t>(t->data);
    }
    if (!m) { return; }

    const auto r = operand::range(residual_out, op), n = operand::range(normalized_out, op);
    operand::disjoint(r, n, op);
    for (const auto* input : {&residual, &branch, &weight}) {
        const auto range = operand::range(*input, op);
        operand::disjoint(n, range, op);
        if (input != &residual || residual_out.data != residual.data) {
            operand::disjoint(r, range, op);
        }
    }

    auto& q              = sycl_detail::queue_from(execution);
    const bool aligned16 = (alignment & 15u) == 0;
    if (aligned16 && (d % 8) == 0 && d <= nrm::kRegCacheMaxD) {
        const std::int32_t vecs   = d / 8;
        constexpr std::size_t kWg = 256;
        const auto* res_u4        = static_cast<const sycl::uint4*>(residual.data);
        const auto* br_u4         = static_cast<const sycl::uint4*>(branch.data);
        const auto* w_u4          = static_cast<const sycl::uint4*>(weight.data);
        auto* rout_u4             = static_cast<sycl::uint4*>(residual_out.data);
        auto* nout_u4             = static_cast<sycl::uint4*>(normalized_out.data);
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> smem(sycl::range<1>(16), h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<std::size_t>(m) * kWg, kWg),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::int64_t col  = static_cast<std::int64_t>(item.get_group(0));
                    const std::int32_t tid  = static_cast<std::int32_t>(item.get_local_id(0));
                    const std::int64_t base = col * vecs;
                    const std::int32_t v0   = tid;
                    const std::int32_t v1   = tid + 256;
                    const std::int32_t v2   = tid + 512;
                    const std::int32_t v3   = tid + 768;
                    sycl::uint4 r0{}, r1{}, r2{}, r3{};
                    float sum = 0.0f;
                    if (v0 < vecs) {
                        r0 = nrm::add_bf16x8_bits(res_u4[base + v0], br_u4[base + v0]);
                        rout_u4[base + v0] = r0;
                        sum = nrm::sum_sq_u4(r0, sum);
                    }
                    if (v1 < vecs) {
                        r1 = nrm::add_bf16x8_bits(res_u4[base + v1], br_u4[base + v1]);
                        rout_u4[base + v1] = r1;
                        sum = nrm::sum_sq_u4(r1, sum);
                    }
                    if (v2 < vecs) {
                        r2 = nrm::add_bf16x8_bits(res_u4[base + v2], br_u4[base + v2]);
                        rout_u4[base + v2] = r2;
                        sum = nrm::sum_sq_u4(r2, sum);
                    }
                    if (v3 < vecs) {
                        r3 = nrm::add_bf16x8_bits(res_u4[base + v3], br_u4[base + v3]);
                        rout_u4[base + v3] = r3;
                        sum = nrm::sum_sq_u4(r3, sum);
                    }
                    const float inv = nrm::reduce_wg256_inv_rms(
                        item, smem.get_multi_ptr<sycl::access::decorated::no>().get(), sum, d, epsilon);
                    if (v0 < vecs) { nout_u4[base + v0] = nrm::apply_rmsnorm_u4<false>(r0, w_u4[v0], inv); }
                    if (v1 < vecs) { nout_u4[base + v1] = nrm::apply_rmsnorm_u4<false>(r1, w_u4[v1], inv); }
                    if (v2 < vecs) { nout_u4[base + v2] = nrm::apply_rmsnorm_u4<false>(r2, w_u4[v2], inv); }
                    if (v3 < vecs) { nout_u4[base + v3] = nrm::apply_rmsnorm_u4<false>(r3, w_u4[v3], inv); }
                });
        });
        return;
    }

    constexpr std::size_t kWg = 256;
    const auto* res_u16       = static_cast<const std::uint16_t*>(residual.data);
    const auto* br_u16        = static_cast<const std::uint16_t*>(branch.data);
    const auto* w_u16         = static_cast<const std::uint16_t*>(weight.data);
    auto* rout_u16            = static_cast<std::uint16_t*>(residual_out.data);
    auto* nout_u16            = static_cast<std::uint16_t*>(normalized_out.data);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(16), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(m) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int64_t col  = static_cast<std::int64_t>(item.get_group(0));
                const std::int32_t tid  = static_cast<std::int32_t>(item.get_local_id(0));
                const std::int64_t base = col * d;

                float sum = 0.0f;
                for (std::int32_t i = tid; i < d; i += 256) {
                    const std::uint16_t r_new = nrm::f32_to_bf16_rn_bits(
                        nrm::bf16_bits_to_f32(res_u16[base + i]) +
                        nrm::bf16_bits_to_f32(br_u16[base + i]));
                    rout_u16[base + i] = r_new;
                    const float rf     = nrm::bf16_bits_to_f32(r_new);
                    sum                = sycl::fma(rf, rf, sum);
                }
                const float inv = nrm::reduce_wg256_inv_rms(
                    item, smem.get_multi_ptr<sycl::access::decorated::no>().get(), sum, d, epsilon);
                for (std::int32_t i = tid; i < d; i += 256) {
                    nout_u16[base + i] =
                        nrm::apply_rmsnorm_scalar<false>(rout_u16[base + i], w_u16[i], inv);
                }
            });
    });
}

void post_rmsnorm_residual_add(const Tensor& residual, const Tensor& branch, const Tensor& weight,
                               float epsilon, float output_scale, Tensor& residual_out,
                               CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "post_rmsnorm_residual_add";
    const int d = residual.ne[0], m = residual.ne[1];
    if (d <= 0 || m < 0 || !(epsilon > 0.0f) || !std::isfinite(epsilon) ||
        !std::isfinite(output_scale)) {
        throw std::invalid_argument(
            "post_rmsnorm_residual_add: invalid extent, epsilon, or output_scale");
    }

    std::uintptr_t alignment = 0;
    for (const Tensor* t :
         std::array<const Tensor*, 4>{&residual, &branch, &weight, &residual_out}) {
        const int cols = (t == &weight) ? 1 : m;
        operand::dtype(*t, DType::BF16, op, "operand must be BF16");
        operand::shape(*t, {d, cols, 1, 1}, op, "operand");
        if (m > 0) {
            operand::tensor(*t, DType::BF16, {d, cols}, 2, op, "operand", execution.device());
        }
        alignment |= reinterpret_cast<std::uintptr_t>(t->data);
    }
    if (m == 0) { return; }

    const auto r_out = operand::range(residual_out, op);
    operand::disjoint(r_out, operand::range(branch, op), op);
    operand::disjoint(r_out, operand::range(weight, op), op);
    if (residual_out.data != residual.data) {
        operand::disjoint(r_out, operand::range(residual, op), op);
    }

    launch_post_direct<false>(residual, branch, weight, nullptr, epsilon, output_scale,
                              residual_out, nullptr, d, m, (alignment & 15u) == 0,
                              sycl_detail::queue_from(execution));
}

void post_rmsnorm_residual_add_rmsnorm(const Tensor& residual, const Tensor& branch,
                                       const Tensor& post_weight, const Tensor& next_weight,
                                       float epsilon, float output_scale, Tensor& residual_out,
                                       Tensor& normalized_out, CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "post_rmsnorm_residual_add_rmsnorm";
    const int d = residual.ne[0], m = residual.ne[1];
    if (d <= 0 || m < 0 || !(epsilon > 0.0f) || !std::isfinite(epsilon) ||
        !std::isfinite(output_scale)) {
        throw std::invalid_argument(
            "post_rmsnorm_residual_add_rmsnorm: invalid extent, epsilon, or output_scale");
    }

    std::uintptr_t alignment = 0;
    for (const Tensor* t :
         std::array<const Tensor*, 6>{&residual, &branch, &post_weight, &next_weight, &residual_out,
                                      &normalized_out}) {
        const int cols = (t == &post_weight || t == &next_weight) ? 1 : m;
        operand::dtype(*t, DType::BF16, op, "operand must be BF16");
        operand::shape(*t, {d, cols, 1, 1}, op, "operand");
        if (m > 0) {
            operand::tensor(*t, DType::BF16, {d, cols}, 2, op, "operand", execution.device());
        }
        alignment |= reinterpret_cast<std::uintptr_t>(t->data);
    }
    if (m == 0) { return; }

    const auto r_out = operand::range(residual_out, op);
    const auto n_out = operand::range(normalized_out, op);
    operand::disjoint(r_out, n_out, op);
    for (const Tensor* input : {&residual, &branch, &post_weight, &next_weight}) {
        const auto in_r = operand::range(*input, op);
        operand::disjoint(n_out, in_r, op);
        if (input != &residual || residual_out.data != residual.data) {
            operand::disjoint(r_out, in_r, op);
        }
    }

    launch_post_direct<true>(residual, branch, post_weight, &next_weight, epsilon, output_scale,
                             residual_out, &normalized_out, d, m, (alignment & 15u) == 0,
                             sycl_detail::queue_from(execution));
}

void post_rmsnorm_residual_add_rmsnorm(const Tensor& residual, const Tensor& branch,
                                       const Tensor& post_weight, float post_epsilon,
                                       bool post_unit_offset, const Tensor& next_weight,
                                       float next_epsilon, bool next_unit_offset,
                                       Tensor& residual_out, Tensor& normalized_out,
                                       CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "post_rmsnorm_residual_add_rmsnorm";
    const int d = residual.ne[0], m = residual.ne[1];
    if (d <= 0 || m < 0 || !(post_epsilon > 0.0f) || !std::isfinite(post_epsilon) ||
        !(next_epsilon > 0.0f) || !std::isfinite(next_epsilon)) {
        throw std::invalid_argument("post_rmsnorm_residual_add_rmsnorm: invalid extent or epsilon");
    }

    std::uintptr_t alignment = 0;
    for (const Tensor* t :
         std::array<const Tensor*, 6>{&residual, &branch, &post_weight, &next_weight, &residual_out,
                                      &normalized_out}) {
        const int cols = (t == &post_weight || t == &next_weight) ? 1 : m;
        operand::dtype(*t, DType::BF16, op, "operand must be BF16");
        operand::shape(*t, {d, cols, 1, 1}, op, "operand");
        if (m > 0) {
            operand::tensor(*t, DType::BF16, {d, cols}, 2, op, "operand", execution.device());
        }
        alignment |= reinterpret_cast<std::uintptr_t>(t->data);
    }
    if (m == 0) { return; }

    const auto r_out = operand::range(residual_out, op);
    const auto n_out = operand::range(normalized_out, op);
    operand::disjoint(r_out, n_out, op);
    for (const Tensor* input : {&residual, &branch, &post_weight, &next_weight}) {
        const auto in_r = operand::range(*input, op);
        operand::disjoint(n_out, in_r, op);
        if (input != &residual || residual_out.data != residual.data) {
            operand::disjoint(r_out, in_r, op);
        }
    }

    auto& q              = sycl_detail::queue_from(execution);
    const bool aligned16 = (alignment & 15u) == 0;
    if (post_unit_offset && next_unit_offset) {
        launch_post_rounded_chained<true, true>(residual, branch, post_weight, next_weight,
                                                post_epsilon, next_epsilon, residual_out,
                                                normalized_out, d, m, aligned16, q);
    } else if (post_unit_offset && !next_unit_offset) {
        launch_post_rounded_chained<true, false>(residual, branch, post_weight, next_weight,
                                                 post_epsilon, next_epsilon, residual_out,
                                                 normalized_out, d, m, aligned16, q);
    } else if (!post_unit_offset && next_unit_offset) {
        launch_post_rounded_chained<false, true>(residual, branch, post_weight, next_weight,
                                                 post_epsilon, next_epsilon, residual_out,
                                                 normalized_out, d, m, aligned16, q);
    } else {
        launch_post_rounded_chained<false, false>(residual, branch, post_weight, next_weight,
                                                  post_epsilon, next_epsilon, residual_out,
                                                  normalized_out, d, m, aligned16, q);
    }
}

namespace arc_b70::norm {

void launch_post_rmsnorm_residual_add_rmsnorm_quant64_6656(
    sycl::queue& q, const std::uint16_t* residual, const std::uint16_t* branch,
    const std::uint16_t* post_weight, float post_eps, bool post_unit_offset,
    const std::uint16_t* next_weight, float next_eps, bool next_unit_offset,
    std::uint16_t* residual_out, std::int8_t* x_i8_out, float* x_scale_out, int cols,
    int k_stride, int t_scale_stride) {
    if (post_unit_offset && next_unit_offset) {
        launch_post_norm_quant64_6656_impl<true, true>(q, residual, branch, post_weight, post_eps,
                                                       next_weight, next_eps, residual_out,
                                                       x_i8_out, x_scale_out, cols, k_stride,
                                                       t_scale_stride);
    } else if (post_unit_offset && !next_unit_offset) {
        launch_post_norm_quant64_6656_impl<true, false>(q, residual, branch, post_weight, post_eps,
                                                        next_weight, next_eps, residual_out,
                                                        x_i8_out, x_scale_out, cols, k_stride,
                                                        t_scale_stride);
    } else if (!post_unit_offset && next_unit_offset) {
        launch_post_norm_quant64_6656_impl<false, true>(q, residual, branch, post_weight, post_eps,
                                                        next_weight, next_eps, residual_out,
                                                        x_i8_out, x_scale_out, cols, k_stride,
                                                        t_scale_stride);
    } else {
        launch_post_norm_quant64_6656_impl<false, false>(q, residual, branch, post_weight, post_eps,
                                                         next_weight, next_eps, residual_out,
                                                         x_i8_out, x_scale_out, cols, k_stride,
                                                         t_scale_stride);
    }
}

void launch_rmsnorm_quant64_6656(sycl::queue& q, const std::uint16_t* x,
                                 const std::uint16_t* weight, float eps, bool unit_offset,
                                 std::int8_t* x_i8_out, float* x_scale_out, int cols, int k_stride,
                                 int t_scale_stride) {
    if (unit_offset) {
        launch_rmsnorm_quant64_6656_impl<true>(q, x, weight, eps, x_i8_out, x_scale_out, cols,
                                               k_stride, t_scale_stride);
    } else {
        launch_rmsnorm_quant64_6656_impl<false>(q, x, weight, eps, x_i8_out, x_scale_out, cols,
                                                k_stride, t_scale_stride);
    }
}

} // namespace arc_b70::norm

} // namespace ninfer::ops
