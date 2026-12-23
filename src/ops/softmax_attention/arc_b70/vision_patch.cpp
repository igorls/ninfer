#include "ninfer/ops/vision_patch.h"

#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

using Bf16 = sycl::ext::oneapi::bfloat16;
namespace esimd = sycl::ext::intel::esimd;

template <int N>
inline SYCL_ESIMD_FUNCTION esimd::simd<float, N> esimd_bf16_to_f32(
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
    return esimd_bf16_to_f32<N>(esimd_f32_to_bf16_bits<N>(v));
}

struct VisionInvFreqTable {
    float v[24];
};

inline VisionInvFreqTable make_vision_inv_freq() noexcept {
    VisionInvFreqTable tbl{};
    for (int i = 0; i < 24; ++i) {
        tbl.v[i] = std::pow(10000.0f, -static_cast<float>(i) / 24.0f);
    }
    return tbl;
}

template <int N>
inline SYCL_ESIMD_FUNCTION void esimd_rotate_chunk(
    const std::uint16_t* src, const std::uint16_t* bias, std::uint16_t* dst,
    const esimd::simd<float, N>& c, const esimd::simd<float, N>& s) noexcept {
    const auto a_raw = esimd::block_load<std::uint16_t, N>(
        src, esimd::properties{esimd::alignment<16>});
    const auto b_raw = esimd::block_load<std::uint16_t, N>(
        src + 48, esimd::properties{esimd::alignment<16>});
    const auto ab_raw = esimd::block_load<std::uint16_t, N>(
        bias, esimd::properties{esimd::alignment<16>});
    const auto bb_raw = esimd::block_load<std::uint16_t, N>(
        bias + 48, esimd::properties{esimd::alignment<16>});
    const auto x = esimd_round_bf16<N>(esimd_bf16_to_f32<N>(a_raw) + esimd_bf16_to_f32<N>(ab_raw));
    const auto y = esimd_round_bf16<N>(esimd_bf16_to_f32<N>(b_raw) + esimd_bf16_to_f32<N>(bb_raw));
    esimd::block_store<std::uint16_t, N>(dst, esimd_f32_to_bf16_bits<N>(x * c - y * s),
                                         esimd::properties{esimd::alignment<16>});
    esimd::block_store<std::uint16_t, N>(dst + 48, esimd_f32_to_bf16_bits<N>(x * s + y * c),
                                         esimd::properties{esimd::alignment<16>});
}

template <int N>
inline SYCL_ESIMD_FUNCTION void esimd_add_bias_chunk(const std::uint16_t* src,
                                                     const std::uint16_t* bias,
                                                     std::uint16_t* dst) noexcept {
    const auto a_raw = esimd::block_load<std::uint16_t, N>(
        src, esimd::properties{esimd::alignment<16>});
    const auto ab_raw = esimd::block_load<std::uint16_t, N>(
        bias, esimd::properties{esimd::alignment<16>});
    esimd::block_store<std::uint16_t, N>(
        dst, esimd_f32_to_bf16_bits<N>(esimd_bf16_to_f32<N>(a_raw) + esimd_bf16_to_f32<N>(ab_raw)),
        esimd::properties{esimd::alignment<16>});
}

struct Check {
    const char* op;
    Device device;

    common::operand::Range operator()(const Tensor& t, std::initializer_list<int> shape,
                                      const char* name, DType type = DType::BF16) const {
        common::operand::tensor(t, type, shape, 16, op, name, device);
        return common::operand::range(t, op);
    }
};

struct VisionQkvBiasRopeKernel {};
struct VisionPixelShuffleKernel {};

} // namespace

void vision_qkv_bias_rope(const Tensor& packed, const Tensor& qb, const Tensor& kb,
                          const Tensor& vb, const Tensor& positions, Tensor& q, Tensor& k,
                          Tensor& v, CudaExecutionView execution) {
    const int n = packed.ne[1];
    const Check check{"vision_qkv_bias_rope", execution.device()};
    const std::array ranges{check(packed, {4608, n}, "packed"),
                            check(qb, {1536}, "query bias"),
                            check(kb, {1536}, "key bias"),
                            check(vb, {1536}, "value bias"),
                            check(positions, {2, n}, "positions", DType::I32),
                            check(q, {96, 16, n}, "q"),
                            check(k, {96, 16, n}, "k"),
                            check(v, {96, 16, n}, "v")};
    common::operand::disjoint(ranges, check.op);

    auto& queue              = sycl_detail::queue_from(execution);
    const auto* packed_ptr   = static_cast<const std::uint16_t*>(packed.data);
    const auto* qb_ptr       = static_cast<const std::uint16_t*>(qb.data);
    const auto* kb_ptr       = static_cast<const std::uint16_t*>(kb.data);
    const auto* vb_ptr       = static_cast<const std::uint16_t*>(vb.data);
    const auto* pos_ptr      = static_cast<const std::int32_t*>(positions.data);
    auto* q_ptr              = static_cast<std::uint16_t*>(q.data);
    auto* k_ptr              = static_cast<std::uint16_t*>(k.data);
    auto* v_ptr              = static_cast<std::uint16_t*>(v.data);
    const VisionInvFreqTable inv_freq = make_vision_inv_freq();
    constexpr int kWorkGroup = 16; // 16 ESIMD HW threads = 16 heads of 1 token (0 SLM, 0 barriers!)

    queue.submit([&](sycl::handler& h) {
        h.parallel_for<VisionQkvBiasRopeKernel>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(n) * kWorkGroup),
                              sycl::range<1>(kWorkGroup)),
            [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                const std::size_t t = item.get_group(0);
                const int head      = static_cast<int>(item.get_local_id(0));
                const float px      = static_cast<float>(pos_ptr[2 * t]);
                const float py      = static_cast<float>(pos_ptr[2 * t + 1]);

                esimd::simd<float, 32> freq_lo;
                esimd::simd<float, 16> freq_hi;
                esimd::simd<float, 32> coord_lo;
#pragma unroll
                for (int i = 0; i < 24; ++i) {
                    freq_lo[i]  = inv_freq.v[i];
                    coord_lo[i] = px;
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    freq_lo[24 + i]  = inv_freq.v[i];
                    coord_lo[24 + i] = py;
                }
#pragma unroll
                for (int i = 0; i < 16; ++i) { freq_hi[i] = inv_freq.v[8 + i]; }

                const auto ang_lo = coord_lo * freq_lo;
                const auto ang_hi = esimd::simd<float, 16>(py) * freq_hi;
                const auto c_lo   = esimd_round_bf16<32>(esimd::cos(ang_lo));
                const auto s_lo   = esimd_round_bf16<32>(esimd::sin(ang_lo));
                const auto c_hi   = esimd_round_bf16<16>(esimd::cos(ang_hi));
                const auto s_hi   = esimd_round_bf16<16>(esimd::sin(ang_hi));

                const std::size_t h_off = static_cast<std::size_t>(head) * 96ULL;
                const auto* src         = packed_ptr + t * 4608ULL + h_off;
                auto* q_dst             = q_ptr + t * 1536ULL + h_off;
                auto* k_dst             = k_ptr + t * 1536ULL + h_off;
                auto* v_dst             = v_ptr + t * 1536ULL + h_off;

                esimd_rotate_chunk<32>(src, qb_ptr + h_off, q_dst, c_lo, s_lo);
                esimd_rotate_chunk<16>(src + 32, qb_ptr + h_off + 32, q_dst + 32, c_hi, s_hi);
                esimd_rotate_chunk<32>(src + 1536, kb_ptr + h_off, k_dst, c_lo, s_lo);
                esimd_rotate_chunk<16>(src + 1536 + 32, kb_ptr + h_off + 32, k_dst + 32, c_hi,
                                       s_hi);
                esimd_add_bias_chunk<32>(src + 3072, vb_ptr + h_off, v_dst);
                esimd_add_bias_chunk<32>(src + 3072 + 32, vb_ptr + h_off + 32, v_dst + 32);
                esimd_add_bias_chunk<32>(src + 3072 + 64, vb_ptr + h_off + 64, v_dst + 64);
            });
    });
}

void vision_pixel_shuffle(const Tensor& patches, const Tensor& rows, Tensor& output,
                          CudaExecutionView execution) {
    const int f = output.ne[1];
    if (f <= 0 || f > std::numeric_limits<std::int32_t>::max() / 4) {
        throw std::invalid_argument("vision_pixel_shuffle: invalid F");
    }
    const Check check{"vision_pixel_shuffle", execution.device()};
    const std::array ranges{check(patches, {1536, 4 * f}, "patches"),
                            check(rows, {4, f}, "rows", DType::I32),
                            check(output, {6144, f}, "output")};
    common::operand::disjoint(ranges, check.op);

    auto& queue              = sycl_detail::queue_from(execution);
    const auto* patches_ptr  = static_cast<const std::uint16_t*>(patches.data);
    const auto* rows_ptr     = static_cast<const sycl::int4*>(rows.data);
    auto* out_ptr            = static_cast<sycl::ushort4*>(output.data);
    constexpr int kWorkGroup = 256; // 16 SG16s

    queue.submit([&](sycl::handler& h) {
        h.parallel_for<VisionPixelShuffleKernel>(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(f) * kWorkGroup),
                              sycl::range<1>(kWorkGroup)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t t  = item.get_group(0);
                const int tid        = static_cast<int>(item.get_local_id(0));
                const sycl::int4 src = rows_ptr[t];
                const std::size_t r0 = static_cast<std::size_t>(src.x()) * 1536ULL;
                const std::size_t r1 = static_cast<std::size_t>(src.y()) * 1536ULL;
                const std::size_t r2 = static_cast<std::size_t>(src.z()) * 1536ULL;
                const std::size_t r3 = static_cast<std::size_t>(src.w()) * 1536ULL;
                const std::size_t o  = t * 1536ULL;
                for (int ch = tid; ch < 1536; ch += kWorkGroup) {
                    out_ptr[o + ch] = sycl::ushort4(patches_ptr[r0 + ch], patches_ptr[r1 + ch],
                                                    patches_ptr[r2 + ch], patches_ptr[r3 + ch]);
                }
            });
    });
}

} // namespace ninfer::ops
