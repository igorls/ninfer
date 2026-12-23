#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace ninfer::ops::arc_b70::norm {

inline float bf16_bits_to_f32(std::uint16_t h) noexcept {
    return sycl::bit_cast<float>(static_cast<std::uint32_t>(h) << 16);
}

inline std::uint16_t f32_to_bf16_rn_bits(float f) noexcept {
    std::uint32_t u = sycl::bit_cast<std::uint32_t>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    }
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}

inline std::uint32_t pack_bf16x2_rn(float lo, float hi) noexcept {
    return static_cast<std::uint32_t>(f32_to_bf16_rn_bits(lo)) |
           (static_cast<std::uint32_t>(f32_to_bf16_rn_bits(hi)) << 16);
}

inline void unpack_bf16x8(const sycl::uint4& raw, float (&out)[8]) noexcept {
    out[0] = bf16_bits_to_f32(static_cast<std::uint16_t>(raw.x() & 0xffffu));
    out[1] = bf16_bits_to_f32(static_cast<std::uint16_t>(raw.x() >> 16));
    out[2] = bf16_bits_to_f32(static_cast<std::uint16_t>(raw.y() & 0xffffu));
    out[3] = bf16_bits_to_f32(static_cast<std::uint16_t>(raw.y() >> 16));
    out[4] = bf16_bits_to_f32(static_cast<std::uint16_t>(raw.z() & 0xffffu));
    out[5] = bf16_bits_to_f32(static_cast<std::uint16_t>(raw.z() >> 16));
    out[6] = bf16_bits_to_f32(static_cast<std::uint16_t>(raw.w() & 0xffffu));
    out[7] = bf16_bits_to_f32(static_cast<std::uint16_t>(raw.w() >> 16));
}

inline sycl::uint4 pack_bf16x8_rn(const float (&in)[8]) noexcept {
    return sycl::uint4(pack_bf16x2_rn(in[0], in[1]), pack_bf16x2_rn(in[2], in[3]),
                       pack_bf16x2_rn(in[4], in[5]), pack_bf16x2_rn(in[6], in[7]));
}

inline std::uint32_t add_bf16x2_bits(std::uint32_t x, std::uint32_t y) noexcept {
    const float r0 = bf16_bits_to_f32(static_cast<std::uint16_t>(x & 0xffffu)) +
                     bf16_bits_to_f32(static_cast<std::uint16_t>(y & 0xffffu));
    const float r1 = bf16_bits_to_f32(static_cast<std::uint16_t>(x >> 16)) +
                     bf16_bits_to_f32(static_cast<std::uint16_t>(y >> 16));
    return pack_bf16x2_rn(r0, r1);
}

inline sycl::uint4 add_bf16x8_bits(const sycl::uint4& x, const sycl::uint4& y) noexcept {
    return sycl::uint4(add_bf16x2_bits(x.x(), y.x()), add_bf16x2_bits(x.y(), y.y()),
                       add_bf16x2_bits(x.z(), y.z()), add_bf16x2_bits(x.w(), y.w()));
}

// Shared exact RMSNorm reduction & epilogue primitives used identically by both
// ops::rmsnorm and ops::post_rmsnorm_residual_add_rmsnorm so fused == unfused is 0-bit exact.
inline float sum_sq_u4(const sycl::uint4& raw, float acc) noexcept {
    float v[8];
    unpack_bf16x8(raw, v);
#pragma unroll
    for (int k = 0; k < 8; ++k) { acc = sycl::fma(v[k], v[k], acc); }
    return acc;
}

template <bool UnitOffset>
inline sycl::uint4 apply_rmsnorm_u4(const sycl::uint4& x_raw, const sycl::uint4& w_raw,
                                    float inv) noexcept {
    float x[8], w[8], o[8];
    unpack_bf16x8(x_raw, x);
    unpack_bf16x8(w_raw, w);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float g = UnitOffset ? (1.0f + w[k]) : w[k];
        o[k]          = (x[k] * inv) * g;
    }
    return pack_bf16x8_rn(o);
}

template <bool UnitOffset>
inline std::uint16_t apply_rmsnorm_scalar(std::uint16_t x_bits, std::uint16_t w_bits,
                                          float inv) noexcept {
    const float xv = bf16_bits_to_f32(x_bits);
    const float wv = bf16_bits_to_f32(w_bits);
    const float g  = UnitOffset ? (1.0f + wv) : wv;
    return f32_to_bf16_rn_bits((xv * inv) * g);
}

inline float reduce_sg16_inv_rms(sycl::sub_group sg, float local_sum, std::int32_t d,
                                 float eps) noexcept {
    const float total = sycl::reduce_over_group(sg, local_sum, sycl::plus<float>());
    return sycl::rsqrt(total / static_cast<float>(d) + eps);
}

inline float reduce_wg256_inv_rms(sycl::nd_item<1> item, float* smem16, float local_sum,
                                  std::int32_t d, float eps) noexcept {
    auto sg                   = item.get_sub_group();
    const std::uint32_t sg_id = sg.get_group_linear_id();
    const std::uint32_t lane  = sg.get_local_linear_id();
    const float sg_sum        = sycl::reduce_over_group(sg, local_sum, sycl::plus<float>());
    if (lane == 0) { smem16[sg_id] = sg_sum; }
    sycl::group_barrier(item.get_group());
    const float total = sycl::reduce_over_group(sg, smem16[lane], sycl::plus<float>());
    return sycl::rsqrt(total / static_cast<float>(d) + eps);
}

// Route thresholds shared between rmsnorm() and post_rmsnorm_residual_add_rmsnorm().
inline constexpr std::int32_t kSg16MaxVecWidth = 512;  // <= 64 uint4 (<= 4 uint4 / lane)
inline constexpr std::int32_t kRegCacheMaxD    = 8192; // <= 1024 uint4 (<= 4 uint4 / thread @ WG256)

// Fused D=6656 RMSNorm + token-major Group-64 INT8 activation quantization launchers
// (implemented in post_rmsnorm_residual_add.cpp for zero-copy Q4_G64 AllowA8 pipelines).
void launch_post_rmsnorm_residual_add_rmsnorm_quant64_6656(
    sycl::queue& q, const std::uint16_t* residual, const std::uint16_t* branch,
    const std::uint16_t* post_weight, float post_eps, bool post_unit_offset,
    const std::uint16_t* next_weight, float next_eps, bool next_unit_offset,
    std::uint16_t* residual_out, std::int8_t* x_i8_out, float* x_scale_out, int cols,
    int k_stride, int t_scale_stride);

void launch_rmsnorm_quant64_6656(sycl::queue& q, const std::uint16_t* x,
                                 const std::uint16_t* weight, float eps, bool unit_offset,
                                 std::int8_t* x_i8_out, float* x_scale_out, int cols, int k_stride,
                                 int t_scale_stride);

} // namespace ninfer::ops::arc_b70::norm
