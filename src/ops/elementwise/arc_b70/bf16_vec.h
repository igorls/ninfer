#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace ninfer::ops::arc_b70::elementwise {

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

} // namespace ninfer::ops::arc_b70::elementwise
