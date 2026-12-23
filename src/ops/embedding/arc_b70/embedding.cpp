#include "ninfer/ops/embedding.h"

#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/math.h"
#include "ops/common/quant/nvfp4.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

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

inline sycl::uint4 pack_bf16x8_rn(const float (&in)[8]) noexcept {
    return sycl::uint4(pack_bf16x2_rn(in[0], in[1]), pack_bf16x2_rn(in[2], in[3]),
                       pack_bf16x2_rn(in[4], in[5]), pack_bf16x2_rn(in[6], in[7]));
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

inline float load_fp16_unaligned(const std::uint8_t* ptr) noexcept {
    const std::uint16_t bits = static_cast<std::uint16_t>(ptr[0]) |
                               (static_cast<std::uint16_t>(ptr[1]) << 8);
    return static_cast<float>(sycl::bit_cast<sycl::half>(bits));
}

inline float decode_e2m1(std::uint32_t nibble) noexcept {
    // Exact 2*mag nibbles for codes 0..7: {0, 1, 2, 3, 4, 6, 8, 12} packed in a 32-bit immediate.
    // Avoids indexed private/constant arrays that can emit GRF-indirect or scratch loads on Xe2.
    const std::uint32_t twice = (0xC8643210u >> ((nibble & 7u) << 2)) & 0xfu;
    const float mag           = static_cast<float>(twice) * 0.5f;
    return (nibble & 8u) ? -mag : mag;
}

inline float decode_e4m3fn(std::uint8_t s) noexcept {
    const std::uint32_t sign = (static_cast<std::uint32_t>(s) & 0x80u) << 24;
    const std::uint32_t exp  = (s >> 3) & 0x0fu;
    const std::uint32_t mant = s & 0x07u;
    if (exp == 0u) {
        const float mag = static_cast<float>(mant) * 0x1p-9f;
        return sign ? -mag : mag;
    }
    const std::uint32_t bits = sign | ((exp + 120u) << 23) | (mant << 20);
    return sycl::bit_cast<float>(bits);
}

inline int unpack_q6_code(const std::uint8_t* codes, const std::uint8_t* high, int index) noexcept {
    const std::uint8_t low_byte   = codes[index >> 1];
    const std::uint32_t low       = (index & 1) ? (low_byte >> 4) : (low_byte & 0x0fu);
    const int high_pos            = index * 2;
    const std::uint32_t high_bits = (high[high_pos >> 3] >> (high_pos & 7)) & 0x03u;
    const std::uint32_t value     = low | (high_bits << 4);
    return (value & 0x20u) ? static_cast<int>(value) - 64 : static_cast<int>(value);
}

std::int32_t align_up_i32(std::int32_t x, std::int32_t m) {
    const std::int64_t y =
        common::round_up(static_cast<std::int64_t>(x), static_cast<std::int64_t>(m));
    if (y > std::numeric_limits<std::int32_t>::max()) {
        throw std::overflow_error("embedding: padded shape overflows int32");
    }
    return static_cast<std::int32_t>(y);
}

void require_ids_shape(const Tensor& ids) {
    if (ids.ne[1] != 1 || ids.ne[2] != 1 || ids.ne[3] != 1) {
        throw std::invalid_argument("embedding: ids must have shape [T]");
    }
}

void require_out_shape(const Tensor& ids, const Tensor& out) {
    if (out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("embedding: out must have shape [d,T]");
    }
    if (out.ne[1] != ids.ne[0]) {
        throw std::invalid_argument("embedding: out T dimension must match ids");
    }
}

void require_weight_2d(const Weight& table) {
    if (table.ndim != 2) { throw std::invalid_argument("embedding: table must be 2-D [vocab,d]"); }
    if (table.shape[0] <= 0 || table.shape[1] <= 0) {
        throw std::invalid_argument("embedding: table shape must be positive");
    }
}

void require_dense_metadata(const Weight& table, const Tensor& out) {
    if (table.layout != QuantLayout::Contiguous) {
        throw std::invalid_argument("embedding: BF16 table must be Contiguous");
    }
    require_weight_2d(table);
    if (table.shape[1] != out.ne[0]) {
        throw std::invalid_argument("embedding: dense table d must match out.ne[0]");
    }
    if (table.qhigh != nullptr || table.high_plane_bytes != 0) {
        throw std::invalid_argument("embedding: dense table high plane must be null");
    }
    const std::uint64_t expected = common::operand::bytes(
        common::operand::bytes(static_cast<std::uint64_t>(table.shape[0]),
                               static_cast<std::uint64_t>(table.shape[1]), "embedding"),
        2, "embedding");
    if (table.payload_bytes != 0 && table.payload_bytes < expected) {
        throw std::invalid_argument("embedding: dense payload is too small");
    }
}

void require_q6_metadata(const Weight& table, const Tensor& out) {
    if (table.layout != QuantLayout::RowSplit) {
        throw std::invalid_argument("embedding: Q6_G64_FP16 table must be RowSplit");
    }
    require_weight_2d(table);
    if (table.group_size != 64 || table.group != 64) {
        throw std::invalid_argument("embedding: Q6_G64_FP16 table group must be 64");
    }
    if (table.scale_dtype != DType::FP16) {
        throw std::invalid_argument("embedding: Q6_G64_FP16 table scale dtype must be FP16");
    }
    if (table.padded_shape[0] != table.shape[0] ||
        table.padded_shape[1] != align_up_i32(table.shape[1], 128)) {
        throw std::invalid_argument("embedding: Q6_G64_FP16 padded shape is invalid");
    }
    if (table.shape[1] != out.ne[0]) {
        throw std::invalid_argument("embedding: Q6_G64_FP16 table d must match out.ne[0]");
    }
    const std::uint64_t kg = static_cast<std::uint64_t>(table.padded_shape[1] / 64);
    const std::uint64_t nibble_plane_bytes = common::operand::bytes(
        common::operand::bytes(static_cast<std::uint64_t>(table.shape[0]), kg, "embedding"), 32,
        "embedding");
    const std::uint64_t high_plane_bytes = common::operand::bytes(
        common::operand::bytes(static_cast<std::uint64_t>(table.shape[0]), kg, "embedding"), 16,
        "embedding");
    const std::uint64_t scale_plane_bytes = common::operand::bytes(
        common::operand::bytes(static_cast<std::uint64_t>(table.shape[0]), kg, "embedding"), 2,
        "embedding");
    const std::uint64_t high_plane_off = ((nibble_plane_bytes + 255u) / 256u) * 256u;
    const std::uint64_t scale_plane_off =
        high_plane_off + ((high_plane_bytes + 255u) / 256u) * 256u;
    const std::uint64_t expected = scale_plane_off + scale_plane_bytes;
    if (table.payload_bytes != 0 && table.payload_bytes < expected) {
        throw std::invalid_argument("embedding: Q6_G64_FP16 payload is too small");
    }
    if (table.qdata == nullptr || table.qhigh == nullptr || table.scales == nullptr) {
        throw std::invalid_argument("embedding: Q6_G64_FP16 planes must be non-null");
    }
    if (table.high_plane_bytes < high_plane_bytes) {
        throw std::invalid_argument("embedding: Q6_G64_FP16 high plane is too small");
    }
}

void require_q8_metadata(const Weight& table, const Tensor& out) {
    if (table.layout != QuantLayout::RowSplit) {
        throw std::invalid_argument("embedding: Q8_G32_FP16 table must be RowSplit");
    }
    require_weight_2d(table);
    if (table.group_size != 32 || table.group != 32) {
        throw std::invalid_argument("embedding: Q8_G32_FP16 table group must be 32");
    }
    if (table.scale_dtype != DType::FP16) {
        throw std::invalid_argument("embedding: Q8_G32_FP16 table scale dtype must be FP16");
    }
    if (table.padded_shape[0] != table.shape[0] ||
        table.padded_shape[1] != align_up_i32(table.shape[1], 128)) {
        throw std::invalid_argument("embedding: Q8_G32_FP16 padded shape is invalid");
    }
    if (table.shape[1] != out.ne[0]) {
        throw std::invalid_argument("embedding: Q8_G32_FP16 table d must match out.ne[0]");
    }
    const std::uint64_t kg               = static_cast<std::uint64_t>(table.padded_shape[1] / 32);
    const std::uint64_t code_plane_bytes = common::operand::bytes(
        common::operand::bytes(static_cast<std::uint64_t>(table.shape[0]), kg, "embedding"), 32,
        "embedding");
    const std::uint64_t scale_plane_bytes = common::operand::bytes(
        common::operand::bytes(static_cast<std::uint64_t>(table.shape[0]), kg, "embedding"), 2,
        "embedding");
    const std::uint64_t scale_plane_off = ((code_plane_bytes + 255u) / 256u) * 256u;
    const std::uint64_t expected        = scale_plane_off + scale_plane_bytes;
    if (table.payload_bytes != 0 && table.payload_bytes < expected) {
        throw std::invalid_argument("embedding: Q8_G32_FP16 payload is too small");
    }
    if (table.qdata == nullptr || table.scales == nullptr) {
        throw std::invalid_argument("embedding: Q8_G32_FP16 planes must be non-null");
    }
    if (table.qhigh != nullptr || table.high_plane_bytes != 0) {
        throw std::invalid_argument("embedding: Q8_G32_FP16 high plane must be empty");
    }
}

void require_fp8_metadata(const Weight& table, const Tensor& out) {
    constexpr std::int32_t kVocabulary = 248320;
    const bool valid_hidden            = table.k == 5120 || table.k == 2048;
    if (table.n != kVocabulary || !valid_hidden || out.ne[0] != table.k) {
        throw std::invalid_argument("embedding: unsupported FP8 table shape");
    }
    if (!common::operand::aligned(out.data, 4)) {
        throw std::invalid_argument("embedding: FP8 output must be 4-byte aligned");
    }
    (void)common::validate_fp8_weight(table, "embedding");
}

bool is_empty_T(const Tensor& ids, const Tensor& out) { return ids.ne[0] == 0 || out.ne[1] == 0; }

void require_non_empty_tensors(const Tensor& ids, const Tensor& out) {
    if (!ids.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("embedding: ids/out must be contiguous");
    }
    if (ids.data == nullptr || out.data == nullptr) {
        throw std::invalid_argument("embedding: ids/out data must be non-null");
    }
}

void check_non_overlap(const Tensor& ids, const Weight& table, const Tensor& out) {
    const auto out_r = common::operand::range(out, "embedding");
    common::operand::disjoint(out_r, common::operand::range(ids, "embedding"), "embedding");
    if (table.payload != nullptr && table.payload_bytes > 0) {
        common::operand::disjoint(
            out_r, common::operand::range(table.payload, table.payload_bytes, "embedding"),
            "embedding");
    } else if (table.qtype == QType::BF16 && table.qdata != nullptr) {
        const std::size_t dense_bytes = common::operand::bytes(
            common::operand::bytes(static_cast<std::uint64_t>(table.shape[0]),
                                   static_cast<std::uint64_t>(table.shape[1]), "embedding"),
            2, "embedding");
        common::operand::disjoint(
            out_r, common::operand::range(table.qdata, dense_bytes, "embedding"), "embedding");
    }
}

constexpr std::size_t kWg         = 256;
constexpr std::int64_t kMaxGroups = 16384;

std::size_t clamp_groups(std::int64_t items) {
    return static_cast<std::size_t>(std::min<std::int64_t>(
        kMaxGroups, std::max<std::int64_t>(1, common::div_up(items, static_cast<std::int64_t>(kWg)))));
}

template <bool Scaled>
void launch_bf16(const Tensor& ids, const Weight& table, float scale, Tensor& out, sycl::queue& q) {
    const std::int32_t d = out.ne[0];
    const std::int32_t t = ids.ne[0];
    const auto* id_ptr   = static_cast<const std::int32_t*>(ids.data);

    if ((d % 8) == 0 && common::operand::aligned(table.qdata, 16) &&
        common::operand::aligned(out.data, 16)) {
        const std::int32_t vecs   = d / 8;
        const std::int64_t full_t = common::div_up(static_cast<std::int64_t>(vecs),
                                                   static_cast<std::int64_t>(kWg));
        const std::size_t tiles   = static_cast<std::size_t>(std::min<std::int64_t>(full_t, 4));
        const auto* tbl_u4        = static_cast<const sycl::uint4*>(table.qdata);
        auto* out_u4              = static_cast<sycl::uint4*>(out.data);
        q.parallel_for(
            sycl::nd_range<2>({static_cast<std::size_t>(t), tiles * kWg}, {1, kWg}),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int64_t tok    = static_cast<std::int64_t>(item.get_group(0));
                const std::int64_t row    = static_cast<std::int64_t>(id_ptr[tok]);
                const std::int64_t src_b  = row * vecs;
                const std::int64_t dst_b  = tok * vecs;
                const std::int32_t start  = static_cast<std::int32_t>(item.get_global_id(1));
                const std::int32_t stride = static_cast<std::int32_t>(item.get_global_range(1));
                for (std::int32_t v = start; v < vecs; v += stride) {
                    const sycl::uint4 raw = tbl_u4[src_b + v];
                    if constexpr (!Scaled) {
                        out_u4[dst_b + v] = raw;
                    } else {
                        float f[8];
                        unpack_bf16x8(raw, f);
#pragma unroll
                        for (int k = 0; k < 8; ++k) { f[k] *= scale; }
                        out_u4[dst_b + v] = pack_bf16x8_rn(f);
                    }
                }
            });
        return;
    }

    const std::int64_t n     = static_cast<std::int64_t>(d) * t;
    const std::size_t groups = clamp_groups(n);
    const auto* tbl_u16      = static_cast<const std::uint16_t*>(table.qdata);
    auto* out_u16            = static_cast<std::uint16_t*>(out.data);
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
            const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
            for (std::int64_t i = start; i < n; i += stride) {
                const std::int64_t tok  = i / d;
                const std::int32_t k    = static_cast<std::int32_t>(i - tok * d);
                const std::uint16_t raw = tbl_u16[static_cast<std::int64_t>(id_ptr[tok]) * d + k];
                if constexpr (!Scaled) {
                    out_u16[i] = raw;
                } else {
                    out_u16[i] = f32_to_bf16_rn_bits(bf16_bits_to_f32(raw) * scale);
                }
            }
        });
}

template <bool Scaled>
void launch_nvfp4_mul(const Tensor& ids, const Weight& table, float out_scale, Tensor& out,
                      sycl::queue& q) {
    const std::int32_t width       = table.k;
    const std::int32_t packs       = width / 8;
    const std::int32_t t           = ids.ne[0];
    const std::int64_t total_packs = static_cast<std::int64_t>(packs) * t;
    const std::size_t groups       = clamp_groups(total_packs);
    const auto* id_ptr             = static_cast<const std::int32_t*>(ids.data);
    const auto* codes              = static_cast<const std::uint32_t*>(table.qdata);
    const auto* scales             = static_cast<const std::uint8_t*>(table.scales);
    const float multiplier         = table.weight_scale;

    if (common::operand::aligned(out.data, 16)) {
        const std::int64_t full_t = common::div_up(static_cast<std::int64_t>(packs),
                                                   static_cast<std::int64_t>(kWg));
        const std::size_t tiles   = static_cast<std::size_t>(
            (static_cast<std::int64_t>(t) * full_t <= 2048) ? full_t : 1);
        const auto* scales_u32 = static_cast<const std::uint32_t*>(table.scales);
        auto* out_u4           = static_cast<sycl::uint4*>(out.data);
        q.parallel_for(
            sycl::nd_range<2>({static_cast<std::size_t>(t), tiles * kWg}, {1, kWg}),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg                   = item.get_sub_group();
                const std::uint32_t lane  = sg.get_local_linear_id();
                const std::int64_t tok    = static_cast<std::int64_t>(item.get_group(0));
                const std::int32_t row    = id_ptr[tok];
                const std::int64_t row_b  = static_cast<std::int64_t>(row) * packs;
                const std::int64_t dst_b  = tok * packs;
                const std::int32_t stride = static_cast<std::int32_t>(item.get_global_range(1));
                const std::int32_t sg_init =
                    static_cast<std::int32_t>(item.get_global_id(1)) - static_cast<std::int32_t>(lane);
                const std::int64_t row_scale_base =
                    static_cast<std::int64_t>((row / 128) * (width / 64)) * 128 +
                    static_cast<std::int64_t>((row & 31) * 4 + ((row & 127) >> 5));

                for (std::int32_t sg_base = sg_init; sg_base < packs; sg_base += stride) {
                    const std::int32_t p = sg_base + static_cast<std::int32_t>(lane);
                    std::uint32_t sw     = 0u;
                    if ((lane == 0u || lane == 8u) && p < packs) {
                        sw = scales_u32[row_scale_base + static_cast<std::int64_t>(p >> 3) * 128];
                    }
                    const std::uint32_t tile_scales = sycl::select_from_group(sg, sw, lane & 8u);
                    if (p < packs) {
                        const std::uint32_t w32 = codes[row_b + p];
                        const std::uint8_t s_u8 = static_cast<std::uint8_t>(
                            (tile_scales >> (((lane >> 1) & 3u) * 8u)) & 0xffu);
                        const float gs    = decode_e4m3fn(s_u8) * multiplier;
                        const float s_eff = Scaled ? (gs * out_scale) : gs;
                        float vals[8];
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            vals[k] = decode_e2m1((w32 >> (4 * k)) & 0x0fu) * s_eff;
                        }
                        out_u4[dst_b + p] = pack_bf16x8_rn(vals);
                    }
                }
            });
        return;
    }

    auto* out_u16 = static_cast<std::uint16_t*>(out.data);
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
            const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
            for (std::int64_t idx = start; idx < total_packs; idx += stride) {
                const std::int64_t tok  = idx / packs;
                const std::int32_t p    = static_cast<std::int32_t>(idx - tok * packs);
                const std::int32_t row  = id_ptr[tok];
                const std::uint32_t w32 = codes[static_cast<std::int64_t>(row) * packs + p];
                const std::uint8_t s_u8 =
                    scales[common::nvfp4_scale_byte_offset(row, p >> 1, width)];
                const float grp_scale  = decode_e4m3fn(s_u8);
                const std::int64_t dst = tok * width + static_cast<std::int64_t>(p) * 8;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float v = decode_e2m1((w32 >> (4 * k)) & 0x0fu) * grp_scale;
                    const float r = Scaled ? ((v * multiplier) * out_scale) : (v * multiplier);
                    out_u16[dst + k] = f32_to_bf16_rn_bits(r);
                }
            }
        });
}

template <bool Scaled>
void launch_q8(const Tensor& ids, const Weight& table, float out_scale, Tensor& out,
               sycl::queue& q) {
    const std::int32_t d        = out.ne[0];
    const std::int32_t t        = ids.ne[0];
    const std::int32_t padded_d = table.padded_shape[1];
    const std::int32_t kg       = padded_d / 32;
    const auto* id_ptr          = static_cast<const std::int32_t*>(ids.data);
    const auto* codes           = static_cast<const std::uint8_t*>(table.qdata);
    const auto* scales          = static_cast<const std::uint8_t*>(table.scales);

    if (d == padded_d && common::operand::aligned(table.qdata, 8) &&
        common::operand::aligned(out.data, 16)) {
        const std::int32_t packs       = d / 8;
        const std::int64_t total_packs = static_cast<std::int64_t>(packs) * t;
        const std::size_t groups       = clamp_groups(total_packs);
        const auto* codes_u2           = static_cast<const sycl::uint2*>(table.qdata);
        auto* out_u4                   = static_cast<sycl::uint4*>(out.data);
        q.parallel_for(
            sycl::nd_range<1>(groups * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
                const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
                for (std::int64_t idx = start; idx < total_packs; idx += stride) {
                    const std::int64_t tok = idx / packs;
                    const std::int32_t p   = static_cast<std::int32_t>(idx - tok * packs);
                    const std::int32_t row = id_ptr[tok];
                    const std::int64_t g_idx =
                        static_cast<std::int64_t>(row) * kg + (p >> 2);
                    const float grp_scale = load_fp16_unaligned(scales + g_idx * 2);
                    const sycl::uint2 raw = codes_u2[static_cast<std::int64_t>(row) * packs + p];
                    float vals[8];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const auto c0 = static_cast<std::int8_t>((raw.x() >> (8 * k)) & 0xffu);
                        const auto c1 = static_cast<std::int8_t>((raw.y() >> (8 * k)) & 0xffu);
                        const float v0 = static_cast<float>(c0) * grp_scale;
                        const float v1 = static_cast<float>(c1) * grp_scale;
                        vals[k]        = Scaled ? (v0 * out_scale) : v0;
                        vals[k + 4]    = Scaled ? (v1 * out_scale) : v1;
                    }
                    out_u4[idx] = pack_bf16x8_rn(vals);
                }
            });
        return;
    }

    const std::int64_t n     = static_cast<std::int64_t>(d) * t;
    const std::size_t groups = clamp_groups(n);
    auto* out_u16            = static_cast<std::uint16_t*>(out.data);
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
            const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
            for (std::int64_t i = start; i < n; i += stride) {
                const std::int64_t tok   = i / d;
                const std::int32_t k     = static_cast<std::int32_t>(i - tok * d);
                const std::int32_t row   = id_ptr[tok];
                const std::int32_t g     = k / 32;
                const std::int32_t lane  = k - g * 32;
                const std::int64_t g_idx = static_cast<std::int64_t>(row) * kg + g;
                const float grp_scale    = load_fp16_unaligned(scales + g_idx * 2);
                const auto code          = static_cast<std::int8_t>(codes[g_idx * 32 + lane]);
                const float v            = static_cast<float>(code) * grp_scale;
                out_u16[i]               = f32_to_bf16_rn_bits(Scaled ? (v * out_scale) : v);
            }
        });
}

template <bool Scaled>
void launch_q6(const Tensor& ids, const Weight& table, float out_scale, Tensor& out,
               sycl::queue& q) {
    const std::int32_t d        = out.ne[0];
    const std::int32_t t        = ids.ne[0];
    const std::int32_t padded_d = table.padded_shape[1];
    const std::int32_t kg       = padded_d / 64;
    const std::int64_t n        = static_cast<std::int64_t>(d) * t;
    const std::size_t groups    = clamp_groups(n);
    const auto* id_ptr          = static_cast<const std::int32_t*>(ids.data);
    const auto* codes           = static_cast<const std::uint8_t*>(table.qdata);
    const auto* high            = static_cast<const std::uint8_t*>(table.qhigh);
    const auto* scales          = static_cast<const std::uint8_t*>(table.scales);
    auto* out_u16               = static_cast<std::uint16_t*>(out.data);

    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
            const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
            for (std::int64_t i = start; i < n; i += stride) {
                const std::int64_t tok   = i / d;
                const std::int32_t k     = static_cast<std::int32_t>(i - tok * d);
                const std::int32_t row   = id_ptr[tok];
                const std::int32_t g     = k / 64;
                const std::int32_t lane  = k - g * 64;
                const std::int64_t g_idx = static_cast<std::int64_t>(row) * kg + g;
                const float grp_scale    = load_fp16_unaligned(scales + g_idx * 2);
                const int code = unpack_q6_code(codes + g_idx * 32, high + g_idx * 16, lane);
                const float v  = static_cast<float>(code) * grp_scale;
                out_u16[i]     = f32_to_bf16_rn_bits(Scaled ? (v * out_scale) : v);
            }
        });
}

template <bool Scaled>
void launch_fp8(const Tensor& ids, const Weight& table, float out_scale, Tensor& out,
                sycl::queue& q) {
    const std::int32_t d     = out.ne[0];
    const std::int32_t t     = ids.ne[0];
    const auto* id_ptr       = static_cast<const std::int32_t*>(ids.data);
    const auto* row_scales   = static_cast<const std::uint16_t*>(table.scales);

    if ((d % 8) == 0 && common::operand::aligned(table.qdata, 8) &&
        common::operand::aligned(out.data, 16)) {
        const std::int32_t packs       = d / 8;
        const std::int64_t total_packs = static_cast<std::int64_t>(packs) * t;
        const std::size_t groups       = clamp_groups(total_packs);
        const auto* codes_u2           = static_cast<const sycl::uint2*>(table.qdata);
        auto* out_u4                   = static_cast<sycl::uint4*>(out.data);
        q.parallel_for(
            sycl::nd_range<1>(groups * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
                const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
                for (std::int64_t idx = start; idx < total_packs; idx += stride) {
                    const std::int64_t tok = idx / packs;
                    const std::int32_t p   = static_cast<std::int32_t>(idx - tok * packs);
                    const std::int32_t row = id_ptr[tok];
                    const float rscale =
                        Scaled ? (bf16_bits_to_f32(row_scales[row]) * out_scale)
                               : bf16_bits_to_f32(row_scales[row]);
                    const sycl::uint2 raw = codes_u2[static_cast<std::int64_t>(row) * packs + p];
                    float vals[8];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        vals[k] = decode_e4m3fn(static_cast<std::uint8_t>((raw.x() >> (8 * k)) & 0xffu)) *
                                  rscale;
                        vals[k + 4] =
                            decode_e4m3fn(static_cast<std::uint8_t>((raw.y() >> (8 * k)) & 0xffu)) *
                            rscale;
                    }
                    out_u4[idx] = pack_bf16x8_rn(vals);
                }
            });
        return;
    }

    // Guaranteed 4-byte aligned output by require_fp8_metadata (use uint32_t stores, never uint2).
    const std::int32_t words       = d / 4;
    const std::int64_t total_words = static_cast<std::int64_t>(words) * t;
    const std::size_t groups       = clamp_groups(total_words);
    const auto* codes_u32          = static_cast<const std::uint32_t*>(table.qdata);
    auto* out_u32                  = static_cast<std::uint32_t*>(out.data);
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
            const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
            for (std::int64_t idx = start; idx < total_words; idx += stride) {
                const std::int64_t tok  = idx / words;
                const std::int32_t w    = static_cast<std::int32_t>(idx - tok * words);
                const std::int32_t row  = id_ptr[tok];
                const float rscale = Scaled ? (bf16_bits_to_f32(row_scales[row]) * out_scale)
                                            : bf16_bits_to_f32(row_scales[row]);
                const std::uint32_t raw = codes_u32[static_cast<std::int64_t>(row) * words + w];
                const float v0 = decode_e4m3fn(static_cast<std::uint8_t>(raw & 0xffu)) * rscale;
                const float v1 =
                    decode_e4m3fn(static_cast<std::uint8_t>((raw >> 8) & 0xffu)) * rscale;
                const float v2 =
                    decode_e4m3fn(static_cast<std::uint8_t>((raw >> 16) & 0xffu)) * rscale;
                const float v3 =
                    decode_e4m3fn(static_cast<std::uint8_t>((raw >> 24) & 0xffu)) * rscale;
                out_u32[idx * 2]     = pack_bf16x2_rn(v0, v1);
                out_u32[idx * 2 + 1] = pack_bf16x2_rn(v2, v3);
            }
        });
}

template <bool Scaled>
void embedding_impl(const Tensor& ids, const Weight& table, float scale, Tensor& out,
                    CudaExecutionView execution) {
    if constexpr (Scaled) {
        if (!std::isfinite(scale)) {
            throw std::invalid_argument("embedding: scale must be finite");
        }
    }
    if (ids.device != execution.device() || table.device != execution.device() ||
        out.device != execution.device()) {
        throw std::invalid_argument("embedding: operands must belong to the execution device");
    }
    if (ids.dtype != DType::I32) { throw std::invalid_argument("embedding: ids must be I32"); }
    if (out.dtype != DType::BF16) { throw std::invalid_argument("embedding: out must be BF16"); }

    (void)common::operand::numel(ids, "embedding");
    (void)common::operand::numel(out, "embedding");
    require_ids_shape(ids);
    require_out_shape(ids, out);

    auto& q = sycl_detail::queue_from(execution);
    switch (table.qtype) {
    case QType::NVFP4_MUL:
        (void)common::validate_nvfp4_mul_weight(table, "embedding");
        if (table.k != out.ne[0]) {
            throw std::invalid_argument("embedding: NVFP4 table width must match output");
        }
        if (is_empty_T(ids, out)) { return; }
        require_non_empty_tensors(ids, out);
        check_non_overlap(ids, table, out);
        launch_nvfp4_mul<Scaled>(ids, table, scale, out, q);
        break;
    case QType::BF16:
        require_dense_metadata(table, out);
        if (is_empty_T(ids, out)) { return; }
        require_non_empty_tensors(ids, out);
        if (table.qdata == nullptr) {
            throw std::invalid_argument("embedding: dense table data must be non-null");
        }
        check_non_overlap(ids, table, out);
        launch_bf16<Scaled>(ids, table, scale, out, q);
        break;
    case QType::Q6_G64_FP16:
        require_q6_metadata(table, out);
        if (is_empty_T(ids, out)) { return; }
        require_non_empty_tensors(ids, out);
        check_non_overlap(ids, table, out);
        launch_q6<Scaled>(ids, table, scale, out, q);
        break;
    case QType::Q8_G32_FP16:
        require_q8_metadata(table, out);
        if (is_empty_T(ids, out)) { return; }
        require_non_empty_tensors(ids, out);
        check_non_overlap(ids, table, out);
        launch_q8<Scaled>(ids, table, scale, out, q);
        break;
    case QType::FP8_E4M3FN_ROW_BF16:
        require_fp8_metadata(table, out);
        if (is_empty_T(ids, out)) { return; }
        require_non_empty_tensors(ids, out);
        check_non_overlap(ids, table, out);
        launch_fp8<Scaled>(ids, table, scale, out, q);
        break;
    default:
        throw std::invalid_argument("embedding: unsupported table qtype");
    }
}

} // namespace

void embedding(const Tensor& ids, const Weight& table, Tensor& out, CudaExecutionView execution) {
    embedding_impl<false>(ids, table, 1.0f, out, execution);
}

void embedding(const Tensor& ids, const Weight& table, float scale, Tensor& out,
               CudaExecutionView execution) {
    embedding_impl<true>(ids, table, scale, out, execution);
}

} // namespace ninfer::ops
