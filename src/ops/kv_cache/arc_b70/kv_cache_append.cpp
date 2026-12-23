#include "ninfer/ops/kv_cache_append.h"

#include "core/device.h"
#include "core/paged_kv_storage.h"
#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kSubGroupSize         = 16;
constexpr int kPageShift            = 6;
constexpr int kPageMask             = kPagedKVPageSize - 1;
constexpr std::int32_t kHeadDim     = 128;
constexpr std::int32_t kKVHeads     = 8;
constexpr std::int32_t kFullHeadDim = 256;
constexpr std::int32_t kMaximumBatch = 8;
constexpr std::int32_t kMaximumWidth = 16;
constexpr const char* kAppendOp       = "kv_cache_append";
constexpr const char* kPrefixAppendOp = "kv_cache_append_prefix";

// ---------------------------------------------------------------------------
// Exact device float & quantization codecs (bit-exact with host oracle)
// ---------------------------------------------------------------------------

inline float bf16_bits_to_f32(std::uint16_t bits) noexcept {
    return sycl::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

inline std::uint16_t f32_to_f16_bits(float value) noexcept {
    return sycl::bit_cast<std::uint16_t>(static_cast<sycl::half>(value));
}

inline float f16_bits_to_f32(std::uint16_t bits) noexcept {
    return static_cast<float>(sycl::bit_cast<sycl::half>(bits));
}

inline sycl::uint4 bf16x8_to_f16x8_u4(sycl::uint4 packed) noexcept {
    const std::uint32_t in[4] = {packed.x(), packed.y(), packed.z(), packed.w()};
    std::uint32_t out[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float f0         = bf16_bits_to_f32(static_cast<std::uint16_t>(in[i] & 0xffffu));
        const float f1         = bf16_bits_to_f32(static_cast<std::uint16_t>(in[i] >> 16));
        const std::uint32_t h0 = f32_to_f16_bits(f0);
        const std::uint32_t h1 = f32_to_f16_bits(f1);
        out[i]                 = h0 | (h1 << 16);
    }
    return sycl::uint4(out[0], out[1], out[2], out[3]);
}

// Exact Sylvester normalized D256 Hadamard on SG16 (matching normalized_hadamard_d256_host order).
// Lane l (0..15) holds v[2*b] = elem[32*b + l], v[2*b + 1] = elem[32*b + l + 16] for b = 0..7.
inline void normalized_hadamard_d256_sg16(sycl::sub_group sg, int lane, float (&v)[16]) noexcept {
    // Stage 1a: within each 32-element block, strides 1, 2, 4, 8 across the 16 lanes.
#pragma unroll
    for (int stride = 1; stride <= 8; stride <<= 1) {
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const float x    = v[r];
            const float peer = sycl::permute_group_by_xor(sg, x, stride);
            v[r]             = (lane & stride) == 0 ? (x + peer) : (peer - x);
        }
    }
    // Stage 1b: stride 16 within each 32-element block is in-register between v[2*b] and v[2*b+1].
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        const float lo = v[2 * b];
        const float hi = v[2 * b + 1];
        v[2 * b]       = lo + hi;
        v[2 * b + 1]   = lo - hi;
    }
    // Stage 2: across the 8 blocks of 32 (span = 1, 2, 4), in-register!
#pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
#pragma unroll
        for (int base = 0; base < 8; base += 2 * span) {
#pragma unroll
            for (int off = 0; off < span; ++off) {
                const int b0 = base + off;
                const int b1 = b0 + span;
                const float lo0 = v[2 * b0], hi0 = v[2 * b1];
                const float lo1 = v[2 * b0 + 1], hi1 = v[2 * b1 + 1];
                v[2 * b0]     = lo0 + hi0;
                v[2 * b1]     = lo0 - hi0;
                v[2 * b0 + 1] = lo1 + hi1;
                v[2 * b1 + 1] = lo1 - hi1;
            }
        }
    }
    // Stage 3: 2^-4 normalization.
#pragma unroll
    for (int r = 0; r < 16; ++r) { v[r] *= 0x1p-4f; }
}

inline std::uint8_t encode_e4m3fn_rne_satfinite(float value) noexcept {
    const std::uint32_t u     = sycl::bit_cast<std::uint32_t>(value);
    const std::uint8_t sign   = static_cast<std::uint8_t>((u >> 24) & 0x80u);
    const std::uint32_t abs_u = u & 0x7fffffffu;
    if (abs_u >= 0x43e00000u) { // >= 448.0f (saturate finite)
        return static_cast<std::uint8_t>(sign | 0x7eu);
    }
    if (abs_u < 0x3c800000u) { // < 2^-6: subnormal (or rounds to min normal 0x08)
        const float mag     = sycl::bit_cast<float>(abs_u);
        const int sub_code  = static_cast<int>(sycl::rint(mag * 512.0f));
        return static_cast<std::uint8_t>(sign | static_cast<std::uint8_t>(sub_code));
    }
    const std::uint32_t exp_e4m3 = (abs_u >> 23) - 120u;
    const std::uint32_t mant     = (abs_u >> 20) & 7u;
    const std::uint32_t tail     = abs_u & 0xfffffu;
    const std::uint32_t inc =
        (tail > 0x80000u || (tail == 0x80000u && (mant & 1u) != 0u)) ? 1u : 0u;
    const std::uint32_t code = ((exp_e4m3 << 3) | mant) + inc;
    return static_cast<std::uint8_t>(sign | static_cast<std::uint8_t>(code));
}

inline float decode_e4m3fn_positive(std::uint8_t code) noexcept {
    const std::uint32_t exp  = (code >> 3) & 0x0fu;
    const std::uint32_t mant = code & 0x07u;
    if (exp == 0u) { return static_cast<float>(mant) * 0x1p-9f; }
    const std::uint32_t f32_bits = ((exp + 120u) << 23) | (mant << 20);
    return sycl::bit_cast<float>(f32_bits);
}

inline float div_f32_rn(float a, float b) noexcept {
    const std::uint32_t au = sycl::bit_cast<std::uint32_t>(a);
    if ((au & 0x7fffffffu) == 0u) { return a; }
    const float r0  = 1.0f / b;
    const float e0  = sycl::fma(-b, r0, 1.0f);
    const float r1  = sycl::fma(r0, e0, r0);
    const float e1  = sycl::fma(-b, r1, 1.0f);
    const float r2  = sycl::fma(r1, e1, r1);
    const float q0  = a * r2;
    const float rem = sycl::fma(-q0, b, a);
    return sycl::fma(rem, r2, q0);
}

inline std::uint8_t encode_e2m1_rne_satfinite(float value) noexcept {
    const std::uint32_t u = sycl::bit_cast<std::uint32_t>(value);
    const std::uint8_t sign = (u & 0x80000000u) != 0u ? 0x08u : 0u;
    const float mag         = sycl::bit_cast<float>(u & 0x7fffffffu);
    const std::uint8_t code = static_cast<std::uint8_t>(
        (mag > 0.25f) + (mag >= 0.75f) + (mag > 1.25f) + (mag >= 1.75f) + (mag > 2.5f) +
        (mag >= 3.5f) + (mag > 5.0f));
    return static_cast<std::uint8_t>(code | sign);
}

struct Fp8Ue8m0Scale {
    std::uint8_t scale;
    float inverse_scale;
};

inline Fp8Ue8m0Scale fp8_ue8m0_scale(float absmax) noexcept {
    if (absmax == 0.0f) { return {127u, 1.0f}; }
    const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(absmax);
    const int exponent       = sycl::max(
        0, static_cast<int>(bits >> 23) - 8 + static_cast<int>((bits & 0x7fffffu) > 0x600000u));
    return {static_cast<std::uint8_t>(exponent),
            sycl::bit_cast<float>(static_cast<std::uint32_t>(254 - exponent) << 23)};
}

inline std::int8_t int8_quant_code(float val, float inv_scale) noexcept {
    if (inv_scale == 0.0f) { return 0; }
    const int q = static_cast<int>(sycl::rint(val * inv_scale));
    return static_cast<std::int8_t>(sycl::clamp(q, -127, 127));
}

template <int Leading, int ElementBytes>
inline std::int64_t paged_record_offset(std::int64_t record, int head, int page_off,
                                        int component) noexcept {
    return record / ElementBytes +
           static_cast<std::int64_t>(Leading) * (kPagedKVPageSize * head + page_off) + component;
}

template <int Dim, int Capacity>
inline std::int64_t cyclic_offset(int position, int head, int padded_capacity,
                                  int component) noexcept {
    return component +
           static_cast<std::int64_t>(Dim) *
               ((position & (Capacity - 1)) + static_cast<std::int64_t>(padded_capacity) * head);
}

// ---------------------------------------------------------------------------
// D=128, Hkv=8 BF16/FP16 Kernels (DFlash2 Cyclic & Paged)
// ---------------------------------------------------------------------------

template <int Capacity>
struct KvAppendPrefixCyclicD128Kernel;

template <int Capacity>
struct KvAppendRaggedCyclicD128Kernel;

struct KvAppendPrefixPagedD128Kernel;
struct KvAppendRaggedPagedD128Kernel;

template <int Capacity>
void launch_prefix_cyclic_d128(const Tensor& k, const Tensor& v, const Tensor& positions,
                               const Tensor& counts, CyclicKVCacheLayerView cache,
                               KVCacheAppendPrefixExecutionEnvelope envelope, sycl::queue& q) {
    if (envelope.max_count == 0) { return; }
    static constexpr int kHeadsPerToken = kKVHeads;
    static constexpr int kSgsPerWg      = 8; // 1 token (8 heads) per WG = 128 threads
    static constexpr int kWgThreads     = kSgsPerWg * kSubGroupSize;

    const int width           = k.ne[2];
    const int batch           = k.ne[3];
    const int max_count       = static_cast<int>(envelope.max_count);
    const int min_count       = static_cast<int>(envelope.min_count);
    const int padded_capacity = static_cast<int>(cache.padded_capacity);

    const auto* k_p       = static_cast<const std::uint16_t*>(k.data);
    const auto* v_p       = static_cast<const std::uint16_t*>(v.data);
    const auto* pos_p     = static_cast<const std::int32_t*>(positions.data);
    const auto* cnt_p     = static_cast<const std::int32_t*>(counts.data);
    const auto* off_p     = static_cast<const std::int64_t*>(cache.k.records.byte_offsets.data);
    auto* cache_k_p       = common::operand::state_field_base<std::uint16_t>(cache.k);
    auto* cache_v_p       = common::operand::state_field_base<std::uint16_t>(cache.v);

    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<KvAppendPrefixCyclicD128Kernel<Capacity>>(
            sycl::nd_range<2>{
                sycl::range<2>{static_cast<std::size_t>(batch),
                               static_cast<std::size_t>(max_count) * kWgThreads},
                sycl::range<2>{1, kWgThreads}},
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                const int b     = static_cast<int>(it.get_group(0));
                const int token = static_cast<int>(it.get_group(1));
                const int count = cnt_p[b];
                if (count < min_count || count > max_count || token >= count) { return; }

                const int tid   = static_cast<int>(it.get_local_id(1));
                const int head  = tid >> 4; // 0..7
                const int lane  = tid & 15; // 0..15 -> 8 elems each = 128 elems
                const int d     = lane * 8;

                const std::int64_t rec_off = off_p[b] / 2;
                const int position         = pos_p[static_cast<std::int64_t>(b) * width + token];
                const std::int64_t src =
                    ((static_cast<std::int64_t>(b) * width + token) * kHeadsPerToken + head) *
                        kHeadDim +
                    d;
                const std::int64_t dst =
                    rec_off + cyclic_offset<kHeadDim, Capacity>(position, head, padded_capacity, d);

                const sycl::uint4 kv = *reinterpret_cast<const sycl::uint4*>(k_p + src);
                const sycl::uint4 vv =
                    bf16x8_to_f16x8_u4(*reinterpret_cast<const sycl::uint4*>(v_p + src));
                *reinterpret_cast<sycl::uint4*>(cache_k_p + dst) = kv;
                *reinterpret_cast<sycl::uint4*>(cache_v_p + dst) = vv;
            });
    });
}

template <int Capacity>
void launch_ragged_cyclic_d128(const Tensor& k, const Tensor& v, const RaggedSequenceView& ragged,
                               const Tensor& positions, CyclicKVCacheLayerView cache,
                               sycl::queue& q) {
    static constexpr int kWgThreads = kKVHeads * kSubGroupSize; // 128 threads = 1 token
    const int tokens                = k.ne[2];
    const int padded_capacity       = static_cast<int>(cache.padded_capacity);

    const auto* k_p   = static_cast<const std::uint16_t*>(k.data);
    const auto* v_p   = static_cast<const std::uint16_t*>(v.data);
    const auto* pos_p = static_cast<const std::int32_t*>(positions.data);
    const auto* t2s_p = static_cast<const std::int32_t*>(ragged.token_to_seq.data);
    const auto* off_p = static_cast<const std::int64_t*>(cache.k.records.byte_offsets.data);
    auto* cache_k_p   = common::operand::state_field_base<std::uint16_t>(cache.k);
    auto* cache_v_p   = common::operand::state_field_base<std::uint16_t>(cache.v);

    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<KvAppendRaggedCyclicD128Kernel<Capacity>>(
            sycl::nd_range<1>{static_cast<std::size_t>(tokens) * kWgThreads, kWgThreads},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                const int token = static_cast<int>(it.get_group_linear_id());
                const int seg   = t2s_p[token];
                // Skip overwritten earlier rows in segments longer than Capacity to avoid write races.
                if (token < tokens - Capacity && seg == t2s_p[token + Capacity]) { return; }

                const int tid   = static_cast<int>(it.get_local_linear_id());
                const int head  = tid >> 4;
                const int lane  = tid & 15;
                const int d     = lane * 8;

                const int position         = pos_p[token];
                const std::int64_t rec_off = off_p[seg] / 2;
                const std::int64_t src =
                    (static_cast<std::int64_t>(token) * kKVHeads + head) * kHeadDim + d;
                const std::int64_t dst =
                    rec_off + cyclic_offset<kHeadDim, Capacity>(position, head, padded_capacity, d);

                const sycl::uint4 kv = *reinterpret_cast<const sycl::uint4*>(k_p + src);
                const sycl::uint4 vv =
                    bf16x8_to_f16x8_u4(*reinterpret_cast<const sycl::uint4*>(v_p + src));
                *reinterpret_cast<sycl::uint4*>(cache_k_p + dst) = kv;
                *reinterpret_cast<sycl::uint4*>(cache_v_p + dst) = vv;
            });
    });
}

void launch_prefix_paged_d128(const Tensor& k, const Tensor& v, const Tensor& positions,
                              const Tensor& counts, const Tensor& table_rows,
                              PagedKVBatchLayerView cache,
                              KVCacheAppendPrefixExecutionEnvelope envelope, sycl::queue& q) {
    if (envelope.max_count == 0) { return; }
    static constexpr int kWgThreads = kKVHeads * kSubGroupSize; // 128 threads = 1 token
    const int width                 = k.ne[2];
    const int batch                 = k.ne[3];
    const int max_count             = static_cast<int>(envelope.max_count);
    const int min_count             = static_cast<int>(envelope.min_count);
    const int logical_pages         = cache.k_pages.records.page_offsets.ne[0];

    const auto* k_p    = static_cast<const std::uint16_t*>(k.data);
    const auto* v_p    = static_cast<const std::uint16_t*>(v.data);
    const auto* pos_p  = static_cast<const std::int32_t*>(positions.data);
    const auto* cnt_p  = static_cast<const std::int32_t*>(counts.data);
    const auto* row_p  = static_cast<const std::int32_t*>(table_rows.data);
    const auto* tbl_p  = static_cast<const std::int64_t*>(cache.k_pages.records.page_offsets.data);
    auto* cache_k_p    = static_cast<std::uint16_t*>(cache.k_pages.data());
    auto* cache_v_p    = static_cast<std::uint16_t*>(cache.v_pages.data());

    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<KvAppendPrefixPagedD128Kernel>(
            sycl::nd_range<2>{
                sycl::range<2>{static_cast<std::size_t>(batch),
                               static_cast<std::size_t>(max_count) * kWgThreads},
                sycl::range<2>{1, kWgThreads}},
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                const int b     = static_cast<int>(it.get_group(0));
                const int token = static_cast<int>(it.get_group(1));
                const int count = cnt_p[b];
                if (count < min_count || count > max_count || token >= count) { return; }

                const int tid  = static_cast<int>(it.get_local_id(1));
                const int head = tid >> 4;
                const int lane = tid & 15;
                const int d    = lane * 8;

                const int position      = pos_p[static_cast<std::int64_t>(b) * width + token];
                const int trow          = row_p[b];
                const std::int64_t page =
                    tbl_p[static_cast<std::int64_t>(trow) * logical_pages + (position >> kPageShift)];
                const std::int64_t src =
                    ((static_cast<std::int64_t>(b) * width + token) * kKVHeads + head) * kHeadDim + d;
                const std::int64_t dst =
                    paged_record_offset<kHeadDim, 2>(page, head, position & kPageMask, d);

                const sycl::uint4 kv = *reinterpret_cast<const sycl::uint4*>(k_p + src);
                const sycl::uint4 vv =
                    bf16x8_to_f16x8_u4(*reinterpret_cast<const sycl::uint4*>(v_p + src));
                *reinterpret_cast<sycl::uint4*>(cache_k_p + dst) = kv;
                *reinterpret_cast<sycl::uint4*>(cache_v_p + dst) = vv;
            });
    });
}

void launch_ragged_paged_d128(const Tensor& k, const Tensor& v, const RaggedSequenceView& ragged,
                              const Tensor& positions, const Tensor& table_rows,
                              PagedKVBatchLayerView cache, sycl::queue& q) {
    static constexpr int kWgThreads = kKVHeads * kSubGroupSize; // 128 threads = 1 token
    const int tokens                = k.ne[2];
    const int logical_pages         = cache.k_pages.records.page_offsets.ne[0];

    const auto* k_p   = static_cast<const std::uint16_t*>(k.data);
    const auto* v_p   = static_cast<const std::uint16_t*>(v.data);
    const auto* pos_p = static_cast<const std::int32_t*>(positions.data);
    const auto* t2s_p = static_cast<const std::int32_t*>(ragged.token_to_seq.data);
    const auto* row_p = static_cast<const std::int32_t*>(table_rows.data);
    const auto* tbl_p = static_cast<const std::int64_t*>(cache.k_pages.records.page_offsets.data);
    auto* cache_k_p   = static_cast<std::uint16_t*>(cache.k_pages.data());
    auto* cache_v_p   = static_cast<std::uint16_t*>(cache.v_pages.data());

    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<KvAppendRaggedPagedD128Kernel>(
            sycl::nd_range<1>{static_cast<std::size_t>(tokens) * kWgThreads, kWgThreads},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                const int token = static_cast<int>(it.get_group_linear_id());
                const int tid   = static_cast<int>(it.get_local_linear_id());
                const int head  = tid >> 4;
                const int lane  = tid & 15;
                const int d     = lane * 8;

                const int seg           = t2s_p[token];
                const int position      = pos_p[token];
                const int trow          = row_p[seg];
                const std::int64_t page =
                    tbl_p[static_cast<std::int64_t>(trow) * logical_pages + (position >> kPageShift)];
                const std::int64_t src =
                    (static_cast<std::int64_t>(token) * kKVHeads + head) * kHeadDim + d;
                const std::int64_t dst =
                    paged_record_offset<kHeadDim, 2>(page, head, position & kPageMask, d);

                const sycl::uint4 kv = *reinterpret_cast<const sycl::uint4*>(k_p + src);
                const sycl::uint4 vv =
                    bf16x8_to_f16x8_u4(*reinterpret_cast<const sycl::uint4*>(v_p + src));
                *reinterpret_cast<sycl::uint4*>(cache_k_p + dst) = kv;
                *reinterpret_cast<sycl::uint4*>(cache_v_p + dst) = vv;
            });
    });
}

// ---------------------------------------------------------------------------
// D=256, Hkv=2|4 Paged Kernels (All 5 Storage Codecs: BF16, INT8, FP8, NVFP4, K8V4)
// ---------------------------------------------------------------------------

enum class D256Mode { Single, Batch, Ragged };

template <KvCacheStorage Storage, D256Mode Mode>
struct KvAppendPagedD256Kernel;

inline void write_d256_nvfp4_vector(sycl::sub_group sg, int lane, const float (&vals)[16],
                                    float* slm_row, std::uint8_t* codes_base,
                                    std::uint8_t* scales_base, std::int64_t record, int head,
                                    int page_off) noexcept {
    // Store strided Hadamard layout (elem 32*b + lane, 32*b + lane + 16) into contiguous SLM[256].
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        slm_row[32 * b + lane]      = vals[2 * b];
        slm_row[32 * b + lane + 16] = vals[2 * b + 1];
    }
    sycl::group_barrier(sg);

    // Lane g (0..15) owns NVFP4 group g of 16 consecutive features.
    const float* grp = slm_row + lane * 16;
    float absmax     = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) { absmax = sycl::fmax(absmax, sycl::fabs(grp[i])); }

    std::uint8_t scale_code = 0u;
    float scale             = 0.0f;
    if (absmax != 0.0f) {
        const float bounded = sycl::clamp(div_f32_rn(absmax, 6.0f), 0x1p-9f, 448.0f);
        scale_code          = encode_e4m3fn_rne_satfinite(bounded);
        scale               = decode_e4m3fn_positive(scale_code);
    }

    const std::int64_t code_off =
        paged_record_offset<128, 1>(record, head, page_off, lane * 8);
    const std::int64_t scale_off =
        paged_record_offset<16, 1>(record, head, page_off, lane);

    std::uint8_t packed[8];
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        const std::uint8_t lo =
            scale == 0.0f ? 0u : encode_e2m1_rne_satfinite(div_f32_rn(grp[2 * pair], scale));
        const std::uint8_t hi =
            scale == 0.0f ? 0u : encode_e2m1_rne_satfinite(div_f32_rn(grp[2 * pair + 1], scale));
        packed[pair] = static_cast<std::uint8_t>(lo | (hi << 4));
    }
    for (int i = 0; i < 8; ++i) { codes_base[code_off + i] = packed[i]; }
    scales_base[scale_off] = scale_code;
}

inline void write_d256_fp8_vector(sycl::sub_group sg, int lane, const float (&vals)[16],
                                  std::uint8_t* codes_base, std::uint8_t* scales_base,
                                  std::int64_t record, int head, int page_off) noexcept {
    // 2 groups of 128: group 0 is blocks b=0..3 (vals[0..7]), group 1 is blocks b=4..7 (vals[8..15]).
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        float local_max = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            local_max = sycl::fmax(local_max, sycl::fabs(vals[g * 8 + r]));
        }
        const float absmax = sycl::reduce_over_group(sg, local_max, sycl::maximum<float>());
        const auto quant   = fp8_ue8m0_scale(absmax);
        const std::int64_t code_base =
            paged_record_offset<256, 1>(record, head, page_off, g * 128);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float x0 = vals[g * 8 + 2 * b];
            const float x1 = vals[g * 8 + 2 * b + 1];
            codes_base[code_base + 32 * b + lane] =
                encode_e4m3fn_rne_satfinite(x0 * quant.inverse_scale);
            codes_base[code_base + 32 * b + lane + 16] =
                encode_e4m3fn_rne_satfinite(x1 * quant.inverse_scale);
        }
        if (lane == 0) {
            scales_base[paged_record_offset<2, 1>(record, head, page_off, g)] = quant.scale;
        }
    }
}

template <KvCacheStorage Storage, D256Mode Mode>
void launch_paged_d256(const Tensor& k, const Tensor& v, const Tensor& positions,
                       const Tensor* valid_columns, const Tensor* table_rows,
                       const Tensor* token_to_seq, PagedKVBatchLayerView cache, int width,
                       int batch, int kv_heads, int min_count, int max_count, sycl::queue& q) {
    static constexpr int kSgsPerWg  = 8; // 8 heads per WG = 128 threads
    static constexpr int kWgThreads = kSgsPerWg * kSubGroupSize;
    static constexpr bool kUsesSlm  = (Storage == KvCacheStorage::Nvfp4Group16 ||
                                      Storage == KvCacheStorage::Fp8KeyNvfp4Value);

    const int logical_pages = cache.k_pages.records.page_offsets.ne[0];
    const auto* k_p         = static_cast<const std::uint16_t*>(k.data);
    const auto* v_p         = static_cast<const std::uint16_t*>(v.data);
    const auto* pos_p       = static_cast<const std::int32_t*>(positions.data);
    const auto* valid_p =
        (valid_columns && valid_columns->data)
            ? static_cast<const std::int32_t*>(valid_columns->data)
            : nullptr;
    const auto* row_p =
        (table_rows && table_rows->data)
            ? static_cast<const std::int32_t*>(table_rows->data)
            : nullptr;
    const auto* t2s_p =
        (token_to_seq && token_to_seq->data)
            ? static_cast<const std::int32_t*>(token_to_seq->data)
            : nullptr;
    const auto* tbl_p = static_cast<const std::int64_t*>(cache.k_pages.records.page_offsets.data);

    void* cache_k_raw = cache.k_pages.data();
    void* cache_v_raw = cache.v_pages.data();
    void* scale_k_raw = cache.k_scale_pages.data();
    void* scale_v_raw = cache.v_scale_pages.data();

    const int active_width = (Mode == D256Mode::Batch) ? max_count : width;
    if (active_width <= 0) { return; }
    const std::size_t units_per_row =
        static_cast<std::size_t>(active_width) * static_cast<std::size_t>(kv_heads);
    const std::size_t wgs_per_row = (units_per_row + kSgsPerWg - 1u) / kSgsPerWg;

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> nvfp4_slm(
            sycl::range<1>{kUsesSlm ? static_cast<std::size_t>(kSgsPerWg * kFullHeadDim) : 1u},
            cgh);

        cgh.parallel_for<KvAppendPagedD256Kernel<Storage, Mode>>(
            sycl::nd_range<2>{
                sycl::range<2>{static_cast<std::size_t>(batch), wgs_per_row * kWgThreads},
                sycl::range<2>{1, kWgThreads}},
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                auto sg         = it.get_sub_group();
                const int b     = static_cast<int>(it.get_group(0));
                const int tid   = static_cast<int>(it.get_local_id(1));
                const int sg_id = tid >> 4;
                const int lane  = tid & 15;

                const std::size_t unit =
                    static_cast<std::size_t>(it.get_group(1)) * kSgsPerWg + sg_id;

                int row_valid = active_width;
                if constexpr (Mode == D256Mode::Batch) {
                    if (valid_p != nullptr) {
                        const int c = valid_p[b];
                        if (c <= 0 || c < min_count || c > max_count) { return; }
                        row_valid = c < width ? c : width;
                    }
                }
                if (unit >= static_cast<std::size_t>(row_valid) * kv_heads) { return; }

                const int token = static_cast<int>(unit / kv_heads);
                const int head  = static_cast<int>(unit - static_cast<std::size_t>(token) * kv_heads);

                int position      = 0;
                std::int64_t page = 0;
                if constexpr (Mode == D256Mode::Single) {
                    position = pos_p[0] + token;
                    page     = tbl_p[position >> kPageShift];
                } else if constexpr (Mode == D256Mode::Batch) {
                    position      = pos_p[static_cast<std::int64_t>(b) * width] + token;
                    const int row = row_p[b];
                    page = tbl_p[static_cast<std::int64_t>(row) * logical_pages +
                                 (position >> kPageShift)];
                } else {
                    const int seg = t2s_p[token];
                    position      = pos_p[token];
                    const int row = row_p[seg];
                    page = tbl_p[static_cast<std::int64_t>(row) * logical_pages +
                                 (position >> kPageShift)];
                }
                const int page_off = position & kPageMask;

                const std::int64_t row_in_base =
                    ((static_cast<std::int64_t>(b) * width + token) * kv_heads + head) *
                    kFullHeadDim;

                if constexpr (Storage == KvCacheStorage::BFloat16) {
                    auto* ck = static_cast<std::uint16_t*>(cache_k_raw);
                    auto* cv = static_cast<std::uint16_t*>(cache_v_raw);
#pragma unroll
                    for (int vec = 0; vec < 2; ++vec) {
                        const int d = (lane + vec * 16) * 8;
                        const sycl::uint4 kv =
                            *reinterpret_cast<const sycl::uint4*>(k_p + row_in_base + d);
                        const sycl::uint4 vv = bf16x8_to_f16x8_u4(
                            *reinterpret_cast<const sycl::uint4*>(v_p + row_in_base + d));
                        const std::int64_t dst =
                            paged_record_offset<kFullHeadDim, 2>(page, head, page_off, d);
                        *reinterpret_cast<sycl::uint4*>(ck + dst) = kv;
                        *reinterpret_cast<sycl::uint4*>(cv + dst) = vv;
                    }
                    return;
                }

                // Load K into exact Hadamard lane layout: elem[32*b + lane] and elem[32*b + lane + 16].
                float k_vals[16];
#pragma unroll
                for (int blk = 0; blk < 8; ++blk) {
                    k_vals[2 * blk]     = bf16_bits_to_f32(k_p[row_in_base + 32 * blk + lane]);
                    k_vals[2 * blk + 1] = bf16_bits_to_f32(k_p[row_in_base + 32 * blk + lane + 16]);
                }
                normalized_hadamard_d256_sg16(sg, lane, k_vals);

                if constexpr (Storage == KvCacheStorage::Int8Group64) {
                    auto* ck = static_cast<std::int8_t*>(cache_k_raw);
                    auto* cv = static_cast<std::int8_t*>(cache_v_raw);
                    auto* sk = static_cast<std::uint16_t*>(scale_k_raw);
                    auto* sv = static_cast<std::uint16_t*>(scale_v_raw);

                    float v_vals[16];
#pragma unroll
                    for (int blk = 0; blk < 8; ++blk) {
                        v_vals[2 * blk] =
                            bf16_bits_to_f32(v_p[row_in_base + 32 * blk + lane]);
                        v_vals[2 * blk + 1] =
                            bf16_bits_to_f32(v_p[row_in_base + 32 * blk + lane + 16]);
                    }

#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        float k_max = 0.0f;
                        float v_max = 0.0f;
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            k_max = sycl::fmax(k_max, sycl::fabs(k_vals[4 * g + r]));
                            v_max = sycl::fmax(v_max, sycl::fabs(v_vals[4 * g + r]));
                        }
                        const float k_abs = sycl::reduce_over_group(sg, k_max, sycl::maximum<float>());
                        const float v_abs = sycl::reduce_over_group(sg, v_max, sycl::maximum<float>());
                        const std::uint16_t ks_bits = f32_to_f16_bits(k_abs / 127.0f);
                        const std::uint16_t vs_bits = f32_to_f16_bits(v_abs / 127.0f);
                        const float ks              = f16_bits_to_f32(ks_bits);
                        const float vs              = f16_bits_to_f32(vs_bits);
                        const float k_inv           = ks == 0.0f ? 0.0f : (1.0f / ks);
                        const float v_inv           = vs == 0.0f ? 0.0f : (1.0f / vs);
                        const std::int64_t cbase =
                            paged_record_offset<256, 1>(page, head, page_off, g * 64);
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            ck[cbase + sub * 32 + lane] =
                                int8_quant_code(k_vals[4 * g + 2 * sub], k_inv);
                            ck[cbase + sub * 32 + lane + 16] =
                                int8_quant_code(k_vals[4 * g + 2 * sub + 1], k_inv);
                            cv[cbase + sub * 32 + lane] =
                                int8_quant_code(v_vals[4 * g + 2 * sub], v_inv);
                            cv[cbase + sub * 32 + lane + 16] =
                                int8_quant_code(v_vals[4 * g + 2 * sub + 1], v_inv);
                        }
                        if (lane == 0) {
                            const std::int64_t soff =
                                paged_record_offset<4, 2>(page, head, page_off, g);
                            sk[soff] = ks_bits;
                            sv[soff] = vs_bits;
                        }
                    }
                } else if constexpr (Storage == KvCacheStorage::Fp8E4m3fnGroup128Ue8m0) {
                    auto* ck = static_cast<std::uint8_t*>(cache_k_raw);
                    auto* cv = static_cast<std::uint8_t*>(cache_v_raw);
                    auto* sk = static_cast<std::uint8_t*>(scale_k_raw);
                    auto* sv = static_cast<std::uint8_t*>(scale_v_raw);
                    write_d256_fp8_vector(sg, lane, k_vals, ck, sk, page, head, page_off);

                    float v_vals[16];
#pragma unroll
                    for (int blk = 0; blk < 8; ++blk) {
                        v_vals[2 * blk] =
                            bf16_bits_to_f32(v_p[row_in_base + 32 * blk + lane]);
                        v_vals[2 * blk + 1] =
                            bf16_bits_to_f32(v_p[row_in_base + 32 * blk + lane + 16]);
                    }
                    write_d256_fp8_vector(sg, lane, v_vals, cv, sv, page, head, page_off);
                } else if constexpr (Storage == KvCacheStorage::Nvfp4Group16) {
                    auto* ck = static_cast<std::uint8_t*>(cache_k_raw);
                    auto* cv = static_cast<std::uint8_t*>(cache_v_raw);
                    auto* sk = static_cast<std::uint8_t*>(scale_k_raw);
                    auto* sv = static_cast<std::uint8_t*>(scale_v_raw);
                    float* slm_row =
                        nvfp4_slm.template get_multi_ptr<sycl::access::decorated::no>().get() +
                        sg_id * kFullHeadDim;
                    write_d256_nvfp4_vector(sg, lane, k_vals, slm_row, ck, sk, page, head, page_off);
                    sycl::group_barrier(sg);

                    float v_vals[16];
#pragma unroll
                    for (int blk = 0; blk < 8; ++blk) {
                        v_vals[2 * blk] =
                            bf16_bits_to_f32(v_p[row_in_base + 32 * blk + lane]);
                        v_vals[2 * blk + 1] =
                            bf16_bits_to_f32(v_p[row_in_base + 32 * blk + lane + 16]);
                    }
                    normalized_hadamard_d256_sg16(sg, lane, v_vals);
                    write_d256_nvfp4_vector(sg, lane, v_vals, slm_row, cv, sv, page, head, page_off);
                } else if constexpr (Storage == KvCacheStorage::Fp8KeyNvfp4Value) {
                    auto* ck = static_cast<std::uint8_t*>(cache_k_raw);
                    auto* cv = static_cast<std::uint8_t*>(cache_v_raw);
                    auto* sk = static_cast<std::uint8_t*>(scale_k_raw);
                    auto* sv = static_cast<std::uint8_t*>(scale_v_raw);
                    write_d256_fp8_vector(sg, lane, k_vals, ck, sk, page, head, page_off);

                    float v_vals[16];
#pragma unroll
                    for (int blk = 0; blk < 8; ++blk) {
                        v_vals[2 * blk] =
                            bf16_bits_to_f32(v_p[row_in_base + 32 * blk + lane]);
                        v_vals[2 * blk + 1] =
                            bf16_bits_to_f32(v_p[row_in_base + 32 * blk + lane + 16]);
                    }
                    normalized_hadamard_d256_sg16(sg, lane, v_vals);
                    float* slm_row =
                        nvfp4_slm.template get_multi_ptr<sycl::access::decorated::no>().get() +
                        sg_id * kFullHeadDim;
                    write_d256_nvfp4_vector(sg, lane, v_vals, slm_row, cv, sv, page, head, page_off);
                }
            });
    });
}

template <D256Mode Mode>
void dispatch_paged_d256(const Tensor& k, const Tensor& v, const Tensor& positions,
                         const Tensor* valid_columns, const Tensor* table_rows,
                         const Tensor* token_to_seq, PagedKVBatchLayerView cache, int width,
                         int batch, int kv_heads, int min_count, int max_count, sycl::queue& q) {
    switch (cache.storage) {
    case KvCacheStorage::BFloat16:
        launch_paged_d256<KvCacheStorage::BFloat16, Mode>(
            k, v, positions, valid_columns, table_rows, token_to_seq, cache, width, batch, kv_heads,
            min_count, max_count, q);
        break;
    case KvCacheStorage::Int8Group64:
        launch_paged_d256<KvCacheStorage::Int8Group64, Mode>(
            k, v, positions, valid_columns, table_rows, token_to_seq, cache, width, batch, kv_heads,
            min_count, max_count, q);
        break;
    case KvCacheStorage::Fp8E4m3fnGroup128Ue8m0:
        launch_paged_d256<KvCacheStorage::Fp8E4m3fnGroup128Ue8m0, Mode>(
            k, v, positions, valid_columns, table_rows, token_to_seq, cache, width, batch, kv_heads,
            min_count, max_count, q);
        break;
    case KvCacheStorage::Nvfp4Group16:
        launch_paged_d256<KvCacheStorage::Nvfp4Group16, Mode>(
            k, v, positions, valid_columns, table_rows, token_to_seq, cache, width, batch, kv_heads,
            min_count, max_count, q);
        break;
    case KvCacheStorage::Fp8KeyNvfp4Value:
        launch_paged_d256<KvCacheStorage::Fp8KeyNvfp4Value, Mode>(
            k, v, positions, valid_columns, table_rows, token_to_seq, cache, width, batch, kv_heads,
            min_count, max_count, q);
        break;
    default:
        throw std::invalid_argument("kv_cache_append: unsupported KV storage format");
    }
}

// ---------------------------------------------------------------------------
// Host operand validation (exact contract match with CUDA implementation)
// ---------------------------------------------------------------------------

void require_shape(const Tensor& tensor, std::int32_t n0, std::int32_t n1, std::int32_t n2,
                   std::int32_t n3, const char* op, const char* name) {
    if (tensor.ne[0] != n0 || tensor.ne[1] != n1 || tensor.ne[2] != n2 || tensor.ne[3] != n3) {
        throw std::invalid_argument(std::string(op) + ": invalid shape for " + name);
    }
}

void require_contiguous_nonnull(const Tensor& tensor, const char* op, const char* name,
                                Device device) {
    common::operand::device(tensor.device, device, op, name);
    if (!tensor.is_contiguous() || tensor.data == nullptr) {
        throw std::invalid_argument(std::string(op) + ": " + name +
                                    " must be contiguous and non-null");
    }
}

std::uint32_t validate_full_cache(const PagedKVBatchLayerView& cache, std::int32_t kv_heads,
                                  Device device, const char* op) {
    PagedKVStorageLayout layout{};
    try {
        layout = paged_kv_storage_layout(cache.storage, kFullHeadDim);
    } catch (const std::invalid_argument&) {
        throw std::invalid_argument(std::string(op) + ": invalid cache geometry or storage");
    }
    if (cache.num_kv_heads != kv_heads || cache.head_dim != kFullHeadDim ||
        cache.k_pages.records.page_tokens != kPagedKVPageSize) {
        throw std::invalid_argument(std::string(op) + ": invalid cache geometry or storage");
    }
    const auto& offsets         = cache.k_pages.records.page_offsets;
    const std::int64_t capacity = static_cast<std::int64_t>(offsets.ne[0]) * kPagedKVPageSize;
    if (capacity <= 0 || capacity > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument(std::string(op) + ": invalid cache capacity");
    }
    common::operand::paged_plane(cache.k_pages, layout.key.data_dtype,
                                 {layout.key.data_leading_extent, kPagedKVPageSize, kv_heads}, 16,
                                 op, "cache K", device);
    common::operand::paged_plane(cache.v_pages, layout.value.data_dtype,
                                 {layout.value.data_leading_extent, kPagedKVPageSize, kv_heads}, 16,
                                 op, "cache V", device);
    common::operand::same_paged_records(cache.k_pages, cache.v_pages, op, "cache K/V");
    const auto validate_scale = [&](const PagedPlaneView& plane, const PagedKVVectorLayout& vector,
                                    const char* name) {
        if (!vector.has_scale()) {
            if (plane.data() != nullptr) {
                throw std::invalid_argument(std::string(op) +
                                            ": unscaled cache must not have scales");
            }
            return;
        }
        common::operand::paged_plane(plane, vector.scale_dtype,
                                     {vector.scale_leading_extent, kPagedKVPageSize, kv_heads}, 16,
                                     op, name, device);
        common::operand::same_paged_records(cache.k_pages, plane, op, name);
    };
    validate_scale(cache.k_scale_pages, layout.key, "cache K scale");
    validate_scale(cache.v_scale_pages, layout.value, "cache V scale");
    return static_cast<std::uint32_t>(capacity);
}

std::uint32_t validate_full_batch_cache(const PagedKVBatchLayerView& cache, std::int32_t kv_heads,
                                        std::int32_t batch, Device device) {
    const auto capacity = validate_full_cache(cache, kv_heads, device, kAppendOp);
    if (cache.k_pages.records.page_offsets.ne[1] < batch) {
        throw std::invalid_argument("kv_cache_append: insufficient page-offset table rows");
    }
    return capacity;
}

bool aligned16(const Tensor& tensor) {
    return (reinterpret_cast<std::uintptr_t>(tensor.data) & 15u) == 0u;
}

void require_vector_aligned(const Tensor& tensor, const char* name, Device device) {
    require_contiguous_nonnull(tensor, kPrefixAppendOp, name, device);
    if (!common::operand::aligned(tensor.data, 16)) {
        throw std::invalid_argument("kv_cache_append_prefix: " + std::string(name) +
                                    " must be 16-byte aligned");
    }
}

void validate_inputs(const Tensor& k, const Tensor& v, const Tensor& positions,
                     const Tensor& counts, const Tensor* selectors,
                     KVCacheAppendPrefixExecutionEnvelope envelope, Device device,
                     std::int32_t head_dim, std::int32_t kv_heads) {
    if (k.dtype != DType::BF16 || v.dtype != DType::BF16) {
        throw std::invalid_argument("kv_cache_append_prefix: k/v must be BF16");
    }
    if (positions.dtype != DType::I32 || counts.dtype != DType::I32 ||
        (selectors && selectors->dtype != DType::I32)) {
        throw std::invalid_argument(
            "kv_cache_append_prefix: positions/counts/selectors must be I32");
    }
    const std::int32_t tokens = k.ne[2];
    const std::int32_t batch  = k.ne[3];
    if (tokens < 1) { throw std::invalid_argument("kv_cache_append_prefix: T must be positive"); }
    if (batch < 1) { throw std::invalid_argument("kv_cache_append_prefix: B must be positive"); }
    require_shape(k, head_dim, kv_heads, tokens, batch, kPrefixAppendOp, "k");
    require_shape(v, head_dim, kv_heads, tokens, batch, kPrefixAppendOp, "v");
    require_shape(positions, tokens, batch, 1, 1, kPrefixAppendOp, "positions");
    require_shape(counts, batch, 1, 1, 1, kPrefixAppendOp, "counts");
    if (selectors) require_shape(*selectors, batch, 1, 1, 1, kPrefixAppendOp, "selectors");
    require_vector_aligned(k, "k", device);
    require_vector_aligned(v, "v", device);
    require_contiguous_nonnull(positions, kPrefixAppendOp, "positions", device);
    require_contiguous_nonnull(counts, kPrefixAppendOp, "counts", device);
    if (selectors) require_contiguous_nonnull(*selectors, kPrefixAppendOp, "selectors", device);
    if (envelope.min_count > envelope.max_count ||
        envelope.max_count > static_cast<std::uint32_t>(tokens)) {
        throw std::invalid_argument("kv_cache_append_prefix: invalid execution envelope");
    }
}

void validate_paged_cache(const PagedKVBatchLayerView& cache,
                          KVCacheAppendPrefixExecutionEnvelope envelope, Device device) {
    if (cache.storage != KvCacheStorage::BFloat16 || cache.num_kv_heads != kKVHeads ||
        cache.head_dim != kHeadDim || cache.k_pages.records.page_tokens != kPagedKVPageSize ||
        envelope.max_count > static_cast<std::uint32_t>(cache.k_pages.records.page_offsets.ne[0]) *
                                 kPagedKVPageSize) {
        throw std::invalid_argument("kv_cache_append_prefix: invalid paged cache");
    }
    common::operand::paged_plane(cache.k_pages, DType::BF16, {kHeadDim, kPagedKVPageSize, kKVHeads},
                                 16, kPrefixAppendOp, "cache K", device);
    common::operand::paged_plane(cache.v_pages, DType::FP16, {kHeadDim, kPagedKVPageSize, kKVHeads},
                                 16, kPrefixAppendOp, "cache V", device);
    common::operand::same_paged_records(cache.k_pages, cache.v_pages, kPrefixAppendOp, "cache K/V");
    if (cache.k_scale_pages.data() || cache.v_scale_pages.data()) {
        throw std::invalid_argument("kv_cache_append_prefix: unscaled cache must not have scales");
    }
}

void validate_cyclic_cache(const CyclicKVCacheLayerView& cache, std::int32_t batch,
                           KVCacheAppendPrefixExecutionEnvelope envelope, Device device) {
    const bool registered_capacity =
        cache.capacity == 1024 || cache.capacity == 2048 || cache.capacity == 4096;
    if (cache.storage != KvCacheStorage::BFloat16 || cache.num_kv_heads != kKVHeads ||
        cache.head_dim != kHeadDim || !registered_capacity ||
        cache.padded_capacity < cache.capacity ||
        cache.padded_capacity >
            static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        envelope.max_count > cache.capacity) {
        throw std::invalid_argument("kv_cache_append_prefix: invalid cyclic cache");
    }
    const auto padded = static_cast<std::int32_t>(cache.padded_capacity);
    common::operand::state_field(cache.k, DType::BF16, {kHeadDim, padded, kKVHeads}, 16,
                                 kPrefixAppendOp, "cache K", device);
    common::operand::state_field(cache.v, DType::FP16, {kHeadDim, padded, kKVHeads}, 16,
                                 kPrefixAppendOp, "cache V", device);
    const auto& offsets = cache.k.records.byte_offsets;
    if (offsets.ne[0] != batch || cache.v.records.byte_offsets.ne[0] != batch ||
        cache.k.field.layers != 1 || cache.v.field.layers != 1 ||
        cache.v.records.byte_offsets.data != offsets.data ||
        cache.v.records.storage.data != cache.k.records.storage.data) {
        throw std::invalid_argument("kv_cache_append_prefix: inconsistent state records");
    }
}

} // namespace

void kv_cache_append(const Tensor& k, const Tensor& v, const Tensor& positions,
                     PagedKVLayerView cache, CudaExecutionView execution) {
    if (k.dtype != DType::BF16 || v.dtype != DType::BF16) {
        throw std::invalid_argument("kv_cache_append: k/v must be BF16");
    }
    if (positions.dtype != DType::I32) {
        throw std::invalid_argument("kv_cache_append: positions must be I32");
    }
    const std::int32_t kv_heads = k.ne[1];
    if (kv_heads != 4 && kv_heads != 2) {
        throw std::invalid_argument("kv_cache_append: unsupported KV head geometry");
    }
    const std::int32_t tokens = k.ne[2];
    if (tokens <= 0) { throw std::invalid_argument("kv_cache_append: T must be positive"); }
    require_shape(k, kFullHeadDim, kv_heads, tokens, 1, kAppendOp, "k");
    require_shape(v, kFullHeadDim, kv_heads, tokens, 1, kAppendOp, "v");
    require_shape(positions, tokens, 1, 1, 1, kAppendOp, "positions");
    require_contiguous_nonnull(k, kAppendOp, "k", execution.device());
    require_contiguous_nonnull(v, kAppendOp, "v", execution.device());
    require_contiguous_nonnull(positions, kAppendOp, "positions", execution.device());
    const auto batch_view        = single_row_paged_kv_batch_view(cache);
    const std::uint32_t capacity = validate_full_cache(batch_view, kv_heads, execution.device(),
                                                       kAppendOp);
    if (static_cast<std::uint32_t>(tokens) > capacity) {
        throw std::invalid_argument("kv_cache_append: T exceeds cache capacity");
    }
    auto& q = sycl_detail::queue_from(execution);
    dispatch_paged_d256<D256Mode::Single>(k, v, positions, nullptr, nullptr, nullptr, batch_view,
                                          tokens, 1, kv_heads, 0, tokens, q);
}

void kv_cache_append(const Tensor& k, const Tensor& v, const Tensor& positions,
                     const Tensor& valid_columns, const Tensor& table_rows,
                     PagedKVBatchLayerView cache, CudaExecutionView execution) {
    if (k.dtype != DType::BF16 || v.dtype != DType::BF16) {
        throw std::invalid_argument("kv_cache_append: k/v must be BF16");
    }
    const bool masked = valid_columns.data != nullptr;
    if (positions.dtype != DType::I32 || table_rows.dtype != DType::I32 ||
        (masked && valid_columns.dtype != DType::I32)) {
        throw std::invalid_argument("kv_cache_append: batch metadata must be I32");
    }
    const std::int32_t kv_heads = k.ne[1];
    if (kv_heads != 4 && kv_heads != 2) {
        throw std::invalid_argument("kv_cache_append: unsupported KV head geometry");
    }
    const std::int32_t width = k.ne[2];
    const std::int32_t batch = k.ne[3];
    if (width < 1 || width > kMaximumWidth || batch < 1 || batch > kMaximumBatch) {
        throw std::invalid_argument("kv_cache_append: unsupported B/W domain");
    }
    require_shape(k, kFullHeadDim, kv_heads, width, batch, kAppendOp, "k");
    require_shape(v, kFullHeadDim, kv_heads, width, batch, kAppendOp, "v");
    require_shape(positions, width, batch, 1, 1, kAppendOp, "positions");
    require_shape(table_rows, batch, 1, 1, 1, kAppendOp, "table rows");
    if (masked) require_shape(valid_columns, batch, 1, 1, 1, kAppendOp, "valid columns");
    require_contiguous_nonnull(k, kAppendOp, "k", execution.device());
    require_contiguous_nonnull(v, kAppendOp, "v", execution.device());
    require_contiguous_nonnull(positions, kAppendOp, "positions", execution.device());
    require_contiguous_nonnull(table_rows, kAppendOp, "table rows", execution.device());
    if (masked) {
        require_contiguous_nonnull(valid_columns, kAppendOp, "valid columns", execution.device());
    }
    if (!aligned16(k) || !aligned16(v)) {
        throw std::invalid_argument("kv_cache_append: k/v must be 16-byte aligned");
    }
    const std::uint32_t capacity = validate_full_batch_cache(cache, kv_heads, batch, execution.device());
    if (static_cast<std::uint32_t>(width) > capacity) {
        throw std::invalid_argument("kv_cache_append: W exceeds cache capacity");
    }
    auto& q = sycl_detail::queue_from(execution);
    dispatch_paged_d256<D256Mode::Batch>(k, v, positions, masked ? &valid_columns : nullptr,
                                         &table_rows, nullptr, cache, width, batch, kv_heads, 0,
                                         width, q);
}

void kv_cache_append(const Tensor& k, const Tensor& v, const RaggedSequenceView& ragged,
                     const Tensor& positions, const Tensor& table_rows,
                     PagedKVBatchLayerView cache, CudaExecutionView execution) {
    const auto device = execution.device();
    common::operand::ragged_batch(ragged, positions, table_rows, kAppendOp, device);
    const bool full_geometry    = k.ne[0] == kFullHeadDim && (k.ne[1] == 2 || k.ne[1] == 4);
    const bool compact_geometry = k.ne[0] == kHeadDim && k.ne[1] == kKVHeads;
    if (!full_geometry && !compact_geometry) {
        throw std::invalid_argument("kv_cache_append: unsupported KV head geometry");
    }
    const std::int32_t head_dim = full_geometry ? kFullHeadDim : kHeadDim;
    const std::int32_t kv_heads = full_geometry ? k.ne[1] : kKVHeads;
    const std::int32_t tokens   = ragged.total_tokens();
    common::operand::tensor(k, DType::BF16, {head_dim, kv_heads, tokens}, 16, kAppendOp, "k",
                            device);
    common::operand::tensor(v, DType::BF16, {head_dim, kv_heads, tokens}, 16, kAppendOp, "v",
                            device);
    std::uint32_t max_segment = 0;
    for (std::int32_t s = 0; s < ragged.num_seqs(); ++s) {
        max_segment = std::max(max_segment, static_cast<std::uint32_t>(ragged.segment_length(s)));
    }
    if (full_geometry) {
        const std::uint32_t capacity = validate_full_cache(cache, kv_heads, device, kAppendOp);
        if (max_segment > capacity) {
            throw std::invalid_argument("kv_cache_append: segment exceeds cache capacity");
        }
    } else {
        validate_paged_cache(cache, {0, max_segment}, device);
    }
    const auto storage = common::operand::range(cache.k_pages.records.storage.data,
                                                cache.k_pages.records.storage.bytes, kAppendOp);
    const std::array inputs{
        common::operand::range(k, kAppendOp),
        common::operand::range(v, kAppendOp),
        common::operand::range(positions, kAppendOp),
        common::operand::range(table_rows, kAppendOp),
        common::operand::range(ragged.cu_seqlens, kAppendOp),
        common::operand::range(ragged.seq_lengths, kAppendOp),
        common::operand::range(ragged.token_to_seq, kAppendOp),
        common::operand::range(cache.k_pages.records.page_offsets, kAppendOp),
    };
    for (const auto input : inputs) common::operand::disjoint(storage, input, kAppendOp);
    std::array<common::operand::Range, 4> planes{};
    std::size_t plane_count = 0;
    for (const auto* plane :
         {&cache.k_pages, &cache.v_pages, &cache.k_scale_pages, &cache.v_scale_pages}) {
        if (!plane->data()) continue;
        const auto& region = plane->plane.tensor.region;
        planes[plane_count++] =
            common::operand::range(static_cast<const std::byte*>(plane->records.storage.data) +
                                       region.offset,
                                   region.bytes, kAppendOp);
    }
    common::operand::disjoint(std::span<const common::operand::Range>(planes.data(), plane_count),
                              kAppendOp);

    auto& q = sycl_detail::queue_from(execution);
    if (full_geometry) {
        dispatch_paged_d256<D256Mode::Ragged>(k, v, positions, nullptr, &table_rows,
                                              &ragged.token_to_seq, cache, tokens, 1, kv_heads, 0,
                                              tokens, q);
    } else {
        launch_ragged_paged_d128(k, v, ragged, positions, table_rows, cache, q);
    }
}

void kv_cache_append(const Tensor& k, const Tensor& v, const RaggedSequenceView& ragged,
                     const Tensor& positions, CyclicKVCacheLayerView cache,
                     CudaExecutionView execution) {
    const auto device = execution.device();
    common::operand::ragged_sequence(ragged, kAppendOp, device);
    const std::int32_t tokens   = ragged.total_tokens();
    const std::int32_t segments = ragged.num_seqs();
    common::operand::tensor(positions, DType::I32, {tokens}, 4, kAppendOp, "positions", device);
    common::operand::tensor(k, DType::BF16, {kHeadDim, kKVHeads, tokens}, 16, kAppendOp, "k",
                            device);
    common::operand::tensor(v, DType::BF16, {kHeadDim, kKVHeads, tokens}, 16, kAppendOp, "v",
                            device);
    std::uint32_t max_segment = 0;
    for (std::int32_t s = 0; s < segments; ++s) {
        max_segment = std::max(max_segment, static_cast<std::uint32_t>(ragged.segment_length(s)));
    }
    validate_cyclic_cache(cache, segments,
                          {0, std::min(max_segment, std::uint32_t(cache.capacity))}, device);
    const auto storage = common::operand::range(cache.k.records.storage.data,
                                                cache.k.records.storage.bytes, kAppendOp);
    const std::array inputs{
        common::operand::range(k, kAppendOp),
        common::operand::range(v, kAppendOp),
        common::operand::range(positions, kAppendOp),
        common::operand::range(ragged.cu_seqlens, kAppendOp),
        common::operand::range(ragged.seq_lengths, kAppendOp),
        common::operand::range(ragged.token_to_seq, kAppendOp),
        common::operand::range(cache.k.records.byte_offsets, kAppendOp),
    };
    for (const auto input : inputs) common::operand::disjoint(storage, input, kAppendOp);
    const auto k_region = common::operand::range(
        static_cast<const std::byte*>(cache.k.records.storage.data) +
            cache.k.field.tensor.region.offset,
        cache.k.field.tensor.region.bytes, kAppendOp);
    const auto v_region = common::operand::range(
        static_cast<const std::byte*>(cache.v.records.storage.data) +
            cache.v.field.tensor.region.offset,
        cache.v.field.tensor.region.bytes, kAppendOp);
    common::operand::disjoint(k_region, v_region, kAppendOp);

    auto& q = sycl_detail::queue_from(execution);
    if (cache.capacity == 1024) {
        launch_ragged_cyclic_d128<1024>(k, v, ragged, positions, cache, q);
    } else if (cache.capacity == 2048) {
        launch_ragged_cyclic_d128<2048>(k, v, ragged, positions, cache, q);
    } else {
        launch_ragged_cyclic_d128<4096>(k, v, ragged, positions, cache, q);
    }
}

void kv_cache_append_prefix(const Tensor& k, const Tensor& v, const Tensor& positions,
                            const Tensor& counts, const Tensor& table_rows,
                            KVCacheAppendPrefixExecutionEnvelope envelope,
                            PagedKVBatchLayerView cache, CudaExecutionView execution) {
    const bool full_geometry = k.ne[0] == kFullHeadDim && (k.ne[1] == 2 || k.ne[1] == 4);
    validate_inputs(k, v, positions, counts, &table_rows, envelope, execution.device(),
                    full_geometry ? kFullHeadDim : kHeadDim, full_geometry ? k.ne[1] : kKVHeads);
    if (full_geometry) {
        const auto capacity =
            validate_full_cache(cache, k.ne[1], execution.device(), kPrefixAppendOp);
        if (envelope.max_count > capacity) {
            throw std::invalid_argument("kv_cache_append_prefix: prefix exceeds cache capacity");
        }
    } else {
        validate_paged_cache(cache, envelope, execution.device());
    }
    auto& q = sycl_detail::queue_from(execution);
    if (full_geometry) {
        dispatch_paged_d256<D256Mode::Batch>(
            k, v, positions, &counts, &table_rows, nullptr, cache, k.ne[2], k.ne[3], k.ne[1],
            static_cast<int>(envelope.min_count), static_cast<int>(envelope.max_count), q);
    } else {
        launch_prefix_paged_d128(k, v, positions, counts, table_rows, cache, envelope, q);
    }
}

void kv_cache_append_prefix(const Tensor& k, const Tensor& v, const Tensor& positions,
                            const Tensor& counts, KVCacheAppendPrefixExecutionEnvelope envelope,
                            CyclicKVCacheLayerView cache, CudaExecutionView execution) {
    validate_inputs(k, v, positions, counts, nullptr, envelope, execution.device(), kHeadDim,
                    kKVHeads);
    validate_cyclic_cache(cache, k.ne[3], envelope, execution.device());
    auto& q = sycl_detail::queue_from(execution);
    if (cache.capacity == 1024) {
        launch_prefix_cyclic_d128<1024>(k, v, positions, counts, cache, envelope, q);
    } else if (cache.capacity == 2048) {
        launch_prefix_cyclic_d128<2048>(k, v, positions, counts, cache, envelope, q);
    } else {
        launch_prefix_cyclic_d128<4096>(k, v, positions, counts, cache, envelope, q);
    }
}

} // namespace ninfer::ops
