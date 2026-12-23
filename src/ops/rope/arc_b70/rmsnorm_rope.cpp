#include "ninfer/ops/rmsnorm_rope.h"

#include "core/device.h"
#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kSubGroupSize = 16;
constexpr std::int32_t kHeadDim = 128;

// Exact 64-bit fixed-point fractional turn table: turns = frac(theta^(-2*i/R) / (2*pi)) * 2^64.
// Because positions are signed 32-bit integers, unsigned 64-bit wraparound multiplication
// (uint64_t(int64_t(pos)) * U) computes the exact reduced phase mod 2*pi in [-pi, pi) using pure
// integer + FP32 arithmetic (zero FP64 device hardware required, exact for all int32 positions and
// wide angles theta < 1).
struct FixedTurnTable64 {
    std::uint64_t turns[64];
};

struct FixedTurnTable32 {
    std::uint64_t turns[32];
};

std::uint64_t frequency_to_fixed_turns(double freq) {
    // High-precision 2*pi split (two_pi_hi + two_pi_lo exact to >105 bits).
    constexpr double kTwoPiHi = 6.28318530717958623200;
    constexpr double kTwoPiLo = 2.44929359829470641392e-16;
    const double q            = std::floor(freq / kTwoPiHi);
    double rem                = (freq - q * kTwoPiHi) - q * kTwoPiLo;
    while (rem < 0.0) rem += kTwoPiHi;
    while (rem >= kTwoPiHi) rem -= kTwoPiHi;
    const double u         = rem / kTwoPiHi;
    const double scaled    = u * 4294967296.0;
    const double hi        = std::floor(scaled);
    const double lo        = std::floor((scaled - hi) * 4294967296.0 + 0.5);
    return (static_cast<std::uint64_t>(hi) << 32) + static_cast<std::uint64_t>(lo);
}

FixedTurnTable64 make_d128_turns(float theta) {
    FixedTurnTable64 table{};
    for (int i = 0; i < 64; ++i) {
        const double freq = std::pow(static_cast<double>(theta), -static_cast<double>(i) / 64.0);
        table.turns[i]    = frequency_to_fixed_turns(freq);
    }
    return table;
}

FixedTurnTable64 cached_d128_turns(float theta) {
    static const auto kTheta1e7  = make_d128_turns(1.0e7f);
    static const auto kTheta1e6  = make_d128_turns(1.0e6f);
    static const auto kTheta500k = make_d128_turns(500000.0f);
    static const auto kTheta10k  = make_d128_turns(10000.0f);
    if (theta == 500000.0f) return kTheta500k;
    if (theta == 1.0e7f) return kTheta1e7;
    if (theta == 1.0e6f) return kTheta1e6;
    if (theta == 10000.0f) return kTheta10k;
    return make_d128_turns(theta);
}

FixedTurnTable32 make_mrope_r64_turns() {
    FixedTurnTable32 table{};
    for (int i = 0; i < 32; ++i) {
        const double freq = std::pow(1.0e7, -2.0 * static_cast<double>(i) / 64.0);
        table.turns[i]    = frequency_to_fixed_turns(freq);
    }
    return table;
}

inline void fixed_turns_sincos(std::int32_t position, std::uint64_t turn_step, float& s,
                               float& c) noexcept {
    constexpr float kTwoPiScale = 6.28318530717958647692f * 0x1p-64f;
    const std::uint64_t prod =
        static_cast<std::uint64_t>(static_cast<std::int64_t>(position)) * turn_step;
    const float angle = static_cast<float>(static_cast<std::int64_t>(prod)) * kTwoPiScale;
    s                 = sycl::sin(angle);
    c                 = sycl::cos(angle);
}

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

inline void unpack_pair(std::uint32_t word, float& lo, float& hi) noexcept {
    lo = bf16_bits_to_f32(static_cast<std::uint16_t>(word & 0xffffu));
    hi = bf16_bits_to_f32(static_cast<std::uint16_t>(word >> 16));
}

inline std::uint32_t pack_pair(float lo, float hi) noexcept {
    return static_cast<std::uint32_t>(f32_to_bf16_bits(lo)) |
           (static_cast<std::uint32_t>(f32_to_bf16_bits(hi)) << 16);
}

// Compute x * inv * w * c +/- u * inv * w1 * s safely even when |w| ~ 3e38 (large gain) or
// |x| ~ 1e30 / 1e-22 (extreme exponent range) in pure FP32.
inline void rotate_normalized_pair(float x0, float x1, float g0, float g1, float inv, float c,
                                   float s, float& out0, float& out1) noexcept {
    constexpr float kMaxF32Gain = 0x1p14f;
    if (sycl::fabs(g0) <= kMaxF32Gain && sycl::fabs(g1) <= kMaxF32Gain) {
        const float n0 = x0 * inv * g0;
        const float n1 = x1 * inv * g1;
        out0           = sycl::fma(n0, c, -n1 * s);
        out1           = sycl::fma(n1, c, n0 * s);
    } else {
        // Scale intermediate by 2^-16 to avoid overflowing FP32 before rotation when |x*inv*g| > FLT_MAX
        // while the rotated result fits in BF16.
        constexpr float kDown = 0x1p-16f;
        constexpr float kUp   = 0x1p16f;
        const float n0        = ((x0 * inv) * kDown) * g0;
        const float n1        = ((x1 * inv) * kDown) * g1;
        out0                  = sycl::fma(n0, c, -n1 * s) * kUp;
        out1                  = sycl::fma(n1, c, n0 * s) * kUp;
    }
}

template <int QueryHeads, int KeyHeads, int HeadsPerWg>
struct RmsNormRopeD128Kernel;

template <int QueryHeads, int KeyHeads, int HeadsPerWg>
void launch_d128(const Tensor& positions, const Tensor* q_norm_weight, const Tensor& k_norm_weight,
                 Tensor* q, Tensor& k, int tokens, float epsilon, FixedTurnTable64 turns,
                 sycl::queue& queue) {
    static constexpr int kTotalHeads = QueryHeads + KeyHeads;
    static constexpr int kGroups     = (kTotalHeads + HeadsPerWg - 1) / HeadsPerWg;
    static constexpr int kWgThreads  = HeadsPerWg * kSubGroupSize;
    static_assert(kWgThreads >= 64);

    // Precompute normal-range scaled epsilon and 1/sqrt(eps) on host in FP64 so denormal
    // epsilons (e.g. float::denorm_min()) are never lost to GPU FTZ.
    const double eps_d           = static_cast<double>(epsilon);
    const float eps_p64          = static_cast<float>(eps_d * 0x1p64);
    const float rsqrt_eps        = static_cast<float>(1.0 / std::sqrt(eps_d));

    const auto* pos_p = static_cast<const std::int32_t*>(positions.data);
    const auto* qw_p =
        q_norm_weight ? static_cast<const std::uint32_t*>(q_norm_weight->data) : nullptr;
    const auto* kw_p = static_cast<const std::uint32_t*>(k_norm_weight.data);
    auto* q_p        = q ? static_cast<std::uint32_t*>(q->data) : nullptr;
    auto* k_p        = static_cast<std::uint32_t*>(k.data);

    const std::size_t total_wgs = static_cast<std::size_t>(tokens) * kGroups;

    queue.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> sin_slm(sycl::range<1>{64}, cgh);
        sycl::local_accessor<float, 1> cos_slm(sycl::range<1>{64}, cgh);

        cgh.parallel_for<RmsNormRopeD128Kernel<QueryHeads, KeyHeads, HeadsPerWg>>(
            sycl::nd_range<1>{total_wgs * kWgThreads, kWgThreads},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                auto wg          = it.get_group();
                auto sg          = it.get_sub_group();
                const std::size_t wg_id = it.get_group_linear_id();
                const int token         = static_cast<int>(wg_id / kGroups);
                const int group         = static_cast<int>(wg_id - static_cast<std::size_t>(token) * kGroups);
                const int tid           = static_cast<int>(it.get_local_linear_id());
                const int sg_id         = tid >> 4;
                const int lane          = tid & 15;

                // First 64 work-items compute the shared token sin/cos phase table in SLM.
                if (tid < 64) {
                    float s = 0.0f, c = 1.0f;
                    fixed_turns_sincos(pos_p[token], turns.turns[tid], s, c);
                    sin_slm[tid] = s;
                    cos_slm[tid] = c;
                }

                const int head   = group * HeadsPerWg + sg_id;
                const bool valid = head < kTotalHeads;

                float f0[4]{}, f1[4]{}, w0[4]{}, w1[4]{};
                std::uint32_t* head_ptr = nullptr;
                float local_sq          = 0.0f;
                float local_max         = 0.0f;

                if (valid) {
                    const bool is_query = head < QueryHeads;
                    const int local_h   = is_query ? head : head - QueryHeads;
                    const int h_stride  = is_query ? QueryHeads : KeyHeads;
                    head_ptr            = (is_query ? q_p : k_p) +
                               (static_cast<std::int64_t>(token) * h_stride + local_h) * 64;
                    const std::uint32_t* weight_ptr = is_query ? qw_p : kw_p;

                    // Lane l owns 2 BF16x2 pairs (4 elements) in each half:
                    // first half pairs: [lane*2, lane*2 + 1], second half: [32 + lane*2, 32 + lane*2 + 1].
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int pair_idx = lane * 2 + j;
                        unpack_pair(head_ptr[pair_idx], f0[2 * j], f0[2 * j + 1]);
                        unpack_pair(head_ptr[pair_idx + 32], f1[2 * j], f1[2 * j + 1]);
                        unpack_pair(weight_ptr[pair_idx], w0[2 * j], w0[2 * j + 1]);
                        unpack_pair(weight_ptr[pair_idx + 32], w1[2 * j], w1[2 * j + 1]);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        local_max = sycl::fmax(local_max, sycl::fmax(sycl::fabs(f0[j]), sycl::fabs(f1[j])));
                        local_sq  = sycl::fma(f0[j], f0[j], local_sq);
                        local_sq  = sycl::fma(f1[j], f1[j], local_sq);
                    }
                }

                const float max_abs = sycl::reduce_over_group(sg, local_max, sycl::maximum<float>());
                float inv           = 0.0f;
                if (max_abs >= 1.0e-18f && max_abs <= 1.0e18f) {
                    const float sum_sq = sycl::reduce_over_group(sg, local_sq, sycl::plus<float>());
                    inv                = sycl::rsqrt(sum_sq * (1.0f / 128.0f) + epsilon);
                } else if (max_abs > 0.0f) {
                    // Rescaled RMSNorm in pure FP32 prevents square overflow/underflow and
                    // preserves denormal epsilons under FTZ across full BF16 exponent range.
                    const float inv_scale = 1.0f / max_abs;
                    float scaled_sq       = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float s0 = f0[j] * inv_scale;
                        const float s1 = f1[j] * inv_scale;
                        scaled_sq      = sycl::fma(s0, s0, scaled_sq);
                        scaled_sq      = sycl::fma(s1, s1, scaled_sq);
                    }
                    const float sum_scaled =
                        sycl::reduce_over_group(sg, scaled_sq, sycl::plus<float>());
                    float eps_scaled = 0.0f;
                    if (max_abs < 1.0e-18f) {
                        const float inv_down = 0x1p-32f * inv_scale;
                        eps_scaled           = (eps_p64 * inv_down) * inv_down;
                    } else {
                        eps_scaled = (epsilon * inv_scale) * inv_scale;
                    }
                    inv = sycl::rsqrt(sum_scaled * (1.0f / 128.0f) + eps_scaled) * inv_scale;
                } else {
                    inv = rsqrt_eps;
                }

                sycl::group_barrier(wg);

                if (valid) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int pair_idx = lane * 2 + j;
                        const int d0       = pair_idx * 2;
                        const int d1       = d0 + 1;
                        float out0_lo = 0.0f, out1_lo = 0.0f;
                        float out0_hi = 0.0f, out1_hi = 0.0f;
                        rotate_normalized_pair(f0[2 * j], f1[2 * j], w0[2 * j], w1[2 * j], inv,
                                               cos_slm[d0], sin_slm[d0], out0_lo, out1_lo);
                        rotate_normalized_pair(f0[2 * j + 1], f1[2 * j + 1], w0[2 * j + 1],
                                               w1[2 * j + 1], inv, cos_slm[d1], sin_slm[d1],
                                               out0_hi, out1_hi);
                        head_ptr[pair_idx]      = pack_pair(out0_lo, out0_hi);
                        head_ptr[pair_idx + 32] = pack_pair(out1_lo, out1_hi);
                    }
                }
            });
    });
}

struct RmsNormRopeGatedD256Kernel;

void launch_gated_d256(const Tensor& projected, const Tensor& positions,
                       const Tensor& q_norm_weight, const Tensor& k_norm_weight, Tensor& q,
                       Tensor& gate, Tensor& k, Tensor& v, int tokens, sycl::queue& queue) {
    static constexpr int kGatedDim        = 256;
    static constexpr int kGatedRows       = 13312;
    static constexpr int kGatedQueryHeads = 24;
    static constexpr int kGatedKeyHeads   = 2;
    static constexpr int kKeyOffset       = 12288;
    static constexpr int kValueOffset     = 12800;
    static constexpr int kSubGroups       = kGatedQueryHeads + kGatedKeyHeads; // 26
    static constexpr int kWgThreads       = kSubGroups * kSubGroupSize;        // 416
    static constexpr float kGatedEps      = 1.0e-6f;

    static const FixedTurnTable32 kMropeTurns = make_mrope_r64_turns();
    const FixedTurnTable32 mrope_turns      = kMropeTurns;

    const auto* proj_p  = static_cast<const std::uint16_t*>(projected.data);
    const auto* pos_p   = static_cast<const std::int32_t*>(positions.data);
    const auto* qnorm_p = static_cast<const std::uint16_t*>(q_norm_weight.data);
    const auto* knorm_p = static_cast<const std::uint16_t*>(k_norm_weight.data);
    auto* q_p           = static_cast<std::uint16_t*>(q.data);
    auto* gate_p        = static_cast<std::uint16_t*>(gate.data);
    auto* k_p           = static_cast<std::uint16_t*>(k.data);
    auto* v_p           = static_cast<std::uint16_t*>(v.data);

    queue.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> sin_slm(sycl::range<1>{32}, cgh);
        sycl::local_accessor<float, 1> cos_slm(sycl::range<1>{32}, cgh);

        cgh.parallel_for<RmsNormRopeGatedD256Kernel>(
            sycl::nd_range<1>{static_cast<std::size_t>(tokens) * kWgThreads, kWgThreads},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                auto wg          = it.get_group();
                auto sg          = it.get_sub_group();
                const std::int64_t token = static_cast<std::int64_t>(it.get_group_linear_id());
                const int tid            = static_cast<int>(it.get_local_linear_id());
                const int sg_id          = tid >> 4;
                const int lane           = tid & 15;

                if (tid < 32) {
                    const std::int32_t axis_pos =
                        pos_p[static_cast<std::int64_t>(tid % 3) * tokens + token];
                    float s = 0.0f, c = 1.0f;
                    fixed_turns_sincos(axis_pos, mrope_turns.turns[tid], s, c);
                    sin_slm[tid] = s;
                    cos_slm[tid] = c;
                }

                const std::uint16_t* row = proj_p + token * kGatedRows;
                const bool is_query      = sg_id < kGatedQueryHeads;
                const int head           = is_query ? sg_id : sg_id - kGatedQueryHeads;

                const std::uint16_t* src =
                    is_query ? (row + head * 2 * kGatedDim) : (row + kKeyOffset + head * kGatedDim);
                const std::uint16_t* copy_src =
                    is_query ? (src + kGatedDim) : (row + kValueOffset + head * kGatedDim);
                std::uint16_t* dst =
                    is_query ? (q_p + (token * kGatedQueryHeads + head) * kGatedDim)
                             : (k_p + (token * kGatedKeyHeads + head) * kGatedDim);
                std::uint16_t* copy_dst =
                    is_query ? (gate_p + (token * kGatedQueryHeads + head) * kGatedDim)
                             : (v_p + (token * kGatedKeyHeads + head) * kGatedDim);
                const std::uint16_t* w_src = is_query ? qnorm_p : knorm_p;

                // Each lane owns 16 consecutive features [16*lane .. 16*lane + 15] = 2 uint4 vectors.
                const int feat_base = lane * 16;
                *reinterpret_cast<sycl::uint4*>(copy_dst + feat_base) =
                    *reinterpret_cast<const sycl::uint4*>(copy_src + feat_base);
                *reinterpret_cast<sycl::uint4*>(copy_dst + feat_base + 8) =
                    *reinterpret_cast<const sycl::uint4*>(copy_src + feat_base + 8);

                float vals[16];
                float gains[16];
                float local_sq = 0.0f;
#pragma unroll
                for (int vec = 0; vec < 2; ++vec) {
                    const sycl::uint4 xv =
                        *reinterpret_cast<const sycl::uint4*>(src + feat_base + vec * 8);
                    const sycl::uint4 wv =
                        *reinterpret_cast<const sycl::uint4*>(w_src + feat_base + vec * 8);
                    const std::uint32_t xw[4] = {xv.x(), xv.y(), xv.z(), xv.w()};
                    const std::uint32_t ww[4] = {wv.x(), wv.y(), wv.z(), wv.w()};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int base = vec * 8 + 2 * i;
                        unpack_pair(xw[i], vals[base], vals[base + 1]);
                        unpack_pair(ww[i], gains[base], gains[base + 1]);
                        local_sq = sycl::fma(vals[base], vals[base], local_sq);
                        local_sq = sycl::fma(vals[base + 1], vals[base + 1], local_sq);
                    }
                }

                const float sum_sq = sycl::reduce_over_group(sg, local_sq, sycl::plus<float>());
                const float inv    = sycl::rsqrt(sum_sq * (1.0f / static_cast<float>(kGatedDim)) + kGatedEps);
#pragma unroll
                for (int i = 0; i < 16; ++i) { vals[i] = vals[i] * inv * (1.0f + gains[i]); }

                sycl::group_barrier(wg);

                // Rotary dims 0..31 live in lanes 0..1; partners 32..63 live in lanes 2..3 (lane ^ 2).
                float partner[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    partner[i] = sycl::permute_group_by_xor(sg, vals[i], 2);
                }
                if (lane < 4) {
                    const bool first = lane < 2;
                    const int pair0  = (lane & 1) * 16;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const int pair = pair0 + i;
                        const float c  = cos_slm[pair];
                        const float s  = sin_slm[pair];
                        vals[i]        = first ? sycl::fma(vals[i], c, -partner[i] * s)
                                               : sycl::fma(vals[i], c, partner[i] * s);
                    }
                }

#pragma unroll
                for (int vec = 0; vec < 2; ++vec) {
                    std::uint32_t ow[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int base = vec * 8 + 2 * i;
                        ow[i]          = pack_pair(vals[base], vals[base + 1]);
                    }
                    *reinterpret_cast<sycl::uint4*>(dst + feat_base + vec * 8) =
                        sycl::uint4(ow[0], ow[1], ow[2], ow[3]);
                }
            });
    });
}

bool is_positive_finite(float x) noexcept {
    // Bit-level check so positive subnormals (e.g. float::denorm_min()) are not flushed by FTZ.
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(x);
    return (bits & 0x80000000u) == 0u && (bits & 0x7f800000u) != 0x7f800000u && bits != 0u;
}

void require_parameters(float epsilon, float theta) {
    if (!is_positive_finite(epsilon) || !is_positive_finite(theta)) {
        throw std::invalid_argument("rmsnorm_rope: epsilon and theta must be positive and finite");
    }
}

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_tensor(const Tensor& tensor, DType dtype, const std::array<std::int32_t, 4>& shape,
                    const char* label, Device device) {
    common::operand::device(tensor.device, device, "rmsnorm_rope", label);
    bool shape_matches = true;
    for (std::size_t dim = 0; dim < shape.size(); ++dim) {
        shape_matches = shape_matches && tensor.ne[dim] == shape[dim];
    }
    if (tensor.dtype != dtype || !shape_matches || !tensor.is_contiguous() ||
        !aligned_to(tensor.data, 4)) {
        throw std::invalid_argument(std::string("rmsnorm_rope: invalid ") + label);
    }
}

bool overlaps(const Tensor& first, const Tensor& second) {
    const auto first_begin  = reinterpret_cast<std::uintptr_t>(first.data);
    const auto second_begin = reinterpret_cast<std::uintptr_t>(second.data);
    return first_begin < second_begin + second.bytes() &&
           second_begin < first_begin + first.bytes();
}

void require_pair_nonoverlap(const Tensor& positions, const Tensor& q_norm_weight,
                             const Tensor& k_norm_weight, const Tensor& q, const Tensor& k) {
    if (overlaps(q, k) || overlaps(q, positions) || overlaps(q, q_norm_weight) ||
        overlaps(q, k_norm_weight) || overlaps(k, positions) || overlaps(k, q_norm_weight) ||
        overlaps(k, k_norm_weight)) {
        throw std::invalid_argument("rmsnorm_rope: pair mutable tensors overlap another operand");
    }
}

void require_single_nonoverlap(const Tensor& positions, const Tensor& norm_weight,
                               const Tensor& x) {
    if (overlaps(x, positions) || overlaps(x, norm_weight)) {
        throw std::invalid_argument(
            "rmsnorm_rope: single mutable tensor overlaps a read-only input");
    }
}

void require_aligned16(const Tensor& tensor, const char* label) {
    if (!aligned_to(tensor.data, 16)) {
        throw std::invalid_argument(std::string("rmsnorm_rope: misaligned ") + label);
    }
}

} // namespace

void rmsnorm_rope(const Tensor& positions, const Tensor& q_norm_weight, const Tensor& k_norm_weight,
                  float epsilon, float theta, Tensor& q, Tensor& k, CudaExecutionView execution) {
    require_parameters(epsilon, theta);
    const std::int32_t batch = q.ne[3];
    const std::int32_t width = q.ne[2];
    if (width < 2 || width > 16) {
        throw std::invalid_argument("rmsnorm_rope: pair W must be 2..16");
    }
    if (batch < 1 || std::int64_t(width) * batch > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("rmsnorm_rope: pair batch or flattened extent is invalid");
    }
    const int query_heads = q.ne[1];
    const int key_heads   = k.ne[1];
    if (!((query_heads == 32 && key_heads == 8) || (query_heads == 24 && key_heads == 8) ||
          (query_heads == 16 && (key_heads == 4 || key_heads == 2)))) {
        throw std::invalid_argument(
            "rmsnorm_rope: pair (Hq,Hkv) must be (32,8), (24,8), (16,4), or (16,2)");
    }
    require_tensor(q, DType::BF16, {kHeadDim, query_heads, width, batch}, "q", execution.device());
    require_tensor(k, DType::BF16, {kHeadDim, key_heads, width, batch}, "k", execution.device());
    require_tensor(q_norm_weight, DType::BF16, {kHeadDim, 1, 1, 1}, "q norm weight",
                   execution.device());
    require_tensor(k_norm_weight, DType::BF16, {kHeadDim, 1, 1, 1}, "k norm weight",
                   execution.device());
    require_tensor(positions, DType::I32, {width, batch, 1, 1}, "positions", execution.device());
    require_pair_nonoverlap(positions, q_norm_weight, k_norm_weight, q, k);

    const int tokens  = width * batch;
    const auto turns  = cached_d128_turns(theta);
    auto& queue       = sycl_detail::queue_from(execution);
    if (key_heads == 2) {
        launch_d128<16, 2, 6>(positions, &q_norm_weight, k_norm_weight, &q, k, tokens, epsilon,
                              turns, queue);
    } else if (query_heads == 16) {
        launch_d128<16, 4, 5>(positions, &q_norm_weight, k_norm_weight, &q, k, tokens, epsilon,
                              turns, queue);
    } else if (query_heads == 24) {
        launch_d128<24, 8, 8>(positions, &q_norm_weight, k_norm_weight, &q, k, tokens, epsilon,
                              turns, queue);
    } else {
        launch_d128<32, 8, 8>(positions, &q_norm_weight, k_norm_weight, &q, k, tokens, epsilon,
                              turns, queue);
    }
}

void rmsnorm_rope(const Tensor& positions, const Tensor& norm_weight, float epsilon, float theta,
                  Tensor& x, CudaExecutionView execution) {
    require_parameters(epsilon, theta);
    const std::int32_t tokens = x.ne[2];
    if (tokens < 1) { throw std::invalid_argument("rmsnorm_rope: single T must be positive"); }
    const int heads = x.ne[1];
    if (heads != 2 && heads != 4 && heads != 8) {
        throw std::invalid_argument("rmsnorm_rope: single Hkv must be 2, 4, or 8");
    }
    require_tensor(x, DType::BF16, {kHeadDim, heads, tokens, 1}, "x", execution.device());
    require_tensor(norm_weight, DType::BF16, {kHeadDim, 1, 1, 1}, "norm weight",
                   execution.device());
    require_tensor(positions, DType::I32, {tokens, 1, 1, 1}, "positions", execution.device());
    require_single_nonoverlap(positions, norm_weight, x);

    const auto turns = cached_d128_turns(theta);
    auto& queue      = sycl_detail::queue_from(execution);
    if (heads == 2) {
        launch_d128<0, 2, 4>(positions, nullptr, norm_weight, nullptr, x, tokens, epsilon, turns,
                             queue);
    } else if (heads == 4) {
        launch_d128<0, 4, 4>(positions, nullptr, norm_weight, nullptr, x, tokens, epsilon, turns,
                             queue);
    } else {
        launch_d128<0, 8, 8>(positions, nullptr, norm_weight, nullptr, x, tokens, epsilon, turns,
                             queue);
    }
}

void rmsnorm_rope(const Tensor& projected, const Tensor& positions, const Tensor& q_norm_weight,
                  const Tensor& k_norm_weight, Tensor& q, Tensor& gate, Tensor& k, Tensor& v,
                  CudaExecutionView execution) {
    if (projected.data) {
        common::operand::device(projected.device, execution.device(), "rmsnorm_rope", "projected");
    }
    if (positions.data) {
        common::operand::device(positions.device, execution.device(), "rmsnorm_rope", "positions");
    }
    if (q_norm_weight.data) {
        common::operand::device(q_norm_weight.device, execution.device(), "rmsnorm_rope",
                                "q_norm_weight");
    }
    if (k_norm_weight.data) {
        common::operand::device(k_norm_weight.device, execution.device(), "rmsnorm_rope",
                                "k_norm_weight");
    }
    if (q.data) common::operand::device(q.device, execution.device(), "rmsnorm_rope", "q");
    if (gate.data) common::operand::device(gate.device, execution.device(), "rmsnorm_rope", "gate");
    if (k.data) common::operand::device(k.device, execution.device(), "rmsnorm_rope", "k");
    if (v.data) common::operand::device(v.device, execution.device(), "rmsnorm_rope", "v");

    constexpr std::int32_t kGatedHeadDim    = 256;
    constexpr std::int32_t kGatedRows       = 13312;
    constexpr std::int32_t kGatedQueryHeads = 24;
    constexpr std::int32_t kGatedKeyHeads   = 2;
    const std::int32_t tokens               = projected.ne[1];
    if (tokens < 1) { throw std::invalid_argument("rmsnorm_rope: gated T must be positive"); }
    require_tensor(projected, DType::BF16, {kGatedRows, tokens, 1, 1}, "gated projection",
                   execution.device());
    require_tensor(positions, DType::I32, {tokens, 3, 1, 1}, "MRoPE positions", execution.device());
    require_tensor(q_norm_weight, DType::BF16, {kGatedHeadDim, 1, 1, 1}, "q norm weight",
                   execution.device());
    require_tensor(k_norm_weight, DType::BF16, {kGatedHeadDim, 1, 1, 1}, "k norm weight",
                   execution.device());
    require_tensor(q, DType::BF16, {kGatedHeadDim, kGatedQueryHeads, tokens, 1}, "q",
                   execution.device());
    require_tensor(gate, DType::BF16, {kGatedHeadDim, kGatedQueryHeads, tokens, 1}, "gate",
                   execution.device());
    require_tensor(k, DType::BF16, {kGatedHeadDim, kGatedKeyHeads, tokens, 1}, "k",
                   execution.device());
    require_tensor(v, DType::BF16, {kGatedHeadDim, kGatedKeyHeads, tokens, 1}, "v",
                   execution.device());
    for (const Tensor* t : std::initializer_list<const Tensor*>{
             &projected, &q_norm_weight, &k_norm_weight, &q, &gate, &k, &v}) {
        require_aligned16(*t, "gated operand");
    }
    const Tensor* outputs[] = {&q, &gate, &k, &v};
    const Tensor* inputs[]  = {&projected, &positions, &q_norm_weight, &k_norm_weight};
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = i + 1; j < 4; ++j) {
            if (overlaps(*outputs[i], *outputs[j])) {
                throw std::invalid_argument("rmsnorm_rope: gated outputs overlap");
            }
        }
        for (const Tensor* input : inputs) {
            if (overlaps(*outputs[i], *input)) {
                throw std::invalid_argument("rmsnorm_rope: gated output overlaps an input");
            }
        }
    }

    auto& queue = sycl_detail::queue_from(execution);
    launch_gated_d256(projected, positions, q_norm_weight, k_norm_weight, q, gate, k, v, tokens,
                      queue);
}

} // namespace ninfer::ops
