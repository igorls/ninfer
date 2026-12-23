#pragma once

#include "core/sycl_interop.h"
#include "ninfer/ops/sampling.h"

#include <sycl/sycl.hpp>

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace ninfer::ops::arc_b70_sampling {

inline constexpr int kSubGroupSize                 = 16;
inline constexpr int kSamplerCandidateCap          = 20;
inline constexpr int kSparseSpeculativeCandidates  = 16;

inline float bf16_bits_to_f32(std::uint16_t bits) noexcept {
    return sycl::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

inline std::uint16_t f32_to_bf16_bits_rne(float value) noexcept {
    std::uint32_t bits = sycl::bit_cast<std::uint32_t>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040u);
    }
    const std::uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

inline float fp16_bits_to_f32(std::uint16_t bits) noexcept {
    return static_cast<float>(sycl::bit_cast<sycl::half>(bits));
}

// Exact IEEE-754 round-to-nearest-even FP32 division without requiring hardware FP64.
// Guarantees 0-ULP agreement with CPU/FP64-rounded FP32 division even if GPU native divide
// uses approximate reciprocal (~2.5 ULP).
inline float ieee_div_f32(float a, float b) noexcept {
    if (a == 0.0f) return 0.0f;
    float q = a / b;
    if (!sycl::isfinite(q) || q == 0.0f) return q;
    // One FMA Newton-Raphson refinement brings q within < 1 ULP of exact a/b.
    float r = sycl::fma(-q, b, a);
    q       = sycl::fma(r, 1.0f / b, q);
    if (!sycl::isfinite(q) || q == 0.0f) return q;
    const std::uint32_t u = sycl::bit_cast<std::uint32_t>(q);
    // Avoid exponent underflow when computing 0.5f * ulp(q) for subnormals.
    if ((u & 0x7f800000u) < 0x01000000u) return q;
    r = sycl::fma(-q, b, a);
    if (r > 0.0f) {
        const float q_up   = sycl::bit_cast<float>(u + 1u);
        const float thresh = (0.5f * (q_up - q)) * b; // power-of-2 * b is bit-exact
        if (r > thresh || (r == thresh && (u & 1u) != 0u)) return q_up;
    } else if (r < 0.0f) {
        const float q_dn   = sycl::bit_cast<float>(u - 1u);
        const float thresh = (0.5f * (q - q_dn)) * b;
        if (-r > thresh || (-r == thresh && (u & 1u) != 0u)) return q_dn;
    }
    return q;
}

inline std::uint32_t ordered_score_bits(float value) noexcept {
    if (value == 0.0f) { value = 0.0f; }
    const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(value);
    return (bits & 0x80000000u) != 0u ? ~bits : (bits ^ 0x80000000u);
}

inline std::uint64_t score_id_order_key(float value, std::int32_t id) noexcept {
    if (id == INT_MAX) { return 0ull; }
    return (static_cast<std::uint64_t>(ordered_score_bits(value)) << 32) |
           static_cast<std::uint32_t>(0xffffffffu - static_cast<std::uint32_t>(id));
}

inline float score_from_order_key(std::uint64_t key) noexcept {
    const std::uint32_t ordered = static_cast<std::uint32_t>(key >> 32);
    const std::uint32_t bits    = (ordered & 0x80000000u) != 0u ? (ordered ^ 0x80000000u) : ~ordered;
    return sycl::bit_cast<float>(bits);
}

inline std::int32_t id_from_order_key(std::uint64_t key) noexcept {
    if (key == 0ull) { return INT_MAX; }
    return static_cast<std::int32_t>(0xffffffffu - static_cast<std::uint32_t>(key));
}

inline std::uint64_t sampling_splitmix64(std::uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

inline float sampling_uniform(unsigned long long seed, int position, int purpose,
                              unsigned int sub) noexcept {
    std::uint64_t key = static_cast<std::uint64_t>(seed);
    key               = sampling_splitmix64(
        key ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(position)) *
               0xD1B54A32D192ED03ull));
    key = sampling_splitmix64(
        key ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(purpose)) << 21) ^
        (static_cast<std::uint64_t>(sub) * 0x2545F4914F6CDD1Dull));
    const std::uint32_t bits = static_cast<std::uint32_t>(key >> 40);
    return static_cast<float>(bits) * (1.0f / 16777216.0f);
}

// Pure FP32 overflow-free (value - maximum) / temperature without hardware FP64.
inline float scaled_score_difference(float value, float maximum, float temperature) noexcept {
    const float difference = value - maximum;
    if (difference == -std::numeric_limits<float>::infinity() && sycl::isfinite(value)) {
        if (temperature >= 1.0f) {
            return (0.5f * value - 0.5f * maximum) / (0.5f * temperature);
        }
        return -std::numeric_limits<float>::infinity();
    }
    return difference / temperature;
}

struct SoftmaxMass {
    static constexpr float kLog2E = 1.4426950408889634074f;

    float maximum = -std::numeric_limits<float>::infinity();
    float sum     = 0.0f;

    static float fast_exp_nonpos(float x) noexcept { return sycl::native::exp2(x * kLog2E); }

    float at_maximum(float reference, float temperature) const noexcept {
        if (sum == 0.0f || maximum == reference) return sum;
        return sum * sycl::exp(scaled_score_difference(maximum, reference, temperature));
    }

    void merge(SoftmaxMass other, float temperature) noexcept {
        if (other.maximum > maximum) {
            sum     = other.sum + at_maximum(other.maximum, temperature);
            maximum = other.maximum;
        } else {
            sum += other.at_maximum(maximum, temperature);
        }
    }

    void add(float score, float temperature) noexcept {
        if (sycl::isfinite(score)) merge({score, 1.0f}, temperature);
    }

    // Fast path for temperature == 1.0f over an 8-element BF16 vector using Xe2 EXP2 SFU.
    void add_unit_vec8(const float (&v)[8], int n_elem) noexcept {
        float bmax = maximum;
        for (int j = 0; j < n_elem; ++j) {
            if (v[j] > bmax) bmax = v[j];
        }
        if (bmax == -std::numeric_limits<float>::infinity()) return;
        if (bmax > maximum) {
            sum     = (sum > 0.0f) ? (sum * fast_exp_nonpos(maximum - bmax)) : 0.0f;
            maximum = bmax;
        }
        float acc = 0.0f;
        for (int j = 0; j < n_elem; ++j) { acc += fast_exp_nonpos(v[j] - maximum); }
        sum += acc;
    }

    void add_unit_vec8_masked(const float (&v)[8], int n_elem, std::uint32_t mask_bits) noexcept {
        if (mask_bits == 0u) return;
        float bmax = maximum;
        for (int j = 0; j < n_elem; ++j) {
            if ((mask_bits & (1u << j)) != 0u && v[j] > bmax) bmax = v[j];
        }
        if (bmax == -std::numeric_limits<float>::infinity()) return;
        if (bmax > maximum) {
            sum     = (sum > 0.0f) ? (sum * fast_exp_nonpos(maximum - bmax)) : 0.0f;
            maximum = bmax;
        }
        float acc = 0.0f;
        for (int j = 0; j < n_elem; ++j) {
            if ((mask_bits & (1u << j)) != 0u) { acc += fast_exp_nonpos(v[j] - maximum); }
        }
        sum += acc;
    }
};

inline SoftmaxMass sg_softmax_mass(sycl::sub_group sg, SoftmaxMass local,
                                   float temperature) noexcept {
    const float maximum = sycl::reduce_over_group(sg, local.maximum, sycl::maximum<float>{});
    const float sum =
        sycl::reduce_over_group(sg, local.at_maximum(maximum, temperature), sycl::plus<float>{});
    return {maximum, sum};
}

template <int Threads>
inline SoftmaxMass block_softmax_mass(sycl::nd_item<1> item, SoftmaxMass local, float temperature,
                                      float* slm_max, float* slm_sum) noexcept {
    static_assert(Threads % kSubGroupSize == 0);
    constexpr int kNumSg = Threads / kSubGroupSize;
    const auto sg        = item.get_sub_group();
    const int sg_id      = static_cast<int>(sg.get_group_linear_id());
    const int lane       = static_cast<int>(sg.get_local_linear_id());
    const auto mass      = sg_softmax_mass(sg, local, temperature);
    if (lane == 0) {
        slm_max[sg_id] = mass.maximum;
        slm_sum[sg_id] = mass.sum;
    }
    sycl::group_barrier(item.get_group());
    if (sg_id == 0) {
        SoftmaxMass part;
        for (int i = lane; i < kNumSg; i += kSubGroupSize) {
            part.merge({slm_max[i], slm_sum[i]}, temperature);
        }
        return sg_softmax_mass(sg, part, temperature);
    }
    return {};
}

inline int sampling_candidate_cap(const SamplingConfig& cfg, std::int32_t vocab) noexcept {
    int cap = kSamplerCandidateCap;
    if (cfg.top_k > 0 && cfg.top_k < cap) { cap = cfg.top_k; }
    if (vocab < cap) { cap = vocab; }
    return cap;
}

inline float sampling_penalized_logit(float raw, const SamplingConfig& cfg, int count,
                                      int token) noexcept {
    if (cfg.repetition_penalty != 1.0f) {
        const bool prompt = cfg.prompt_presence != nullptr &&
                            (static_cast<std::uint32_t>(cfg.prompt_presence[token >> 5]) &
                             (1u << (token & 31))) != 0u;
        if (prompt || count > 0) {
            raw = raw < 0.0f ? raw * cfg.repetition_penalty
                             : ieee_div_f32(raw, cfg.repetition_penalty);
        }
    }
    if (count > 0) raw -= cfg.presence_penalty;
    if (cfg.frequency_penalty != 0.0f) raw -= cfg.frequency_penalty * static_cast<float>(count);
    return raw;
}

inline void sampling_finalize_support_weights(const SamplingConfig& cfg, float* prob,
                                              int* n_support, int n) noexcept {
    if (n <= 0) {
        *n_support = 0;
        return;
    }
    float sum = 0.0f;
    for (int j = 0; j < n; ++j) { sum += prob[j]; }
    const float e0           = prob[0];
    const float min_p_thresh = (cfg.min_p > 0.0f) ? cfg.min_p * e0 : -1.0f;
    const bool top_p_active  = (cfg.top_p < 1.0f);
    const float top_p_target = cfg.top_p * sum;
    float cum                = 0.0f;
    int support              = 0;
    for (int j = 0; j < n; ++j) {
        if (min_p_thresh >= 0.0f && prob[j] < min_p_thresh) { break; }
        cum += prob[j];
        support = j + 1;
        if (top_p_active && cum >= top_p_target) { break; }
    }
    if (support < 1) { support = 1; }
    float ssum = 0.0f;
    for (int j = 0; j < support; ++j) { ssum += prob[j]; }
    const float inv = 1.0f / ssum;
    for (int j = 0; j < support; ++j) { prob[j] *= inv; }
    *n_support = support;
}

inline int sampling_pick_from_support(const int* cand_idx, const float* prob, int n, int exclude,
                                      float u) noexcept {
    float mass = 0.0f;
    for (int j = 0; j < n; ++j) {
        if (cand_idx[j] == exclude) { continue; }
        mass += prob[j];
    }
    if (mass <= 0.0f) { return cand_idx[0]; }
    const float goal = u * mass;
    float acc        = 0.0f;
    int picked       = -1;
    for (int j = 0; j < n; ++j) {
        if (cand_idx[j] == exclude) { continue; }
        acc += prob[j];
        picked = cand_idx[j];
        if (goal < acc) { return picked; }
    }
    return picked;
}

struct TokenRow {
    const std::int32_t* data = nullptr;
    std::int64_t stride      = 1;

    TokenRow() = default;
    TokenRow(const std::int32_t* d, std::int64_t s = 1) : data(d), stride(s) {}

    std::int32_t operator[](int column) const noexcept { return data[column * stride]; }
    explicit operator bool() const noexcept { return data != nullptr; }
};

struct TokenRows {
    const std::int32_t* data   = nullptr;
    std::int64_t column_stride = 1;
    std::int64_t row_stride    = 0;
    int columns                = 0;

    int extent(int requested, int verify_drafts) const noexcept {
        const int clamped = requested < 0 ? 0 : requested;
        const int lim     = columns < verify_drafts ? columns : verify_drafts;
        return clamped < lim ? clamped : lim;
    }

    TokenRow operator[](int row) const noexcept {
        return {data ? data + row * row_stride : nullptr, column_stride};
    }
};

inline TokenRows make_token_rows(const Tensor& tensor) noexcept {
    return {static_cast<const std::int32_t*>(tensor.data), tensor.nb[0] / 4, tensor.nb[1] / 4,
            tensor.ne[0]};
}

template <typename T>
struct CandidatePlane {
    const T* data              = nullptr;
    std::int64_t column_stride = 0;
    std::int64_t row_stride    = 0;

    const T* at(int row, int column) const noexcept {
        return data + row * row_stride + column * column_stride;
    }
};

struct SparseProposalView {
    CandidatePlane<std::int32_t> ids;
    CandidatePlane<float> q;
};

inline SparseProposalView make_sparse_proposal(const Tensor& ids, const Tensor& q) noexcept {
    return {{static_cast<const std::int32_t*>(ids.data), ids.nb[1] / 4, ids.nb[2] / 4},
            {static_cast<const float*>(q.data), q.nb[1] / 4, q.nb[2] / 4}};
}

inline void load_bf16x8(const std::uint16_t* src, int available, bool aligned16,
                        std::uint16_t (&dst)[8]) noexcept {
    if (aligned16 && available >= 8) {
        const sycl::uint4 raw = *reinterpret_cast<const sycl::uint4*>(src);
        const std::uint32_t w[4] = {raw.x(), raw.y(), raw.z(), raw.w()};
        for (int i = 0; i < 4; ++i) {
            dst[2 * i]     = static_cast<std::uint16_t>(w[i] & 0xffffu);
            dst[2 * i + 1] = static_cast<std::uint16_t>(w[i] >> 16);
        }
    } else {
        for (int j = 0; j < 8; ++j) {
            dst[j] = j < available ? src[j] : static_cast<std::uint16_t>(0u);
        }
    }
}

inline void load_i32x8(const std::int32_t* src, int available, bool aligned16,
                       std::int32_t (&dst)[8]) noexcept {
    if (!src) {
        for (int j = 0; j < 8; ++j) dst[j] = 0;
        return;
    }
    if (aligned16 && available >= 8) {
        const sycl::int4 lo = *reinterpret_cast<const sycl::int4*>(src);
        const sycl::int4 hi = *reinterpret_cast<const sycl::int4*>(src + 4);
        dst[0]              = lo.x();
        dst[1]              = lo.y();
        dst[2]              = lo.z();
        dst[3]              = lo.w();
        dst[4]              = hi.x();
        dst[5]              = hi.y();
        dst[6]              = hi.z();
        dst[7]              = hi.w();
    } else {
        for (int j = 0; j < 8; ++j) dst[j] = j < available ? src[j] : 0;
    }
}

inline std::uint32_t load_mask8(const std::uint32_t* mask_row, int first_token,
                                int available) noexcept {
    if (!mask_row) return available >= 8 ? 0xffu : ((1u << (available > 0 ? available : 0)) - 1u);
    if ((first_token & 7) == 0 && available >= 8) {
        return (mask_row[first_token >> 5] >> (first_token & 24)) & 0xffu;
    }
    std::uint32_t bits = 0u;
    for (int j = 0; j < 8; ++j) {
        if (j < available) {
            const int token = first_token + j;
            if (((mask_row[token >> 5] >> (token & 31)) & 1u) != 0u) bits |= (1u << j);
        }
    }
    return bits;
}

} // namespace ninfer::ops::arc_b70_sampling
