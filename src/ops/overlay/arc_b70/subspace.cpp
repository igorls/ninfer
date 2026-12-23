#include "core/sycl_interop.h"
#include "ninfer/ops/overlay.h"
#include "ninfer/ops/residual_add_rmsnorm.h"
#include "ops/common/host/operands.h"

#include <sycl/sycl.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

namespace operand         = common::operand;
constexpr const char* kOp = "subspace_project";

constexpr int kSubGroupSize = 16;
constexpr int kThreads      = 256; // 16 SG16s
constexpr int kNumSgs       = kThreads / kSubGroupSize;

constexpr int kHiddenH6656  = 6656;
constexpr int kThreadsH6656 = 832; // 52 SG16s x 8 BF16 = 6656 exact
constexpr int kSgsH6656     = kThreadsH6656 / kSubGroupSize;
static_assert(kThreadsH6656 * 8 == kHiddenH6656);
static_assert(kThreadsH6656 % kSubGroupSize == 0);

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

inline void unpack_bf16_8(const sycl::uint4& raw, float (&out)[8]) noexcept {
    const std::uint32_t w[4] = {raw.x(), raw.y(), raw.z(), raw.w()};
    for (int j = 0; j < 4; ++j) {
        out[2 * j]     = bf16_bits_to_f32(static_cast<std::uint16_t>(w[j] & 0xffffu));
        out[2 * j + 1] = bf16_bits_to_f32(static_cast<std::uint16_t>(w[j] >> 16));
    }
}

inline sycl::uint4 pack_bf16_8(const float (&in)[8]) noexcept {
    std::uint32_t w[4];
    for (int j = 0; j < 4; ++j) {
        const std::uint32_t lo = f32_to_bf16_bits_rne(in[2 * j]);
        const std::uint32_t hi = f32_to_bf16_bits_rne(in[2 * j + 1]);
        w[j]                   = lo | (hi << 16);
    }
    return sycl::uint4{w[0], w[1], w[2], w[3]};
}

inline sycl::uint4 pack_bf16_bits_8(const std::uint16_t (&bits)[8]) noexcept {
    return sycl::uint4{
        static_cast<std::uint32_t>(bits[0]) | (static_cast<std::uint32_t>(bits[1]) << 16),
        static_cast<std::uint32_t>(bits[2]) | (static_cast<std::uint32_t>(bits[3]) << 16),
        static_cast<std::uint32_t>(bits[4]) | (static_cast<std::uint32_t>(bits[5]) << 16),
        static_cast<std::uint32_t>(bits[6]) | (static_cast<std::uint32_t>(bits[7]) << 16),
    };
}

struct ResolvedSubspace {
    bool apply         = false;
    float req_scale    = 0.0f;
    int rank           = 0;
    const float* q_cols = nullptr;
    const float* w_ptr  = nullptr;
    const float* d_ptr  = nullptr;
};

inline ResolvedSubspace resolve_subspace(int col, int hidden, int tokens_per_row,
                                         const std::int32_t* token_to_row, SubspaceTarget target,
                                         std::uint32_t layer,
                                         const SubspaceOverlayDeviceSlot* device_slots,
                                         const RowOverlayBinding* row_bindings) noexcept {
    ResolvedSubspace r{};
    if (!device_slots || !row_bindings) return r;
    const int row                   = token_to_row ? token_to_row[col] : (col / tokens_per_row);
    const RowOverlayBinding binding = row_bindings[row];
    const std::int32_t slot_idx     = binding.subspace_slot;
    r.req_scale                     = binding.subspace_scale;
    if (slot_idx < 0 || slot_idx >= static_cast<std::int32_t>(kMaxOverlaySlots) ||
        r.req_scale == 0.0f) {
        return r;
    }
    const SubspaceOverlayDeviceSlot& slot = device_slots[slot_idx];
    if (!slot.active || layer >= slot.num_layers || static_cast<int>(slot.hidden_size) != hidden) {
        return r;
    }
    const SubspaceLayerDevice& ld = slot.layers[layer];
    if (ld.rank <= 0 || ld.rank > static_cast<int>(kMaxSubspaceRank) || !ld.q_cols) {
        return r;
    }
    r.rank   = ld.rank;
    r.q_cols = ld.q_cols;
    switch (target) {
    case SubspaceTarget::AttnOut:
        r.apply = (ld.has_attn != 0) || (ld.attn_row_norm_scale != nullptr);
        r.w_ptr = ld.has_attn ? ld.w_attn : nullptr;
        r.d_ptr = ld.attn_row_norm_scale;
        break;
    case SubspaceTarget::SharedMlp:
        r.apply = (ld.has_shared != 0) || (ld.shared_mlp_row_norm_scale != nullptr);
        r.w_ptr = ld.has_shared ? ld.w_shared_mlp : nullptr;
        r.d_ptr = ld.shared_mlp_row_norm_scale;
        break;
    case SubspaceTarget::RoutedMlp:
        r.apply = (ld.has_routed != 0);
        r.w_ptr = ld.w_routed_mlp;
        r.d_ptr = nullptr;
        break;
    case SubspaceTarget::RoutedMlpUnmasked:
        r.apply = (ld.has_routed != 0) && (ld.has_mask == 0);
        r.w_ptr = ld.w_routed_mlp;
        r.d_ptr = nullptr;
        break;
    }
    return r;
}

inline float reduce_52_sgs(sycl::sub_group sg, int lane, const float* sg_vals) noexcept {
    float s = 0.0f;
    for (int idx = lane; idx < kSgsH6656; idx += kSubGroupSize) { s += sg_vals[idx]; }
    return sycl::reduce_over_group(sg, s, sycl::plus<float>{});
}

template <int FixedRank>
inline void apply_h6656_fixed_rank(sycl::nd_item<1> item, float (&yv)[8], const float* q_cols,
                                   const float* w_ptr, float req_scale, int base,
                                   float* slm_dots) noexcept {
    const auto group = item.get_group();
    const auto sg    = item.get_sub_group();
    const int sg_id  = static_cast<int>(sg.get_group_linear_id());
    const int lane   = static_cast<int>(sg.get_local_linear_id());

    sycl::float4 q0_reg[FixedRank];
    sycl::float4 q1_reg[FixedRank];
    for (int k = 0; k < FixedRank; ++k) {
        const float* qk = q_cols + static_cast<std::int64_t>(k) * kHiddenH6656 + base;
        q0_reg[k]       = *reinterpret_cast<const sycl::float4*>(qk);
        q1_reg[k]       = *reinterpret_cast<const sycl::float4*>(qk + 4);
    }

    for (int k = 0; k < FixedRank; ++k) {
        const sycl::float4 q0 = q0_reg[k];
        const sycl::float4 q1 = q1_reg[k];
        float a               = sycl::fma(q0.x(), yv[0], 0.0f);
        a                     = sycl::fma(q0.y(), yv[1], a);
        a                     = sycl::fma(q0.z(), yv[2], a);
        a                     = sycl::fma(q0.w(), yv[3], a);
        a                     = sycl::fma(q1.x(), yv[4], a);
        a                     = sycl::fma(q1.y(), yv[5], a);
        a                     = sycl::fma(q1.z(), yv[6], a);
        a                     = sycl::fma(q1.w(), yv[7], a);
        const float sum       = sycl::reduce_over_group(sg, a, sycl::plus<float>{});
        if (lane == 0) slm_dots[k * kSgsH6656 + sg_id] = sum;
    }
    sycl::group_barrier(group);

    for (int k = 0; k < FixedRank; ++k) {
        const float total = reduce_52_sgs(sg, lane, slm_dots + k * kSgsH6656);
        const float ck    = req_scale * w_ptr[k] * total;
        if (ck == 0.0f) continue;
        const sycl::float4 q0 = q0_reg[k];
        const sycl::float4 q1 = q1_reg[k];
        yv[0]                 = sycl::fma(-ck, q0.x(), yv[0]);
        yv[1]                 = sycl::fma(-ck, q0.y(), yv[1]);
        yv[2]                 = sycl::fma(-ck, q0.z(), yv[2]);
        yv[3]                 = sycl::fma(-ck, q0.w(), yv[3]);
        yv[4]                 = sycl::fma(-ck, q1.x(), yv[4]);
        yv[5]                 = sycl::fma(-ck, q1.y(), yv[5]);
        yv[6]                 = sycl::fma(-ck, q1.z(), yv[6]);
        yv[7]                 = sycl::fma(-ck, q1.w(), yv[7]);
    }
}

inline void apply_h6656_subspace(sycl::nd_item<1> item, float (&yv)[8], const ResolvedSubspace& r,
                                 int base, float* slm_dots) noexcept {
    const auto group = item.get_group();
    const auto sg    = item.get_sub_group();
    const int sg_id  = static_cast<int>(sg.get_group_linear_id());
    const int lane   = static_cast<int>(sg.get_local_linear_id());

    if (r.w_ptr != nullptr) {
        if (r.rank == 3) {
            apply_h6656_fixed_rank<3>(item, yv, r.q_cols, r.w_ptr, r.req_scale, base, slm_dots);
        } else if (r.rank == 1) {
            apply_h6656_fixed_rank<1>(item, yv, r.q_cols, r.w_ptr, r.req_scale, base, slm_dots);
        } else if (r.rank == 2) {
            apply_h6656_fixed_rank<2>(item, yv, r.q_cols, r.w_ptr, r.req_scale, base, slm_dots);
        } else if (r.rank == 4) {
            apply_h6656_fixed_rank<4>(item, yv, r.q_cols, r.w_ptr, r.req_scale, base, slm_dots);
        } else {
            for (int k = 0; k < r.rank; ++k) {
                const float* qk       = r.q_cols + static_cast<std::int64_t>(k) * kHiddenH6656 + base;
                const sycl::float4 q0 = *reinterpret_cast<const sycl::float4*>(qk);
                const sycl::float4 q1 = *reinterpret_cast<const sycl::float4*>(qk + 4);
                float a               = sycl::fma(q0.x(), yv[0], 0.0f);
                a                     = sycl::fma(q0.y(), yv[1], a);
                a                     = sycl::fma(q0.z(), yv[2], a);
                a                     = sycl::fma(q0.w(), yv[3], a);
                a                     = sycl::fma(q1.x(), yv[4], a);
                a                     = sycl::fma(q1.y(), yv[5], a);
                a                     = sycl::fma(q1.z(), yv[6], a);
                a                     = sycl::fma(q1.w(), yv[7], a);
                const float sum       = sycl::reduce_over_group(sg, a, sycl::plus<float>{});
                if (lane == 0) slm_dots[k * kSgsH6656 + sg_id] = sum;
            }
            sycl::group_barrier(group);
            for (int k = 0; k < r.rank; ++k) {
                const float total = reduce_52_sgs(sg, lane, slm_dots + k * kSgsH6656);
                const float ck    = r.req_scale * r.w_ptr[k] * total;
                if (ck == 0.0f) continue;
                const float* qk       = r.q_cols + static_cast<std::int64_t>(k) * kHiddenH6656 + base;
                const sycl::float4 q0 = *reinterpret_cast<const sycl::float4*>(qk);
                const sycl::float4 q1 = *reinterpret_cast<const sycl::float4*>(qk + 4);
                yv[0]                 = sycl::fma(-ck, q0.x(), yv[0]);
                yv[1]                 = sycl::fma(-ck, q0.y(), yv[1]);
                yv[2]                 = sycl::fma(-ck, q0.z(), yv[2]);
                yv[3]                 = sycl::fma(-ck, q0.w(), yv[3]);
                yv[4]                 = sycl::fma(-ck, q1.x(), yv[4]);
                yv[5]                 = sycl::fma(-ck, q1.y(), yv[5]);
                yv[6]                 = sycl::fma(-ck, q1.z(), yv[6]);
                yv[7]                 = sycl::fma(-ck, q1.w(), yv[7]);
            }
        }
    }

    if (r.d_ptr != nullptr) {
        const sycl::float4 d0 = *reinterpret_cast<const sycl::float4*>(r.d_ptr + base);
        const sycl::float4 d1 = *reinterpret_cast<const sycl::float4*>(r.d_ptr + base + 4);
        yv[0] *= sycl::fma(r.req_scale, d0.x() - 1.0f, 1.0f);
        yv[1] *= sycl::fma(r.req_scale, d0.y() - 1.0f, 1.0f);
        yv[2] *= sycl::fma(r.req_scale, d0.z() - 1.0f, 1.0f);
        yv[3] *= sycl::fma(r.req_scale, d0.w() - 1.0f, 1.0f);
        yv[4] *= sycl::fma(r.req_scale, d1.x() - 1.0f, 1.0f);
        yv[5] *= sycl::fma(r.req_scale, d1.y() - 1.0f, 1.0f);
        yv[6] *= sycl::fma(r.req_scale, d1.z() - 1.0f, 1.0f);
        yv[7] *= sycl::fma(r.req_scale, d1.w() - 1.0f, 1.0f);
    }
}

template <bool Accumulate>
void launch_subspace_h6656(sycl::queue& q, std::uint16_t* y_data, std::uint16_t* acc_data,
                           int columns, int tokens_per_row, const std::int32_t* token_to_row,
                           SubspaceTarget target, std::uint32_t layer,
                           const SubspaceOverlayDeviceSlot* device_slots,
                           const RowOverlayBinding* row_bindings) {
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> slm_dots(sycl::range<1>(kMaxSubspaceRank * kSgsH6656), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(columns) * kThreadsH6656),
                              sycl::range<1>(kThreadsH6656)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                const int col  = static_cast<int>(item.get_group_linear_id());
                const int tid  = static_cast<int>(item.get_local_linear_id());
                const int base = tid * 8;
                auto* y_col    = y_data + static_cast<std::int64_t>(col) * kHiddenH6656;
                auto* acc_col  = Accumulate
                                     ? (acc_data + static_cast<std::int64_t>(col) * kHiddenH6656)
                                     : nullptr;

                const ResolvedSubspace r =
                    resolve_subspace(col, kHiddenH6656, tokens_per_row, token_to_row, target, layer,
                                     device_slots, row_bindings);
                if (!r.apply) {
                    if constexpr (Accumulate) {
                        float yv[8], av[8];
                        unpack_bf16_8(*reinterpret_cast<const sycl::uint4*>(y_col + base), yv);
                        unpack_bf16_8(*reinterpret_cast<const sycl::uint4*>(acc_col + base), av);
                        for (int j = 0; j < 8; ++j) av[j] += yv[j];
                        *reinterpret_cast<sycl::uint4*>(acc_col + base) = pack_bf16_8(av);
                    }
                    return;
                }

                float yv[8];
                unpack_bf16_8(*reinterpret_cast<const sycl::uint4*>(y_col + base), yv);
                apply_h6656_subspace(item, yv, r, base,
                                     slm_dots.get_multi_ptr<sycl::access::decorated::no>().get());

                if constexpr (Accumulate) {
                    float av[8];
                    unpack_bf16_8(*reinterpret_cast<const sycl::uint4*>(acc_col + base), av);
                    for (int j = 0; j < 8; ++j) av[j] += yv[j];
                    *reinterpret_cast<sycl::uint4*>(acc_col + base) = pack_bf16_8(av);
                } else {
                    *reinterpret_cast<sycl::uint4*>(y_col + base) = pack_bf16_8(yv);
                }
            });
    });
}

template <bool Accumulate>
void launch_subspace_generic(sycl::queue& q, std::uint16_t* y_data, std::uint16_t* acc_data,
                             int hidden, int columns, int tokens_per_row,
                             const std::int32_t* token_to_row, SubspaceTarget target,
                             std::uint32_t layer, const SubspaceOverlayDeviceSlot* device_slots,
                             const RowOverlayBinding* row_bindings) {
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> slm_dots(sycl::range<1>(kNumSgs * kMaxSubspaceRank), cgh);
        sycl::local_accessor<float, 1> slm_coeff(sycl::range<1>(kMaxSubspaceRank), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(columns) * kThreads),
                              sycl::range<1>(kThreads)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                const int col    = static_cast<int>(item.get_group_linear_id());
                const int tid    = static_cast<int>(item.get_local_linear_id());
                const auto group = item.get_group();
                const auto sg    = item.get_sub_group();
                const int sg_id  = static_cast<int>(sg.get_group_linear_id());
                const int lane   = static_cast<int>(sg.get_local_linear_id());

                auto* y_col   = y_data + static_cast<std::int64_t>(col) * hidden;
                auto* acc_col = Accumulate ? (acc_data + static_cast<std::int64_t>(col) * hidden)
                                           : nullptr;

                const ResolvedSubspace r =
                    resolve_subspace(col, hidden, tokens_per_row, token_to_row, target, layer,
                                     device_slots, row_bindings);
                if (!r.apply) {
                    if constexpr (Accumulate) {
                        for (int base = tid * 8; base < hidden; base += kThreads * 8) {
                            float yv[8], av[8];
                            unpack_bf16_8(*reinterpret_cast<const sycl::uint4*>(y_col + base), yv);
                            unpack_bf16_8(*reinterpret_cast<const sycl::uint4*>(acc_col + base),
                                          av);
                            for (int j = 0; j < 8; ++j) av[j] += yv[j];
                            *reinterpret_cast<sycl::uint4*>(acc_col + base) = pack_bf16_8(av);
                        }
                    }
                    return;
                }

                // Fast 1-pass register-cached path for H=2048 and rank<=4.
                if (hidden == kThreads * 8 && r.rank <= 4) {
                    const int base = tid * 8;
                    float yv[8];
                    unpack_bf16_8(*reinterpret_cast<const sycl::uint4*>(y_col + base), yv);
                    sycl::float4 q0_reg[4], q1_reg[4];
                    if (r.w_ptr != nullptr) {
                        for (int k = 0; k < r.rank; ++k) {
                            const float* qk = r.q_cols + static_cast<std::int64_t>(k) * hidden + base;
                            const sycl::float4 q0 = *reinterpret_cast<const sycl::float4*>(qk);
                            const sycl::float4 q1 = *reinterpret_cast<const sycl::float4*>(qk + 4);
                            q0_reg[k]             = q0;
                            q1_reg[k]             = q1;
                            float a               = sycl::fma(q0.x(), yv[0], 0.0f);
                            a                     = sycl::fma(q0.y(), yv[1], a);
                            a                     = sycl::fma(q0.z(), yv[2], a);
                            a                     = sycl::fma(q0.w(), yv[3], a);
                            a                     = sycl::fma(q1.x(), yv[4], a);
                            a                     = sycl::fma(q1.y(), yv[5], a);
                            a                     = sycl::fma(q1.z(), yv[6], a);
                            a                     = sycl::fma(q1.w(), yv[7], a);
                            const float sum       = sycl::reduce_over_group(sg, a, sycl::plus<float>{});
                            if (lane == 0) slm_dots[sg_id * kMaxSubspaceRank + k] = sum;
                        }
                        sycl::group_barrier(group);
                        if (tid < r.rank) {
                            float total = 0.0f;
                            for (int w = 0; w < kNumSgs; ++w) {
                                total += slm_dots[w * kMaxSubspaceRank + tid];
                            }
                            slm_coeff[tid] = r.req_scale * r.w_ptr[tid] * total;
                        }
                        sycl::group_barrier(group);
                        for (int k = 0; k < r.rank; ++k) {
                            const float ck = slm_coeff[k];
                            if (ck == 0.0f) continue;
                            const sycl::float4 q0 = q0_reg[k];
                            const sycl::float4 q1 = q1_reg[k];
                            yv[0]                 = sycl::fma(-ck, q0.x(), yv[0]);
                            yv[1]                 = sycl::fma(-ck, q0.y(), yv[1]);
                            yv[2]                 = sycl::fma(-ck, q0.z(), yv[2]);
                            yv[3]                 = sycl::fma(-ck, q0.w(), yv[3]);
                            yv[4]                 = sycl::fma(-ck, q1.x(), yv[4]);
                            yv[5]                 = sycl::fma(-ck, q1.y(), yv[5]);
                            yv[6]                 = sycl::fma(-ck, q1.z(), yv[6]);
                            yv[7]                 = sycl::fma(-ck, q1.w(), yv[7]);
                        }
                    }
                    if (r.d_ptr != nullptr) {
                        const sycl::float4 d0 =
                            *reinterpret_cast<const sycl::float4*>(r.d_ptr + base);
                        const sycl::float4 d1 =
                            *reinterpret_cast<const sycl::float4*>(r.d_ptr + base + 4);
                        yv[0] *= sycl::fma(r.req_scale, d0.x() - 1.0f, 1.0f);
                        yv[1] *= sycl::fma(r.req_scale, d0.y() - 1.0f, 1.0f);
                        yv[2] *= sycl::fma(r.req_scale, d0.z() - 1.0f, 1.0f);
                        yv[3] *= sycl::fma(r.req_scale, d0.w() - 1.0f, 1.0f);
                        yv[4] *= sycl::fma(r.req_scale, d1.x() - 1.0f, 1.0f);
                        yv[5] *= sycl::fma(r.req_scale, d1.y() - 1.0f, 1.0f);
                        yv[6] *= sycl::fma(r.req_scale, d1.z() - 1.0f, 1.0f);
                        yv[7] *= sycl::fma(r.req_scale, d1.w() - 1.0f, 1.0f);
                    }
                    if constexpr (Accumulate) {
                        float av[8];
                        unpack_bf16_8(*reinterpret_cast<const sycl::uint4*>(acc_col + base), av);
                        for (int j = 0; j < 8; ++j) av[j] += yv[j];
                        *reinterpret_cast<sycl::uint4*>(acc_col + base) = pack_bf16_8(av);
                    } else {
                        *reinterpret_cast<sycl::uint4*>(y_col + base) = pack_bf16_8(yv);
                    }
                    return;
                }

                if (r.w_ptr != nullptr) {
                    float local_dot[kMaxSubspaceRank];
                    for (int k = 0; k < static_cast<int>(kMaxSubspaceRank); ++k) local_dot[k] = 0.0f;
                    for (int base = tid * 8; base < hidden; base += kThreads * 8) {
                        float yv[8];
                        unpack_bf16_8(*reinterpret_cast<const sycl::uint4*>(y_col + base), yv);
                        for (int k = 0; k < r.rank; ++k) {
                            const float* qk = r.q_cols + static_cast<std::int64_t>(k) * hidden + base;
                            const sycl::float4 q0 = *reinterpret_cast<const sycl::float4*>(qk);
                            const sycl::float4 q1 = *reinterpret_cast<const sycl::float4*>(qk + 4);
                            float a               = local_dot[k];
                            a                     = sycl::fma(q0.x(), yv[0], a);
                            a                     = sycl::fma(q0.y(), yv[1], a);
                            a                     = sycl::fma(q0.z(), yv[2], a);
                            a                     = sycl::fma(q0.w(), yv[3], a);
                            a                     = sycl::fma(q1.x(), yv[4], a);
                            a                     = sycl::fma(q1.y(), yv[5], a);
                            a                     = sycl::fma(q1.z(), yv[6], a);
                            a                     = sycl::fma(q1.w(), yv[7], a);
                            local_dot[k]          = a;
                        }
                    }
                    for (int k = 0; k < r.rank; ++k) {
                        const float sum = sycl::reduce_over_group(sg, local_dot[k], sycl::plus<float>{});
                        if (lane == 0) slm_dots[sg_id * kMaxSubspaceRank + k] = sum;
                    }
                    sycl::group_barrier(group);
                    if (tid < r.rank) {
                        float total = 0.0f;
                        for (int w = 0; w < kNumSgs; ++w) {
                            total += slm_dots[w * kMaxSubspaceRank + tid];
                        }
                        slm_coeff[tid] = r.req_scale * r.w_ptr[tid] * total;
                    }
                    sycl::group_barrier(group);
                } else {
                    if (tid < r.rank) slm_coeff[tid] = 0.0f;
                    sycl::group_barrier(group);
                }

                for (int base = tid * 8; base < hidden; base += kThreads * 8) {
                    float yv[8];
                    unpack_bf16_8(*reinterpret_cast<const sycl::uint4*>(y_col + base), yv);
                    if (r.w_ptr != nullptr) {
                        for (int k = 0; k < r.rank; ++k) {
                            const float ck = slm_coeff[k];
                            if (ck == 0.0f) continue;
                            const float* qk = r.q_cols + static_cast<std::int64_t>(k) * hidden + base;
                            const sycl::float4 q0 = *reinterpret_cast<const sycl::float4*>(qk);
                            const sycl::float4 q1 = *reinterpret_cast<const sycl::float4*>(qk + 4);
                            yv[0]                 = sycl::fma(-ck, q0.x(), yv[0]);
                            yv[1]                 = sycl::fma(-ck, q0.y(), yv[1]);
                            yv[2]                 = sycl::fma(-ck, q0.z(), yv[2]);
                            yv[3]                 = sycl::fma(-ck, q0.w(), yv[3]);
                            yv[4]                 = sycl::fma(-ck, q1.x(), yv[4]);
                            yv[5]                 = sycl::fma(-ck, q1.y(), yv[5]);
                            yv[6]                 = sycl::fma(-ck, q1.z(), yv[6]);
                            yv[7]                 = sycl::fma(-ck, q1.w(), yv[7]);
                        }
                    }
                    if (r.d_ptr != nullptr) {
                        const sycl::float4 d0 =
                            *reinterpret_cast<const sycl::float4*>(r.d_ptr + base);
                        const sycl::float4 d1 =
                            *reinterpret_cast<const sycl::float4*>(r.d_ptr + base + 4);
                        yv[0] *= sycl::fma(r.req_scale, d0.x() - 1.0f, 1.0f);
                        yv[1] *= sycl::fma(r.req_scale, d0.y() - 1.0f, 1.0f);
                        yv[2] *= sycl::fma(r.req_scale, d0.z() - 1.0f, 1.0f);
                        yv[3] *= sycl::fma(r.req_scale, d0.w() - 1.0f, 1.0f);
                        yv[4] *= sycl::fma(r.req_scale, d1.x() - 1.0f, 1.0f);
                        yv[5] *= sycl::fma(r.req_scale, d1.y() - 1.0f, 1.0f);
                        yv[6] *= sycl::fma(r.req_scale, d1.z() - 1.0f, 1.0f);
                        yv[7] *= sycl::fma(r.req_scale, d1.w() - 1.0f, 1.0f);
                    }
                    if constexpr (Accumulate) {
                        float av[8];
                        unpack_bf16_8(*reinterpret_cast<const sycl::uint4*>(acc_col + base), av);
                        for (int j = 0; j < 8; ++j) av[j] += yv[j];
                        *reinterpret_cast<sycl::uint4*>(acc_col + base) = pack_bf16_8(av);
                    } else {
                        *reinterpret_cast<sycl::uint4*>(y_col + base) = pack_bf16_8(yv);
                    }
                }
            });
    });
}

template <bool PostUnitOffset, bool NextUnitOffset>
void launch_post_rmsnorm_subspace_h6656(
    sycl::queue& q, const std::uint16_t* residual, const std::uint16_t* branch,
    const std::uint16_t* post_weight, const std::uint16_t* next_weight, float post_eps,
    float next_eps, std::uint16_t* residual_out, std::uint16_t* normalized_out, int columns,
    int tokens_per_row, const std::int32_t* token_to_row, SubspaceTarget target,
    std::uint32_t layer, const SubspaceOverlayDeviceSlot* device_slots,
    const RowOverlayBinding* row_bindings) {
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> slm_dots(sycl::range<1>(kMaxSubspaceRank * kSgsH6656), cgh);
        sycl::local_accessor<float, 1> slm_rms(sycl::range<1>(2 * kSgsH6656), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(columns) * kThreadsH6656),
                              sycl::range<1>(kThreadsH6656)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                const int col    = static_cast<int>(item.get_group_linear_id());
                const int tid    = static_cast<int>(item.get_local_linear_id());
                const auto group = item.get_group();
                const auto sg    = item.get_sub_group();
                const int sg_id  = static_cast<int>(sg.get_group_linear_id());
                const int lane   = static_cast<int>(sg.get_local_linear_id());
                const int base   = tid * 8;
                const std::int64_t off = static_cast<std::int64_t>(col) * kHiddenH6656 + base;

                const ResolvedSubspace r =
                    resolve_subspace(col, kHiddenH6656, tokens_per_row, token_to_row, target, layer,
                                     device_slots, row_bindings);

                float yv[8];
                unpack_bf16_8(*reinterpret_cast<const sycl::uint4*>(branch + off), yv);

                if (r.apply) {
                    apply_h6656_subspace(item, yv, r, base,
                                         slm_dots.get_multi_ptr<sycl::access::decorated::no>().get());
                    // Preserve exact BF16 semantic boundary between subspace_project and post_rmsnorm.
                    unpack_bf16_8(pack_bf16_8(yv), yv);
                }

                const sycl::uint4 pw_raw =
                    *reinterpret_cast<const sycl::uint4*>(post_weight + base);
                const sycl::uint4 r_raw = *reinterpret_cast<const sycl::uint4*>(residual + off);

                float sum1 = 0.0f;
                for (int j = 0; j < 8; ++j) sum1 += yv[j] * yv[j];
                sum1 = sycl::reduce_over_group(sg, sum1, sycl::plus<float>{});
                if (lane == 0) slm_rms[sg_id] = sum1;
                sycl::group_barrier(group);

                const float* rms_ptr = slm_rms.get_multi_ptr<sycl::access::decorated::no>().get();
                const float total1   = reduce_52_sgs(sg, lane, rms_ptr);
                const float inv1 =
                    sycl::rsqrt(total1 / static_cast<float>(kHiddenH6656) + post_eps);

                float pwf[8], rf[8];
                unpack_bf16_8(pw_raw, pwf);
                unpack_bf16_8(r_raw, rf);

                std::uint16_t rout_bits[8];
                float rnew_f[8];
                float sum2 = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    const float g = PostUnitOffset ? (pwf[j] + 1.0f) : pwf[j];
                    const std::uint16_t n1_bits = f32_to_bf16_bits_rne(yv[j] * inv1 * g);
                    const float n1f             = bf16_bits_to_f32(n1_bits);
                    const std::uint16_t rn_bits = f32_to_bf16_bits_rne(rf[j] + n1f);
                    rout_bits[j]                = rn_bits;
                    const float rnf             = bf16_bits_to_f32(rn_bits);
                    rnew_f[j]                   = rnf;
                    sum2 += rnf * rnf;
                }
                *reinterpret_cast<sycl::uint4*>(residual_out + off) = pack_bf16_bits_8(rout_bits);

                const sycl::uint4 nw_raw =
                    *reinterpret_cast<const sycl::uint4*>(next_weight + base);
                sum2 = sycl::reduce_over_group(sg, sum2, sycl::plus<float>{});
                if (lane == 0) slm_rms[kSgsH6656 + sg_id] = sum2;
                sycl::group_barrier(group);

                const float total2 = reduce_52_sgs(sg, lane, rms_ptr + kSgsH6656);
                const float inv2 =
                    sycl::rsqrt(total2 / static_cast<float>(kHiddenH6656) + next_eps);

                float nwf[8];
                unpack_bf16_8(nw_raw, nwf);
                std::uint16_t nout_bits[8];
                for (int j = 0; j < 8; ++j) {
                    const float g = NextUnitOffset ? (nwf[j] + 1.0f) : nwf[j];
                    nout_bits[j]  = f32_to_bf16_bits_rne(rnew_f[j] * inv2 * g);
                }
                *reinterpret_cast<sycl::uint4*>(normalized_out + off) = pack_bf16_bits_8(nout_bits);
            });
    });
}

} // namespace

void subspace_project(Tensor& y, Tensor* accumulate_into, SubspaceTarget target,
                      std::uint32_t layer, const SubspaceOverlayDeviceSlot* device_slots,
                      const RowOverlayBinding* row_bindings, std::int32_t tokens_per_row,
                      const std::int32_t* token_to_row, CudaExecutionView execution) {
    if (!device_slots || !row_bindings) return;
    const int hidden  = y.ne[0];
    const int columns = y.ne[1];
    if (hidden <= 0 || columns <= 0 || (hidden % 8) != 0) {
        throw std::invalid_argument(std::string(kOp) + ": invalid BF16 [H,M] geometry");
    }
    if (!token_to_row && tokens_per_row <= 0) {
        throw std::invalid_argument(std::string(kOp) + ": tokens_per_row must be positive");
    }
    operand::tensor(y, DType::BF16, {hidden, columns}, 16, kOp, "y", execution.device());
    sycl::queue& q = sycl_detail::queue_from(execution);
    if (accumulate_into) {
        operand::tensor(*accumulate_into, DType::BF16, {hidden, columns}, 16, kOp,
                        "accumulate_into", execution.device());
        operand::disjoint(operand::range(y, kOp), operand::range(*accumulate_into, kOp), kOp);
        if (hidden == kHiddenH6656) {
            launch_subspace_h6656<true>(q, static_cast<std::uint16_t*>(y.data),
                                        static_cast<std::uint16_t*>(accumulate_into->data), columns,
                                        tokens_per_row, token_to_row, target, layer, device_slots,
                                        row_bindings);
        } else {
            launch_subspace_generic<true>(q, static_cast<std::uint16_t*>(y.data),
                                          static_cast<std::uint16_t*>(accumulate_into->data),
                                          hidden, columns, tokens_per_row, token_to_row, target,
                                          layer, device_slots, row_bindings);
        }
    } else {
        if (hidden == kHiddenH6656) {
            launch_subspace_h6656<false>(q, static_cast<std::uint16_t*>(y.data), nullptr, columns,
                                         tokens_per_row, token_to_row, target, layer, device_slots,
                                         row_bindings);
        } else {
            launch_subspace_generic<false>(q, static_cast<std::uint16_t*>(y.data), nullptr, hidden,
                                           columns, tokens_per_row, token_to_row, target, layer,
                                           device_slots, row_bindings);
        }
    }
}

void subspace_project_moe_combine(const Tensor& shared, const Tensor& routed_ones,
                                  const Tensor& routed_zeros, Tensor& output, std::uint32_t layer,
                                  const SubspaceOverlayDeviceSlot* device_slots,
                                  const RowOverlayBinding* row_bindings,
                                  std::int32_t tokens_per_row, const std::int32_t* token_to_row,
                                  CudaExecutionView execution) {
    if (!device_slots || !row_bindings) return;
    const int hidden  = output.ne[0];
    const int columns = output.ne[1];
    if (hidden <= 0 || columns <= 0 || (hidden % 8) != 0) {
        throw std::invalid_argument(std::string(kOp) + "_moe_combine: invalid BF16 [H,M] geometry");
    }
    if (!token_to_row && tokens_per_row <= 0) {
        throw std::invalid_argument(std::string(kOp) +
                                    "_moe_combine: tokens_per_row must be positive");
    }
    const char* op = "subspace_project_moe_combine";
    operand::tensor(shared, DType::BF16, {hidden, columns}, 16, op, "shared", execution.device());
    operand::tensor(routed_ones, DType::BF16, {hidden, columns}, 16, op, "routed_ones",
                    execution.device());
    operand::tensor(routed_zeros, DType::BF16, {hidden, columns}, 16, op, "routed_zeros",
                    execution.device());
    operand::tensor(output, DType::BF16, {hidden, columns}, 16, op, "output", execution.device());

    const auto* s_data  = static_cast<const std::uint16_t*>(shared.data);
    const auto* r1_data = static_cast<const std::uint16_t*>(routed_ones.data);
    const auto* r0_data = static_cast<const std::uint16_t*>(routed_zeros.data);
    auto* out_data      = static_cast<std::uint16_t*>(output.data);

    sycl::queue& q = sycl_detail::queue_from(execution);
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> slm_dots(sycl::range<1>(3 * kNumSgs * kMaxSubspaceRank), cgh);
        sycl::local_accessor<float, 1> slm_coeffs(sycl::range<1>(3 * kMaxSubspaceRank), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(columns) * kThreads),
                              sycl::range<1>(kThreads)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                const int col    = static_cast<int>(item.get_group_linear_id());
                const int tid    = static_cast<int>(item.get_local_linear_id());
                const auto group = item.get_group();
                const auto sg    = item.get_sub_group();
                const int sg_id  = static_cast<int>(sg.get_group_linear_id());
                const int lane   = static_cast<int>(sg.get_local_linear_id());

                const int row                   = token_to_row ? token_to_row[col] : (col / tokens_per_row);
                const RowOverlayBinding binding = row_bindings[row];
                const std::int32_t slot_idx     = binding.subspace_slot;
                const float req_scale           = binding.subspace_scale;

                const SubspaceLayerDevice* ld = nullptr;
                int rank                      = 0;
                bool apply_s                  = false;
                bool apply_1                  = false;
                bool apply_0                  = false;
                const float* d_shared         = nullptr;

                if (slot_idx >= 0 && slot_idx < static_cast<std::int32_t>(kMaxOverlaySlots) &&
                    req_scale != 0.0f) {
                    const auto& slot = device_slots[slot_idx];
                    if (slot.active && layer < slot.num_layers &&
                        static_cast<int>(slot.hidden_size) == hidden) {
                        const auto& desc = slot.layers[layer];
                        if (desc.rank > 0 && desc.rank <= static_cast<int>(kMaxSubspaceRank) &&
                            desc.q_cols) {
                            ld       = &desc;
                            rank     = desc.rank;
                            apply_s  = (desc.has_shared != 0);
                            d_shared = desc.shared_mlp_row_norm_scale;
                            apply_1  = (desc.has_routed != 0);
                            apply_0  = (desc.has_routed != 0) && (desc.has_mask == 0);
                        }
                    }
                }

                const auto* s_col  = s_data + static_cast<std::int64_t>(col) * hidden;
                const auto* r1_col = r1_data + static_cast<std::int64_t>(col) * hidden;
                const auto* r0_col = r0_data + static_cast<std::int64_t>(col) * hidden;
                auto* out_col      = out_data + static_cast<std::int64_t>(col) * hidden;
                const bool any_p   = apply_s || apply_1 || apply_0;

                if (!any_p && d_shared == nullptr) {
                    for (int base = tid * 8; base < hidden; base += kThreads * 8) {
                        float sv[8], r1v[8], r0v[8];
                        unpack_bf16_8(*reinterpret_cast<const sycl::uint4*>(s_col + base), sv);
                        unpack_bf16_8(*reinterpret_cast<const sycl::uint4*>(r1_col + base), r1v);
                        unpack_bf16_8(*reinterpret_cast<const sycl::uint4*>(r0_col + base), r0v);
                        for (int j = 0; j < 8; ++j) sv[j] = sv[j] + r1v[j] + r0v[j];
                        *reinterpret_cast<sycl::uint4*>(out_col + base) = pack_bf16_8(sv);
                    }
                    return;
                }

                const float* q_cols = ld->q_cols;
                const auto dot_idx  = [&](int p, int s, int k) {
                    return (p * kNumSgs + s) * static_cast<int>(kMaxSubspaceRank) + k;
                };

                if (any_p) {
                    float ds[kMaxSubspaceRank]{}, d1[kMaxSubspaceRank]{}, d0[kMaxSubspaceRank]{};
                    for (int base = tid * 8; base < hidden; base += kThreads * 8) {
                        float sv[8], r1v[8], r0v[8];
                        if (apply_s) unpack_bf16_8(*reinterpret_cast<const sycl::uint4*>(s_col + base), sv);
                        if (apply_1) unpack_bf16_8(*reinterpret_cast<const sycl::uint4*>(r1_col + base), r1v);
                        if (apply_0) unpack_bf16_8(*reinterpret_cast<const sycl::uint4*>(r0_col + base), r0v);
                        for (int k = 0; k < rank; ++k) {
                            const float* qk = q_cols + static_cast<std::int64_t>(k) * hidden + base;
                            const sycl::float4 q0 = *reinterpret_cast<const sycl::float4*>(qk);
                            const sycl::float4 q1 = *reinterpret_cast<const sycl::float4*>(qk + 4);
                            if (apply_s) {
                                float a = ds[k];
                                a = sycl::fma(q0.x(), sv[0], a); a = sycl::fma(q0.y(), sv[1], a);
                                a = sycl::fma(q0.z(), sv[2], a); a = sycl::fma(q0.w(), sv[3], a);
                                a = sycl::fma(q1.x(), sv[4], a); a = sycl::fma(q1.y(), sv[5], a);
                                a = sycl::fma(q1.z(), sv[6], a); a = sycl::fma(q1.w(), sv[7], a);
                                ds[k] = a;
                            }
                            if (apply_1) {
                                float a = d1[k];
                                a = sycl::fma(q0.x(), r1v[0], a); a = sycl::fma(q0.y(), r1v[1], a);
                                a = sycl::fma(q0.z(), r1v[2], a); a = sycl::fma(q0.w(), r1v[3], a);
                                a = sycl::fma(q1.x(), r1v[4], a); a = sycl::fma(q1.y(), r1v[5], a);
                                a = sycl::fma(q1.z(), r1v[6], a); a = sycl::fma(q1.w(), r1v[7], a);
                                d1[k] = a;
                            }
                            if (apply_0) {
                                float a = d0[k];
                                a = sycl::fma(q0.x(), r0v[0], a); a = sycl::fma(q0.y(), r0v[1], a);
                                a = sycl::fma(q0.z(), r0v[2], a); a = sycl::fma(q0.w(), r0v[3], a);
                                a = sycl::fma(q1.x(), r0v[4], a); a = sycl::fma(q1.y(), r0v[5], a);
                                a = sycl::fma(q1.z(), r0v[6], a); a = sycl::fma(q1.w(), r0v[7], a);
                                d0[k] = a;
                            }
                        }
                    }
                    for (int k = 0; k < rank; ++k) {
                        if (apply_s) {
                            const float sum = sycl::reduce_over_group(sg, ds[k], sycl::plus<float>{});
                            if (lane == 0) slm_dots[dot_idx(0, sg_id, k)] = sum;
                        }
                        if (apply_1) {
                            const float sum = sycl::reduce_over_group(sg, d1[k], sycl::plus<float>{});
                            if (lane == 0) slm_dots[dot_idx(1, sg_id, k)] = sum;
                        }
                        if (apply_0) {
                            const float sum = sycl::reduce_over_group(sg, d0[k], sycl::plus<float>{});
                            if (lane == 0) slm_dots[dot_idx(2, sg_id, k)] = sum;
                        }
                    }
                    sycl::group_barrier(group);
                    if (tid < rank) {
                        float ts = 0.0f, t1 = 0.0f, t0 = 0.0f;
                        for (int w = 0; w < kNumSgs; ++w) {
                            if (apply_s) ts += slm_dots[dot_idx(0, w, tid)];
                            if (apply_1) t1 += slm_dots[dot_idx(1, w, tid)];
                            if (apply_0) t0 += slm_dots[dot_idx(2, w, tid)];
                        }
                        slm_coeffs[tid] = apply_s ? (req_scale * ld->w_shared_mlp[tid] * ts) : 0.0f;
                        slm_coeffs[kMaxSubspaceRank + tid] =
                            apply_1 ? (req_scale * ld->w_routed_mlp[tid] * t1) : 0.0f;
                        slm_coeffs[2 * kMaxSubspaceRank + tid] =
                            apply_0 ? (req_scale * ld->w_routed_mlp[tid] * t0) : 0.0f;
                    }
                    sycl::group_barrier(group);
                } else {
                    if (tid < rank) {
                        slm_coeffs[tid]                        = 0.0f;
                        slm_coeffs[kMaxSubspaceRank + tid]     = 0.0f;
                        slm_coeffs[2 * kMaxSubspaceRank + tid] = 0.0f;
                    }
                    sycl::group_barrier(group);
                }

                for (int base = tid * 8; base < hidden; base += kThreads * 8) {
                    float sv[8], r1v[8], r0v[8];
                    unpack_bf16_8(*reinterpret_cast<const sycl::uint4*>(s_col + base), sv);
                    unpack_bf16_8(*reinterpret_cast<const sycl::uint4*>(r1_col + base), r1v);
                    unpack_bf16_8(*reinterpret_cast<const sycl::uint4*>(r0_col + base), r0v);
                    if (any_p) {
                        for (int k = 0; k < rank; ++k) {
                            const float cs = slm_coeffs[k];
                            const float c1 = slm_coeffs[kMaxSubspaceRank + k];
                            const float c0 = slm_coeffs[2 * kMaxSubspaceRank + k];
                            if (cs == 0.0f && c1 == 0.0f && c0 == 0.0f) continue;
                            const float* qk = q_cols + static_cast<std::int64_t>(k) * hidden + base;
                            const sycl::float4 q0 = *reinterpret_cast<const sycl::float4*>(qk);
                            const sycl::float4 q1 = *reinterpret_cast<const sycl::float4*>(qk + 4);
                            if (cs != 0.0f) {
                                sv[0] = sycl::fma(-cs, q0.x(), sv[0]); sv[1] = sycl::fma(-cs, q0.y(), sv[1]);
                                sv[2] = sycl::fma(-cs, q0.z(), sv[2]); sv[3] = sycl::fma(-cs, q0.w(), sv[3]);
                                sv[4] = sycl::fma(-cs, q1.x(), sv[4]); sv[5] = sycl::fma(-cs, q1.y(), sv[5]);
                                sv[6] = sycl::fma(-cs, q1.z(), sv[6]); sv[7] = sycl::fma(-cs, q1.w(), sv[7]);
                            }
                            if (c1 != 0.0f) {
                                r1v[0] = sycl::fma(-c1, q0.x(), r1v[0]); r1v[1] = sycl::fma(-c1, q0.y(), r1v[1]);
                                r1v[2] = sycl::fma(-c1, q0.z(), r1v[2]); r1v[3] = sycl::fma(-c1, q0.w(), r1v[3]);
                                r1v[4] = sycl::fma(-c1, q1.x(), r1v[4]); r1v[5] = sycl::fma(-c1, q1.y(), r1v[5]);
                                r1v[6] = sycl::fma(-c1, q1.z(), r1v[6]); r1v[7] = sycl::fma(-c1, q1.w(), r1v[7]);
                            }
                            if (c0 != 0.0f) {
                                r0v[0] = sycl::fma(-c0, q0.x(), r0v[0]); r0v[1] = sycl::fma(-c0, q0.y(), r0v[1]);
                                r0v[2] = sycl::fma(-c0, q0.z(), r0v[2]); r0v[3] = sycl::fma(-c0, q0.w(), r0v[3]);
                                r0v[4] = sycl::fma(-c0, q1.x(), r0v[4]); r0v[5] = sycl::fma(-c0, q1.y(), r0v[5]);
                                r0v[6] = sycl::fma(-c0, q1.z(), r0v[6]); r0v[7] = sycl::fma(-c0, q1.w(), r0v[7]);
                            }
                        }
                    }
                    if (d_shared != nullptr) {
                        const sycl::float4 d0 =
                            *reinterpret_cast<const sycl::float4*>(d_shared + base);
                        const sycl::float4 d1 =
                            *reinterpret_cast<const sycl::float4*>(d_shared + base + 4);
                        sv[0] *= sycl::fma(req_scale, d0.x() - 1.0f, 1.0f);
                        sv[1] *= sycl::fma(req_scale, d0.y() - 1.0f, 1.0f);
                        sv[2] *= sycl::fma(req_scale, d0.z() - 1.0f, 1.0f);
                        sv[3] *= sycl::fma(req_scale, d0.w() - 1.0f, 1.0f);
                        sv[4] *= sycl::fma(req_scale, d1.x() - 1.0f, 1.0f);
                        sv[5] *= sycl::fma(req_scale, d1.y() - 1.0f, 1.0f);
                        sv[6] *= sycl::fma(req_scale, d1.z() - 1.0f, 1.0f);
                        sv[7] *= sycl::fma(req_scale, d1.w() - 1.0f, 1.0f);
                    }
                    for (int j = 0; j < 8; ++j) sv[j] = sv[j] + r1v[j] + r0v[j];
                    *reinterpret_cast<sycl::uint4*>(out_col + base) = pack_bf16_8(sv);
                }
            });
    });
}

void prepare_active_expert_masks(const SubspaceOverlayDeviceSlot* device_slots,
                                 const RowOverlayBinding* row_bindings, std::int32_t num_rows,
                                 std::uint32_t num_layers, std::uint32_t num_experts,
                                 std::int32_t* active_masks, CudaExecutionView execution) {
    if (!device_slots || !row_bindings || !active_masks || num_layers == 0 || num_experts == 0) {
        return;
    }
    sycl::queue& q = sycl_detail::queue_from(execution);
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<int, 1> slm_slot(sycl::range<1>(1), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(kThreads), sycl::range<1>(kThreads)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                const int tid = static_cast<int>(item.get_local_linear_id());
                if (tid == 0) {
                    int found = -1;
                    for (int b = 0; b < num_rows; ++b) {
                        const auto& binding = row_bindings[b];
                        if (binding.subspace_slot >= 0 &&
                            binding.subspace_slot < static_cast<int>(kMaxOverlaySlots) &&
                            binding.subspace_scale != 0.0f) {
                            const auto& slot = device_slots[binding.subspace_slot];
                            if (slot.active && slot.has_any_mask) {
                                found = binding.subspace_slot;
                                break;
                            }
                        }
                    }
                    slm_slot[0] = found;
                }
                sycl::group_barrier(item.get_group());

                const int slot_idx = slm_slot[0];
                for (std::uint32_t l = 0; l < num_layers; ++l) {
                    const std::uint8_t* src =
                        (slot_idx >= 0 && l < device_slots[slot_idx].num_layers)
                            ? device_slots[slot_idx].layers[l].routed_expert_mask
                            : nullptr;
                    std::int32_t* dst = active_masks + static_cast<std::size_t>(l) * num_experts;
                    for (std::uint32_t e = static_cast<std::uint32_t>(tid); e < num_experts;
                         e += static_cast<std::uint32_t>(kThreads)) {
                        dst[e] = src ? static_cast<std::int32_t>(src[e] != 0 ? 1 : 0) : 1;
                    }
                }
            });
    });
}

void post_rmsnorm_residual_add_rmsnorm_subspace(
    const Tensor& residual, const Tensor& branch, const Tensor& post_weight, float post_epsilon,
    bool post_unit_offset, const Tensor& next_weight, float next_epsilon, bool next_unit_offset,
    Tensor& residual_out, Tensor& normalized_out, SubspaceTarget target, std::uint32_t layer,
    const SubspaceOverlayDeviceSlot* device_slots, const RowOverlayBinding* row_bindings,
    std::int32_t tokens_per_row, const std::int32_t* token_to_row, CudaExecutionView execution) {
    constexpr const char* op = "post_rmsnorm_residual_add_rmsnorm_subspace";
    const int d = residual.ne[0], m = residual.ne[1];
    if (d != kHiddenH6656 || m < 0 || !(post_epsilon > 0.0f) || !std::isfinite(post_epsilon) ||
        !(next_epsilon > 0.0f) || !std::isfinite(next_epsilon)) {
        throw std::invalid_argument(
            "post_rmsnorm_residual_add_rmsnorm_subspace: requires D == 6656, valid M and epsilon");
    }
    if (device_slots && row_bindings && !token_to_row && tokens_per_row <= 0) {
        throw std::invalid_argument(
            "post_rmsnorm_residual_add_rmsnorm_subspace: tokens_per_row must be positive");
    }

    for (const Tensor* t :
         std::array<const Tensor*, 6>{&residual, &branch, &post_weight, &next_weight, &residual_out,
                                      &normalized_out}) {
        const int cols = (t == &post_weight || t == &next_weight) ? 1 : m;
        operand::dtype(*t, DType::BF16, op, "operand must be BF16");
        operand::shape(*t, {d, cols, 1, 1}, op, "operand");
        if (m > 0) {
            operand::tensor(*t, DType::BF16, {d, cols}, 16, op, "operand", execution.device());
        }
    }
    if (m == 0) return;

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

    sycl::queue& q    = sycl_detail::queue_from(execution);
    const auto launch = [&]<bool PostOff, bool NextOff>() {
        launch_post_rmsnorm_subspace_h6656<PostOff, NextOff>(
            q, static_cast<const std::uint16_t*>(residual.data),
            static_cast<const std::uint16_t*>(branch.data),
            static_cast<const std::uint16_t*>(post_weight.data),
            static_cast<const std::uint16_t*>(next_weight.data), post_epsilon, next_epsilon,
            static_cast<std::uint16_t*>(residual_out.data),
            static_cast<std::uint16_t*>(normalized_out.data), m, tokens_per_row, token_to_row,
            target, layer, device_slots, row_bindings);
    };
    if (post_unit_offset && next_unit_offset)
        launch.template operator()<true, true>();
    else if (post_unit_offset && !next_unit_offset)
        launch.template operator()<true, false>();
    else if (!post_unit_offset && next_unit_offset)
        launch.template operator()<false, true>();
    else
        launch.template operator()<false, false>();
}

} // namespace ninfer::ops
