#include "ninfer/ops/embedding.h"

#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/math.h"

#include <algorithm>
#include <cstdint>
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

} // namespace

void embedding_interpolate_add(const Tensor& table, const Tensor& indices, const Tensor& weights,
                               Tensor& x, CudaExecutionView execution) {
    if (table.dtype != DType::BF16 || x.dtype != DType::BF16 || indices.dtype != DType::I32 ||
        weights.dtype != DType::FP32) {
        throw std::invalid_argument(
            "embedding_interpolate_add: table/x must be BF16, indices I32, weights FP32");
    }
    if (table.ne[2] != 1 || table.ne[3] != 1 || x.ne[2] != 1 || x.ne[3] != 1 ||
        indices.ne[0] != 4 || indices.ne[1] != x.ne[1] || indices.ne[2] != 1 ||
        indices.ne[3] != 1 || weights.ne[0] != 4 || weights.ne[1] != x.ne[1] ||
        weights.ne[2] != 1 || weights.ne[3] != 1 || table.ne[0] != x.ne[0]) {
        throw std::invalid_argument(
            "embedding_interpolate_add: expected table [D,R], controls [4,P], x [D,P]");
    }
    if (x.ne[0] < 0 || x.ne[1] < 0 || table.ne[1] <= 0) {
        throw std::invalid_argument("embedding_interpolate_add: invalid dimensions");
    }
    if (x.ne[0] == 0 || x.ne[1] == 0) { return; }
    if (table.device != execution.device() || indices.device != execution.device() ||
        weights.device != execution.device() || x.device != execution.device()) {
        throw std::invalid_argument(
            "embedding_interpolate_add: operands must belong to the execution device");
    }
    if (!table.is_contiguous() || !indices.is_contiguous() || !weights.is_contiguous() ||
        !x.is_contiguous()) {
        throw std::invalid_argument("embedding_interpolate_add: tensors must be contiguous");
    }
    if (table.data == nullptr || indices.data == nullptr || weights.data == nullptr ||
        x.data == nullptr) {
        throw std::invalid_argument("embedding_interpolate_add: tensor data must be non-null");
    }
    const auto xr = common::operand::range(x, "embedding_interpolate_add");
    common::operand::disjoint(xr, common::operand::range(table, "embedding_interpolate_add"),
                              "embedding_interpolate_add");
    common::operand::disjoint(xr, common::operand::range(indices, "embedding_interpolate_add"),
                              "embedding_interpolate_add");
    common::operand::disjoint(xr, common::operand::range(weights, "embedding_interpolate_add"),
                              "embedding_interpolate_add");

    const std::int32_t d          = x.ne[0];
    const std::int32_t patches    = x.ne[1];
    const std::int32_t table_rows = table.ne[1];
    const auto* idx_ptr           = static_cast<const std::int32_t*>(indices.data);
    const auto* wgt_ptr           = static_cast<const float*>(weights.data);
    auto& q                       = sycl_detail::queue_from(execution);

    // Fast 16B vectorized path for D % 8 == 0 (Muse Glimmer Vision D=1536, Qwen Vision D=1152).
    if ((d % 8) == 0 && common::operand::aligned(table.data, 16) &&
        common::operand::aligned(x.data, 16)) {
        const std::int32_t vecs   = d / 8;
        constexpr std::size_t kWg = 128; // 8 SG16s per patch (or split when P is small)
        const std::int32_t tiles =
            std::min<std::int32_t>(common::div_up(vecs, static_cast<std::int32_t>(kWg)),
                                   std::max<std::int32_t>(1, common::div_up(256, patches)));
        const std::size_t groups = static_cast<std::size_t>(patches) * static_cast<std::size_t>(tiles);
        const auto* tbl_u4       = static_cast<const sycl::uint4*>(table.data);
        auto* x_u4               = static_cast<sycl::uint4*>(x.data);

        q.parallel_for(
            sycl::nd_range<1>(groups * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int32_t group = static_cast<std::int32_t>(item.get_group(0));
                const std::int32_t patch = group / tiles;
                const std::int32_t tile  = group - patch * tiles;
                const std::int32_t tid   = static_cast<std::int32_t>(item.get_local_id(0));
                if (patch >= patches) { return; }

                // Subgroup-broadcast the 4 corner indices & weights from lanes 0..3.
                auto sg                 = item.get_sub_group();
                const std::uint32_t ln  = sg.get_local_linear_id();
                const std::int64_t ctrl = static_cast<std::int64_t>(patch) * 4 + ln;
                const std::int32_t li   = ln < 4u ? idx_ptr[ctrl] : 0;
                const float lw          = ln < 4u ? wgt_ptr[ctrl] : 0.0f;
                std::int32_t c_idx[4];
                float c_wgt[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    c_idx[c] = sycl::select_from_group(sg, li, static_cast<std::uint32_t>(c));
                    c_wgt[c] = sycl::select_from_group(sg, lw, static_cast<std::uint32_t>(c));
                }

                const std::int64_t x_base = static_cast<std::int64_t>(patch) * vecs;
                const std::int32_t stride = tiles * static_cast<std::int32_t>(kWg);
                for (std::int32_t v = tile * static_cast<std::int32_t>(kWg) + tid; v < vecs;
                     v += stride) {
                    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const std::int32_t r = c_idx[c];
                        if (r >= 0 && r < table_rows) {
                            float tv[8];
                            unpack_bf16x8(tbl_u4[static_cast<std::int64_t>(r) * vecs + v], tv);
                            const float w = c_wgt[c];
#pragma unroll
                            for (int k = 0; k < 8; ++k) { acc[k] = sycl::fma(tv[k], w, acc[k]); }
                        }
                    }
                    float xv[8];
                    unpack_bf16x8(x_u4[x_base + v], xv);
#pragma unroll
                    for (int k = 0; k < 8; ++k) { xv[k] += acc[k]; }
                    x_u4[x_base + v] = pack_bf16x8_rn(xv);
                }
            });
        return;
    }

    constexpr std::size_t kWg         = 256;
    constexpr std::int64_t kMaxGroups = 16384;
    const std::int64_t n              = static_cast<std::int64_t>(d) * patches;
    const std::size_t groups = static_cast<std::size_t>(std::min<std::int64_t>(
        kMaxGroups, std::max<std::int64_t>(1, common::div_up(n, static_cast<std::int64_t>(kWg)))));
    const auto* tbl_u16 = static_cast<const std::uint16_t*>(table.data);
    auto* x_u16         = static_cast<std::uint16_t*>(x.data);
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
            const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
            for (std::int64_t linear = start; linear < n; linear += stride) {
                const std::int32_t patch = static_cast<std::int32_t>(linear / d);
                const std::int32_t row   = static_cast<std::int32_t>(linear - static_cast<std::int64_t>(patch) * d);
                float pos                = 0.0f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const std::int64_t ctrl = static_cast<std::int64_t>(patch) * 4 + c;
                    const std::int32_t idx  = idx_ptr[ctrl];
                    if (idx >= 0 && idx < table_rows) {
                        pos = sycl::fma(
                            bf16_bits_to_f32(tbl_u16[static_cast<std::int64_t>(idx) * d + row]),
                            wgt_ptr[ctrl], pos);
                    }
                }
                x_u16[linear] = f32_to_bf16_rn_bits(bf16_bits_to_f32(x_u16[linear]) + pos);
            }
        });
}

} // namespace ninfer::ops
