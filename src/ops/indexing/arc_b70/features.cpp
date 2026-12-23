#include "ninfer/ops/indexing.h"

#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/math.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

inline constexpr std::int32_t kSplitRows  = 14336;
inline constexpr std::int32_t kWideRows   = 6144;
inline constexpr std::int32_t kNarrowRows = 1024;

} // namespace

void concat_bf16_features(const Tensor& first, const Tensor& second, Tensor& out,
                          CudaExecutionView execution) {
    constexpr const char* op = "concat_bf16_features";
    common::operand::dtype(first, DType::BF16, op, "first");
    common::operand::contiguous_nonnull(first, op, "first", execution.device());
    common::operand::dtype(second, DType::BF16, op, "second");
    common::operand::contiguous_nonnull(second, op, "second", execution.device());
    common::operand::dtype(out, DType::BF16, op, "out");
    common::operand::contiguous_nonnull(out, op, "out", execution.device());
    const std::int32_t rows   = first.ne[0];
    const std::int32_t tokens = first.ne[1];
    if (rows <= 0) { throw std::invalid_argument("concat_bf16_features: D must be positive"); }
    if (tokens <= 0) { throw std::invalid_argument("concat_bf16_features: T must be positive"); }
    common::operand::shape(first, {rows, tokens, 1, 1}, op, "first");
    common::operand::shape(second, {rows, tokens, 1, 1}, op, "second");
    common::operand::shape(out, {2 * rows, tokens, 1, 1}, op, "out");
    const auto out_r = common::operand::range(out, op);
    common::operand::disjoint(out_r, common::operand::range(first, op), op);
    common::operand::disjoint(out_r, common::operand::range(second, op), op);

    auto& q                     = sycl_detail::queue_from(execution);
    constexpr std::size_t kWg   = 256;
    constexpr std::int64_t kMax = 16384;

    if ((rows % 8) == 0 && common::operand::aligned(first.data, 16) &&
        common::operand::aligned(second.data, 16) && common::operand::aligned(out.data, 16)) {
        const std::int32_t vecs  = rows / 8;
        const std::int64_t total = static_cast<std::int64_t>(vecs) * tokens;
        const std::size_t groups = static_cast<std::size_t>(std::min<std::int64_t>(
            kMax, std::max<std::int64_t>(1, common::div_up(total, static_cast<std::int64_t>(kWg)))));
        const auto* f_u4 = static_cast<const sycl::uint4*>(first.data);
        const auto* s_u4 = static_cast<const sycl::uint4*>(second.data);
        auto* o_u4       = static_cast<sycl::uint4*>(out.data);
        q.parallel_for(
            sycl::nd_range<1>(groups * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
                const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
                for (std::int64_t idx = start; idx < total; idx += stride) {
                    const std::int64_t tok  = idx / vecs;
                    const std::int32_t v    = static_cast<std::int32_t>(idx - tok * vecs);
                    const std::int64_t obas = tok * (2 * static_cast<std::int64_t>(vecs));
                    o_u4[obas + v]          = f_u4[idx];
                    o_u4[obas + vecs + v]   = s_u4[idx];
                }
            });
        return;
    }

    const std::int64_t total = static_cast<std::int64_t>(rows) * tokens;
    const std::size_t groups = static_cast<std::size_t>(std::min<std::int64_t>(
        kMax, std::max<std::int64_t>(1, common::div_up(total, static_cast<std::int64_t>(kWg)))));
    const auto* f_u16 = static_cast<const std::uint16_t*>(first.data);
    const auto* s_u16 = static_cast<const std::uint16_t*>(second.data);
    auto* o_u16       = static_cast<std::uint16_t*>(out.data);
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
            const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
            for (std::int64_t idx = start; idx < total; idx += stride) {
                const std::int64_t tok  = idx / rows;
                const std::int32_t r    = static_cast<std::int32_t>(idx - tok * rows);
                const std::int64_t obas = tok * (2 * static_cast<std::int64_t>(rows));
                o_u16[obas + r]         = f_u16[idx];
                o_u16[obas + rows + r]  = s_u16[idx];
            }
        });
}

void split_bf16_features(const Tensor& source, Tensor& first, Tensor& second, Tensor& third,
                         Tensor& fourth, CudaExecutionView execution) {
    constexpr const char* op = "split_bf16_features";
    common::operand::dtype(source, DType::BF16, op, "source");
    common::operand::contiguous_nonnull(source, op, "source", execution.device());
    common::operand::dtype(first, DType::BF16, op, "first");
    common::operand::contiguous_nonnull(first, op, "first", execution.device());
    common::operand::dtype(second, DType::BF16, op, "second");
    common::operand::contiguous_nonnull(second, op, "second", execution.device());
    common::operand::dtype(third, DType::BF16, op, "third");
    common::operand::contiguous_nonnull(third, op, "third", execution.device());
    common::operand::dtype(fourth, DType::BF16, op, "fourth");
    common::operand::contiguous_nonnull(fourth, op, "fourth", execution.device());
    const std::int32_t tokens = source.ne[1];
    if (tokens <= 0) { throw std::invalid_argument("split_bf16_features: T must be positive"); }
    common::operand::shape(source, {kSplitRows, tokens, 1, 1}, op, "source");
    if (first.ne[0] != 256 || first.ne[1] != 24 || first.ne[2] != tokens || first.ne[3] != 1) {
        throw std::invalid_argument("split_bf16_features: invalid shape for first");
    }
    if (second.ne[0] != 256 || second.ne[1] != 4 || second.ne[2] != tokens || second.ne[3] != 1) {
        throw std::invalid_argument("split_bf16_features: invalid shape for second");
    }
    if (third.ne[0] != 256 || third.ne[1] != 24 || third.ne[2] != tokens || third.ne[3] != 1) {
        throw std::invalid_argument("split_bf16_features: invalid shape for third");
    }
    if (fourth.ne[0] != 256 || fourth.ne[1] != 4 || fourth.ne[2] != tokens || fourth.ne[3] != 1) {
        throw std::invalid_argument("split_bf16_features: invalid shape for fourth");
    }

    auto& q                     = sycl_detail::queue_from(execution);
    constexpr std::size_t kWg   = 256;
    constexpr std::int64_t kMax = 16384;
    const bool aligned16 =
        common::operand::aligned(source.data, 16) && common::operand::aligned(first.data, 16) &&
        common::operand::aligned(second.data, 16) && common::operand::aligned(third.data, 16) &&
        common::operand::aligned(fourth.data, 16);

    if (aligned16) {
        constexpr std::int32_t kSplitV  = kSplitRows / 8;  // 1792
        constexpr std::int32_t kWideV   = kWideRows / 8;   // 768
        constexpr std::int32_t kNarrowV = kNarrowRows / 8; // 128
        const std::int64_t total        = static_cast<std::int64_t>(kSplitV) * tokens;
        const std::size_t groups        = static_cast<std::size_t>(std::min<std::int64_t>(
            kMax, std::max<std::int64_t>(1, common::div_up(total, static_cast<std::int64_t>(kWg)))));
        const auto* src_u4 = static_cast<const sycl::uint4*>(source.data);
        auto* f_u4         = static_cast<sycl::uint4*>(first.data);
        auto* s_u4         = static_cast<sycl::uint4*>(second.data);
        auto* t_u4         = static_cast<sycl::uint4*>(third.data);
        auto* q_u4         = static_cast<sycl::uint4*>(fourth.data);
        q.parallel_for(
            sycl::nd_range<1>(groups * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
                const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
                for (std::int64_t idx = start; idx < total; idx += stride) {
                    const std::int64_t tok  = idx / kSplitV;
                    const std::int32_t v    = static_cast<std::int32_t>(idx - tok * kSplitV);
                    const sycl::uint4 value = src_u4[idx];
                    if (v < kWideV) {
                        f_u4[tok * kWideV + v] = value;
                    } else if (v < kWideV + kNarrowV) {
                        s_u4[tok * kNarrowV + (v - kWideV)] = value;
                    } else if (v < kWideV + kNarrowV + kWideV) {
                        t_u4[tok * kWideV + (v - kWideV - kNarrowV)] = value;
                    } else {
                        q_u4[tok * kNarrowV + (v - kWideV - kNarrowV - kWideV)] = value;
                    }
                }
            });
        return;
    }

    const std::int64_t total = static_cast<std::int64_t>(kSplitRows) * tokens;
    const std::size_t groups = static_cast<std::size_t>(std::min<std::int64_t>(
        kMax, std::max<std::int64_t>(1, common::div_up(total, static_cast<std::int64_t>(kWg)))));
    const auto* src_u16 = static_cast<const std::uint16_t*>(source.data);
    auto* f_u16         = static_cast<std::uint16_t*>(first.data);
    auto* s_u16         = static_cast<std::uint16_t*>(second.data);
    auto* t_u16         = static_cast<std::uint16_t*>(third.data);
    auto* q_u16         = static_cast<std::uint16_t*>(fourth.data);
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
            const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
            for (std::int64_t idx = start; idx < total; idx += stride) {
                const std::int64_t tok     = idx / kSplitRows;
                const std::int32_t row     = static_cast<std::int32_t>(idx - tok * kSplitRows);
                const std::uint16_t value  = src_u16[idx];
                if (row < kWideRows) {
                    f_u16[tok * kWideRows + row] = value;
                } else if (row < kWideRows + kNarrowRows) {
                    s_u16[tok * kNarrowRows + (row - kWideRows)] = value;
                } else if (row < kWideRows + kNarrowRows + kWideRows) {
                    t_u16[tok * kWideRows + (row - kWideRows - kNarrowRows)] = value;
                } else {
                    q_u16[tok * kNarrowRows + (row - kWideRows - kNarrowRows - kWideRows)] = value;
                }
            }
        });
}

} // namespace ninfer::ops
