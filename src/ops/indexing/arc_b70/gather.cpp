#include "ninfer/ops/indexing.h"

#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/math.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

template <class Word>
void launch_gather_rows(const Word* source, const std::int32_t* rows, Word* out,
                        std::int64_t elements, std::int32_t batch, sycl::queue& q) {
    constexpr std::size_t kWg = 256;
    const std::int64_t tiles  = std::min<std::int64_t>(
        32, std::max<std::int64_t>(1, common::div_up(elements, static_cast<std::int64_t>(kWg))));
    q.parallel_for(
        sycl::nd_range<2>({static_cast<std::size_t>(batch), static_cast<std::size_t>(tiles) * kWg},
                          {1, kWg}),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int32_t b      = static_cast<std::int32_t>(item.get_group(0));
            const std::int32_t row    = rows[b];
            const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(1));
            const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(1));
            const std::int64_t dst_b  = static_cast<std::int64_t>(b) * elements;
            const std::int64_t src_b  = row >= 0 ? static_cast<std::int64_t>(row) * elements : 0;
            for (std::int64_t i = start; i < elements; i += stride) {
                out[dst_b + i] = row < 0 ? Word{} : source[src_b + i];
            }
        });
}

} // namespace

void gather_batch_rows(const Tensor& source, const Tensor& rows, Tensor& out,
                       CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "gather_batch_rows";
    const int d = source.ne[0], t = source.ne[1], s = source.ne[2], b = out.ne[2];
    if (d <= 0 || t <= 0 || s <= 0 || b <= 0 ||
        (source.dtype != DType::BF16 && source.dtype != DType::I32 && source.dtype != DType::I64)) {
        throw std::invalid_argument("gather_batch_rows: invalid shape or type");
    }
    const auto bytes = dtype_size(source.dtype);
    operand::tensor(source, source.dtype, {d, t, s}, bytes, op, "source", execution.device());
    operand::tensor(rows, DType::I32, {b}, 4, op, "rows", execution.device());
    operand::tensor(out, source.dtype, {d, t, b}, bytes, op, "out", execution.device());
    operand::disjoint(operand::range(out, op), operand::range(source, op), op);
    operand::disjoint(operand::range(out, op), operand::range(rows, op), op);

    auto& q                    = sycl_detail::queue_from(execution);
    const std::int64_t elems   = static_cast<std::int64_t>(d) * t;
    const std::int64_t row_byt = elems * static_cast<std::int64_t>(bytes);
    const auto* rows_ptr       = static_cast<const std::int32_t*>(rows.data);

    if ((row_byt % 16) == 0 && operand::aligned(source.data, 16) && operand::aligned(out.data, 16)) {
        launch_gather_rows<sycl::uint4>(static_cast<const sycl::uint4*>(source.data), rows_ptr,
                                        static_cast<sycl::uint4*>(out.data), row_byt / 16, b, q);
    } else if (bytes == 2) {
        launch_gather_rows<std::uint16_t>(static_cast<const std::uint16_t*>(source.data), rows_ptr,
                                          static_cast<std::uint16_t*>(out.data), elems, b, q);
    } else if (bytes == 4) {
        launch_gather_rows<std::uint32_t>(static_cast<const std::uint32_t*>(source.data), rows_ptr,
                                          static_cast<std::uint32_t*>(out.data), elems, b, q);
    } else {
        launch_gather_rows<std::uint64_t>(static_cast<const std::uint64_t*>(source.data), rows_ptr,
                                          static_cast<std::uint64_t*>(out.data), elems, b, q);
    }
}

void gather(const ConstStateFieldView& source, const Tensor& active, Tensor& out,
            CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "gather_state_field";
    const int d = out.ne[0], b = out.ne[1];
    if (d <= 0 || b <= 0 || source.field.layers != 1) {
        throw std::invalid_argument("gather_state_field: invalid shape");
    }
    operand::tensor(out, DType::BF16, {d, b}, 2, op, "out", execution.device());
    operand::tensor(active, DType::I32, {b}, 4, op, "active", execution.device());
    operand::state_field(source, DType::BF16, {d}, 2, op, "source", execution.device());
    operand::tensor(source.records.byte_offsets, DType::I64, {b}, 8, op, "offsets",
                    execution.device());
    operand::disjoint(operand::range(out, op), operand::range(active, op), op);
    operand::disjoint(operand::range(out, op), operand::range(source.records.byte_offsets, op), op);

    auto& q             = sycl_detail::queue_from(execution);
    const auto* src_b   = operand::state_field_base<const std::uint8_t>(source);
    const auto* offsets = static_cast<const std::int64_t*>(source.records.byte_offsets.data);
    const auto* act_ptr = static_cast<const std::int32_t*>(active.data);

    if ((d % 8) == 0 && operand::aligned(src_b, 16) && operand::aligned(out.data, 16)) {
        const std::int32_t vecs   = d / 8;
        constexpr std::size_t kWg = 64; // 4 SG16s: divides Muse Glimmer vecs=832 (13x64) cleanly
        const std::int64_t full_t = common::div_up(static_cast<std::int64_t>(vecs),
                                                   static_cast<std::int64_t>(kWg));
        const std::int32_t tiles  = static_cast<std::int32_t>(
            (static_cast<std::int64_t>(b) * full_t <= 2048) ? full_t : 1);
        auto* out_u4 = static_cast<sycl::uint4*>(out.data);
        q.parallel_for(
            sycl::nd_range<2>({static_cast<std::size_t>(b), static_cast<std::size_t>(tiles) * kWg},
                              {1, kWg}),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int32_t row    = static_cast<std::int32_t>(item.get_group(0));
                const bool live           = act_ptr[row] > 0;
                const std::int64_t off    = live ? offsets[row] : 0;
                const std::int32_t start  = static_cast<std::int32_t>(item.get_global_id(1));
                const std::int32_t stride = static_cast<std::int32_t>(item.get_global_range(1));
                const std::int64_t dst_b  = static_cast<std::int64_t>(row) * vecs;
                if (!live) {
                    for (std::int32_t v = start; v < vecs; v += stride) {
                        out_u4[dst_b + v] = sycl::uint4(0u, 0u, 0u, 0u);
                    }
                    return;
                }
                if ((off & 15) == 0) {
                    const auto* s_u4 = reinterpret_cast<const sycl::uint4*>(src_b + off);
                    for (std::int32_t v = start; v < vecs; v += stride) {
                        out_u4[dst_b + v] = s_u4[v];
                    }
                } else {
                    const auto* s_u16 = reinterpret_cast<const std::uint16_t*>(src_b + off);
                    auto* d_u16       = reinterpret_cast<std::uint16_t*>(out_u4 + dst_b);
                    for (std::int32_t v = start; v < vecs; v += stride) {
#pragma unroll
                        for (int k = 0; k < 8; ++k) { d_u16[v * 8 + k] = s_u16[v * 8 + k]; }
                    }
                }
            });
        return;
    }

    constexpr std::size_t kWg = 256;
    const std::int32_t tiles  = std::min<std::int32_t>(
        32, std::max<std::int32_t>(1, common::div_up(d, static_cast<std::int32_t>(kWg))));
    auto* out_u16 = static_cast<std::uint16_t*>(out.data);
    q.parallel_for(
        sycl::nd_range<2>({static_cast<std::size_t>(b), static_cast<std::size_t>(tiles) * kWg},
                          {1, kWg}),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int32_t row    = static_cast<std::int32_t>(item.get_group(0));
            const bool live           = act_ptr[row] > 0;
            const auto* src_u16 =
                live ? reinterpret_cast<const std::uint16_t*>(src_b + offsets[row]) : nullptr;
            const std::int32_t start  = static_cast<std::int32_t>(item.get_global_id(1));
            const std::int32_t stride = static_cast<std::int32_t>(item.get_global_range(1));
            const std::int64_t dst_b  = static_cast<std::int64_t>(row) * d;
            for (std::int32_t i = start; i < d; i += stride) {
                out_u16[dst_b + i] = live ? src_u16[i] : std::uint16_t{0};
            }
        });
}

} // namespace ninfer::ops
