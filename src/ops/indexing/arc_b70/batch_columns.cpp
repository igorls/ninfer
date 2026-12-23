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
void launch_scatter_columns(const Word* source, const std::int32_t* columns,
                            const std::int64_t* offsets, Word* destination, std::int32_t features,
                            std::int32_t tokens, std::int32_t batch, sycl::queue& q) {
    constexpr std::size_t kWg = 256;
    const std::int32_t tiles  = std::min<std::int32_t>(
        32, std::max<std::int32_t>(1, common::div_up(features, static_cast<std::int32_t>(kWg))));
    q.parallel_for(
        sycl::nd_range<2>(
            {static_cast<std::size_t>(batch), static_cast<std::size_t>(tiles) * kWg}, {1, kWg}),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int32_t row = static_cast<std::int32_t>(item.get_group(0));
            const std::int32_t col = columns[row];
            if (col < 0) { return; }
            const std::int64_t dst_base =
                offsets[row] / static_cast<std::int64_t>(sizeof(Word));
            const std::int64_t src_base =
                (static_cast<std::int64_t>(row) * tokens + col) * features;
            const std::int32_t start  = static_cast<std::int32_t>(item.get_global_id(1));
            const std::int32_t stride = static_cast<std::int32_t>(item.get_global_range(1));
            for (std::int32_t d = start; d < features; d += stride) {
                destination[dst_base + d] = source[src_base + d];
            }
        });
}

template <class Word>
void launch_scatter_ragged_last(const Word* source, const std::int32_t* cu_seqlens,
                                const std::int64_t* offsets, Word* destination,
                                std::int32_t features, std::int32_t segments, sycl::queue& q) {
    constexpr std::size_t kWg = 256;
    const std::int32_t tiles  = std::min<std::int32_t>(
        32, std::max<std::int32_t>(1, common::div_up(features, static_cast<std::int32_t>(kWg))));
    q.parallel_for(
        sycl::nd_range<2>(
            {static_cast<std::size_t>(segments), static_cast<std::size_t>(tiles) * kWg}, {1, kWg}),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int32_t seg = static_cast<std::int32_t>(item.get_group(0));
            const std::int32_t col = cu_seqlens[seg + 1] - 1;
            const std::int64_t dst_base =
                offsets[seg] / static_cast<std::int64_t>(sizeof(Word));
            const std::int64_t src_base = static_cast<std::int64_t>(col) * features;
            const std::int32_t start    = static_cast<std::int32_t>(item.get_global_id(1));
            const std::int32_t stride   = static_cast<std::int32_t>(item.get_global_range(1));
            for (std::int32_t d = start; d < features; d += stride) {
                destination[dst_base + d] = source[src_base + d];
            }
        });
}

} // namespace

void gather_bf16_batch_columns(const Tensor& source, const Tensor& selectors, Tensor& out,
                               CudaExecutionView execution) {
    constexpr const char* op = "gather_bf16_batch_columns";
    common::operand::dtype(source, DType::BF16, op, "source");
    common::operand::contiguous_nonnull(source, op, "source", execution.device());
    if (source.ne[0] <= 0 || source.ne[1] <= 0 || source.ne[2] <= 0 || source.ne[3] != 1) {
        throw std::invalid_argument("gather_bf16_batch_columns: invalid source shape");
    }
    common::operand::tensor(selectors, DType::I32, {source.ne[2]}, 1, op, "selectors",
                            execution.device());
    common::operand::dtype(out, DType::BF16, op, "out");
    common::operand::contiguous_nonnull(out, op, "out", execution.device());
    if (out.ne[0] != source.ne[0] || out.ne[1] != source.ne[2] || out.ne[2] != 1 ||
        out.ne[3] != 1) {
        throw std::invalid_argument("gather_bf16_batch_columns: invalid output shape");
    }

    auto& q                   = sycl_detail::queue_from(execution);
    const std::int32_t rows   = source.ne[0];
    const std::int32_t cols   = source.ne[1];
    const std::int32_t batch  = source.ne[2];
    const auto* sel_ptr       = static_cast<const std::int32_t*>(selectors.data);
    constexpr std::size_t kWg = 256;

    if ((rows % 8) == 0 && common::operand::aligned(source.data, 16) &&
        common::operand::aligned(out.data, 16)) {
        const std::int32_t vecs  = rows / 8;
        const std::int32_t tiles = std::max<std::int32_t>(
            1, common::div_up(vecs, static_cast<std::int32_t>(kWg)));
        const auto* src_u4 = static_cast<const sycl::uint4*>(source.data);
        auto* out_u4       = static_cast<sycl::uint4*>(out.data);
        q.parallel_for(
            sycl::nd_range<2>({static_cast<std::size_t>(batch),
                               static_cast<std::size_t>(tiles) * kWg},
                              {1, kWg}),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int32_t b = static_cast<std::int32_t>(item.get_group(0));
                const std::int32_t v = static_cast<std::int32_t>(item.get_global_id(1));
                if (v >= vecs) { return; }
                const std::int32_t col = sel_ptr[b];
                if (col < 0 || col >= cols) { return; }
                out_u4[static_cast<std::int64_t>(b) * vecs + v] =
                    src_u4[(static_cast<std::int64_t>(b) * cols + col) * vecs + v];
            });
        return;
    }

    const std::int32_t tiles =
        std::max<std::int32_t>(1, common::div_up(rows, static_cast<std::int32_t>(kWg)));
    const auto* src_u16 = static_cast<const std::uint16_t*>(source.data);
    auto* out_u16       = static_cast<std::uint16_t*>(out.data);
    q.parallel_for(
        sycl::nd_range<2>(
            {static_cast<std::size_t>(batch), static_cast<std::size_t>(tiles) * kWg}, {1, kWg}),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int32_t b = static_cast<std::int32_t>(item.get_group(0));
            const std::int32_t r = static_cast<std::int32_t>(item.get_global_id(1));
            if (r >= rows) { return; }
            const std::int32_t col = sel_ptr[b];
            if (col < 0 || col >= cols) { return; }
            out_u16[static_cast<std::int64_t>(b) * rows + r] =
                src_u16[(static_cast<std::int64_t>(b) * cols + col) * rows + r];
        });
}

void remap_ids_inplace(Tensor& ids, const std::int32_t* id_map, std::int32_t n,
                       CudaExecutionView execution) {
    constexpr const char* op = "remap_ids_inplace";
    common::operand::dtype(ids, DType::I32, op, "ids");
    common::operand::contiguous_nonnull(ids, op, "ids", execution.device());
    if (ids.ne[0] <= 0 || ids.ne[1] != 1 || ids.ne[2] != 1 || ids.ne[3] != 1) {
        throw std::invalid_argument("remap_ids_inplace: ids must be a non-empty vector");
    }
    if (id_map == nullptr || n <= 0) {
        throw std::invalid_argument("remap_ids_inplace: id_map must be non-null and n>0");
    }

    auto& q                   = sycl_detail::queue_from(execution);
    const std::int32_t count  = ids.ne[0];
    constexpr std::size_t kWg = 256;
    const std::size_t groups =
        static_cast<std::size_t>(std::max<std::int32_t>(1, common::div_up(count, 256)));
    auto* id_ptr = static_cast<std::int32_t*>(ids.data);
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int32_t i = static_cast<std::int32_t>(item.get_global_id(0));
            if (i >= count) { return; }
            const std::int32_t idx = id_ptr[i];
            if (idx >= 0 && idx < n) { id_ptr[i] = id_map[idx]; }
        });
}

void scatter_batch_columns(const Tensor& source, const Tensor& columns,
                           const StateFieldView& destination, CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "scatter_batch_columns";
    const int d = source.ne[0], t = source.ne[1], b = source.ne[2];
    if (d <= 0 || t <= 0 || b < 1 || (source.dtype != DType::BF16 && source.dtype != DType::I32)) {
        throw std::invalid_argument("scatter_batch_columns: invalid shape or type");
    }
    const auto bytes = dtype_size(source.dtype);
    operand::tensor(source, source.dtype, {d, t, b}, bytes, op, "source", execution.device());
    operand::tensor(columns, DType::I32, {b}, 4, op, "columns", execution.device());
    operand::state_field(destination, source.dtype, {d}, bytes, op, "destination",
                         execution.device());
    operand::tensor(destination.records.byte_offsets, DType::I64, {b}, 8, op, "offsets",
                    execution.device());
    if (destination.field.layers != 1) {
        throw std::invalid_argument("scatter_batch_columns: expected a single-layer field");
    }

    auto& q             = sycl_detail::queue_from(execution);
    const auto* col_ptr = static_cast<const std::int32_t*>(columns.data);
    const auto* off_ptr = static_cast<const std::int64_t*>(destination.records.byte_offsets.data);
    auto* dst_base      = operand::state_field_base<std::byte>(destination);
    const std::size_t row_bytes = static_cast<std::size_t>(d) * bytes;

    if ((row_bytes % 16) == 0 && operand::aligned(source.data, 16) &&
        operand::aligned(dst_base, 16)) {
        launch_scatter_columns<sycl::uint4>(
            static_cast<const sycl::uint4*>(source.data), col_ptr, off_ptr,
            reinterpret_cast<sycl::uint4*>(dst_base), static_cast<std::int32_t>(row_bytes / 16), t,
            b, q);
    } else if (source.dtype == DType::BF16) {
        launch_scatter_columns<std::uint16_t>(
            static_cast<const std::uint16_t*>(source.data), col_ptr, off_ptr,
            reinterpret_cast<std::uint16_t*>(dst_base), d, t, b, q);
    } else {
        launch_scatter_columns<std::uint32_t>(
            static_cast<const std::uint32_t*>(source.data), col_ptr, off_ptr,
            reinterpret_cast<std::uint32_t*>(dst_base), d, t, b, q);
    }
}

void scatter_ragged_last_columns(const Tensor& source, const RaggedSequenceView& ragged,
                                 const StateFieldView& destination, CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "scatter_ragged_last_columns";
    const auto device        = execution.device();
    operand::ragged_sequence(ragged, op, device);
    const int d = source.ne[0], n = ragged.total_tokens(), s = ragged.num_seqs();
    if (d <= 0 || (source.dtype != DType::BF16 && source.dtype != DType::I32)) {
        throw std::invalid_argument("scatter_ragged_last_columns: invalid shape or type");
    }
    const auto bytes = dtype_size(source.dtype);
    operand::tensor(source, source.dtype, {d, n}, bytes, op, "source", device);
    operand::state_field(destination, source.dtype, {d}, bytes, op, "destination", device);
    operand::tensor(destination.records.byte_offsets, DType::I64, {s}, 8, op, "offsets", device);
    if (destination.field.layers != 1) {
        throw std::invalid_argument("scatter_ragged_last_columns: expected a single-layer field");
    }
    const auto storage =
        operand::range(destination.records.storage.data, destination.records.storage.bytes, op);
    for (const auto input : {operand::range(source, op), operand::range(ragged.cu_seqlens, op),
                             operand::range(ragged.seq_lengths, op),
                             operand::range(ragged.token_to_seq, op),
                             operand::range(destination.records.byte_offsets, op)}) {
        operand::disjoint(storage, input, op);
    }

    auto& q             = sycl_detail::queue_from(execution);
    const auto* cu_ptr  = static_cast<const std::int32_t*>(ragged.cu_seqlens.data);
    const auto* off_ptr = static_cast<const std::int64_t*>(destination.records.byte_offsets.data);
    auto* dst_base      = operand::state_field_base<std::byte>(destination);
    const std::size_t row_bytes = static_cast<std::size_t>(d) * bytes;

    if ((row_bytes % 16) == 0 && operand::aligned(source.data, 16) &&
        operand::aligned(dst_base, 16)) {
        launch_scatter_ragged_last<sycl::uint4>(
            static_cast<const sycl::uint4*>(source.data), cu_ptr, off_ptr,
            reinterpret_cast<sycl::uint4*>(dst_base), static_cast<std::int32_t>(row_bytes / 16), s,
            q);
    } else if (source.dtype == DType::BF16) {
        launch_scatter_ragged_last<std::uint16_t>(
            static_cast<const std::uint16_t*>(source.data), cu_ptr, off_ptr,
            reinterpret_cast<std::uint16_t*>(dst_base), d, s, q);
    } else {
        launch_scatter_ragged_last<std::uint32_t>(
            static_cast<const std::uint32_t*>(source.data), cu_ptr, off_ptr,
            reinterpret_cast<std::uint32_t*>(dst_base), d, s, q);
    }
}

} // namespace ninfer::ops
