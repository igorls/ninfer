#include "ninfer/ops/indexing.h"

#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/math.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops {
namespace {

template <class Unit, class Index, bool Masked>
void launch_scatter_impl(const Unit* source, const Index* indices, Unit* destination,
                         std::int32_t columns, std::int32_t units, std::int64_t source_stride,
                         std::int64_t destination_stride, const std::int32_t* live,
                         sycl::queue& q) {
    constexpr std::size_t kWg = sizeof(Unit) == 16 ? 128 : 256;
    const std::int32_t tiles  = std::min<std::int32_t>(
        8, std::max<std::int32_t>(1, common::div_up(units, static_cast<std::int32_t>(kWg))));
    const std::size_t groups =
        static_cast<std::size_t>(columns) * static_cast<std::size_t>(tiles);

    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int32_t g      = static_cast<std::int32_t>(item.get_group(0));
            const std::int32_t column = g / tiles;
            const std::int32_t tile   = g - column * tiles;
            if constexpr (Masked) {
                if (!live[column]) { return; }
            }
            const std::int64_t src_base = static_cast<std::int64_t>(column) * source_stride;
            std::int64_t dst_base;
            if constexpr (std::is_same_v<Index, std::int64_t>) {
                dst_base = indices[column] / static_cast<std::int64_t>(sizeof(Unit));
            } else {
                dst_base = static_cast<std::int64_t>(indices[column]) * destination_stride;
            }
            const std::int32_t tid    = static_cast<std::int32_t>(item.get_local_id(0));
            const std::int32_t stride = tiles * static_cast<std::int32_t>(kWg);
            for (std::int32_t u = tile * static_cast<std::int32_t>(kWg) + tid; u < units;
                 u += stride) {
                destination[dst_base + u] = source[src_base + u];
            }
        });
}

} // namespace

void scatter(const Tensor& src, const Tensor& indices, Tensor& dst, CudaExecutionView execution) {
    if (src.dtype != DType::BF16 || dst.dtype != DType::BF16 || indices.dtype != DType::I32) {
        throw std::invalid_argument("scatter: src/dst must be BF16 and indices must be I32");
    }
    if (src.ne[2] != 1 || src.ne[3] != 1 || dst.ne[2] != 1 || dst.ne[3] != 1 ||
        indices.ne[1] != 1 || indices.ne[2] != 1 || indices.ne[3] != 1 || src.ne[0] != dst.ne[0] ||
        indices.ne[0] != src.ne[1]) {
        throw std::invalid_argument("scatter: expected src [D,V], indices [V], dst [D,T]");
    }
    if (src.ne[0] < 0 || src.ne[1] < 0 || dst.ne[1] < 0) {
        throw std::invalid_argument("scatter: negative dimension");
    }
    if (src.ne[0] == 0 || src.ne[1] == 0) { return; }
    if (src.device != execution.device() || indices.device != execution.device() ||
        dst.device != execution.device()) {
        throw std::invalid_argument("scatter: operands must belong to the execution device");
    }
    common::operand::slotted_tensor(src, DType::BF16, {src.ne[0], src.ne[1]}, 1, 2, "scatter",
                                    "source", execution.device());
    common::operand::slotted_tensor(dst, DType::BF16, {dst.ne[0], dst.ne[1]}, 1, 2, "scatter",
                                    "destination", execution.device());
    common::operand::contiguous_nonnull(indices, "scatter", "indices", execution.device());
    if (src.data == nullptr || indices.data == nullptr || dst.data == nullptr) {
        throw std::invalid_argument("scatter: tensor data must be non-null");
    }
    const auto destination = common::operand::blocks(dst, "scatter");
    if (common::operand::overlaps(destination, common::operand::blocks(src, "scatter")) ||
        common::operand::overlaps(destination, common::operand::range(indices, "scatter"))) {
        throw std::invalid_argument("scatter: destination overlaps an input");
    }

    auto& q           = sycl_detail::queue_from(execution);
    const auto* map   = static_cast<const std::int32_t*>(indices.data);
    const int d       = src.ne[0];
    const int columns = src.ne[1];
    if ((d % 8) == 0 && common::operand::aligned(src.data, 16) &&
        common::operand::aligned(dst.data, 16) && (src.nb[1] % 16) == 0 &&
        (dst.nb[1] % 16) == 0) {
        launch_scatter_impl<sycl::uint4, std::int32_t, false>(
            static_cast<const sycl::uint4*>(src.data), map, static_cast<sycl::uint4*>(dst.data),
            columns, d / 8, src.nb[1] / 16, dst.nb[1] / 16, nullptr, q);
    } else if ((d % 2) == 0 && common::operand::aligned(src.data, 4) &&
               common::operand::aligned(dst.data, 4) && (src.nb[1] % 4) == 0 &&
               (dst.nb[1] % 4) == 0) {
        launch_scatter_impl<std::uint32_t, std::int32_t, false>(
            static_cast<const std::uint32_t*>(src.data), map,
            static_cast<std::uint32_t*>(dst.data), columns, d / 2, src.nb[1] / 4, dst.nb[1] / 4,
            nullptr, q);
    } else {
        launch_scatter_impl<std::uint16_t, std::int32_t, false>(
            static_cast<const std::uint16_t*>(src.data), map,
            static_cast<std::uint16_t*>(dst.data), columns, d, src.nb[1] / 2, dst.nb[1] / 2,
            nullptr, q);
    }
}

void scatter(const Tensor& source, const StateFieldView& destination, const Tensor& live_rows,
             CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "scatter";
    const int d = source.ne[0], batch = source.ne[1];
    if (d <= 0 || batch <= 0 || destination.field.layers != 1) {
        throw std::invalid_argument("scatter: invalid record geometry");
    }
    operand::slotted_tensor(source, DType::BF16, {d, batch}, 1, 2, op, "source",
                            execution.device());
    operand::state_field(destination, DType::BF16, {d}, 2, op, "destination", execution.device());
    operand::tensor(destination.records.byte_offsets, DType::I64, {batch}, 8, op, "offsets",
                    execution.device());
    if (live_rows.data) {
        operand::tensor(live_rows, DType::I32, {batch}, 4, op, "live rows", execution.device());
    }

    const auto* offsets = static_cast<const std::int64_t*>(destination.records.byte_offsets.data);
    const auto* live    = static_cast<const std::int32_t*>(live_rows.data);
    auto* target        = operand::state_field_base<std::byte>(destination);
    auto& q             = sycl_detail::queue_from(execution);

    const auto dispatch = [&]<bool Masked>() {
        if ((d % 8) == 0 && operand::aligned(source.data, 16) && operand::aligned(target, 16) &&
            (source.nb[1] % 16) == 0) {
            launch_scatter_impl<sycl::uint4, std::int64_t, Masked>(
                static_cast<const sycl::uint4*>(source.data), offsets,
                reinterpret_cast<sycl::uint4*>(target), batch, d / 8, source.nb[1] / 16, 0, live, q);
        } else if ((d % 2) == 0 && operand::aligned(source.data, 4) &&
                   operand::aligned(target, 4) && (source.nb[1] % 4) == 0) {
            launch_scatter_impl<std::uint32_t, std::int64_t, Masked>(
                static_cast<const std::uint32_t*>(source.data), offsets,
                reinterpret_cast<std::uint32_t*>(target), batch, d / 2, source.nb[1] / 4, 0, live,
                q);
        } else {
            launch_scatter_impl<std::uint16_t, std::int64_t, Masked>(
                static_cast<const std::uint16_t*>(source.data), offsets,
                reinterpret_cast<std::uint16_t*>(target), batch, d, source.nb[1] / 2, 0, live, q);
        }
    };
    if (live) {
        dispatch.template operator()<true>();
    } else {
        dispatch.template operator()<false>();
    }
}

void scatter_bf16_batch(const Tensor& source, const Tensor& lanes, const Tensor& valid_columns,
                        Tensor& destination, CudaExecutionView execution) {
    if (source.device != execution.device() || lanes.device != execution.device() ||
        valid_columns.device != execution.device() || destination.device != execution.device()) {
        throw std::invalid_argument(
            "scatter_bf16_batch: operands must belong to the execution device");
    }
    const std::int32_t width = source.ne[1];
    const std::int32_t batch = source.ne[2];
    if (source.dtype != DType::BF16 || destination.dtype != DType::BF16 ||
        lanes.dtype != DType::I32 || valid_columns.dtype != DType::I32 || source.ne[0] <= 0 ||
        (source.ne[0] % 8) != 0 || width <= 0 || batch <= 0 || source.ne[3] != 1 ||
        destination.ne[0] != source.ne[0] || destination.ne[1] != width || destination.ne[2] <= 0 ||
        destination.ne[3] != 1 || lanes.ne[0] != batch || valid_columns.ne[0] != batch ||
        lanes.ne[1] != 1 || valid_columns.ne[1] != 1 || lanes.ne[2] != 1 ||
        valid_columns.ne[2] != 1 || lanes.ne[3] != 1 || valid_columns.ne[3] != 1) {
        throw std::invalid_argument("scatter_bf16_batch: invalid [D,W,B] to [D,W,C] geometry");
    }
    if (!source.is_contiguous() || !lanes.is_contiguous() || !valid_columns.is_contiguous() ||
        source.data == nullptr || lanes.data == nullptr || valid_columns.data == nullptr ||
        destination.data == nullptr || destination.nb[0] != 2 ||
        (destination.nb[1] % 16) != 0 || (destination.nb[2] % 16) != 0 ||
        !common::operand::aligned(source.data, 16) ||
        !common::operand::aligned(destination.data, 16)) {
        throw std::invalid_argument(
            "scatter_bf16_batch: tensors must have aligned dense-column storage");
    }

    auto& q                     = sycl_detail::queue_from(execution);
    constexpr std::size_t kWg   = 128;
    const std::int32_t vecs     = source.ne[0] / 8;
    const std::int32_t f_tiles  = std::min<std::int32_t>(
        64, std::max<std::int32_t>(1, common::div_up(vecs, static_cast<std::int32_t>(kWg))));
    const std::int64_t dst_col_stride  = destination.nb[1] / 16;
    const std::int64_t dst_lane_stride = destination.nb[2] / 16;
    const auto* src_u4                 = static_cast<const sycl::uint4*>(source.data);
    const auto* lanes_ptr              = static_cast<const std::int32_t*>(lanes.data);
    const auto* valid_ptr              = static_cast<const std::int32_t*>(valid_columns.data);
    auto* dst_u4                       = static_cast<sycl::uint4*>(destination.data);

    q.parallel_for(
        sycl::nd_range<3>({static_cast<std::size_t>(batch), static_cast<std::size_t>(width),
                           static_cast<std::size_t>(f_tiles) * kWg},
                          {1, 1, kWg}),
        [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int32_t b   = static_cast<std::int32_t>(item.get_group(0));
            const std::int32_t col = static_cast<std::int32_t>(item.get_group(1));
            if (col >= valid_ptr[b]) { return; }

            const std::int64_t src_base =
                (static_cast<std::int64_t>(b) * width + col) * vecs;
            const std::int64_t dst_base =
                static_cast<std::int64_t>(lanes_ptr[b]) * dst_lane_stride +
                static_cast<std::int64_t>(col) * dst_col_stride;
            const std::int32_t tile   = static_cast<std::int32_t>(item.get_group(2));
            const std::int32_t tid    = static_cast<std::int32_t>(item.get_local_id(2));
            const std::int32_t stride = f_tiles * static_cast<std::int32_t>(kWg);
            for (std::int32_t v = tile * static_cast<std::int32_t>(kWg) + tid; v < vecs;
                 v += stride) {
                dst_u4[dst_base + v] = src_u4[src_base + v];
            }
        });
}

void extract_bf16_features(const Tensor& source, std::int32_t feature_offset, Tensor& destination,
                           CudaExecutionView execution) {
    if (source.device != execution.device() || destination.device != execution.device()) {
        throw std::invalid_argument(
            "extract_bf16_features: operands must belong to the execution device");
    }
    if (source.dtype != DType::BF16 || destination.dtype != DType::BF16) {
        throw std::invalid_argument("extract_bf16_features: tensors must be BF16");
    }
    if (source.ne[0] <= 0 || source.ne[1] <= 0 || destination.ne[0] <= 0 ||
        destination.ne[1] != source.ne[1] || source.ne[2] != 1 || source.ne[3] != 1 ||
        destination.ne[2] != 1 || destination.ne[3] != 1 || feature_offset < 0 ||
        feature_offset > source.ne[0] - destination.ne[0]) {
        throw std::invalid_argument("extract_bf16_features: invalid rank-2 slice geometry");
    }
    if (!source.is_contiguous() || !destination.is_contiguous() || source.data == nullptr ||
        destination.data == nullptr) {
        throw std::invalid_argument(
            "extract_bf16_features: tensors must be contiguous and non-null");
    }
    if (source.data == destination.data) {
        throw std::invalid_argument("extract_bf16_features: source and destination must not alias");
    }
    common::operand::disjoint(common::operand::range(source, "extract_bf16_features"),
                              common::operand::range(destination, "extract_bf16_features"),
                              "extract_bf16_features");

    auto& q                     = sycl_detail::queue_from(execution);
    const std::int32_t src_d    = source.ne[0];
    const std::int32_t dst_d    = destination.ne[0];
    const std::int32_t tokens   = destination.ne[1];
    constexpr std::size_t kWg   = 256;
    constexpr std::int64_t kMax = 16384;

    if ((src_d % 8) == 0 && (dst_d % 8) == 0 && (feature_offset % 8) == 0 &&
        common::operand::aligned(source.data, 16) &&
        common::operand::aligned(destination.data, 16)) {
        const std::int32_t src_v  = src_d / 8;
        const std::int32_t dst_v  = dst_d / 8;
        const std::int32_t off_v  = feature_offset / 8;
        const std::int64_t total  = static_cast<std::int64_t>(dst_v) * tokens;
        const std::size_t groups  = static_cast<std::size_t>(std::min<std::int64_t>(
            kMax, std::max<std::int64_t>(1, common::div_up(total, static_cast<std::int64_t>(kWg)))));
        const auto* src_u4 = static_cast<const sycl::uint4*>(source.data);
        auto* dst_u4       = static_cast<sycl::uint4*>(destination.data);
        q.parallel_for(
            sycl::nd_range<1>(groups * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
                const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
                for (std::int64_t idx = start; idx < total; idx += stride) {
                    const std::int64_t tok = idx / dst_v;
                    const std::int32_t v   = static_cast<std::int32_t>(idx - tok * dst_v);
                    dst_u4[idx]            = src_u4[tok * src_v + off_v + v];
                }
            });
        return;
    }

    const std::int64_t total = static_cast<std::int64_t>(dst_d) * tokens;
    const std::size_t groups = static_cast<std::size_t>(std::min<std::int64_t>(
        kMax, std::max<std::int64_t>(1, common::div_up(total, static_cast<std::int64_t>(kWg)))));
    const auto* src_u16 = static_cast<const std::uint16_t*>(source.data);
    auto* dst_u16       = static_cast<std::uint16_t*>(destination.data);
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int64_t start  = static_cast<std::int64_t>(item.get_global_id(0));
            const std::int64_t stride = static_cast<std::int64_t>(item.get_global_range(0));
            for (std::int64_t idx = start; idx < total; idx += stride) {
                const std::int64_t tok = idx / dst_d;
                const std::int32_t d   = static_cast<std::int32_t>(idx - tok * dst_d);
                dst_u16[idx]           = src_u16[tok * src_d + feature_offset + d];
            }
        });
}

} // namespace ninfer::ops
