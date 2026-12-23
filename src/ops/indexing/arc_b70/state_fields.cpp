#include "ninfer/ops/indexing.h"

#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

namespace operand     = common::operand;
constexpr int kFields = 8;

struct FieldDesc {
    const char* source;
    char* destination;
    const std::int64_t* offsets;
    const std::int32_t* selectors;
    std::int64_t column_stride;
    std::int64_t row_stride;
    std::int32_t features;
    std::int32_t tiles;
    std::int32_t end;
    std::int32_t word_bytes;
};

struct FieldDescs {
    FieldDesc values[kFields];
};

template <class Word, bool Gather>
inline void assign_field(const FieldDesc& f, std::int32_t block, std::int32_t tid,
                         std::int32_t wg_size) noexcept {
    const std::int32_t row      = block / f.tiles;
    const std::int32_t tile     = block - row * f.tiles;
    const std::int32_t selected = f.selectors[row];
    if constexpr (!Gather) {
        if (selected < 0) { return; }
    }
    const bool live    = !Gather || selected > 0;
    const Word* source = nullptr;
    Word* destination  = nullptr;
    if constexpr (Gather) {
        if (live) { source = reinterpret_cast<const Word*>(f.source + f.offsets[row]); }
        destination = reinterpret_cast<Word*>(f.destination + row * f.row_stride);
    } else {
        source = reinterpret_cast<const Word*>(f.source + row * f.row_stride +
                                               selected * f.column_stride);
        destination = reinterpret_cast<Word*>(f.destination + f.offsets[row]);
    }
    const std::int32_t stride = f.tiles * wg_size;
    for (std::int32_t d = tile * wg_size + tid; d < f.features; d += stride) {
        destination[d] = live ? source[d] : Word{};
    }
}

template <class View>
void check_state(const View& state, DType dtype, int features, int batch, const Tensor& selector,
                 const char* op, CudaExecutionView execution) {
    if (features <= 0 || batch < 1 || state.field.layers != 1 ||
        (dtype != DType::BF16 && dtype != DType::I32)) {
        throw std::invalid_argument(std::string(op) + ": invalid field geometry or type");
    }
    operand::state_field(state, dtype, {features}, dtype_size(dtype), op, "state",
                         execution.device());
    operand::tensor(state.records.byte_offsets, DType::I64, {batch}, 8, op, "offsets",
                    execution.device());
    operand::tensor(selector, DType::I32, {batch}, 4, op, "selectors", execution.device());
}

void check_fields(std::size_t count, const char* op) {
    if (count > kFields) {
        throw std::invalid_argument(std::string(op) + ": at most eight fields are supported");
    }
}

} // namespace

void gather_state_fields(std::span<const StateGather> fields, CudaExecutionView execution) {
    constexpr const char* op = "gather_state_fields";
    check_fields(fields.size(), op);
    if (fields.empty()) { return; }

    FieldDescs args{};
    std::int32_t blocks = 0;
    for (std::size_t i = 0; i < fields.size(); ++i) {
        const auto& f   = fields[i];
        const auto& out = f.output;
        const int d = out.ne[0], b = out.ne[1];
        check_state(f.source, out.dtype, d, b, f.active, op, execution);
        operand::strided_tensor(out, out.dtype, {d, b}, dtype_size(out.dtype), op, "output",
                                execution.device());
        if (out.nb[0] != static_cast<std::int64_t>(dtype_size(out.dtype))) {
            throw std::invalid_argument("gather_state_fields: features must be contiguous");
        }
        for (std::size_t j = 0; j < fields.size(); ++j) {
            operand::disjoint(operand::strided_range(out, op), operand::range(fields[j].active, op),
                              op);
            operand::disjoint(operand::strided_range(out, op),
                              operand::range(fields[j].source.records.byte_offsets, op), op);
            if (j < i) {
                operand::disjoint(operand::strided_range(out, op),
                                  operand::strided_range(fields[j].output, op), op);
            }
        }
        const int tiles = std::min(32, (d - 1) / 256 + 1);
        blocks += tiles * b;
        args.values[i] = {operand::state_field_base<const char>(f.source),
                          static_cast<char*>(out.data),
                          static_cast<const std::int64_t*>(f.source.records.byte_offsets.data),
                          static_cast<const std::int32_t*>(f.active.data),
                          0,
                          out.nb[1],
                          d,
                          tiles,
                          blocks,
                          static_cast<std::int32_t>(dtype_size(out.dtype))};
    }

    auto& q                   = sycl_detail::queue_from(execution);
    constexpr std::size_t kWg = 256;
    q.parallel_for(
        sycl::nd_range<1>(static_cast<std::size_t>(blocks) * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int32_t g   = static_cast<std::int32_t>(item.get_group(0));
            const std::int32_t tid = static_cast<std::int32_t>(item.get_local_id(0));
            int index = 0, begin = 0;
            while (g >= args.values[index].end) { begin = args.values[index++].end; }
            const auto& field = args.values[index];
            if (field.word_bytes == 2) {
                assign_field<std::uint16_t, true>(field, g - begin, tid, static_cast<std::int32_t>(kWg));
            } else {
                assign_field<std::uint32_t, true>(field, g - begin, tid, static_cast<std::int32_t>(kWg));
            }
        });
}

void scatter_state_fields(std::span<const StateColumnScatter> fields, CudaExecutionView execution) {
    constexpr const char* op = "scatter_state_fields";
    check_fields(fields.size(), op);
    if (fields.empty()) { return; }

    FieldDescs args{};
    std::int32_t blocks = 0;
    for (std::size_t i = 0; i < fields.size(); ++i) {
        const auto& f      = fields[i];
        const auto& source = f.source;
        const int d = source.ne[0], t = source.ne[1], b = source.ne[2];
        check_state(f.destination, source.dtype, d, b, f.columns, op, execution);
        operand::strided_tensor(source, source.dtype, {d, t, b}, dtype_size(source.dtype), op,
                                "source", execution.device());
        if (source.nb[0] != static_cast<std::int64_t>(dtype_size(source.dtype))) {
            throw std::invalid_argument("scatter_state_fields: features must be contiguous");
        }
        const int tiles = std::min(32, (d - 1) / 256 + 1);
        blocks += tiles * b;
        args.values[i] = {static_cast<const char*>(source.data),
                          operand::state_field_base<char>(f.destination),
                          static_cast<const std::int64_t*>(f.destination.records.byte_offsets.data),
                          static_cast<const std::int32_t*>(f.columns.data),
                          source.nb[1],
                          source.nb[2],
                          d,
                          tiles,
                          blocks,
                          static_cast<std::int32_t>(dtype_size(source.dtype))};
    }

    auto& q                   = sycl_detail::queue_from(execution);
    constexpr std::size_t kWg = 256;
    q.parallel_for(
        sycl::nd_range<1>(static_cast<std::size_t>(blocks) * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int32_t g   = static_cast<std::int32_t>(item.get_group(0));
            const std::int32_t tid = static_cast<std::int32_t>(item.get_local_id(0));
            int index = 0, begin = 0;
            while (g >= args.values[index].end) { begin = args.values[index++].end; }
            const auto& field = args.values[index];
            if (field.word_bytes == 2) {
                assign_field<std::uint16_t, false>(field, g - begin, tid, static_cast<std::int32_t>(kWg));
            } else {
                assign_field<std::uint32_t, false>(field, g - begin, tid, static_cast<std::int32_t>(kWg));
            }
        });
}

} // namespace ninfer::ops
