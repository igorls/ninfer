#include "core/weight.h"
#include "ninfer/ops/linear_topk.h"

#include "ops/common/host/operands.h"
#include "ops/linear/topk/linear_topk_launch.h"
#include "ops/linear/topk/linear_topk_workspace.h"

#include <cstddef>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

enum class HeadProfile : std::uint8_t {
    Q8Full,
    Fp8Full,
    Bf16Full,
    Q4Optimized,
};

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

bool overlaps(const void* lhs, std::size_t lhs_bytes, const void* rhs, std::size_t rhs_bytes) {
    if (lhs == nullptr || rhs == nullptr || lhs_bytes == 0 || rhs_bytes == 0) { return false; }
    const auto lhs_begin = reinterpret_cast<std::uintptr_t>(lhs);
    const auto rhs_begin = reinterpret_cast<std::uintptr_t>(rhs);
    return lhs_begin < rhs_begin + rhs_bytes && rhs_begin < lhs_begin + lhs_bytes;
}

bool overlaps(const Tensor& lhs, const Tensor& rhs) {
    return overlaps(lhs.data, lhs.bytes(), rhs.data, rhs.bytes());
}

bool full_hidden(std::int32_t rows) {
    return rows == detail::kLinearTopKHidden || rows == detail::kLinearTopKHidden2048;
}

HeadProfile resolve_profile(QType qtype, std::int32_t head_rows, std::int32_t input_rows) {
    if (head_rows == detail::kLinearTopKFullRows && qtype == QType::BF16 && full_hidden(input_rows)) {
        return HeadProfile::Bf16Full;
    }
    if (head_rows == detail::kLinearTopKFullRows && qtype == QType::FP8_E4M3FN_ROW_BF16 &&
        full_hidden(input_rows)) {
        return HeadProfile::Fp8Full;
    }
    if (input_rows != detail::kLinearTopKHidden) {
        throw std::invalid_argument("linear_topk: unsupported head profile");
    }
    if (head_rows == detail::kLinearTopKFullRows && qtype == QType::Q8_G32_FP16) {
        return HeadProfile::Q8Full;
    }
    if (head_rows == detail::kLinearTopKOptimizedRows && qtype == QType::Q4_G64_FP16) {
        return HeadProfile::Q4Optimized;
    }
    throw std::invalid_argument("linear_topk: unsupported head profile");
}

struct Plan {
    int rows; // Vocabulary rows reduced by each producer CTA.
    int tile; // Zero selects K-split; otherwise this is the MMA column tile.
    int block_k = 128;
};

Plan plan_for(HeadProfile profile, int columns) {
    // BF16 has only the MMA tiles: its K-split producer would stage twice the FP8 bytes.
    if (profile == HeadProfile::Bf16Full) {
        if (columns <= 32) return {64, 32};
        if (columns <= 64) return {64, 64};
        return {64, 128, 64};
    }
    if (profile == HeadProfile::Q4Optimized) {
        if (columns <= 16) return {16, 0};
        if (columns <= 32) return {64, 32};
        if (columns <= 48) return {64, 48};
    } else {
        if (columns <= 24) return {128, 0};
        if (columns <= 32) return {profile == HeadProfile::Q8Full ? 128 : 64, 32};
        if (columns <= 40) return {64, 40};
        if (columns <= 48) return {64, 48};
    }
    if (columns <= 64) return {64, 64};
    if (columns <= 80) return {64, 80};
    if (columns <= 96) return {64, 96, profile == HeadProfile::Fp8Full && columns > 88 ? 64 : 128};
    if (columns <= 112) return {64, 112, 64};
    if (columns <= 120) return {64, 120, 64};
    return {64, 128, 64};
}

void require_matrix(const Tensor& tensor, DType dtype, std::int32_t rows, std::int32_t columns,
                    const char* label, std::uintptr_t alignment = 16) {
    if (tensor.dtype != dtype || tensor.ne[0] != rows || tensor.ne[1] != columns ||
        tensor.ne[2] != 1 || tensor.ne[3] != 1 || !tensor.is_contiguous() ||
        !aligned_to(tensor.data, alignment)) {
        throw std::invalid_argument(std::string("linear_topk: invalid ") + label);
    }
}

void validate_io(const Tensor& hidden, const Tensor& candidate_ids,
                 const Tensor& candidate_scores) {
    if (hidden.dtype != DType::BF16 || !full_hidden(hidden.ne[0]) ||
        hidden.ne[1] <= 0 || hidden.ne[2] != 1 || hidden.ne[3] != 1 || !hidden.is_contiguous() ||
        !aligned_to(hidden.data, 16)) {
        throw std::invalid_argument("linear_topk: invalid hidden");
    }
    const std::int32_t columns = hidden.ne[1];
    const auto require_output  = [&](const Tensor& tensor, DType dtype, const char* label) {
        if (tensor.dtype != dtype || tensor.ne[0] != detail::kLinearTopK ||
            tensor.ne[1] != columns || tensor.ne[2] != 1 || tensor.ne[3] != 1 ||
            !tensor.is_contiguous() || !aligned_to(tensor.data, 16)) {
            throw std::invalid_argument(std::string("linear_topk: invalid ") + label);
        }
    };
    require_output(candidate_ids, DType::I32, "candidate_ids");
    require_output(candidate_scores, DType::FP32, "candidate_scores");
    if (overlaps(hidden, candidate_ids) || overlaps(hidden, candidate_scores) ||
        overlaps(candidate_ids, candidate_scores)) {
        throw std::invalid_argument("linear_topk: input and outputs must not overlap");
    }
}

void require_q8(const Weight& head) {
    const bool common =
        head.qtype == QType::Q8_G32_FP16 && head.layout == QuantLayout::RowSplit &&
        head.scale_dtype == DType::FP16 && head.group_size == 32 && head.group == 32 &&
        head.ndim == 2 && head.n == detail::kLinearTopKFullRows &&
        head.k == detail::kLinearTopKHidden && head.shape[0] == head.n && head.shape[1] == head.k &&
        head.padded_shape[0] == head.n && head.padded_shape[1] == head.k && head.qhigh == nullptr &&
        head.high_plane_bytes == 0 && aligned_to(head.qdata, 16) && aligned_to(head.scales, 16);
    if (!common) { throw std::invalid_argument("linear_topk: invalid Q8 full head"); }
}

void require_q4(const Weight& head) {
    const bool common =
        head.qtype == QType::Q4_G64_FP16 && head.layout == QuantLayout::RowSplit &&
        head.scale_dtype == DType::FP16 && head.group_size == 64 && head.group == 64 &&
        head.ndim == 2 && head.n == detail::kLinearTopKOptimizedRows &&
        head.k == detail::kLinearTopKHidden && head.shape[0] == head.n && head.shape[1] == head.k &&
        head.padded_shape[0] == head.n && head.padded_shape[1] == head.k && head.qhigh == nullptr &&
        head.high_plane_bytes == 0 && aligned_to(head.qdata, 16) && aligned_to(head.scales, 16);
    if (!common) { throw std::invalid_argument("linear_topk: invalid Q4 optimized head"); }
}

void require_no_weight_overlap(const Weight& head, const Tensor& hidden,
                               const Tensor& candidate_ids, const Tensor& candidate_scores,
                               const Tensor* id_map, const detail::LinearTopKWorkspace& scratch) {
    const std::size_t code_bytes = head.qtype == QType::Q4_G64_FP16
                                       ? static_cast<std::size_t>(head.n) * head.k / 2
                                       : static_cast<std::size_t>(head.n) * head.k *
                                             (head.qtype == QType::BF16 ? 2U : 1U);
    const std::size_t scale_bytes =
        head.qtype == QType::BF16 ? 0U
        : head.qtype == QType::Q8_G32_FP16
            ? static_cast<std::size_t>(head.n) * (head.k / 32) * sizeof(std::uint16_t)
        : head.qtype == QType::Q4_G64_FP16
            ? static_cast<std::size_t>(head.n) * (head.k / 64) * sizeof(std::uint16_t)
            : static_cast<std::size_t>(head.n) * sizeof(std::uint16_t);
    const Tensor* tensors[]{&hidden,
                            &candidate_ids,
                            &candidate_scores,
                            &scratch.partial_keys,
                            &scratch.group_keys,
                            &scratch.secondary_keys,
                            id_map};
    for (const Tensor* tensor : tensors) {
        if (tensor == nullptr) { continue; }
        if (overlaps(head.qdata, code_bytes, tensor->data, tensor->bytes()) ||
            overlaps(head.scales, scale_bytes, tensor->data, tensor->bytes())) {
            throw std::invalid_argument("linear_topk: weight plane overlaps a live tensor");
        }
    }
}

void require_scratch_nonoverlap(const Tensor& hidden, const Tensor& candidate_ids,
                                const Tensor& candidate_scores, const Tensor* id_map,
                                const detail::LinearTopKWorkspace& scratch) {
    const Tensor* live[]{&hidden, &candidate_ids, &candidate_scores, id_map};
    const Tensor* work[]{&scratch.partial_keys, &scratch.group_keys, &scratch.secondary_keys};
    for (const Tensor* lhs : live) {
        if (lhs == nullptr) { continue; }
        for (const Tensor* rhs : work) {
            if (overlaps(*lhs, *rhs)) {
                throw std::invalid_argument("linear_topk: workspace overlaps a live tensor");
            }
        }
    }
}

Tensor column_slice(const Tensor& tensor, int first, int columns) {
    return Tensor(static_cast<std::uint8_t*>(tensor.data) +
                      static_cast<std::int64_t>(first) * tensor.nb[1],
                  tensor.device, tensor.dtype, {tensor.ne[0], columns});
}

void execute(const Tensor& hidden, const Weight& head, const Tensor* id_map, Tensor& ids,
             Tensor& scores, MemoryArena& workspace, cudaStream_t stream) {
    if (hidden.ne[0] != head.k) {
        throw std::invalid_argument("linear_topk: hidden rows do not match the head");
    }
    const auto profile = resolve_profile(head.qtype, head.n, head.k);
    for (int first = 0; first < hidden.ne[1];) {
        const int columns  = std::min(detail::kLinearTopKMaxChunkColumns, hidden.ne[1] - first);
        auto x             = column_slice(hidden, first, columns);
        auto out_ids       = column_slice(ids, first, columns);
        auto out_scores    = column_slice(scores, first, columns);
        const auto plan    = plan_for(profile, columns);
        auto scope         = workspace.scope();
        const auto scratch = detail::allocate_linear_topk_workspace(
            workspace, head.n, columns, plan.rows, plan.tile, plan.block_k);
        require_scratch_nonoverlap(hidden, ids, scores, id_map, scratch);
        require_no_weight_overlap(head, hidden, ids, scores, id_map, scratch);
        if (profile == HeadProfile::Q8Full)
            detail::linear_topk_q8_launch(x, head, detail::kLinearTopKFullValidRows, scratch,
                                          stream);
        else if (profile == HeadProfile::Fp8Full)
            detail::linear_topk_fp8_launch(x, head, detail::kLinearTopKFullValidRows, scratch,
                                           stream);
        else if (profile == HeadProfile::Bf16Full)
            detail::linear_topk_bf16_launch(x, head, detail::kLinearTopKFullValidRows, scratch,
                                            stream);
        else
            detail::linear_topk_q4_launch(x, head, *id_map, scratch, stream);
        detail::linear_topk_merge_launch(scratch, out_ids, out_scores, stream);
        first += columns;
    }
}
} // namespace

std::size_t linear_topk_workspace_capacity_bytes(QType qtype, std::int32_t head_rows,
                                                 std::int32_t input_rows, std::int32_t min_columns,
                                                 std::int32_t max_columns) {
    const auto profile = resolve_profile(qtype, head_rows, input_rows);
    if (min_columns < 1 || max_columns < min_columns)
        throw std::invalid_argument("linear_topk workspace: invalid column interval");
    WorkspaceLayoutBuilder layout;
    for (int columns = 1; columns <= detail::kLinearTopKMaxChunkColumns; ++columns) {
        bool reachable = columns >= min_columns && columns <= max_columns;
        if (max_columns > detail::kLinearTopKMaxChunkColumns) {
            if (columns == detail::kLinearTopKMaxChunkColumns)
                reachable = true;
            else {
                const auto first = static_cast<std::int64_t>(min_columns) +
                                   (columns - min_columns % detail::kLinearTopKMaxChunkColumns +
                                    detail::kLinearTopKMaxChunkColumns) %
                                       detail::kLinearTopKMaxChunkColumns;
                reachable |= first <= max_columns;
            }
        }
        if (!reachable) continue;
        const auto plan = plan_for(profile, columns);
        auto scope      = layout.scope();
        (void)detail::allocate_linear_topk_workspace(layout, head_rows, columns, plan.rows,
                                                     plan.tile, plan.block_k);
    }
    return layout.peak_bytes();
}

void linear_topk(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                 Tensor& candidate_ids, Tensor& candidate_scores, MemoryArena& workspace,
                 CudaExecutionView execution) {
    const auto stream = execution.stream();
    common::operand::device(hidden.device, execution.device(), "linear_topk", "hidden");
    common::operand::device(head.device, execution.device(), "linear_topk", "head");
    common::operand::device(candidate_ids.device, execution.device(), "linear_topk", "ids");
    common::operand::device(candidate_scores.device, execution.device(), "linear_topk", "scores");
    common::operand::device(workspace.device(), execution.device(), "linear_topk", "workspace");
    validate_io(hidden, candidate_ids, candidate_scores);
    const HeadProfile profile = resolve_profile(head.qtype, head.n, head.k);
    if (profile == HeadProfile::Q4Optimized || valid_rows != detail::kLinearTopKFullValidRows) {
        throw std::invalid_argument("linear_topk: invalid full-head profile or valid_rows");
    }
    if (profile == HeadProfile::Q8Full) {
        require_q8(head);
    } else if (profile == HeadProfile::Bf16Full) {
        if (head.layout != QuantLayout::Contiguous || !aligned_to(head.qdata, 16) ||
            head.scales != nullptr || head.qhigh != nullptr || head.high_plane_bytes != 0 ||
            head.ndim != 2 || head.shape[0] != head.n || head.shape[1] != head.k ||
            head.payload_bytes < static_cast<std::uint64_t>(head.n) * head.k * 2U) {
            throw std::invalid_argument("linear_topk: invalid BF16 full head");
        }
    } else {
        (void)common::validate_fp8_weight(head, "linear_topk FP8 full head");
    }

    execute(hidden, head, nullptr, candidate_ids, candidate_scores, workspace, stream);
}

void linear_topk(const Tensor& hidden, const Weight& head, const Tensor& row_to_global_ids,
                 Tensor& candidate_ids, Tensor& candidate_scores, MemoryArena& workspace,
                 CudaExecutionView execution) {
    const auto stream = execution.stream();
    common::operand::device(hidden.device, execution.device(), "linear_topk", "hidden");
    common::operand::device(head.device, execution.device(), "linear_topk", "head");
    common::operand::device(row_to_global_ids.device, execution.device(), "linear_topk", "id map");
    common::operand::device(candidate_ids.device, execution.device(), "linear_topk", "ids");
    common::operand::device(candidate_scores.device, execution.device(), "linear_topk", "scores");
    common::operand::device(workspace.device(), execution.device(), "linear_topk", "workspace");
    validate_io(hidden, candidate_ids, candidate_scores);
    if (resolve_profile(head.qtype, head.n, head.k) != HeadProfile::Q4Optimized) {
        throw std::invalid_argument("linear_topk: invalid optimized-head profile");
    }
    require_q4(head);
    require_matrix(row_to_global_ids, DType::I32, detail::kLinearTopKOptimizedRows, 1,
                   "row_to_global_ids", 4);
    if (overlaps(hidden, row_to_global_ids) || overlaps(candidate_ids, row_to_global_ids) ||
        overlaps(candidate_scores, row_to_global_ids)) {
        throw std::invalid_argument("linear_topk: id map overlaps input or output");
    }

    execute(hidden, head, &row_to_global_ids, candidate_ids, candidate_scores, workspace, stream);
}

std::size_t linear_split_shortlist_topk_workspace_capacity_bytes(
    QType qtype, std::int32_t head_rows, std::int32_t input_rows, std::int32_t prefix_rows,
    std::int32_t tail_rows, std::int32_t min_columns, std::int32_t max_columns) {
    if (resolve_profile(qtype, head_rows, input_rows) != HeadProfile::Fp8Full) {
        throw std::invalid_argument("linear_split_shortlist_topk: requires FP8_E4M3FN_ROW_BF16 head");
    }
    if (prefix_rows <= 0 || (prefix_rows % detail::kLinearTopKGroupedRows) != 0 ||
        prefix_rows > head_rows || tail_rows <= 0 || min_columns < 1 ||
        max_columns < min_columns) {
        throw std::invalid_argument("linear_split_shortlist_topk: invalid workspace arguments");
    }
    const std::int32_t tail_groups = common::div_up(tail_rows, 64);
    WorkspaceLayoutBuilder layout;
    const int upper = std::min(max_columns, detail::kLinearTopKMaxChunkColumns);
    const int lower = max_columns > detail::kLinearTopKMaxChunkColumns ? 1 : min_columns;
    for (int columns = lower; columns <= upper; ++columns) {
        const auto plan                = plan_for(HeadProfile::Fp8Full, columns);
        const std::int32_t total_groups = prefix_rows / plan.rows + tail_groups;
        auto scope                     = layout.scope();
        (void)detail::allocate_linear_topk_workspace_groups(layout, total_groups, columns,
                                                            plan.rows, plan.tile, plan.block_k);
    }
    return layout.peak_bytes();
}

void linear_split_shortlist_topk(const Tensor& hidden, const Weight& head,
                                 std::int32_t prefix_rows, const Tensor& tail_ids,
                                 std::int32_t valid_rows, std::int32_t steps_per_row,
                                 Tensor& candidate_ids, Tensor& candidate_scores,
                                 MemoryArena& workspace, CudaExecutionView execution) {
    const auto stream = execution.stream();
    common::operand::device(hidden.device, execution.device(), "linear_split_shortlist_topk",
                            "hidden");
    common::operand::device(head.device, execution.device(), "linear_split_shortlist_topk", "head");
    common::operand::device(tail_ids.device, execution.device(), "linear_split_shortlist_topk",
                            "tail_ids");
    common::operand::device(candidate_ids.device, execution.device(), "linear_split_shortlist_topk",
                            "ids");
    common::operand::device(candidate_scores.device, execution.device(),
                            "linear_split_shortlist_topk", "scores");
    common::operand::device(workspace.device(), execution.device(), "linear_split_shortlist_topk",
                            "workspace");
    validate_io(hidden, candidate_ids, candidate_scores);
    if (hidden.ne[0] != head.k ||
        resolve_profile(head.qtype, head.n, head.k) != HeadProfile::Fp8Full) {
        throw std::invalid_argument("linear_split_shortlist_topk: invalid FP8 head profile");
    }
    (void)common::validate_fp8_weight(head, "linear_split_shortlist_topk FP8 head");
    if (prefix_rows <= 0 || (prefix_rows % detail::kLinearTopKGroupedRows) != 0 ||
        valid_rows < prefix_rows || valid_rows > head.n || steps_per_row < 1 ||
        steps_per_row > 16 || (hidden.ne[1] % steps_per_row) != 0) {
        throw std::invalid_argument(
            "linear_split_shortlist_topk: invalid prefix_rows, valid_rows, or steps_per_row");
    }
    const std::int32_t batch = hidden.ne[1] / steps_per_row;
    if (tail_ids.dtype != DType::I32 || tail_ids.ne[0] <= 0 || tail_ids.ne[1] != batch ||
        tail_ids.ne[2] != 1 || tail_ids.ne[3] != 1 ||
        tail_ids.nb[0] != static_cast<std::int64_t>(sizeof(std::int32_t)) ||
        tail_ids.nb[1] < static_cast<std::int64_t>(tail_ids.ne[0]) * sizeof(std::int32_t) ||
        (tail_ids.nb[1] % static_cast<std::int64_t>(sizeof(std::int32_t))) != 0 ||
        !aligned_to(tail_ids.data, 4)) {
        throw std::invalid_argument("linear_split_shortlist_topk: invalid tail_ids");
    }
    const std::size_t tail_span_bytes =
        static_cast<std::size_t>(batch - 1) * static_cast<std::size_t>(tail_ids.nb[1]) +
        static_cast<std::size_t>(tail_ids.ne[0]) * sizeof(std::int32_t);
    if (overlaps(tail_ids.data, tail_span_bytes, hidden.data, hidden.bytes()) ||
        overlaps(tail_ids.data, tail_span_bytes, candidate_ids.data, candidate_ids.bytes()) ||
        overlaps(tail_ids.data, tail_span_bytes, candidate_scores.data, candidate_scores.bytes())) {
        throw std::invalid_argument(
            "linear_split_shortlist_topk: tail_ids overlaps input or output");
    }

    const std::int32_t tail_groups = common::div_up(tail_ids.ne[0], 64);
    const std::int32_t batch_chunk =
        std::max<std::int32_t>(1, detail::kLinearTopKMaxChunkColumns / steps_per_row);
    for (std::int32_t b_first = 0; b_first < batch; b_first += batch_chunk) {
        const std::int32_t b_count = std::min(batch_chunk, batch - b_first);
        const std::int32_t columns = b_count * steps_per_row;
        const auto x               = column_slice(hidden, b_first * steps_per_row, columns);
        auto out_ids               = column_slice(candidate_ids, b_first * steps_per_row, columns);
        auto out_scores = column_slice(candidate_scores, b_first * steps_per_row, columns);
        const auto tail_slice      = tail_ids.slice(1, b_first, b_count);
        const auto plan            = plan_for(HeadProfile::Fp8Full, columns);
        const std::int32_t prefix_groups = prefix_rows / plan.rows;
        const std::int32_t total_groups  = prefix_groups + tail_groups;
        auto scope                       = workspace.scope();
        const auto scratch = detail::allocate_linear_topk_workspace_groups(
            workspace, total_groups, columns, plan.rows, plan.tile, plan.block_k);
        require_scratch_nonoverlap(hidden, candidate_ids, candidate_scores, nullptr, scratch);
        require_no_weight_overlap(head, hidden, candidate_ids, candidate_scores, nullptr, scratch);
        if (overlaps(tail_ids.data, tail_span_bytes, scratch.partial_keys.data,
                     scratch.partial_keys.bytes()) ||
            overlaps(tail_ids.data, tail_span_bytes, scratch.group_keys.data,
                     scratch.group_keys.bytes()) ||
            overlaps(tail_ids.data, tail_span_bytes, scratch.secondary_keys.data,
                     scratch.secondary_keys.bytes())) {
            throw std::invalid_argument(
                "linear_split_shortlist_topk: workspace overlaps tail_ids");
        }
        detail::linear_topk_fp8_launch(x, head, prefix_rows, scratch, stream, prefix_groups);
        detail::linear_topk_fp8_shortlist_tail_launch(x, head, prefix_rows, tail_slice, valid_rows,
                                                      steps_per_row, prefix_groups, scratch,
                                                      stream);
        detail::linear_topk_merge_launch(scratch, out_ids, out_scores, stream);
    }
}

} // namespace ninfer::ops
