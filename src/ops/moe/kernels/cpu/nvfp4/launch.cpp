#include "ops/moe/kernels/cpu/nvfp4/work.h"
#include "core/layout.h"
#include "core/nvtx.h"

#include <algorithm>
#include <array>

namespace ninfer::ops::detail::moe_cpu::nvfp4 {
namespace {
template <Geometry geometry, class Arena>
Scratch allocate(Arena& arena, int tokens, int token_block) {
    const int assignments = geometry.top_k * std::min(tokens, token_block);
    return {
        static_cast<Group*>(arena.alloc_bytes(sizeof(Group) * std::min(geometry.experts, assignments)).data),
        static_cast<Task*>(arena.alloc_bytes(sizeof(Task) * assignments).data),
        static_cast<Member*>(arena.alloc_bytes(sizeof(Member) * assignments).data),
        static_cast<float*>(arena.alloc(DType::FP32, {geometry.intermediate, assignments}).data)};
}

Matrix matrix(const WeightBankView& bank, int expert) noexcept {
    const auto& layout = bank.layout;
    const auto* base   = reinterpret_cast<const std::uint8_t*>(bank.parent->data);
    return {base + layout.codes.offset + expert * layout.codes.expert_stride,
            base + layout.scales.offset + expert * layout.scales.expert_stride,
            bank.parent
                ->matrix_scales[layout.matrix_scale_begin + expert * layout.matrix_scale_stride]};
}
} // namespace

template <Geometry geometry>
std::size_t capacity(int tokens, int token_block) {
    WorkspaceLayoutBuilder layout;
    (void)allocate<geometry>(layout, tokens, token_block);
    return layout.peak_bytes(1);
}

template <Geometry geometry>
void prepare_chunk(Work<geometry>& work, int begin, int columns) noexcept {
    std::array<int, geometry.experts> indices;
    indices.fill(-1);
    work.group_count = work.task_count = 0;
    const auto& args                   = work.args;
    for (int t = 0; t < columns; ++t) {
        for (int j = 0; j < geometry.top_k; ++j) {
            const int expert = args.ids[std::size_t(begin + t) * geometry.top_k + j];
            if (!participates(args.subset, args.mask, expert)) { continue; }
            auto& index = indices[expert];
            if (index < 0) {
                index                      = work.group_count++;
                work.scratch.groups[index] = {matrix(args.experts.gate_up, expert),
                                              matrix(args.experts.down, expert), 0, 0};
            }
            ++work.scratch.groups[index].count;
        }
    }
    int offset = 0;
    for (int g = 0; g < work.group_count; ++g) {
        auto& group        = work.scratch.groups[g];
        group.first_member = offset;
        offset += group.count;
        group.count = 0;
    }
    for (int t = 0; t < columns; ++t) {
        for (int j = 0; j < geometry.top_k; ++j) {
            const auto slot  = std::size_t(begin + t) * geometry.top_k + j;
            const int expert = args.ids[slot];
            if (!participates(args.subset, args.mask, expert)) { continue; }
            auto& group = work.scratch.groups[indices[expert]];
            work.scratch.members[group.first_member + group.count++] = {t, j, args.coefficients[slot]};
        }
    }
    for (int g = 0; g < work.group_count; ++g) {
        const auto& group = work.scratch.groups[g];
        for (int first = 0; first < group.count;) {
            const int count = std::min(work.plan.max_columns, group.count - first);
            work.scratch.tasks[work.task_count++] = {
                .group_index = g, .first_member = group.first_member + first, .columns = count};
            first += count;
        }
    }
}

template <Geometry geometry>
void launch(const Invocation& args, const Plan& plan, MemoryArena& arena,
            CpuExecutionView execution) {
    Work<geometry> work{
        .args = args, .plan = plan, .scratch = allocate<geometry>(arena, args.tokens, plan.token_block)};
    prepare_chunk<geometry>(work, 0, std::min(args.tokens, plan.token_block));
    nvtx::ScopedRange compute(nvtx::Name::MoeCpuCompute, nvtx::Category::Moe, work.group_count);
    execution.run(plan.run, &work);
}

template std::size_t capacity<h2560_i640_e512_k10>(int, int);
template std::size_t capacity<h2048_i512_e256_k8>(int, int);
template void prepare_chunk<h2560_i640_e512_k10>(Work<h2560_i640_e512_k10>&, int, int) noexcept;
template void prepare_chunk<h2048_i512_e256_k8>(Work<h2048_i512_e256_k8>&, int, int) noexcept;
template void launch<h2560_i640_e512_k10>(const Invocation&, const Plan&, MemoryArena&, CpuExecutionView);
template void launch<h2048_i512_e256_k8>(const Invocation&, const Plan&, MemoryArena&, CpuExecutionView);

} // namespace ninfer::ops::detail::moe_cpu::nvfp4
