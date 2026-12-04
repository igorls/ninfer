#include "core/pdl.cuh"
#include "ops/common/host/launch.h"
#include "ops/ple/operands.h"

#include <cstdint>

namespace ninfer::ops::detail::ple {
namespace {

struct ExtractArguments {
    const std::uint16_t *before, *records;
    std::uint16_t* after;
    const std::int64_t *source, *destination;
    const std::int32_t *accepted, *live;
    std::int64_t before_column, record_column, record_batch, after_column;
    const std::int32_t* record_starts = nullptr;
};

template <int Channels, class Word, bool Ragged>
__global__ void extract_kernel(const __grid_constant__ ExtractArguments a) {
    constexpr int width = sizeof(Word) / 2;
    const int c         = (blockIdx.x * blockDim.x + threadIdx.x) * width;
    if (c >= Channels) return;
    pdl::wait_for_dependencies();
    const int b = blockIdx.y;
    if (a.live && !a.live[b]) return;
    const int accepted = a.accepted[b];
    const auto* before = a.before + a.source[b] / 2 + c;
    auto* after        = a.after + a.destination[b] / 2 + c;
    if (accepted == 0 && before == after) return;
    const auto record_start = Ragged ? std::int64_t(a.record_starts[b]) * a.record_column
                                     : std::int64_t(b) * a.record_batch;
    const auto* records     = a.records + record_start + c;
    Word values[kHistory];
#pragma unroll
    for (int j = 0; j < kHistory; ++j) {
        const int k = accepted - kHistory + j;
        values[j]   = k < 0 ? *reinterpret_cast<const Word*>(before + (k + kHistory) * a.before_column)
                            : *reinterpret_cast<const Word*>(records + k * a.record_column);
    }
#pragma unroll
    for (int j = 0; j < kHistory; ++j)
        *reinterpret_cast<Word*>(after + j * a.after_column) = values[j];
}

template <int Channels, class Word, bool Ragged>
void launch_extract(const ExtractArguments& args, int batch, cudaStream_t stream) {
    constexpr int threads = sizeof(Word) == 16 ? 64 : sizeof(Word) == 4 ? 128 : 256;
    constexpr int per_cta = threads * (sizeof(Word) / 2);
    static_assert(Channels % per_cta == 0);
    common::for_each_token_slice(batch, 1, [&](int offset, int count) {
        auto slice = args;
        slice.source += offset;
        slice.destination += offset;
        slice.accepted += offset;
        if (slice.live) slice.live += offset;
        if constexpr (Ragged)
            slice.record_starts += offset;
        else
            slice.records += std::int64_t(offset) * args.record_batch;
        if (offset == 0) {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(Channels / per_cta, count), dim3(threads), 0, stream},
                extract_kernel<Channels, Word, Ragged>, slice));
        } else {
            extract_kernel<Channels, Word, Ragged>
                <<<dim3(Channels / per_cta, count), threads, 0, stream>>>(slice);
            CUDA_CHECK(cudaGetLastError());
        }
    });
}

using ExtractLaunch = void (*)(const ExtractArguments&, int, cudaStream_t);

inline bool vec16_aligned(const Tensor& t) {
    if (reinterpret_cast<std::uintptr_t>(t.data) % 16 != 0) return false;
    for (int d = 1; d <= 3; ++d)
        if (t.ne[d] > 1 && t.nb[d] % 16 != 0) return false;
    return true;
}

template <int Channels, bool Ragged>
ExtractLaunch select_extract(const ConstStateFieldView& before, const Tensor& records,
                             const StateFieldView& after) {
    if (field_aligned(before, 16) && field_aligned(after, 16) && vec16_aligned(records))
        return launch_extract<Channels, uint4, Ragged>;
    return field_aligned(before, 4) && field_aligned(after, 4) && pair_aligned(records)
               ? launch_extract<Channels, std::uint32_t, Ragged>
               : launch_extract<Channels, std::uint16_t, Ragged>;
}

void execute_extract(const ConstPleConvStateView& before, const Tensor& records,
                     const Tensor& accepted, const PleConvStateView& after,
                     const std::int32_t* live, const std::int32_t* record_starts, int channels,
                     CudaExecutionView execution) {
    const ExtractArguments a{
        common::operand::state_field_base<const std::uint16_t>(before.history),
        static_cast<const std::uint16_t*>(records.data),
        common::operand::state_field_base<std::uint16_t>(after.history),
        static_cast<const std::int64_t*>(before.history.records.byte_offsets.data),
        static_cast<const std::int64_t*>(after.history.records.byte_offsets.data),
        static_cast<const std::int32_t*>(accepted.data),
        live,
        channels,
        records.nb[1] / 2,
        records.nb[2] / 2,
        channels,
        record_starts};
    const auto launch =
        channels == 8192
            ? (record_starts ? select_extract<8192, true>(before.history, records, after.history)
                             : select_extract<8192, false>(before.history, records, after.history))
            : (record_starts
                   ? select_extract<10240, true>(before.history, records, after.history)
                   : select_extract<10240, false>(before.history, records, after.history));
    launch(a, accepted.ne[0], execution.stream());
}
} // namespace
} // namespace ninfer::ops::detail::ple

namespace ninfer::ops {

void ple_state_extract(const ConstPleConvStateView& before, const PleConvRecordReadView& records,
                       const Tensor& accepted, PleConvStateView after, const Tensor& live_rows,
                       CudaExecutionView execution) {
    using namespace detail::ple;
    const int channels = validate_extract(before, records, accepted, after, live_rows, execution);
    execute_extract(before, records.values, accepted, after,
                    static_cast<const std::int32_t*>(live_rows.data), nullptr, channels, execution);
}

void ple_state_extract(const ConstPleConvStateView& before, const Tensor& records,
                       const RaggedSequenceView& ragged, PleConvStateView after,
                       CudaExecutionView execution) {
    using namespace detail::ple;
    const int channels = validate_extract(before, records, ragged, after, execution);
    // The only segment starts at column zero, so it can use the dense kernel.
    const auto* starts =
        ragged.num_seqs() > 1 ? static_cast<const std::int32_t*>(ragged.cu_seqlens.data) : nullptr;
    execute_extract(before, records, ragged.seq_lengths, after, nullptr, starts, channels,
                    execution);
}

} // namespace ninfer::ops
