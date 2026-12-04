#include "ninfer/ops/ple.h"
#include "ops/ple/conv_kernel.cuh"
#include "core/platform.h"

namespace ninfer::ops::detail::ple {
namespace {
inline ConvArguments conv_arguments(const Tensor& residual, const Tensor& gated,
                                    const Tensor& kernel, const PleBatchView& batch,
                                    const ConstPleConvStateView& before,
                                    const PleConvRecordWindowView& current, Tensor& updated,
                                    const Tensor* norm, float epsilon, Tensor* normalized,
                                    int features) {
    return {static_cast<const __nv_bfloat16*>(residual.data),
            static_cast<const __nv_bfloat16*>(gated.data),
            static_cast<const __nv_bfloat16*>(kernel.data),
            common::operand::state_field_base<const __nv_bfloat16>(before.history),
            static_cast<const __nv_bfloat16*>(current.values.data),
            norm ? static_cast<const __nv_bfloat16*>(norm->data) : nullptr,
            static_cast<__nv_bfloat16*>(updated.data),
            normalized ? static_cast<__nv_bfloat16*>(normalized->data) : nullptr,
            static_cast<const std::int32_t*>(batch.valid_columns.data),
            static_cast<const std::int32_t*>(current.offsets.data),
            static_cast<const std::int64_t*>(before.history.records.byte_offsets.data),
            features * kStreams,
            current.values.nb[1] / 2,
            current.values.nb[2] / 2,
            residual.ne[2],
            residual.ne[3],
            epsilon};
}

inline unsigned conv_grid(std::int64_t count) {
    return static_cast<unsigned>(count < 65535 ? count : 65535);
}

template <int Features, bool Ragged>
void launch_tiled_conv(const ConvArguments& a, cudaStream_t stream) {
    constexpr int kChannelTiles = (Features * kStreams) / 256;
    const auto tiles            = (std::int64_t(a.tokens) + 7) / 8;
    conv_add_tiled_kernel<Features, 128, 2, 8, Ragged>
        <<<conv_grid(tiles * a.batch * kChannelTiles), 128, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

template <int Features, int Block, int Width, bool Ragged>
void launch_conv_add(const ConvArguments& a, cudaStream_t stream) {
    constexpr int kChannelTiles = (Features * kStreams) / 256;
    const auto columns          = std::int64_t(a.tokens) * a.batch;
    conv_add_kernel<Features, Block, Width, Ragged>
        <<<conv_grid(columns * kChannelTiles), Block, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

template <int Features, int Block, int Width, bool WithConv, bool Ragged>
void launch_conv_norm(const ConvArguments& a, cudaStream_t stream) {
    if constexpr (!WithConv) launch_tiled_conv<Features, Ragged>(a, stream);
    const auto groups = std::int64_t(a.tokens) * a.batch * kStreams;
    CUDA_CHECK(pdl::launch_dependent(
        {dim3(conv_grid(groups)), dim3(Block), 0, stream},
        conv_norm_kernel<Features, Block, Width, WithConv, Ragged>, a));
}

using ConvLaunch = void (*)(const ConvArguments&, cudaStream_t);

template <int Features, bool Ragged>
ConvLaunch select_conv(const ConvArguments& a, bool paired, bool wide_history,
                       bool wide16_history, int multiprocessors) {
    const auto columns = std::int64_t(a.tokens) * a.batch;
    if (a.normalized) {
        if (!paired) return launch_conv_norm<Features, 256, 1, true, Ragged>;
        if (columns * kStreams <= 2LL * multiprocessors) {
            if constexpr (Features == 2048) {
                bool aligned16 = wide16_history;
                for (const auto* p : {a.kernel, a.history, a.records, a.norm})
                    aligned16 &= reinterpret_cast<std::uintptr_t>(p) % 16 == 0;
                aligned16 &= a.history_column % 8 == 0 && a.record_column % 8 == 0;
                if constexpr (!Ragged) aligned16 &= a.record_batch % 8 == 0;
                if (aligned16) return launch_conv_norm<Features, 256, 8, true, Ragged>;
            }
            return launch_conv_norm<Features, 512, 2, true, Ragged>;
        }
#if NINFER_TARGET_SPARK
        if (columns >= 1024) {
            bool aligned = wide_history;
            for (const auto* p : {a.kernel, a.history, a.records, a.norm})
                aligned &= reinterpret_cast<std::uintptr_t>(p) % 8 == 0;
            aligned &= a.history_column % 4 == 0 && a.record_column % 4 == 0;
            if constexpr (!Ragged) aligned &= a.record_batch % 4 == 0;
            if (aligned) return launch_conv_norm<Features, 512, 4, true, Ragged>;
        }
#else
        // Reuse across tokens pays for a separate norm launch in this extent range.
        if (columns >= 1024 && columns <= 2304)
            return launch_conv_norm<Features, 256, 2, false, Ragged>;
#endif
        return launch_conv_norm<Features, 256, 2, true, Ragged>;
    }
    if (paired && a.tokens >= 128) return launch_tiled_conv<Features, Ragged>;
    return paired ? launch_conv_add<Features, 128, 2, Ragged>
                  : launch_conv_add<Features, 256, 1, Ragged>;
}

void execute_conv(const Tensor& residual, const Tensor& gated, const Tensor& kernel,
                  const PleBatchView& batch, const ConstPleConvStateView& before,
                  const PleConvRecordWindowView& current, Tensor& updated,
                  const Tensor* norm_weight, float epsilon, Tensor* normalized,
                  CudaExecutionView execution, const RaggedSequenceView* ragged = nullptr) {
    const int features = validate_conv(residual, gated, kernel, batch, before, current, updated,
                                       norm_weight, epsilon, normalized, execution, ragged);
    auto args          = conv_arguments(residual, gated, kernel, batch, before, current, updated,
                                        norm_weight, epsilon, normalized, features);
    const bool paired  = pair_aligned(kernel) && field_aligned(before.history, 4) &&
                         pair_aligned(current.values) &&
                         (!norm_weight || pair_aligned(*norm_weight));
    if (ragged && ragged->num_seqs() > 1) {
        args.cu_seqlens   = static_cast<const std::int32_t*>(ragged->cu_seqlens.data);
        args.token_to_seq = static_cast<const std::int32_t*>(ragged->token_to_seq.data);
    }
    const bool wide   = field_aligned(before.history, 8);
    const bool wide16 = field_aligned(before.history, 16);
    const int sms     = execution.multiprocessor_count();
    const auto launch =
        features == 2048
            ? (args.token_to_seq ? select_conv<2048, true>(args, paired, wide, wide16, sms)
                                 : select_conv<2048, false>(args, paired, wide, wide16, sms))
            : (args.token_to_seq ? select_conv<2560, true>(args, paired, wide, wide16, sms)
                                 : select_conv<2560, false>(args, paired, wide, wide16, sms));
    launch(args, execution.stream());
}
} // namespace
} // namespace ninfer::ops::detail::ple

namespace ninfer::ops {

void ple_conv_add(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                  const PleBatchView& batch, const ConstPleConvStateView& before,
                  const PleConvRecordWindowView& current, Tensor& updated_residual,
                  CudaExecutionView execution) {
    detail::ple::execute_conv(residual, gated_value, kernel, batch, before, current,
                              updated_residual, nullptr, 0, nullptr, execution);
}

void ple_conv_add_norm(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                       const PleBatchView& batch, const ConstPleConvStateView& before,
                       const PleConvRecordWindowView& current, const Tensor& next_hc_norm_weight,
                       float next_hc_epsilon, Tensor& updated_residual, Tensor& normalized,
                       CudaExecutionView execution) {
    detail::ple::execute_conv(residual, gated_value, kernel, batch, before, current,
                              updated_residual, &next_hc_norm_weight, next_hc_epsilon, &normalized,
                              execution);
}

namespace {
void ragged_conv(const Tensor& residual, const Tensor& gated, const Tensor& kernel,
                 const RaggedSequenceView& ragged, const ConstPleConvStateView& before,
                 const Tensor& current, Tensor& updated, const Tensor* norm, float epsilon,
                 Tensor* normalized, CudaExecutionView execution) {
    common::operand::ragged_sequence(ragged, "ple_conv_add", execution.device());
    const auto offset = ragged.num_seqs() == 1 ? ragged.cu_seqlens.slice(0, 0, 1) : Tensor{};
    detail::ple::execute_conv(residual, gated, kernel, {ragged.seq_lengths}, before,
                              {current, offset}, updated, norm, epsilon, normalized, execution,
                              &ragged);
}
} // namespace

void ple_conv_add(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                  const RaggedSequenceView& ragged, const ConstPleConvStateView& before,
                  const Tensor& current_values, Tensor& updated_residual,
                  CudaExecutionView execution) {
    ragged_conv(residual, gated_value, kernel, ragged, before, current_values, updated_residual,
                nullptr, 0, nullptr, execution);
}

void ple_conv_add_norm(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                       const RaggedSequenceView& ragged, const ConstPleConvStateView& before,
                       const Tensor& current_values, const Tensor& next_hc_norm_weight,
                       float next_hc_epsilon, Tensor& updated_residual, Tensor& normalized,
                       CudaExecutionView execution) {
    ragged_conv(residual, gated_value, kernel, ragged, before, current_values, updated_residual,
                &next_hc_norm_weight, next_hc_epsilon, &normalized, execution);
}

} // namespace ninfer::ops
