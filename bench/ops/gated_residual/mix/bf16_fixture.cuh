#pragma once

#include "core/buffer.h"
#include "../options.h"
#include "ninfer/ops/gated_residual.h"

namespace ninfer::bench::hc {
inline Weight bf16_weight(const DeviceBuffer& buffer, int n, int k) {
    Weight w;
    w.device  = buffer.device();
    w.payload = w.qdata = buffer.data();
    w.payload_bytes     = buffer.size();
    w.qtype             = QType::BF16;
    w.layout            = QuantLayout::Contiguous;
    w.ndim              = 2;
    w.n = w.shape[0] = w.padded_shape[0] = n;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    return w;
}

// The represented weights remain resident while M varies, as they do in a Program.
struct Bf16MixWeights {
    explicit Bf16MixWeights(Op form, int width = kWidth)
        : width(width), rank(width / 8), op(form),
          down(make_bf16(
              std::size_t(rank + (op == Op::BlockMix ? kStreams : 0)) * width * kStreams, 6203,
              -std::sqrt(3.F / (width * kStreams)), std::sqrt(3.F / (width * kStreams)))),
          up(make_bf16(std::size_t(width) * kStreams * rank, 6207, -4.F * std::sqrt(3.F / rank),
                       4.F * std::sqrt(3.F / rank))),
          wd(bf16_weight(down, rank + (op == Op::BlockMix ? kStreams : 0), width * kStreams)),
          wu(bf16_weight(up, width * kStreams, rank)) {}

    int width, rank;
    Op op;
    DeviceBuffer down, up;
    Weight wd, wu;
};

struct Bf16MixFixture {
    Bf16MixFixture(const Options& options, int tokens, const Bf16MixWeights& resident)
        : width(resident.width), rank(resident.rank), weights(resident), op(options.op),
          m(columns(tokens, options.batch)),
          input(make_bf16(std::size_t(width) * kStreams * m, 6201, -1.F, 1.F)),
          output(make_zeros(std::size_t(width) * m * sizeof(__nv_bfloat16))),
          injection(op == Op::BlockMix ? make_zeros(std::size_t(kStreams) * m * sizeof(float))
                                       : DeviceBuffer{}),
          wd(bf16_weight(weights.down, rank, width * kStreams)),
          wi([&] { auto w = bf16_weight(weights.down, kStreams, width * kStreams);
                    w.qdata = static_cast<const std::byte*>(w.qdata) + std::size_t(rank) * width * kStreams * 2;
                    return w; }()),
          wu(bf16_weight(weights.up, width * kStreams, rank)),
          z(input.span(), DType::BF16, {width, kStreams, m}),
          x(output.span(), DType::BF16, {width, m}),
          j(injection.size() ? Tensor(injection.span(), DType::FP32, {kStreams, m}) : Tensor{}),
          capacity(
              op == Op::BlockMix
                  ? ops::hc_mix_workspace_capacity_bytes(ops::HcBf16MixWeights{wd, wi, wu}, m, m)
                  : ops::hc_mix_workspace_capacity_bytes(ops::HcBf16FinalMixWeights{wd, wu}, m, m)),
          arena_storage(make_buffer(capacity)), arena(arena_storage.span()) {}

    void launch(CudaExecutionView execution) {
        if (op == Op::BlockMix)
            ops::hc_mix(z, ops::HcBf16MixWeights{wd, wi, wu}, arena, x, j, execution);
        else
            ops::hc_mix(z, ops::HcBf16FinalMixWeights{wd, wu}, arena, x, execution);
    }

    void restore(CudaExecutionView) {}

    std::size_t workspace_capacity() const { return capacity; }

    std::size_t workspace_peak() const { return arena.peak_used(); }

    int width, rank;
    const Bf16MixWeights& weights;
    Op op;
    int m;
    DeviceBuffer input;
    DeviceBuffer output;
    DeviceBuffer injection;
    Weight wd, wi, wu;
    Tensor z, x, j;
    std::size_t capacity;
    DeviceBuffer arena_storage;
    MemoryArena arena;
};
} // namespace ninfer::bench::hc
