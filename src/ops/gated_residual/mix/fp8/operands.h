#pragma once
#include "ninfer/ops/gated_residual.h"
#include "ops/gated_residual/operands.h"
#include "core/layout.h"
#include "ops/linear/kernels/fp8/fp8_a8_plan.h"
#include <cuda_bf16.h>

namespace ninfer::ops::detail::hc::mix::fp8 {
inline constexpr int kStreams = 4;

struct Geometry {
    int width;
    int rank;

    constexpr int total() const noexcept { return width * kStreams; }

    constexpr bool operator==(Geometry other) const noexcept {
        return width == other.width && rank == other.rank;
    }
};

inline constexpr Geometry kH5120{5120, 640};
inline constexpr Geometry kH2048{2048, 256};

struct Weights {
    const SingleProjectionWeight& down;
    const SingleProjectionWeight& up;
    const Weight* injection;
};

inline constexpr int kDownVectorColumns = 4, kDownPartitions = 16;
inline constexpr int kSmallColumns = 32, kUpGroup = 128;

enum class DownSchedule { SplitVector, Vector, A8Segmented, A8Thin, A8Medium, A8Wide };

enum class UpSchedule { Thin, Medium, WideRows, WideTokens };
enum class UpEncoding { None, Row, Group };
int up_token_tile(UpSchedule);

struct Plan {
    DownSchedule down;
    UpEncoding up_encoding;
    UpSchedule up;
    int down_columns;

    bool down_a8() const { return down >= DownSchedule::A8Segmented; }

    bool up_a8() const { return up_encoding != UpEncoding::None; }

    bool grouped_up() const { return up_encoding == UpEncoding::Group; }
};

struct Scratch {
    __nv_bfloat16* u;
    Fp8A8Workspace encoded;
};

struct Layout {
    LayoutRegion u, codes, scales, partials;
    std::size_t bytes;
};

Plan plan(LinearPolicy down, LinearPolicy up, int columns);
Layout layout(Geometry geometry, int columns, Plan plan, bool injection);
void launch(Geometry geometry, Weights weights, const Tensor& z, Tensor& output, Tensor* injection,
            Scratch scratch, Plan plan, CudaExecutionView execution);

std::size_t fused_h2048_capacity(LinearPolicy down, LinearPolicy up, bool injection, int first,
                                 int last);
void launch_fused_h2048(Weights weights, hc::Operands combine, Tensor& output, Tensor* injection,
                        MemoryArena& workspace, CudaExecutionView execution);
} // namespace ninfer::ops::detail::hc::mix::fp8
