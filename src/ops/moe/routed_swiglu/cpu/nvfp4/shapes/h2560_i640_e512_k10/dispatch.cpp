#include <exception>
#include "ops/moe/routed_swiglu/cpu/dispatch.h"
#include "ops/moe/kernels/cpu/nvfp4/work.h"

namespace ninfer::ops::detail::moe_routed_cpu {
namespace {
namespace kernel          = moe_cpu::nvfp4;
constexpr int token_block = 256;

template <moe_cpu::nvfp4::Geometry geometry>
kernel::Plan select_plan(CpuFeatures features) {
    switch (select_isa(features)) {
    case Isa::Avx512Bf16:
        return {.run = kernel::run_avx512_bf16<geometry>, .token_block = token_block, .max_columns = 8};
    case Isa::Avx512:
        return {.run = kernel::run_avx512<geometry>, .token_block = token_block, .max_columns = 8};
    case Isa::Avx2:
        return {.run = kernel::run_avx2<geometry>, .token_block = token_block, .max_columns = 2};
    }
    std::terminate();
}

template <moe_cpu::nvfp4::Geometry geometry>
std::size_t capacity(int tokens) { return kernel::capacity<geometry>(tokens, token_block); }

template <moe_cpu::nvfp4::Geometry geometry>
void launch(const moe_cpu::Invocation& args, MemoryArena& arena, CpuExecutionView execution) {
    kernel::launch<geometry>(args, select_plan<geometry>(execution.features()), arena, execution);
}

template std::size_t capacity<moe_cpu::nvfp4::h2560_i640_e512_k10>(int);
template void launch<moe_cpu::nvfp4::h2560_i640_e512_k10>(const moe_cpu::Invocation&, MemoryArena&, CpuExecutionView);
} // namespace

const ShapePolicy& nvfp4_h2560_i640_e512_k10() {
    static const ShapePolicy policy{.capacity = capacity<moe_cpu::nvfp4::h2560_i640_e512_k10>, .launch = launch<moe_cpu::nvfp4::h2560_i640_e512_k10>};
    return policy;
}
} // namespace ninfer::ops::detail::moe_routed_cpu
