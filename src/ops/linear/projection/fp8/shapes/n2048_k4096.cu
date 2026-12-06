#include "ops/linear/projection/fp8/fp8_shapes.h"
#include "core/target.h"
#include "ops/linear/projection/fp8/fp8_launch.cuh"

// FP8_E4M3FN_ROW_FP32 [2048,4096]: Qwen4 GDN and QSA output projections.
namespace ninfer::ops::detail {
namespace {
using Geometry  = Fp8Geometry<2048, 4096>;
using Scale     = float;
using Gemv   = Fp8A16GemvSchedule<8, 2, 8, 4, Fp8CodeCache::Default, 2, 2>;
using T64R16 = Fp8A8MmaSchedule<64, 16, 128, 2, 2, 3, 2, Cache::cg, Cache::cg,
                                Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>;
using T64R32 = Fp8A8MmaSchedule<64, 32, 128, 2, 2, 3, 2, Cache::cg, Cache::cg,
                                Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>;
using Tma64x128 = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
using MidBulk   = Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1>;
using Bulk      = Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1>;

template <int Tokens>
void decode(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    // One output row per warp gives this narrow projection enough independent CTAs.
    using Tile = Fp8A16SimtSchedule<4, 1, 8, Tokens, 4, Fp8SimtActivationAccess::TokenPacked,
                                    Fp8CodeCache::Default, 2, Fp8SimtBlockOrder::RowsContiguous, 2>;
    fp8_linear_a16_simt<Geometry, Tokens, Tile, true, Scale>(x, weight, out, stream);
}

void launch_a16(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens == 1) return fp8_linear_a16_gemv<Geometry, Gemv, Scale>(x, weight, out, stream);
#if NINFER_TARGET_RTX5090
    if (tokens == 2) return decode<2>(x, weight, out, stream);
    if (tokens == 3) return decode<3>(x, weight, out, stream);
#endif
    // Single-pass Tensor Core sliced-K MMA eliminates the M=8..48 multi-pass SIMT wall
    // (3x reads at M=24) while keeping exact A16 FP32 accumulation and zero workspace.
    if (tokens <= 8)
        return fp8_linear_a16_sliced_k<Geometry, Fp8SlicedInstance<8, 8, 2>, Scale>(x, weight, out,
                                                                                    stream);
    if (tokens <= 16)
        return fp8_linear_a16_sliced_k<Geometry, Fp8SlicedInstance<16, 8, 2>, Scale>(x, weight, out,
                                                                                     stream);
    if (tokens <= 32)
        return fp8_linear_a16_sliced_k<Geometry, Fp8SlicedInstance<32, 8, 2>, Scale>(x, weight, out,
                                                                                     stream);
    if (tokens <= 48)
        return fp8_linear_a16_sliced_k<Geometry, Fp8SlicedInstance<48, 4, 2>, Scale>(x, weight, out,
                                                                                     stream);
    if (tokens <= 64)
        return fp8_linear_a16_sliced_k<Geometry, Fp8SlicedInstance<64, 4, 2>, Scale>(x, weight, out,
                                                                                     stream);
    if (tokens <= 128)
        return fp8_linear_a16_mma<Geometry, Fp8A16MmaSchedule<64, 64, 128, 32, 16, 2, 2>, Scale>(
            x, weight, out, stream);
    fp8_linear_a16_mma<Geometry, Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>, Scale>(x, weight, out,
                                                                               stream);
}

void launch_a8(const Tensor& x, const Weight& weight, Tensor& out, Fp8A8Workspace scratch,
               cudaStream_t stream) {
    if (x.ne[1] <= 32)
        return launch_fp8_a8<Geometry, Fp8A8T32R32K128, Scale>(x, weight, out, scratch, stream);
    if (x.ne[1] <= 64)
        return launch_fp8_a8<Geometry, T64R16, Scale>(x, weight, out, scratch, stream);
    if (x.ne[1] <= 128)
        return launch_fp8_a8<Geometry, T64R32, Scale>(x, weight, out, scratch, stream);
    if (x.ne[1] <= 640)
        return launch_fp8_a8_tma<Geometry, Tma64x128, Scale>(x, weight, out, scratch, stream);
    if (x.ne[1] <= 1536)
        return launch_fp8_a8_tma<Geometry, MidBulk, Scale>(x, weight, out, scratch, stream);
    launch_fp8_a8_tma<Geometry, Bulk, Scale>(x, weight, out, scratch, stream);
}

bool uses_a8(std::int32_t, std::int32_t max_tokens) { return max_tokens > 48; }

std::size_t partial_capacity_bytes(std::int32_t) { return 0; }

} // namespace

const Fp8LinearShape kFp8F32N2048K4096{2048,    4096,    launch_a16,           launch_a8,
                                       uses_a8, partial_capacity_bytes, QType::FP8_E4M3FN_ROW_FP32};
} // namespace ninfer::ops::detail
