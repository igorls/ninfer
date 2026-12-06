#include "ops/linear/projection/fp8/fp8_launch.cuh"
#include "ops/linear/projection/fp8/fp8_shapes.h"

// Row-scaled FP8 [248320, 2048] lm_head projection for Qwen4-35B-A3B.
// Tuned for both RTX PRO 6000 Blackwell (188 SMs) and RTX 5090 (170 SMs):
//   - M=1:     Streaming FP8 GEMV (15,520 CTAs, zero L2 weight pollution)
//   - M=2..16: Tensor-Core sliced-K MMA (single-pass weight reads, zero SIMT multi-pass)
//   - M>=17:   TMA FP8 A8 Tensor Cores when AllowA8; A16 MMA + tail split when A16Only.
namespace ninfer::ops::detail {
namespace {

using Geometry = Fp8Geometry<248320, 2048>;

template <class Schedule, class Tag>
struct N248320K2048Schedule : Schedule {};

struct Bf16Tag {};
struct Fp32Tag {};

template <class Tag>
using GemvSchedule = N248320K2048Schedule<
    Fp8A16GemvSchedule<8, 2, 8, 4, Fp8CodeCache::Streaming, 2, 2>, Tag>;

template <class Tag>
using Sliced8 = N248320K2048Schedule<Fp8SlicedInstance<8, 2, 1>, Tag>;
template <class Tag>
using Sliced16 = N248320K2048Schedule<Fp8SlicedInstance<16, 4, 2>, Tag>;

template <class Tag>
using Small32 = N248320K2048Schedule<Fp8A16MmaSchedule<64, 32, 128, 16, 16, 2, 2>, Tag>;
template <class Tag>
using Tail64 = N248320K2048Schedule<Fp8A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>, Tag>;
template <class Tag>
using Tail96 = N248320K2048Schedule<Fp8A16MmaSchedule<64, 96, 64, 64, 16, 2, 2>, Tag>;
template <class Tag>
using Main128 = N248320K2048Schedule<Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>, Tag>;

template <class Tag>
using A8Tma32 = N248320K2048Schedule<Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>, Tag>;
template <class Tag>
using A8Tma64 = N248320K2048Schedule<Fp8A8TmaMmaSchedule<64, 64, 128, 2, 2, 3, 2>, Tag>;
template <class Tag>
using A8Tma128 = N248320K2048Schedule<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>, Tag>;
template <class Tag>
using A8TmaBulk = N248320K2048Schedule<Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1>, Tag>;

template <class Scale, class Tag>
void launch_small(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens == 1) return fp8_linear_a16_gemv<Geometry, GemvSchedule<Tag>, Scale>(x, w, out, stream);
    if (tokens <= 8) {
        const LinearBf16Output output{static_cast<__nv_bfloat16*>(out.data), Geometry::kOutputRows};
        return launch_fp8_a16_sliced_k_mma<
            Fp8ScheduleInstance<Sliced8<Tag>, Geometry::kInputRows, 8>>(
            fp8_a16_operands<Scale>(x, w), output, LinearIdentityEpilogue{}, stream);
    }
    if (tokens <= 16) {
        const LinearBf16Output output{static_cast<__nv_bfloat16*>(out.data), Geometry::kOutputRows};
        return launch_fp8_a16_sliced_k_mma<
            Fp8ScheduleInstance<Sliced16<Tag>, Geometry::kInputRows, 16>>(
            fp8_a16_operands<Scale>(x, w), output, LinearIdentityEpilogue{}, stream);
    }
    fp8_linear_a16_mma<Geometry, Small32<Tag>, Scale>(x, w, out, stream);
}

template <class Scale, class Tag>
void launch_tail(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    if (x.ne[1] <= 32) return launch_small<Scale, Tag>(x, w, out, stream);
    if (x.ne[1] <= 64) return fp8_linear_a16_mma<Geometry, Tail64<Tag>, Scale>(x, w, out, stream);
    fp8_linear_a16_mma<Geometry, Tail96<Tag>, Scale>(x, w, out, stream);
}

template <class Scale, class Tag>
void launch_a16(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    if (tokens <= 96) return launch_tail<Scale, Tag>(x, w, out, stream);
    if ((tokens > 160 && tokens <= 192) || (tokens > 256 && tokens <= 288))
        return fp8_linear_a16_mma<Geometry, Tail96<Tag>, Scale>(x, w, out, stream);

    const std::int32_t tail = tokens % Main128<Tag>::kBlockTokens;
    if (tokens <= Main128<Tag>::kBlockTokens || tail == 0 || tail > 96)
        return fp8_linear_a16_mma<Geometry, Main128<Tag>, Scale>(x, w, out, stream);

    const std::int32_t prefix = tokens - tail;
    Tensor output_prefix      = out.slice(1, 0, prefix);
    fp8_linear_a16_mma<Geometry, Main128<Tag>, Scale>(x.slice(1, 0, prefix), w, output_prefix,
                                                      stream);
    Tensor output_tail = out.slice(1, prefix, tail);
    launch_tail<Scale, Tag>(x.slice(1, prefix, tail), w, output_tail, stream);
}

template <class Scale, class Tag>
void launch_a8(const Tensor& x, const Weight& w, Tensor& out, Fp8A8Workspace scratch,
               cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    if (tokens <= 32) return launch_fp8_a8_tma<Geometry, A8Tma32<Tag>, Scale>(x, w, out, scratch, stream);
    if (tokens <= 64) return launch_fp8_a8_tma<Geometry, A8Tma64<Tag>, Scale>(x, w, out, scratch, stream);
    if (tokens <= 128) return launch_fp8_a8_tma<Geometry, A8Tma128<Tag>, Scale>(x, w, out, scratch, stream);
    launch_fp8_a8_tma<Geometry, A8TmaBulk<Tag>, Scale>(x, w, out, scratch, stream);
}

bool uses_a8(std::int32_t, std::int32_t max_tokens) { return max_tokens >= 17; }

std::size_t partial_capacity_bytes(std::int32_t) { return 0; }

} // namespace

const Fp8LinearShape kFp8N248320K2048{248320,
                                      2048,
                                      launch_a16<__nv_bfloat16, Bf16Tag>,
                                      launch_a8<__nv_bfloat16, Bf16Tag>,
                                      uses_a8,
                                      partial_capacity_bytes,
                                      QType::FP8_E4M3FN_ROW_BF16};

const Fp8LinearShape kFp8F32N248320K2048{248320,
                                         2048,
                                         launch_a16<float, Fp32Tag>,
                                         launch_a8<float, Fp32Tag>,
                                         uses_a8,
                                         partial_capacity_bytes,
                                         QType::FP8_E4M3FN_ROW_FP32};

} // namespace ninfer::ops::detail
