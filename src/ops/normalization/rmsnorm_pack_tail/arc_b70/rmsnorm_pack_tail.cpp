#include "ninfer/ops/rmsnorm_pack_tail.h"

#include "core/device.h"
#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kSubGroupSize = 16;
constexpr int kWorkGroupSize = 256;
constexpr int kSubGroupsPerWg = kWorkGroupSize / kSubGroupSize;

inline float bf16_bits_to_f32(std::uint16_t bits) noexcept {
    return sycl::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

inline std::uint16_t f32_to_bf16_bits(float value) noexcept {
    const std::uint32_t u = sycl::bit_cast<std::uint32_t>(value);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<std::uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline void unpack_u4_bf16(sycl::uint4 packed, float (&out)[8]) noexcept {
    const std::uint32_t w[4] = {packed.x(), packed.y(), packed.z(), packed.w()};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i]     = bf16_bits_to_f32(static_cast<std::uint16_t>(w[i] & 0xffffu));
        out[2 * i + 1] = bf16_bits_to_f32(static_cast<std::uint16_t>(w[i] >> 16));
    }
}

inline sycl::uint4 pack_u4_bf16(const float (&vals)[8]) noexcept {
    std::uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t lo = f32_to_bf16_bits(vals[2 * i]);
        const std::uint32_t hi = f32_to_bf16_bits(vals[2 * i + 1]);
        w[i]                   = lo | (hi << 16);
    }
    return sycl::uint4(w[0], w[1], w[2], w[3]);
}

template <int Hidden>
struct RmsNormPackTailKernel;

template <int Hidden>
void launch_rmsnorm_pack_tail(const Tensor& input, const Tensor& weight, float epsilon,
                              Tensor& output, sycl::queue& q) {
    static constexpr int kVectors  = Hidden / 8;
    static constexpr int kMaxIters = (kVectors + kWorkGroupSize - 1) / kWorkGroupSize;
    static_assert(Hidden % 8 == 0);
    static_assert(kMaxIters <= 4);

    const int width        = input.ne[1];
    const int batch        = input.ne[2];
    const int tail_columns = output.ne[1] / batch;
    const std::size_t total_columns =
        static_cast<std::size_t>(tail_columns) * static_cast<std::size_t>(batch);

    const auto* input_ptr  = static_cast<const sycl::uint4*>(input.data);
    const auto* weight_ptr = static_cast<const sycl::uint4*>(weight.data);
    auto* output_ptr       = static_cast<sycl::uint4*>(output.data);

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> sg_sums(sycl::range<1>{kSubGroupsPerWg}, cgh);

        cgh.parallel_for<RmsNormPackTailKernel<Hidden>>(
            sycl::nd_range<1>{total_columns * static_cast<std::size_t>(kWorkGroupSize),
                              static_cast<std::size_t>(kWorkGroupSize)},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                auto wg       = it.get_group();
                auto sg       = it.get_sub_group();
                const int tid = static_cast<int>(it.get_local_linear_id());
                const int sg_id = tid >> 4;
                const int lane  = tid & 15;

                const std::size_t out_col = it.get_group_linear_id();
                const std::size_t b       = out_col / static_cast<std::size_t>(tail_columns);
                const std::size_t tail    = out_col - b * static_cast<std::size_t>(tail_columns);
                // Anchor column 0 is never read.
                const std::size_t in_col = b * static_cast<std::size_t>(width) + tail + 1u;

                const sycl::uint4* row_in  = input_ptr + in_col * kVectors;
                sycl::uint4* row_out       = output_ptr + out_col * kVectors;

                sycl::uint4 x_raw[kMaxIters];
                sycl::uint4 w_raw[kMaxIters];
                float local_sum = 0.0f;

#pragma unroll
                for (int iter = 0; iter < kMaxIters; ++iter) {
                    const int vec = tid + iter * kWorkGroupSize;
                    if (vec < kVectors) {
                        const sycl::uint4 xv = row_in[vec];
                        const sycl::uint4 wv = weight_ptr[vec];
                        x_raw[iter]          = xv;
                        w_raw[iter]          = wv;
                        float xf[8];
                        unpack_u4_bf16(xv, xf);
#pragma unroll
                        for (int j = 0; j < 8; ++j) { local_sum = sycl::fma(xf[j], xf[j], local_sum); }
                    }
                }

                const float sg_sum = sycl::reduce_over_group(sg, local_sum, sycl::plus<float>());
                if (lane == 0) { sg_sums[sg_id] = sg_sum; }
                sycl::group_barrier(wg);

                // Every sub-group reads all 16 partial sums (16 lanes == 16 SGs) after 1 barrier.
                const float total_sum =
                    sycl::reduce_over_group(sg, sg_sums[lane], sycl::plus<float>());
                const float inv =
                    sycl::rsqrt(total_sum * (1.0f / static_cast<float>(Hidden)) + epsilon);

#pragma unroll
                for (int iter = 0; iter < kMaxIters; ++iter) {
                    const int vec = tid + iter * kWorkGroupSize;
                    if (vec < kVectors) {
                        float xf[8], wf[8], yf[8];
                        unpack_u4_bf16(x_raw[iter], xf);
                        unpack_u4_bf16(w_raw[iter], wf);
#pragma unroll
                        for (int j = 0; j < 8; ++j) { yf[j] = xf[j] * inv * wf[j]; }
                        row_out[vec] = pack_u4_bf16(yf);
                    }
                }
            });
    });
}

void require_bf16_contiguous_aligned(const Tensor& tensor, const char* name) {
    if (tensor.dtype != DType::BF16 || !tensor.is_contiguous() || tensor.data == nullptr ||
        (reinterpret_cast<std::uintptr_t>(tensor.data) & 15u) != 0) {
        throw std::invalid_argument(std::string("rmsnorm_pack_tail: ") + name +
                                    " must be contiguous 16-byte-aligned BF16");
    }
}

} // namespace

void rmsnorm_pack_tail(const Tensor& input, const Tensor& weight, float epsilon, Tensor& output,
                       CudaExecutionView execution) {
    if (input.device != execution.device() || weight.device != execution.device() ||
        output.device != execution.device()) {
        throw std::invalid_argument(
            "rmsnorm_pack_tail: operands must belong to the execution device");
    }
    if (!(epsilon > 0.0f) || !std::isfinite(epsilon)) {
        throw std::invalid_argument("rmsnorm_pack_tail: epsilon must be positive and finite");
    }
    require_bf16_contiguous_aligned(input, "input");
    require_bf16_contiguous_aligned(weight, "weight");
    require_bf16_contiguous_aligned(output, "output");

    const std::int32_t batch = input.ne[2];
    const std::int32_t width = input.ne[1];
    const int hidden         = input.ne[0];
    if ((hidden != 2048 && hidden != 2304 && hidden != 4096 && hidden != 5120 && hidden != 6656) ||
        (width < 2 || width > 16) || batch < 1 || input.ne[3] != 1) {
        throw std::invalid_argument(
            "rmsnorm_pack_tail: invalid [H,W,B] geometry or flattened output extent");
    }
    if (weight.ne[0] != hidden || weight.ne[1] != 1 || weight.ne[2] != 1 || weight.ne[3] != 1) {
        throw std::invalid_argument("rmsnorm_pack_tail: weight must have shape [H]");
    }
    if (output.ne[0] != hidden || output.ne[1] < batch || output.ne[1] % batch != 0 ||
        output.ne[1] / batch >= width || output.ne[2] != 1 || output.ne[3] != 1) {
        throw std::invalid_argument(
            "rmsnorm_pack_tail: output must have shape [H,g*B] with 1 <= g < W");
    }

    const common::operand::Range ranges[]{
        common::operand::range(input.data, input.bytes(), "rmsnorm_pack_tail"),
        common::operand::range(weight.data, weight.bytes(), "rmsnorm_pack_tail"),
        common::operand::range(output.data, output.bytes(), "rmsnorm_pack_tail"),
    };
    common::operand::disjoint(ranges, "rmsnorm_pack_tail");

    auto& q = sycl_detail::queue_from(execution);
    switch (hidden) {
    case 2048:
        launch_rmsnorm_pack_tail<2048>(input, weight, epsilon, output, q);
        break;
    case 2304:
        launch_rmsnorm_pack_tail<2304>(input, weight, epsilon, output, q);
        break;
    case 4096:
        launch_rmsnorm_pack_tail<4096>(input, weight, epsilon, output, q);
        break;
    case 5120:
        launch_rmsnorm_pack_tail<5120>(input, weight, epsilon, output, q);
        break;
    case 6656:
        launch_rmsnorm_pack_tail<6656>(input, weight, epsilon, output, q);
        break;
    default:
        throw std::invalid_argument("rmsnorm_pack_tail: unsupported hidden size");
    }
}

} // namespace ninfer::ops
