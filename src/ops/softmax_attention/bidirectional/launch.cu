#include "ops/softmax_attention/bidirectional/launch.h"
#include "ops/softmax_attention/bidirectional/kernel.cuh"

#include "core/device.h"

#include <stdexcept>

namespace ninfer::ops::detail::bidirectional {
namespace {

template <int D, int Hq, int Hkv>
void launch_profile(const Tensor& q, const Tensor& k, const Tensor& v,
                    const BidirectionalAttentionPlan& plan, float scale, std::int32_t half_window,
                    Tensor& out, cudaStream_t stream) {
    constexpr int kBr       = kTileRows; // 32
    constexpr int kBc       = 32;
    constexpr int kWarpsQ   = kBr / 16;
    constexpr int kWarpsD   = D / 128;
    constexpr int kThreads  = kWarpsQ * kWarpsD * 32;
    constexpr int kSmemBytes =
        (kBr + kBc) * D * static_cast<int>(sizeof(__nv_bfloat16)) +
        kWarpsQ * kWarpsD * (kBc / 8) * 4 * 32 * static_cast<int>(sizeof(float));

    constexpr auto kernel = bidirectional_flash_kernel<D, Hq, Hkv, kBr, kBc>;
    if constexpr (kSmemBytes > 48 * 1024) {
        static const auto configured = []() {
            CUDA_CHECK(cudaFuncSetAttribute(bidirectional_flash_kernel<D, Hq, Hkv, kBr, kBc>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            kSmemBytes));
            return true;
        }();
        (void)configured;
    }

    const std::int32_t tiles = max_tile_count(plan.max_tokens, plan.max_segments);
    const dim3 grid(static_cast<unsigned>(tiles), static_cast<unsigned>(Hq), 1u);
    kernel<<<grid, kThreads, kSmemBytes, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(k.data),
        static_cast<const __nv_bfloat16*>(v.data),
        static_cast<const TileDescriptor*>(plan.storage.data), scale, half_window,
        static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_prepare_plan(const DeviceRaggedBatch& batch, BidirectionalAttentionPlan& plan,
                         cudaStream_t stream) {
    const std::int32_t tiles = max_tile_count(plan.max_tokens, plan.max_segments);
    prepare_tiles_kernel<kTileRows><<<1, 256, 0, stream>>>(
        static_cast<const std::int32_t*>(batch.cu_seqlens.data),
        static_cast<const std::int32_t*>(batch.num_seqs.data),
        static_cast<const std::int32_t*>(batch.total_tokens.data), plan.max_segments,
        plan.max_tokens, static_cast<TileDescriptor*>(plan.storage.data), tiles);
    CUDA_CHECK(cudaGetLastError());
}

void launch_bidirectional_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                    const BidirectionalAttentionPlan& plan, float scale,
                                    std::int32_t half_window, Tensor& out, cudaStream_t stream) {
    const auto g = plan.geometry;
    if (g.head_dim == 256 && g.query_heads == 4 && g.kv_heads == 2) {
        launch_profile<256, 4, 2>(q, k, v, plan, scale, half_window, out, stream);
        return;
    }
    if (g.head_dim == 512 && g.query_heads == 4 && g.kv_heads == 1) {
        launch_profile<512, 4, 1>(q, k, v, plan, scale, half_window, out, stream);
        return;
    }
    throw std::invalid_argument("bidirectional_attention: unregistered geometry");
}

} // namespace ninfer::ops::detail::bidirectional
