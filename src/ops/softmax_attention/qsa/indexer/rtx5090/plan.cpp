#include "ops/softmax_attention/qsa/indexer/plan.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>

namespace ninfer::ops::detail::qsa {
namespace {
constexpr int kLargeL2ThresholdBytes = 112 << 20;

int current_device_l2_bytes() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0) return 0;
    static std::array<std::atomic<int>, 32> cached{};
    if (device < int(cached.size())) {
        const int value = cached[device].load(std::memory_order_relaxed);
        if (value > 0) return value;
    }
    int l2_bytes = 0;
    if (cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, device) != cudaSuccess ||
        l2_bytes <= 0)
        return 0;
    if (device < int(cached.size())) cached[device].store(l2_bytes, std::memory_order_relaxed);
    return l2_bytes;
}
} // namespace

int indexer_window_capacity(int) {
    return current_device_l2_bytes() >= kLargeL2ThresholdBytes ? kIndexerLargeL2WindowQueries
                                                               : kIndexerMaxWindowQueries;
}

IndexerWindowPlan select_indexer_window(IndexerPlan plan, int width, int batch, int sms, bool) {
    const int slots = width * batch;
    if (plan.partitions == 0) return {0, 0, indexer_workers(2, sms, slots)};
    const int tile = width <= 4  ? 4
                   : width <= 8  ? 8
                   : width <= 16 ? 16
                   : width <= 32 ? 32
                   : width <= 64 ? 64
                                 : 128;
    const int stages = tile >= 32 ? 2 : 1;
    const auto tasks =
        std::int64_t(batch) * ((width + tile - 1) / tile) * (plan.columns / kIndexerKeyTile);
    const int score_waves = tile == 128 ? 1
                          : tile == 64  ? 2
                          : width <= 2 || width > 32 || batch > 8 ? 4
                                                                  : 2;
    const int select_waves = width > 32 ? 4 : 2;
    return {tile, indexer_workers(score_waves, sms, tasks),
            indexer_workers(select_waves, sms, std::int64_t(slots) * plan.partitions), stages};
}

} // namespace ninfer::ops::detail::qsa
