#pragma once

#include "core/device.h"
#include "core/pdl.cuh"

#include <utility>

namespace ninfer::ops::detail::moe_cuda::block_scaled {

// Launches one kernel of the block-scaled MoE chain. A programmatic launch lets the kernel be
// scheduled while the kernel launched immediately before it on the stream is still running;
// such a kernel calls pdl::wait_for_dependencies() before it reads anything, so every kernel
// after it is still ordered behind the whole chain.
template <class... KernelArgs, class... CallArgs>
void launch_chained(bool programmatic, dim3 grid, dim3 block, cudaStream_t stream,
                    void (*kernel)(KernelArgs...), CallArgs&&... args) {
    if (programmatic) {
        CUDA_CHECK(pdl::launch_dependent({grid, block, 0, stream}, kernel,
                                         std::forward<CallArgs>(args)...));
        return;
    }
    cudaLaunchConfig_t config{};
    config.gridDim  = grid;
    config.blockDim = block;
    config.stream   = stream;
    CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, std::forward<CallArgs>(args)...));
}

} // namespace ninfer::ops::detail::moe_cuda::block_scaled
