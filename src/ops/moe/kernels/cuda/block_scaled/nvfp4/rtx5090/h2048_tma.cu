#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_tma.cuh"

#include <stdexcept>

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048::tma {
namespace {

template <class S, int BlocksPerSm>
void dispatch_tma_contract(const ExpertMatrixDeviceView& bank, float input_divisor,
                           float product_divisor, const Storage& storage, int max_jobs, int tokens,
                           CudaExecutionView execution) {
    constexpr auto promotion =
        S::gate ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE;
    launch_tma_schedule<S, promotion, BlocksPerSm>(
        bank, input_divisor, product_divisor, storage, max_jobs, tokens, S::gate, execution);
}

} // namespace

bool supports_bank(const ExpertBankDeviceView& bank) {
    return affine_matrix(bank.gate_up, kH, 2 * kI) && affine_matrix(bank.down, kI, kH);
}

void launch_contract(bool gate, int columns, const ExpertMatrixDeviceView& bank,
                     float input_divisor, float product_divisor, const Storage& storage,
                     int max_jobs, int tokens, CudaExecutionView execution) {
    switch (columns) {
    case 32:
        if (gate) {
            // 25.6 KiB SMEM -> 3 CTAs/SM (564 CTAs on PRO 6000 188 SMs, 510 on 5090 170 SMs).
            dispatch_tma_contract<TmaSchedule<true, 32, 64, 2, 2, 1, true, 128>, 3>(
                bank, input_divisor, product_divisor, storage, max_jobs, tokens, execution);
        } else {
            // 23.5 KiB SMEM -> 3 CTAs/SM.
            dispatch_tma_contract<TmaSchedule<false, 32, 128, 2, 4, 1, true, 128>, 3>(
                bank, input_divisor, product_divisor, storage, max_jobs, tokens, execution);
        }
        return;
    case 64:
        if (gate) {
            // 46.1 KiB SMEM (3 stages) -> 2 CTAs/SM (376 CTAs on PRO 6000, 340 on 5090).
            dispatch_tma_contract<TmaSchedule<true, 64, 64, 3, 2, 2, true, 128>, 2>(
                bank, input_divisor, product_divisor, storage, max_jobs, tokens, execution);
        } else {
            // 28.7 KiB SMEM -> 3 CTAs/SM.
            dispatch_tma_contract<TmaSchedule<false, 64, 128, 2, 4, 2, true, 128>, 3>(
                bank, input_divisor, product_divisor, storage, max_jobs, tokens, execution);
        }
        return;
    case 128:
        if (gate) {
            // 77.8 KiB SMEM (Step=256, SWIZZLE_128B) -> 1 CTA/SM (188 PRO 6000 / 170 5090).
            dispatch_tma_contract<TmaSchedule<true, 128, 64, 2, 2, 4, true, 256>, 1>(
                bank, input_divisor, product_divisor, storage, max_jobs, tokens, execution);
        } else {
            // 38.9 KiB SMEM (Step=128) -> 2 CTAs/SM (376 PRO 6000 / 340 5090).
            dispatch_tma_contract<TmaSchedule<false, 128, 128, 2, 4, 2, true, 128>, 2>(
                bank, input_divisor, product_divisor, storage, max_jobs, tokens, execution);
        }
        return;
    case 160:
        if (gate) {
            // 87.0 KiB SMEM (Step=256, SWIZZLE_128B) -> 1 CTA/SM.
            dispatch_tma_contract<TmaSchedule<true, 160, 64, 2, 2, 5, true, 256>, 1>(
                bank, input_divisor, product_divisor, storage, max_jobs, tokens, execution);
        } else {
            // 44.0 KiB SMEM (Step=128) -> 2 CTAs/SM.
            dispatch_tma_contract<TmaSchedule<false, 160, 128, 2, 4, 2, true, 128>, 2>(
                bank, input_divisor, product_divisor, storage, max_jobs, tokens, execution);
        }
        return;
    default:
        throw std::logic_error("nvfp4_h2048: invalid TMA column tile");
    }
}

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048::tma
