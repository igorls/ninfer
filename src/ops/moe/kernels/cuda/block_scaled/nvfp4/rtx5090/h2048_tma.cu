#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_tma.cuh"

#include <stdexcept>

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048::tma {
namespace {

template <class S, int BlocksPerSm>
void dispatch_tma_contract(const ExpertMatrixDeviceView& bank, float input_divisor,
                           float product_divisor, const Storage& storage, int max_jobs, int tokens,
                           CudaExecutionView execution) {
    // At Step=128 (64-byte K boxes), L2 128B promotion prefetches the adjacent K-step into L2.
    constexpr auto promotion = (S::gate || S::step_k == 128)
                                   ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                                   : CU_TENSOR_MAP_L2_PROMOTION_NONE;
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
    case 16:
        if (gate) {
            // M = 17..48 (e.g. B=8 MTP-2 M=24): 22.6 KiB SMEM, 4 consumer + 1 producer warps ->
            // 4 CTAs/SM (752 resident CTAs on PRO 6000 188 SMs / 680 on 5090 170 SMs), dynamic
            // hardware work scheduling across variable job.columns with zero SM tail imbalance.
            dispatch_tma_contract<TmaSchedule<true, 16, 64, 2, 4, 1, false, 128>, 4>(
                bank, input_divisor, product_divisor, storage, max_jobs, tokens, execution);
        } else {
            // 20.6 KiB SMEM, 4 consumer + 1 producer warps -> 4 CTAs/SM, dynamic scheduling.
            dispatch_tma_contract<TmaSchedule<false, 16, 128, 2, 4, 1, false, 128>, 4>(
                bank, input_divisor, product_divisor, storage, max_jobs, tokens, execution);
        }
        return;
    case 32:
        if (gate) {
            // M = 49..64 (e.g. B=8 DFlash2 M=64): 25.1 KiB SMEM, 4 consumer + 1 producer warps ->
            // 3 CTAs/SM (564 CTAs on PRO 6000 / 510 on 5090, 2x more consumer warps/SM than 96t).
            dispatch_tma_contract<TmaSchedule<true, 32, 64, 2, 4, 1, true, 128>, 3>(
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
            // 28.7 KiB SMEM, 288t (~102 regs) -> 2 CTAs/SM (matches true register residency).
            dispatch_tma_contract<TmaSchedule<false, 64, 128, 2, 4, 2, true, 128>, 2>(
                bank, input_divisor, product_divisor, storage, max_jobs, tokens, execution);
        }
        return;
    case 128:
        if (gate) {
            // 77.8 KiB SMEM (Step=256, SWIZZLE_128B) -> 1 CTA/SM (188 PRO 6000 / 170 5090).
            dispatch_tma_contract<TmaSchedule<true, 128, 64, 2, 2, 4, true, 256>, 1>(
                bank, input_divisor, product_divisor, storage, max_jobs, tokens, execution);
        } else {
            // 38.9 KiB SMEM (Step=128), 288t (~148 regs) -> 1 CTA/SM.
            dispatch_tma_contract<TmaSchedule<false, 128, 128, 2, 4, 2, true, 128>, 1>(
                bank, input_divisor, product_divisor, storage, max_jobs, tokens, execution);
        }
        return;
    case 160:
        if (gate) {
            // 87.0 KiB SMEM (Step=256, SWIZZLE_128B) -> 1 CTA/SM.
            dispatch_tma_contract<TmaSchedule<true, 160, 64, 2, 2, 5, true, 256>, 1>(
                bank, input_divisor, product_divisor, storage, max_jobs, tokens, execution);
        } else {
            // 44.0 KiB SMEM (Step=128), 288t (~168 regs) -> 1 CTA/SM.
            dispatch_tma_contract<TmaSchedule<false, 160, 128, 2, 4, 2, true, 128>, 1>(
                bank, input_divisor, product_divisor, storage, max_jobs, tokens, execution);
        }
        return;
    default:
        throw std::logic_error("nvfp4_h2048: invalid TMA column tile");
    }
}

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048::tma
