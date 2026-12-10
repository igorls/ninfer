#pragma once

#include "core/pdl.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/host/launch.h"
#include "ops/common/numeric/math.cuh"
#include "ops/common/quant/nvfp4.cuh"
#include "ops/moe/kernels/cuda/block_scaled/launch.h"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_engine.h"

#include <climits>
#include <cuda.h>
#include <numeric>
#include <stdexcept>

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048::tma {

inline constexpr int kH = Shape::hidden;
inline constexpr int kI = Shape::intermediate;
inline constexpr int kE = Shape::experts;
inline constexpr int kK = Shape::top_k;

// 64-byte alignment: SM120a TMA requires 64, and MSVC cannot pass parameters aligned > 64 bytes
// by value.
struct alignas(64) Maps {
    CUtensorMap codes;
    CUtensorMap weights;
    CUtensorMap input_scales;
    CUtensorMap weight_scales;
};

template <bool Gate, int Columns, int Features, int Stages, int RowWarps, int TokenWarps,
          bool Persistent = true, int Step = 128>
struct TmaSchedule {
    static constexpr bool gate       = Gate;
    static constexpr bool persistent = Persistent;
    static constexpr int columns     = Columns;
    static constexpr int features    = Features;
    static constexpr int stages      = Stages;
    static constexpr int step_k      = Step;
    static_assert(Step == 128 || Step == 256);
    static_assert(Stages >= 2);

    static constexpr int k                = Gate ? kH : kI;
    static constexpr int code_bytes       = step_k / 2;
    static constexpr int steps            = k / step_k;
    static constexpr int scale_step       = step_k / 64;
    static constexpr int scale_box_rows   = scale_step * 32;
    static constexpr int scale_box_bytes  = 16 * scale_box_rows;
    static constexpr int scale_pack_steps = 256 / step_k;
    static_assert(!Persistent || steps % 2 == 0);

    static constexpr int rows               = Gate ? kI : kH;
    static constexpr int branches           = Gate ? 2 : 1;
    static constexpr int row_warps          = RowWarps;
    static constexpr int token_warps        = TokenWarps;
    static constexpr int warps              = RowWarps * TokenWarps;
    static constexpr bool redistribute_regs = (warps == 16);
    static constexpr int producer_warps     = redistribute_regs ? 4 : 1;
    static constexpr int threads            = (warps + producer_warps) * 32;
    static constexpr int warp_columns       = Columns / TokenWarps;
    static constexpr int warp_features      = Features / RowWarps;
    static constexpr int mmas_tokens        = warp_columns / 16;
    static constexpr int mmas_rows          = warp_features / 8;
    static constexpr int scale_tiles        = (Features + 127 - std::gcd(Features, 128) + 128) / 128;
    static constexpr int input_scale_stride = Gate ? (kH / 16) : (kI / 16);

    static_assert(rows % Features == 0);
    static_assert(Columns % TokenWarps == 0 && warp_columns % 16 == 0);
    static_assert(Features % RowWarps == 0 && warp_features % (Gate ? 16 : 8) == 0);
    static_assert(input_scale_stride % 16 == 0);
};

template <class S>
struct alignas(128) Tile {
    static constexpr int kTaskRing = 4;
    alignas(128) std::uint8_t input[S::stages][S::columns * S::code_bytes];
    alignas(128) std::uint8_t weights[S::stages][S::branches][S::features * S::code_bytes];
    alignas(128) unsigned input_scales[S::stages][S::columns][4];
    alignas(128) unsigned weight_scales[S::stages][S::branches][S::scale_tiles]
                                       [S::scale_box_bytes / 4];
    std::uint64_t full[S::stages];
    std::uint64_t empty[S::stages];
    std::uint64_t task_full[kTaskRing];
    std::uint64_t task_empty[kTaskRing];
    int task_ring[kTaskRing];
};

__device__ __forceinline__ void tma_load_2d_hint(void* destination, const CUtensorMap* map, int c0,
                                                 int c1, std::uint64_t* barrier,
                                                 std::uint64_t cache_policy) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
        ".L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
        :
        : "r"(common::smem_addr(destination)), "l"(map), "r"(c0), "r"(c1),
          "r"(common::smem_addr(barrier)), "l"(cache_policy)
        : "memory");
}

template <bool StreamWeights>
__device__ __forceinline__ void tma_load_weight(void* destination, const CUtensorMap* map, int c0,
                                                int c1, std::uint64_t* barrier,
                                                std::uint64_t cache_policy) {
    if constexpr (StreamWeights) {
        tma_load_2d_hint(destination, map, c0, c1, barrier, cache_policy);
    } else {
        common::tma_load_2d(destination, map, c0, c1, barrier);
    }
}

inline std::uint32_t bank_slots(const ExpertMatrixDeviceView& bank) {
    return bank.physical_count ? bank.physical_count : static_cast<std::uint32_t>(kE);
}

inline bool affine_matrix(const ExpertMatrixDeviceView& bank, int k, int rows) {
    const std::uint32_t slots = bank_slots(bank);
    if (bank.offsets || slots == 0) return false;
    if (bank.code_stride % (k / 2) != 0 || bank.scale_stride % 16 != 0) return false;
    const std::uint64_t code_rows =
        static_cast<std::uint64_t>(slots - 1) * (bank.code_stride / (k / 2)) + rows;
    const std::uint64_t scale_rows =
        static_cast<std::uint64_t>(slots - 1) * (bank.scale_stride / 16) +
        static_cast<std::uint64_t>(rows) * k / 256;
    return code_rows <= static_cast<std::uint64_t>(INT_MAX) &&
           scale_rows <= static_cast<std::uint64_t>(INT_MAX);
}

inline CUtensorMap make_map(const void* storage, std::uint64_t columns, std::uint64_t rows,
                            std::uint32_t box_columns, std::uint32_t box_rows,
                            CUtensorMapSwizzle swizzle,
                            CUtensorMapL2promotion promotion = CU_TENSOR_MAP_L2_PROMOTION_NONE) {
    CUtensorMap map{};
    const std::uint64_t dimensions[]{columns, rows};
    const std::uint64_t strides[]{columns};
    const std::uint32_t box[]{box_columns, box_rows};
    const std::uint32_t steps[]{1, 1};
    if (cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(storage),
                               dimensions, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
                               swizzle, promotion,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        throw std::runtime_error("nvfp4_h2048: failed to encode SM120a TMA descriptor");
    }
    return map;
}

template <class S>
__device__ __forceinline__ int swizzle(int row, int column) {
    if constexpr (S::step_k == 128) {
        return row * 64 + (((column >> 4) ^ ((row >> 1) & 3)) << 4);
    } else {
        return row * 128 + (((column >> 4) ^ (row & 7)) << 4);
    }
}

struct Job {
    int expert;
    int relative;
    int packed;
    int columns;
    int row_begin;
    unsigned physical;
};

template <class S>
__device__ __forceinline__ Job get_job(block_scaled::Groups groups, ExpertMatrixDeviceView bank,
                                       int task) {
    constexpr int row_tiles = S::rows / S::features;
    const int j             = task / row_tiles;
    const int e             = groups.job_experts[j];
    const int count         = groups.counts[e];
    int relative            = groups.job_columns[j];
    int row                 = task % row_tiles;
    if constexpr (S::persistent) {
        // Group consecutive column tiles of the same expert to maximize weight L2 reuse.
        const int grouped_tiles = (count + S::columns - 1) / S::columns;
        const int index         = (relative / S::columns) * row_tiles + row;
        row                     = index / grouped_tiles;
        relative                = (index % grouped_tiles) * S::columns;
    }
    return {e,
            relative,
            groups.offsets[e] + relative,
            min(S::columns, count - relative),
            row * S::features,
            bank.expert_indices ? bank.expert_indices[e] : static_cast<unsigned>(e)};
}

template <class S, bool StreamWeights>
__device__ void produce(Tile<S>& tile, const Maps& maps, int input_begin, int code_row,
                        int scale_row, int row_begin, int epoch, std::uint64_t weight_policy,
                        bool& pdl_waited) {
    constexpr int input_bytes  = S::columns * S::code_bytes;
    constexpr int weight_bytes = S::branches * S::features * S::code_bytes +
                                 S::branches * S::scale_tiles * S::scale_box_bytes;
    constexpr int total_bytes  = input_bytes + weight_bytes;
#pragma unroll 1
    for (int kt = 0; kt < S::steps; ++kt) {
        const int step         = (S::persistent ? epoch * S::steps : 0) + kt;
        const int stage        = step % S::stages;
        const int scale_slot   = (step / S::scale_pack_steps) % S::stages;
        const int phase        = 1 ^ ((step / S::stages) & 1);
        common::cta_mbarrier_wait(&tile.empty[stage], phase);
        const bool read_scales = (kt % S::scale_pack_steps) == 0;
        const int scale_bytes  = read_scales ? S::columns * 16 : 0;
        auto* full             = &tile.full[stage];

        if (!pdl_waited) {
            // Overlap Stage-0 read-only weight TMA loads with the predecessor kernel's tail
            // before waiting on PDL for dependent activation inputs (input_codes/product_codes).
            common::cta_mbarrier_expect_tx(full, weight_bytes);
#pragma unroll
            for (int b = 0; b < S::branches; ++b) {
                const int row = row_begin + b * S::rows;
                tma_load_weight<StreamWeights>(tile.weights[stage][b], &maps.weights,
                                               kt * S::code_bytes, code_row + row, full,
                                               weight_policy);
#pragma unroll
                for (int m = 0; m < S::scale_tiles; ++m) {
                    const int scale = ((row / 128 + m) * (S::k / 64) + kt * S::scale_step) * 32;
                    tma_load_weight<StreamWeights>(tile.weight_scales[stage][b][m],
                                                   &maps.weight_scales, 0, scale_row + scale, full,
                                                   weight_policy);
                }
            }
            pdl::wait_for_dependencies();
            pdl_waited = true;
            common::cta_mbarrier_arrive_expect_tx(full, input_bytes + scale_bytes);
            common::tma_load_2d(tile.input[stage], &maps.codes, kt * S::code_bytes, input_begin,
                                full);
            if (read_scales) {
                common::tma_load_2d(tile.input_scales[scale_slot], &maps.input_scales,
                                    (kt / S::scale_pack_steps) * 16, input_begin, full);
            }
            continue;
        }

        common::cta_mbarrier_arrive_expect_tx(full, total_bytes + scale_bytes);
        common::tma_load_2d(tile.input[stage], &maps.codes, kt * S::code_bytes, input_begin, full);
#pragma unroll
        for (int b = 0; b < S::branches; ++b) {
            const int row = row_begin + b * S::rows;
            tma_load_weight<StreamWeights>(tile.weights[stage][b], &maps.weights,
                                           kt * S::code_bytes, code_row + row, full, weight_policy);
#pragma unroll
            for (int m = 0; m < S::scale_tiles; ++m) {
                const int scale = ((row / 128 + m) * (S::k / 64) + kt * S::scale_step) * 32;
                tma_load_weight<StreamWeights>(tile.weight_scales[stage][b][m],
                                               &maps.weight_scales, 0, scale_row + scale, full,
                                               weight_policy);
            }
        }
        if (read_scales) {
            common::tma_load_2d(tile.input_scales[scale_slot], &maps.input_scales,
                                (kt / S::scale_pack_steps) * 16, input_begin, full);
        }
    }
}

template <class S>
__device__ void consume(Tile<S>& tile, int row_begin, int lane, int warp, int columns,
                        float (&acc)[S::mmas_tokens][S::branches][S::mmas_rows][4], int epoch) {
    const int warp_m       = warp / S::row_warps;
    const int warp_n       = warp % S::row_warps;
    const int a_row        = (lane & 7) + (((lane >> 3) & 1) * 8);
    const int a_byte       = (lane >> 4) * 16;
    const int b_row        = lane & 7;
    const int b_byte       = ((lane >> 3) & 1) * 16;
    const int a_scale_row  = ((lane & 1) * 8) + (lane >> 2);
    const int b_scale_row  = lane >> 2;
    const int column_begin = warp_m * S::warp_columns;

#pragma unroll 1
    for (int kt = 0; kt < S::steps; ++kt) {
        const int step       = (S::persistent ? epoch * S::steps : 0) + kt;
        const int stage      = step % S::stages;
        const int scale_slot = (step / S::scale_pack_steps) % S::stages;
        common::cta_mbarrier_wait(&tile.full[stage], (step / S::stages) & 1);
        if (column_begin >= columns) {
            common::cta_mbarrier_arrive(&tile.empty[stage]);
            continue;
        }
#pragma unroll
        for (int half = 0; half < S::scale_step; ++half) {
            unsigned a[S::mmas_tokens][4];
            unsigned ax[S::mmas_tokens];
#pragma unroll
            for (int m = 0; m < S::mmas_tokens; ++m) {
                const int base = column_begin + m * 16;
                if (base >= columns) continue;
                const auto* ptr = tile.input[stage] + swizzle<S>(base + a_row, half * 32 + a_byte);
                common::ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3], common::smem_addr(ptr));
                ax[m] = tile.input_scales[scale_slot][base + a_scale_row]
                                         [(kt % S::scale_pack_steps) * S::scale_step + half];
            }
#pragma unroll
            for (int b = 0; b < S::branches; ++b) {
                const auto load_weight = [&](int n) {
                    uint3 fragment;
                    const int base = warp_n * S::warp_features + n * 8;
                    const auto* ptr =
                        tile.weights[stage][b] + swizzle<S>(base + b_row, half * 32 + b_byte);
                    common::ldmatrix_x2(fragment.x, fragment.y, common::smem_addr(ptr));
                    const int row   = (row_begin & 127) + base + b_scale_row;
                    const int index = (half * 32 + (row & 31)) * 4 + ((row & 127) >> 5);
                    fragment.z      = tile.weight_scales[stage][b][row / 128][index];
                    return fragment;
                };
                auto weight = load_weight(0);
#pragma unroll
                for (int n = 0; n < S::mmas_rows; ++n) {
                    const auto current = weight;
                    if (n + 1 < S::mmas_rows) weight = load_weight(n + 1);
#pragma unroll
                    for (int m = 0; m < S::mmas_tokens; ++m) {
                        if (column_begin + m * 16 >= columns) continue;
                        auto& d = acc[m][b][n];
                        common::mma_nvfp4_e4m3(d[0], d[1], d[2], d[3], a[m][0], a[m][1], a[m][2],
                                               a[m][3], current.x, current.y, ax[m], current.z);
                    }
                }
            }
        }
        // LDMATRIX and scale loads use the generic proxy; the next TMA write uses the async proxy.
        // Order every lane's reads across that boundary and have each reader lane supply its own
        // release arrival before the producer can reuse this stage.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        common::cta_mbarrier_arrive(&tile.empty[stage]);
    }
}

struct EncodedProduct {
    uint2 codes;
    std::uint8_t scale;
};

__device__ __forceinline__ EncodedProduct encode_product_quad(float2 a, float2 b, float divisor,
                                                              int lane) {
    const unsigned quad_mask = 0xfu << (lane & ~3);
    float largest = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
    largest       = fmaxf(largest, __shfl_xor_sync(quad_mask, largest, 1));
    largest       = fmaxf(largest, __shfl_xor_sync(quad_mask, largest, 2));
    const std::uint8_t scale = common::nvfp4_activation_scale(largest, divisor);
    const unsigned a_code    = common::quantize_nvfp4_activation_pair(a, divisor, scale);
    const unsigned b_code    = common::quantize_nvfp4_activation_pair(b, divisor, scale);
    unsigned pair            = (a_code | (b_code << 16)) << ((lane & 1) * 8);
    pair |= __shfl_xor_sync(quad_mask, pair, 1);
    const unsigned other = __shfl_xor_sync(quad_mask, pair, 2);
    const unsigned lo    = (pair & 0xffffu) | (other << 16);
    const unsigned hi    = (pair >> 16) | (other & 0xffff0000u);
    return {make_uint2(lo, hi), scale};
}

__device__ __forceinline__ float rescale_tma(float v, float factor, float input_divisor,
                                             float weight_divisor) {
    return isfinite(factor) && factor != 0.0F
               ? v * factor
               : static_cast<float>(static_cast<double>(v) / input_divisor / weight_divisor);
}

template <class S>
__device__ void emit_gate(const Job& job, const ExpertMatrixDeviceView& bank, float input_divisor,
                          float product_divisor, std::uint8_t* product_codes,
                          std::uint8_t* product_scales, int lane, int warp,
                          float (&acc)[S::mmas_tokens][S::branches][S::mmas_rows][4]) {
    const int warp_m        = warp / S::row_warps;
    const int warp_n        = warp % S::row_warps;
    const int column_begin  = warp_m * S::warp_columns;
    const float w_div       = bank.matrix_scales[job.physical * bank.matrix_scale_stride];
    const float factor      = 1.0F / (input_divisor * w_div);

#pragma unroll
    for (int m = 0; m < S::mmas_tokens; ++m) {
        if (column_begin + m * 16 >= job.columns) continue;
        const int col0 = column_begin + m * 16 + (lane >> 2);
        const int col1 = col0 + 8;
#pragma unroll
        for (int n = 0; n < S::mmas_rows; n += 2) {
            const int feat = job.row_begin + warp_n * S::warp_features + n * 8;
            {
                const float g0 = rescale_tma(acc[m][0][n][0], factor, input_divisor, w_div);
                const float g1 = rescale_tma(acc[m][0][n][1], factor, input_divisor, w_div);
                const float u0 = rescale_tma(acc[m][1][n][0], factor, input_divisor, w_div);
                const float u1 = rescale_tma(acc[m][1][n][1], factor, input_divisor, w_div);
                const float g2 = rescale_tma(acc[m][0][n + 1][0], factor, input_divisor, w_div);
                const float g3 = rescale_tma(acc[m][0][n + 1][1], factor, input_divisor, w_div);
                const float u2 = rescale_tma(acc[m][1][n + 1][0], factor, input_divisor, w_div);
                const float u3 = rescale_tma(acc[m][1][n + 1][1], factor, input_divisor, w_div);
                const float2 a = make_float2(common::silu(g0) * u0, common::silu(g1) * u1);
                const float2 b = make_float2(common::silu(g2) * u2, common::silu(g3) * u3);
                const auto enc = encode_product_quad(a, b, product_divisor, lane);
                if ((lane & 3) == 0 && col0 < job.columns) {
                    const int c = job.packed + col0;
                    common::store_vec(product_codes + std::int64_t(c) * (kI / 2) + feat / 2,
                                      enc.codes);
                    product_scales[std::int64_t(c) * (kI / 16) + feat / 16] = enc.scale;
                }
            }
            {
                const float g0 = rescale_tma(acc[m][0][n][2], factor, input_divisor, w_div);
                const float g1 = rescale_tma(acc[m][0][n][3], factor, input_divisor, w_div);
                const float u0 = rescale_tma(acc[m][1][n][2], factor, input_divisor, w_div);
                const float u1 = rescale_tma(acc[m][1][n][3], factor, input_divisor, w_div);
                const float g2 = rescale_tma(acc[m][0][n + 1][2], factor, input_divisor, w_div);
                const float g3 = rescale_tma(acc[m][0][n + 1][3], factor, input_divisor, w_div);
                const float u2 = rescale_tma(acc[m][1][n + 1][2], factor, input_divisor, w_div);
                const float u3 = rescale_tma(acc[m][1][n + 1][3], factor, input_divisor, w_div);
                const float2 a = make_float2(common::silu(g0) * u0, common::silu(g1) * u1);
                const float2 b = make_float2(common::silu(g2) * u2, common::silu(g3) * u3);
                const auto enc = encode_product_quad(a, b, product_divisor, lane);
                if ((lane & 3) == 0 && col1 < job.columns) {
                    const int c = job.packed + col1;
                    common::store_vec(product_codes + std::int64_t(c) * (kI / 2) + feat / 2,
                                      enc.codes);
                    product_scales[std::int64_t(c) * (kI / 16) + feat / 16] = enc.scale;
                }
            }
        }
    }
}

// Deterministic Down epilogue: writes each packed assignment's contribution directly to
// contributions_bf16[packed * H + row] as packed __nv_bfloat162 (16-byte L2 half-sector per 4 lanes,
// halving L2/DRAM traffic to 64 MiB at M=2048 so the entire buffer stays inside PRO 6000's 128 MiB L2).
// ZERO atomics -> preserves fixed expert-rank accumulation order and prefill chunk invariance!
template <class S>
__device__ void emit_down_deterministic(
    const Job& job, const ExpertMatrixDeviceView& bank, float product_divisor,
    __nv_bfloat16* contributions, int lane, int warp,
    float (&acc)[S::mmas_tokens][S::branches][S::mmas_rows][4]) {
    const int warp_m       = warp / S::row_warps;
    const int warp_n       = warp % S::row_warps;
    const int column_begin = warp_m * S::warp_columns;
    const float w_div      = bank.matrix_scales[job.physical * bank.matrix_scale_stride];
    const float factor     = 1.0F / (product_divisor * w_div);

#pragma unroll
    for (int m = 0; m < S::mmas_tokens; ++m) {
        const int col0 = column_begin + m * 16 + (lane >> 2);
        const int col1 = col0 + 8;
        if (col0 >= job.columns) continue;
        const std::int64_t base0 = std::int64_t(job.packed + col0) * kH;
        const std::int64_t base1 = std::int64_t(job.packed + col1) * kH;
#pragma unroll
        for (int n = 0; n < S::mmas_rows; ++n) {
            const int feat =
                job.row_begin + warp_n * S::warp_features + n * 8 + ((lane & 3) << 1);
            const auto& d = acc[m][0][n];
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(
                rescale_tma(d[0], factor, product_divisor, w_div),
                rescale_tma(d[1], factor, product_divisor, w_div));
            common::store_vec(contributions + base0 + feat, p0);
            if (col1 < job.columns) {
                const __nv_bfloat162 p1 = __floats2bfloat162_rn(
                    rescale_tma(d[2], factor, product_divisor, w_div),
                    rescale_tma(d[3], factor, product_divisor, w_div));
                common::store_vec(contributions + base1 + feat, p1);
            }
        }
    }
}

template <class S, bool StreamWeights = false, int MinBlocks = 1>
__global__ __launch_bounds__(S::threads, MinBlocks) void persistent_tma_kernel(
    const __grid_constant__ Maps maps, ExpertMatrixDeviceView bank, block_scaled::Groups groups,
    int* work_cursor, float input_divisor, float product_divisor, std::uint8_t* product_codes,
    std::uint8_t* product_scales, __nv_bfloat16* contributions, int tokens, bool allow_broadcast) {
    extern __shared__ __align__(128) std::uint8_t smem_raw[];
    auto& tile = *reinterpret_cast<Tile<S>*>(smem_raw);

    constexpr int row_tiles = S::rows / S::features;
    const int tasks         = *groups.jobs * row_tiles;
    if (tasks <= 0) {
        pdl::wait_for_dependencies();
        if (!threadIdx.x) pdl::trigger_dependents();
        return;
    }
    if constexpr (!S::persistent) {
        if (static_cast<int>(blockIdx.x) >= tasks) {
            pdl::wait_for_dependencies();
            if (!threadIdx.x) pdl::trigger_dependents();
            return;
        }
    }

    if (!threadIdx.x) {
#pragma unroll
        for (int s = 0; s < S::stages; ++s) {
            common::cta_mbarrier_init(&tile.full[s], 1);
            common::cta_mbarrier_init(&tile.empty[s], S::warps * 32);
        }
        if constexpr (S::persistent) {
#pragma unroll
            for (int q = 0; q < Tile<S>::kTaskRing; ++q) {
                common::cta_mbarrier_init(&tile.task_full[q], 1);
                common::cta_mbarrier_init(&tile.task_empty[q], S::warps * 32);
            }
        }
        common::cta_mbarrier_fence_init();
    }
    __syncthreads();

    const bool broadcast = S::gate && allow_broadcast && groups.load_range &&
                           groups.load_range[0] == tokens && groups.load_range[1] == tokens;

    if (threadIdx.x < S::producer_warps * 32) {
        if constexpr (S::redistribute_regs) {
            asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" : : : "memory");
        }
        if (!threadIdx.x) {
            const int code_stride_rows   = static_cast<int>(bank.code_stride / (S::k / 2));
            const int scale_stride_rows  = static_cast<int>(bank.scale_stride / 16);
            const std::uint64_t w_policy = StreamWeights ? common::l2_streaming_policy() : 0ull;
            bool pdl_waited              = false;
            int epoch                    = 0;
            if constexpr (S::persistent) {
                int job_idx = 0;
                for (;;) {
                    const int q           = job_idx & (Tile<S>::kTaskRing - 1);
                    const int empty_phase = 1 ^ ((job_idx / Tile<S>::kTaskRing) & 1);
                    common::cta_mbarrier_wait(&tile.task_empty[q], empty_phase);
                    const int task    = atomicAdd(work_cursor, 1);
                    tile.task_ring[q] = (task < tasks) ? task : -1;
                    common::cta_mbarrier_arrive(&tile.task_full[q]);
                    ++job_idx;
                    if (task >= tasks) break;
                    const auto job = get_job<S>(groups, bank, task);
                    if (job.physical != UINT32_MAX) {
                        produce<S, StreamWeights>(
                            tile, maps, broadcast ? job.relative : job.packed,
                            static_cast<int>(job.physical) * code_stride_rows,
                            static_cast<int>(job.physical) * scale_stride_rows, job.row_begin,
                            epoch++, w_policy, pdl_waited);
                    }
                }
            } else {
                const auto job = get_job<S>(groups, bank, static_cast<int>(blockIdx.x));
                if (job.physical != UINT32_MAX) {
                    produce<S, StreamWeights>(tile, maps, broadcast ? job.relative : job.packed,
                                              static_cast<int>(job.physical) * code_stride_rows,
                                              static_cast<int>(job.physical) * scale_stride_rows,
                                              job.row_begin, epoch++, w_policy, pdl_waited);
                }
            }
            if (!pdl_waited) pdl::wait_for_dependencies();
            // Signal dependents once all TMA stages of this CTA's final job have been issued
            // so Down / wide_shared_mma<Down> overlaps with our consumer tail.
            pdl::trigger_dependents();
        }
        return;
    }

    if constexpr (S::redistribute_regs) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 112;" : : : "memory");
    }
    const int lane = threadIdx.x & 31;
    const int warp = (threadIdx.x >> 5) - S::producer_warps;
    int epoch      = 0;

    const auto run_task = [&](int task) {
        const auto job = get_job<S>(groups, bank, task);
        if (job.physical != UINT32_MAX) {
            float acc[S::mmas_tokens][S::branches][S::mmas_rows][4]{};
            consume<S>(tile, job.row_begin, lane, warp, job.columns, acc, epoch++);
            if constexpr (S::gate) {
                emit_gate<S>(job, bank, input_divisor, product_divisor, product_codes,
                             product_scales, lane, warp, acc);
            } else {
                emit_down_deterministic<S>(job, bank, product_divisor, contributions, lane, warp,
                                           acc);
            }
        } else if constexpr (S::gate) {
            constexpr int consumers = S::warps * 32;
            const int tid           = threadIdx.x - S::producer_warps * 32;
            for (int v = tid; v < job.columns * (S::features / 16); v += consumers) {
                const int c = job.packed + v / (S::features / 16);
                const int r = job.row_begin / 16 + v % (S::features / 16);
                common::store_vec(product_codes + std::int64_t(c) * (kI / 2) + r * 8,
                                  make_uint2(0, 0));
                product_scales[std::int64_t(c) * (kI / 16) + r] = 0;
            }
        }
    };

    if constexpr (S::persistent) {
        int job_idx = 0;
        for (;;) {
            const int q          = job_idx & (Tile<S>::kTaskRing - 1);
            const int full_phase = (job_idx / Tile<S>::kTaskRing) & 1;
            common::cta_mbarrier_wait(&tile.task_full[q], full_phase);
            const int task = tile.task_ring[q];
            common::cta_mbarrier_arrive(&tile.task_empty[q]);
            ++job_idx;
            if (task < 0) break;
            run_task(task);
        }
    } else {
        run_task(static_cast<int>(blockIdx.x));
    }
}

template <class S, bool StreamWeights = false,
          CUtensorMapL2promotion WeightPromotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
          int BlocksPerSm = 2>
void launch_tma_schedule(const ExpertMatrixDeviceView& bank, float input_divisor,
                         float product_divisor, const Storage& storage, int max_jobs, int tokens,
                         bool allow_broadcast, bool pdl_dependent, CudaExecutionView execution) {
    constexpr int k       = S::k;
    constexpr int rows    = S::rows * S::branches;
    const std::uint32_t s = bank_slots(bank) - 1;
    const int assignments = tokens * kK;
    constexpr auto code_swizzle =
        S::step_k == 128 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;

    Maps maps{
        make_map(S::gate ? storage.input_codes : storage.product_codes, k / 2, assignments,
                 S::code_bytes, S::columns, code_swizzle),
        make_map(bank.codes, k / 2,
                 static_cast<std::uint64_t>(s) * (bank.code_stride / (k / 2)) + rows, S::code_bytes,
                 S::features, code_swizzle, WeightPromotion),
        make_map(S::gate ? storage.input_scales : storage.product_scales, S::input_scale_stride,
                 assignments, 16, S::columns, CU_TENSOR_MAP_SWIZZLE_NONE),
        make_map(bank.scales, 16,
                 static_cast<std::uint64_t>(s) * (bank.scale_stride / 16) +
                     static_cast<std::uint64_t>(rows) * k / 256,
                 16, S::scale_box_rows, CU_TENSOR_MAP_SWIZZLE_NONE, WeightPromotion)};

    const int shared =
        common::prepare_shared<sizeof(Tile<S>),
                               persistent_tma_kernel<S, StreamWeights, BlocksPerSm>, true>();
    const int max_tasks = max_jobs * (S::rows / S::features);
    // Size persistent CTA grid natively from device SM count (188 PRO 6000 / 170 RTX 5090).
    const int sms      = execution.multiprocessor_count();
    const int blocks   = S::persistent ? std::min(max_tasks, BlocksPerSm * sms) : max_tasks;
    int* work_cursor   = S::gate ? storage.gate_work_cursor : storage.down_work_cursor;
    const auto stream  = execution.stream();
    if (pdl_dependent) {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(blocks), dim3(S::threads), static_cast<std::size_t>(shared), stream},
            persistent_tma_kernel<S, StreamWeights, BlocksPerSm>, maps, bank, storage.groups,
            work_cursor, input_divisor, product_divisor, storage.product_codes,
            storage.product_scales, storage.contributions_bf16, tokens, allow_broadcast));
    } else {
        persistent_tma_kernel<S, StreamWeights, BlocksPerSm>
            <<<blocks, S::threads, shared, stream>>>(
                maps, bank, storage.groups, work_cursor, input_divisor, product_divisor,
                storage.product_codes, storage.product_scales, storage.contributions_bf16, tokens,
                allow_broadcast);
        CUDA_CHECK(cudaGetLastError());
    }
}

bool supports_bank(const ExpertBankDeviceView& bank);
void launch_contract(bool gate, int columns, const ExpertMatrixDeviceView& bank,
                     float input_divisor, float product_divisor, const Storage& storage,
                     int max_jobs, int tokens, bool pdl_dependent, CudaExecutionView execution);

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048::tma
