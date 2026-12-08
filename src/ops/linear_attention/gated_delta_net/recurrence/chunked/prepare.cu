#include "ops/linear_attention/gated_delta_net/recurrence/chunked/launch.h"
#include "ops/common/numeric/math.h"
#include "ops/common/numeric/math.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/memory.cuh"

#include "ops/common/host/launch.h"
#include "ops/linear_attention/gated_delta_net/recurrence/chunked/packed.cuh"

#include <atomic>

namespace ninfer::ops::detail::gated_delta_net::chunked {
namespace {

struct PrepareShared {
    alignas(256) QkChunk qk;
    alignas(256) ControlChunk control;
    alignas(16) float prefix[kChunkSize];
    alignas(16) float beta[kChunkSize];
    alignas(16) float lower[kChunkSize * kChunkSize];
};

static_assert(sizeof(PrepareShared) <= 99 * 1024);

__device__ __forceinline__ ChunkIndexEntry sequence_for_chunk(const ChunkIndexEntry* index,
                                                              int segments, int chunk) {
    int first = 0, last = segments;
    while (first + 1 < last) {
        const int mid = first + (last - first) / 2;
        if (index[mid].first_chunk <= chunk)
            first = mid;
        else
            last = mid;
    }
    return index[first];
}

template <bool Normalize, class... Metadata>
__global__ __launch_bounds__(256,
                             1) void prepare_kernel(RecurrenceOperands args,
                                                    QkChunk* __restrict__ qk_workspace,
                                                    ControlChunk* __restrict__ control_workspace,
                                                    const __grid_constant__ Metadata... metadata) {
    constexpr bool Packed = sizeof...(Metadata) != 0;
    extern __shared__ __align__(256) unsigned char smem[];
    auto& sm      = *reinterpret_cast<PrepareShared*>(smem);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int head, chunk, start, length;
    int packed_chunks = 0;
    if constexpr (Packed) {
        const auto& packed = (..., metadata);
        const unsigned c   = blockIdx.y + blockIdx.z * gridDim.y;
        if (c >= static_cast<unsigned>(packed.total_chunks)) return;
        const auto [s, first] = sequence_for_chunk(packed.index(), packed.chunked_segments, int(c));
        const int local_start = (int(c) - first) * kChunkSize;
        head                  = blockIdx.x;
        chunk                 = c;
        start                 = packed.segments.cu_seqlens[s] + local_start;
        length                = min(kChunkSize, packed.segments.lengths[s] - local_start);
        packed_chunks         = packed.total_chunks;
    } else {
        head   = blockIdx.x % args.value_heads;
        chunk  = blockIdx.x / args.value_heads;
        start  = chunk * kChunkSize;
        length = min(kChunkSize, args.tokens - start);
    }
    const int group = args.value_heads / args.qk_heads, qh = head / group;
    const int col = (tid & 15) * 8;

#pragma unroll
    for (int row_base = 0; row_base < kChunkSize; row_base += 16) {
        const int row = row_base + tid / 16;
        const auto qo =
            (static_cast<std::int64_t>(start + (Packed && row >= length ? 0 : row)) *
                 args.qk_heads +
             qh) *
            kStateDim;
        float q[8]{}, k[8]{};
        if (row < length) {
            const uint4 qp = common::load_vec<uint4>(args.q + qo + col);
            const uint4 kp = common::load_vec<uint4>(args.k + qo + col);
            const auto* qb = reinterpret_cast<const __nv_bfloat16*>(&qp);
            const auto* kb = reinterpret_cast<const __nv_bfloat16*>(&kp);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[i] = __bfloat162float(qb[i]);
                k[i] = __bfloat162float(kb[i]);
            }
        }
        if constexpr (Normalize) {
            float qs = 0, ks = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qs = fmaf(q[i], q[i], qs);
                ks = fmaf(k[i], k[i], ks);
            }
            qs             = common::warp_sum<16>(qs);
            ks             = common::warp_sum<16>(ks);
            const float qi = rsqrtf(qs + kNormEps), ki = rsqrtf(ks + kNormEps);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[i] *= qi;
                k[i] *= ki;
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sm.qk.q[vector_index(row, col + i)] = __float2bfloat16_rn(q[i]);
            sm.qk.k[vector_index(row, col + i)] = __float2bfloat16_rn(k[i]);
        }
    }

    if (tid < kChunkSize) {
        const auto off = static_cast<std::int64_t>(start + (Packed && tid >= length ? 0 : tid)) *
                             args.value_heads +
                         head;
        float g        = tid < length ? args.g[off] : 0.0F;
        sm.beta[tid]   = tid < length ? args.beta[off] : 0.0F;
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const float previous = __shfl_up_sync(0xffffffffU, g, offset);
            if (lane >= offset) g += previous;
        }
        sm.prefix[tid] = g;
    }
    __syncthreads();
    if (tid < kChunkSize) {
        float g = sm.prefix[tid];
        if (tid >= 32) {
            g += sm.prefix[31];
            sm.prefix[tid] = g;
        }
        sm.control.prefix[tid] = common::exp2_approx(g * common::kLog2E);
    }
    __syncthreads();
    if (tid < kChunkSize) {
        const float last       = sm.prefix[kChunkSize - 1];
        sm.control.suffix[tid] = common::exp2_approx((last - sm.prefix[tid]) * common::kLog2E);
    }
    __syncthreads();

    // All 8 warps compute lower-triangular KK^T (warps 0..3) and QK^T (warps 4..7) in parallel.
    // Both products consume the same represented Q/K that recurrence will load.
    {
        const bool is_kk  = warp < 4;
        const int w_r     = warp & 3;
        const int r_base  = w_r * 16;
        const int n_tiles = (w_r + 1) * 2;
        const auto* a     = is_kk ? sm.qk.k : sm.qk.q;
        float acc[8][4]{};
#pragma unroll
        for (int offset = 0; offset < kStateDim; offset += 16) {
            unsigned af[4];
            common::ldmatrix_x4(
                af[0], af[1], af[2], af[3],
                common::smem_addr(a + vector_index(r_base + (lane & 7) + ((lane >> 3) & 1) * 8,
                                                   offset + (lane >> 4) * 8)));
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                if (n < n_tiles) {
                    unsigned bf[2];
                    common::ldmatrix_x2(
                        bf[0], bf[1],
                        common::smem_addr(sm.qk.k + vector_index(n * 8 + (lane & 7),
                                                                 offset + ((lane >> 3) & 1) * 8)));
                    common::mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], af[0], af[1],
                                     af[2], af[3], bf[0], bf[1]);
                }
            }
        }
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = r_base + lane / 4 + (i / 2) * 8;
                const int c = n * 8 + (lane & 3) * 2 + (i & 1);
                // Do not evaluate upper-triangle exponentials: g can be strongly negative.
                const float value =
                    r >= c ? acc[n][i] *
                                 common::exp2_approx((sm.prefix[r] - sm.prefix[c]) * common::kLog2E)
                           : 0.0F;
                if (is_kk)
                    sm.lower[r * kChunkSize + c] = r > c ? sm.beta[r] * value : 0.0F;
                else
                    sm.control.mqk[square_index(r, c)] = value;
            }
        }
    }
    __syncthreads();

    // Forward substitution for (I + L)^-1: each column c in 0..63 depends only on earlier rows of
    // its own column and read-only sm.lower, so 64 threads solve all columns independently.
    if (tid < kChunkSize) {
        const int c = tid;
        for (int r = 0; r < c; ++r) sm.control.solve[square_index(r, c)] = 0.0F;
        sm.control.solve[square_index(c, c)] = 1.0F;
        for (int r = c + 1; r < kChunkSize; ++r) {
            float v0 = 0.0F, v1 = 0.0F;
            int j = c;
            for (; j + 1 < r; j += 2) {
                v0 = fmaf(-sm.lower[r * kChunkSize + j], sm.control.solve[square_index(j, c)], v0);
                v1 = fmaf(-sm.lower[r * kChunkSize + j + 1],
                          sm.control.solve[square_index(j + 1, c)], v1);
            }
            if (j < r)
                v0 = fmaf(-sm.lower[r * kChunkSize + j], sm.control.solve[square_index(j, c)], v0);
            sm.control.solve[square_index(r, c)] = v0 + v1;
        }
    }
    __syncthreads();
#pragma unroll
    for (int idx = tid; idx < kChunkSize * kChunkSize; idx += 256) {
        const int r = idx / kChunkSize, c = idx % kChunkSize;
        sm.control.solve[square_index(r, c)] *= sm.beta[c];
    }
    __syncthreads();

    const int chunks = Packed ? packed_chunks : chunk_count(args.tokens);
    auto* ctrl       = reinterpret_cast<uint4*>(control_workspace +
                                                static_cast<std::int64_t>(head) * chunks + chunk);
    const auto* src  = reinterpret_cast<const uint4*>(&sm.control);
#pragma unroll
    for (int i = tid; i < int(sizeof(ControlChunk) / 16); i += 256) ctrl[i] = src[i];
    // Only the first value head in a group publishes Q/K. Other producers never read this
    // workspace; the following kernel supplies the only producer/consumer synchronization.
    if (head % group == 0) {
        auto* dst =
            reinterpret_cast<uint4*>(qk_workspace + static_cast<std::int64_t>(qh) * chunks + chunk);
        const auto* data = reinterpret_cast<const uint4*>(&sm.qk);
#pragma unroll
        for (int i = tid; i < int(sizeof(QkChunk) / 16); i += 256) dst[i] = data[i];
    }
}

template <bool Normalize, class... Metadata>
void opt_in_prepare_shared() {
    constexpr int shared_bytes = sizeof(PrepareShared);
    if constexpr (shared_bytes > 48 * 1024) {
        static std::atomic<std::uint64_t> configured{0};
        int device;
        CUDA_CHECK(cudaGetDevice(&device));
        const auto bit = device < 64 ? std::uint64_t{1} << device : 0;
        if ((configured.load(std::memory_order_acquire) & bit) == 0) {
            CUDA_CHECK(cudaFuncSetAttribute(
                reinterpret_cast<const void*>(prepare_kernel<Normalize, Metadata...>),
                cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
            if (bit) configured.fetch_or(bit, std::memory_order_release);
        }
    }
}

constexpr int kScanThreads = 256;

__global__ void build_chunk_index_kernel(RaggedSegments segments, int first_chunked,
                                         ChunkIndexEntry* index) {
    build_chunk_index<kScanThreads>(segments, first_chunked, index);
}

} // namespace

void launch_build_chunk_index(RaggedSegments segments, int first_chunked, ChunkIndexEntry* index,
                              cudaStream_t stream) {
    build_chunk_index_kernel<<<1, kScanThreads, 0, stream>>>(segments, first_chunked, index);
    CUDA_CHECK(cudaGetLastError());
}

void launch_prepare_ragged(const RecurrenceOperands& args, const PackedChunks& packed, QkChunk* qk,
                           ControlChunk* control, bool normalize_qk, cudaStream_t stream) {
    const int rows = std::min(packed.total_chunks, common::kCudaGridYLimit);
    const dim3 grid(args.value_heads, rows, common::div_up(packed.total_chunks, rows));
    constexpr int shared_bytes = sizeof(PrepareShared);
    if (normalize_qk) {
        opt_in_prepare_shared<true, PackedChunks>();
        prepare_kernel<true, PackedChunks>
            <<<grid, 256, shared_bytes, stream>>>(args, qk, control, packed);
    } else {
        opt_in_prepare_shared<false, PackedChunks>();
        prepare_kernel<false, PackedChunks>
            <<<grid, 256, shared_bytes, stream>>>(args, qk, control, packed);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_prepare(const RecurrenceOperands& args, QkChunk* qk, ControlChunk* control,
                    bool normalize_qk, cudaStream_t stream) {
    const unsigned blocks = static_cast<unsigned>(static_cast<std::int64_t>(args.value_heads) *
                                                  chunk_count(args.tokens));
    constexpr int shared_bytes = sizeof(PrepareShared);
    if (normalize_qk) {
        opt_in_prepare_shared<true>();
        prepare_kernel<true><<<blocks, 256, shared_bytes, stream>>>(args, qk, control);
    } else {
        opt_in_prepare_shared<false>();
        prepare_kernel<false><<<blocks, 256, shared_bytes, stream>>>(args, qk, control);
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail::gated_delta_net::chunked
