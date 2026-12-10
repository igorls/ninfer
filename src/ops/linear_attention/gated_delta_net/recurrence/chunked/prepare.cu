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

// 49 KiB overlaid shared memory fits 2 CTAs/SM on sm_120a (100 KiB SMEM/SM):
//   Phase 1 (Q/K load + norm):  buf0 = q (16K), buf1 = k (16K)
//   Phase 2 (raw KK^T & QK^T):  buf0 = q, buf1 = k -> buf2 = raw_both (16K)
//   Phase 3 (per value head):   buf2 = raw_both (read-only),
//                               buf0 = mqk (10K) then solve (16K),
//                               buf1 = lower (16K, upper half scratch) then packed_solve (10K).
struct PrepareShared {
    alignas(256) unsigned char buf0[16384];
    alignas(256) unsigned char buf1[16384];
    alignas(256) unsigned char buf2[16384];
    alignas(256) float prefix[kChunkSize];
    float beta[kChunkSize];
    float ctrl_prefix[kChunkSize];
    float ctrl_suffix[kChunkSize];
};

static_assert(sizeof(PrepareShared) == 50176);
static_assert(sizeof(PrepareShared) <= 50 * 1024);

// XOR-swizzled 64x64 index conflict-free for both row-major and column-major 32-thread accesses.
__device__ __forceinline__ int raw_index(int row, int col) {
    return row * kChunkSize + (col ^ (row & 31));
}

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

template <bool Normalize, bool GroupShared, class... Metadata>
__global__ __launch_bounds__(256,
                             2) void prepare_kernel(RecurrenceOperands args,
                                                    QkChunk* __restrict__ qk_workspace,
                                                    ControlChunk* __restrict__ control_workspace,
                                                    const __grid_constant__ Metadata... metadata) {
    constexpr bool Packed = sizeof...(Metadata) != 0;
    extern __shared__ __align__(256) unsigned char smem[];
    auto& sm      = *reinterpret_cast<PrepareShared*>(smem);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int group = args.value_heads / args.qk_heads;

    int base_head, qh, chunk, start, length;
    int packed_chunks = 0;
    if constexpr (Packed) {
        const auto& packed = (..., metadata);
        const unsigned c   = blockIdx.y + blockIdx.z * gridDim.y;
        if (c >= static_cast<unsigned>(packed.total_chunks)) return;
        const auto [s, first] = sequence_for_chunk(packed.index(), packed.chunked_segments, int(c));
        const int local_start = (int(c) - first) * kChunkSize;
        if constexpr (GroupShared) {
            qh        = blockIdx.x;
            base_head = qh * group;
        } else {
            base_head = blockIdx.x;
            qh        = base_head / group;
        }
        chunk         = int(c);
        start         = packed.segments.cu_seqlens[s] + local_start;
        length        = min(kChunkSize, packed.segments.lengths[s] - local_start);
        packed_chunks = packed.total_chunks;
    } else {
        if constexpr (GroupShared) {
            qh        = blockIdx.x % args.qk_heads;
            chunk     = blockIdx.x / args.qk_heads;
            base_head = qh * group;
        } else {
            base_head = blockIdx.x % args.value_heads;
            chunk     = blockIdx.x / args.value_heads;
            qh        = base_head / group;
        }
        start  = chunk * kChunkSize;
        length = min(kChunkSize, args.tokens - start);
    }

    auto* q_sm = reinterpret_cast<__nv_bfloat16*>(sm.buf0);
    auto* k_sm = reinterpret_cast<__nv_bfloat16*>(sm.buf1);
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
            q_sm[vector_index(row, col + i)] = __float2bfloat16_rn(q[i]);
            k_sm[vector_index(row, col + i)] = __float2bfloat16_rn(k[i]);
        }
    }
    __syncthreads();

    const int chunks = Packed ? packed_chunks : chunk_count(args.tokens);
    // Only one producer per Q/K group publishes Q/K. Publish before buf0/buf1 are reused.
    if (GroupShared || (base_head % group == 0)) {
        auto* qk_dst    = qk_workspace + static_cast<std::int64_t>(qh) * chunks + chunk;
        auto* dst_q     = reinterpret_cast<uint4*>(qk_dst->q);
        auto* dst_k     = reinterpret_cast<uint4*>(qk_dst->k);
        const auto* sq  = reinterpret_cast<const uint4*>(q_sm);
        const auto* sk  = reinterpret_cast<const uint4*>(k_sm);
        constexpr int kVecs = (kChunkSize * kStateDim * sizeof(__nv_bfloat16)) / 16;
#pragma unroll
        for (int i = tid; i < kVecs; i += 256) {
            dst_q[i] = sq[i];
            dst_k[i] = sk[i];
        }
    }

    // All 8 warps compute raw lower-triangular KK^T (warps 0..3) and QK^T (warps 4..7) in parallel.
    // Pack raw KK^T (r > c) into strictly lower triangle of buf2 and raw QK^T (r >= c) transposed
    // into diagonal + strictly upper triangle of buf2.
    auto* raw_both = reinterpret_cast<float*>(sm.buf2);
    {
        const bool is_kk  = warp < 4;
        const int w_r     = warp & 3;
        const int r_base  = w_r * 16;
        const int n_tiles = (w_r + 1) * 2;
        const auto* a     = is_kk ? k_sm : q_sm;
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
                        common::smem_addr(k_sm + vector_index(n * 8 + (lane & 7),
                                                              offset + ((lane >> 3) & 1) * 8)));
                    common::mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], af[0], af[1],
                                     af[2], af[3], bf[0], bf[1]);
                }
            }
        }
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            if (n < n_tiles) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = r_base + lane / 4 + (i / 2) * 8;
                    const int c = n * 8 + (lane & 3) * 2 + (i & 1);
                    if (is_kk) {
                        if (r > c) raw_both[raw_index(r, c)] = acc[n][i];
                    } else {
                        if (r >= c) raw_both[raw_index(c, r)] = acc[n][i];
                    }
                }
            }
        }
    }
    __syncthreads();

    auto* buf0_f = reinterpret_cast<float*>(sm.buf0);
    auto* buf1_f = reinterpret_cast<float*>(sm.buf1);
    const int sub_count = GroupShared ? group : 1;

    for (int sub = 0; sub < sub_count; ++sub) {
        const int head = base_head + sub;
        if (tid < kChunkSize) {
            const auto off =
                static_cast<std::int64_t>(start + (Packed && tid >= length ? 0 : tid)) *
                    args.value_heads +
                head;
            float g      = tid < length ? args.g[off] : 0.0F;
            sm.beta[tid] = tid < length ? args.beta[off] : 0.0F;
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
            sm.ctrl_prefix[tid] = common::exp2_approx(g * common::kLog2E);
        }
        __syncthreads();
        if (tid < kChunkSize) {
            const float last    = sm.prefix[kChunkSize - 1];
            sm.ctrl_suffix[tid] = common::exp2_approx((last - sm.prefix[tid]) * common::kLog2E);
        }
        __syncthreads();

        // Apply decay gates once to form packed mqk (buf0, 10 KiB) and lower L (buf1, 16 KiB).
        float* mqk_buf = buf0_f;
        float* lower   = buf1_f;
        const int lr   = tid >> 4;
        const int lc   = tid & 15;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int r       = b * 16 + lr;
            const float pr    = sm.prefix[r];
            const float br    = sm.beta[r];
#pragma unroll
            for (int cb = 0; cb <= b; ++cb) {
                const int c = cb * 16 + lc;
                float mval  = 0.0F;
                float lval  = 0.0F;
                if (r >= c) {
                    const float decay = common::exp2_approx((pr - sm.prefix[c]) * common::kLog2E);
                    mval              = raw_both[raw_index(c, r)] * decay;
                    if (r > c) lval = br * raw_both[raw_index(r, c)] * decay;
                }
                mqk_buf[tri_index(r, c)]  = mval;
                lower[r * kChunkSize + c] = lval;
            }
        }
        __syncthreads();

        auto* ctrl_dst = control_workspace + static_cast<std::int64_t>(head) * chunks + chunk;
        {
            auto* dst_mqk      = reinterpret_cast<uint4*>(ctrl_dst->mqk);
            const auto* src_mq = reinterpret_cast<const uint4*>(mqk_buf);
            constexpr int kTriVecs = kTriElements / 4;
#pragma unroll
            for (int i = tid; i < kTriVecs; i += 256) dst_mqk[i] = src_mq[i];
            if (tid < kChunkSize / 4) {
                reinterpret_cast<uint4*>(ctrl_dst->prefix)[tid] =
                    reinterpret_cast<const uint4*>(sm.ctrl_prefix)[tid];
                reinterpret_cast<uint4*>(ctrl_dst->suffix)[tid] =
                    reinterpret_cast<const uint4*>(sm.ctrl_suffix)[tid];
            }
        }
        __syncthreads();

        // Block-recursive (I + L)^-1 in FP32 across all 256 threads:
        //   1. Invert four 16x16 unit-lower diagonal blocks in registers (0 SMEM conflicts).
        //   2. Double to two 32x32 blocks: X10 = -D1^-1 L10 D0^-1, X32 = -D3^-1 L32 D2^-1.
        //   3. Double to full 64x64 lower-left block: X = -B^-1 L[32:64, 0:32] A^-1.
        // Intermediate products stage in the unused strictly upper half of `lower`.
        float* solve = buf0_f;
        if (tid < kChunkSize) {
            const int base = (tid >> 4) * 16;
            const int c    = tid & 15;
            float x[16];
#pragma unroll
            for (int r = 0; r < 16; ++r) x[r] = r == c ? 1.0F : 0.0F;
#pragma unroll
            for (int j = 0; j < 15; ++j) {
#pragma unroll
                for (int r = j + 1; r < 16; ++r) {
                    x[r] = fmaf(-lower[(base + r) * kChunkSize + base + j], x[j], x[r]);
                }
            }
#pragma unroll
            for (int r = 0; r < 16; ++r) solve[(base + r) * kChunkSize + base + c] = x[r];
        } else {
            // Zero the two strictly upper 16x16 blocks inside A^-1 ([0:16, 16:32]) and
            // B^-1 ([32:48, 48:64]) that Step 3 reads; buf0 still held mqk before this step.
            for (int idx = tid - kChunkSize; idx < 512; idx += 256 - kChunkSize) {
                const int half = idx >> 8;
                const int e    = idx & 255;
                const int r    = half * 32 + (e >> 4);
                const int c    = half * 32 + 16 + (e & 15);
                solve[r * kChunkSize + c] = 0.0F;
            }
        }
        __syncthreads();
        {
            const int a = (tid >> 7) * 32;
            const int b = a + 16;
            const int c = tid & 15;
            const int r = (tid >> 4) & 7;
            float t0 = 0.0F, t1 = 0.0F;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float x = solve[(a + k) * kChunkSize + a + c];
                t0            = fmaf(lower[(b + r) * kChunkSize + a + k], x, t0);
                t1            = fmaf(lower[(b + r + 8) * kChunkSize + a + k], x, t1);
            }
            lower[(a + r) * kChunkSize + b + c]     = t0;
            lower[(a + r + 8) * kChunkSize + b + c] = t1;
            __syncthreads();
            t0 = t1 = 0.0F;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float t = lower[(a + k) * kChunkSize + b + c];
                t0            = fmaf(solve[(b + r) * kChunkSize + b + k], t, t0);
                t1            = fmaf(solve[(b + r + 8) * kChunkSize + b + k], t, t1);
            }
            solve[(b + r) * kChunkSize + a + c]     = -t0;
            solve[(b + r + 8) * kChunkSize + a + c] = -t1;
        }
        __syncthreads();
        {
            const int c = tid & 31;
            const int r = tid >> 5;
            float t[4]{};
#pragma unroll 8
            for (int k = 0; k < 32; ++k) {
                const float x = solve[k * kChunkSize + c];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    t[i] = fmaf(lower[(32 + r + 8 * i) * kChunkSize + k], x, t[i]);
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) lower[(r + 8 * i) * kChunkSize + 32 + c] = t[i];
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 4; ++i) t[i] = 0.0F;
#pragma unroll 8
            for (int k = 0; k < 32; ++k) {
                const float y = lower[k * kChunkSize + 32 + c];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    t[i] = fmaf(solve[(32 + r + 8 * i) * kChunkSize + 32 + k], y, t[i]);
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) solve[(32 + r + 8 * i) * kChunkSize + c] = -t[i];
        }
        __syncthreads();

        // Scale by beta[c] and pack lower-triangular bands into buf1 (tri_index), then store.
        float* pack_buf = buf1_f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int r = b * 16 + lr;
#pragma unroll
            for (int cb = 0; cb <= b; ++cb) {
                const int c                = cb * 16 + lc;
                pack_buf[tri_index(r, c)]  = solve[r * kChunkSize + c] * sm.beta[c];
            }
        }
        __syncthreads();

        auto* dst_solve        = reinterpret_cast<uint4*>(ctrl_dst->solve);
        const auto* src_solve  = reinterpret_cast<const uint4*>(pack_buf);
        constexpr int kTriVecs = kTriElements / 4;
#pragma unroll
        for (int i = tid; i < kTriVecs; i += 256) dst_solve[i] = src_solve[i];

        if constexpr (GroupShared) {
            if (sub + 1 < sub_count) __syncthreads();
        }
    }
}

template <bool Normalize, bool GroupShared, class... Metadata>
void opt_in_prepare_shared() {
    constexpr int shared_bytes = sizeof(PrepareShared);
    if constexpr (shared_bytes > 48 * 1024) {
        static std::atomic<std::uint64_t> configured{0};
        int device;
        CUDA_CHECK(cudaGetDevice(&device));
        const auto bit = device < 64 ? std::uint64_t{1} << device : 0;
        if ((configured.load(std::memory_order_acquire) & bit) == 0) {
            CUDA_CHECK(cudaFuncSetAttribute(
                reinterpret_cast<const void*>(
                    prepare_kernel<Normalize, GroupShared, Metadata...>),
                cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
            if (bit) configured.fetch_or(bit, std::memory_order_release);
        }
    }
}

bool use_group_shared(int qk_heads, int value_heads, int chunks) {
    // Share Q/K load, L2 norm, and raw KK^T/QK^T MMAs across the value-head group once
    // qk_heads * chunks supplies enough CTAs to saturate the GPU (>= 256 CTAs).
    return value_heads > qk_heads && static_cast<std::int64_t>(qk_heads) * chunks >= 256;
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
    const bool grouped = use_group_shared(args.qk_heads, args.value_heads, packed.total_chunks);
    const int head_grid = grouped ? args.qk_heads : args.value_heads;
    const int rows      = std::min(packed.total_chunks, common::kCudaGridYLimit);
    const dim3 grid(head_grid, rows, common::div_up(packed.total_chunks, rows));
    constexpr int shared_bytes = sizeof(PrepareShared);
    const auto invoke          = [&]<bool Norm, bool Grp>() {
        opt_in_prepare_shared<Norm, Grp, PackedChunks>();
        prepare_kernel<Norm, Grp, PackedChunks>
            <<<grid, 256, shared_bytes, stream>>>(args, qk, control, packed);
    };
    if (normalize_qk) {
        if (grouped)
            invoke.template operator()<true, true>();
        else
            invoke.template operator()<true, false>();
    } else {
        if (grouped)
            invoke.template operator()<false, true>();
        else
            invoke.template operator()<false, false>();
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_prepare(const RecurrenceOperands& args, QkChunk* qk, ControlChunk* control,
                    bool normalize_qk, cudaStream_t stream) {
    const int chunks   = chunk_count(args.tokens);
    const bool grouped = use_group_shared(args.qk_heads, args.value_heads, chunks);
    const unsigned blocks = static_cast<unsigned>(
        static_cast<std::int64_t>(grouped ? args.qk_heads : args.value_heads) * chunks);
    constexpr int shared_bytes = sizeof(PrepareShared);
    const auto invoke          = [&]<bool Norm, bool Grp>() {
        opt_in_prepare_shared<Norm, Grp>();
        prepare_kernel<Norm, Grp><<<blocks, 256, shared_bytes, stream>>>(args, qk, control);
    };
    if (normalize_qk) {
        if (grouped)
            invoke.template operator()<true, true>();
        else
            invoke.template operator()<true, false>();
    } else {
        if (grouped)
            invoke.template operator()<false, true>();
        else
            invoke.template operator()<false, false>();
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail::gated_delta_net::chunked
