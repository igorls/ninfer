#include "ops/common/host/launch.h"
#include "ops/linear_attention/gated_delta_net/recurrence/chunked/launch.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/memory.cuh"

#include <atomic>
#include <climits>

namespace ninfer::ops::detail::gated_delta_net::chunked {
namespace {

template <int DV>
inline constexpr int kThreads = DV >= 16 ? 256 : 128;

template <int Width>
__device__ __forceinline__ int value_index(int row, int col) {
    if constexpr (Width == 8) return row * Width + col;
    if constexpr (Width == 16) return row * Width + (col ^ (((row >> 1) & 1) * 8));
    return row * Width + (col ^ ((row & 3) * 8));
}

template <int Width>
__device__ __forceinline__ int snapshot_index(int row, int col) {
    if constexpr (Width == 8) return row * Width + col;
    if constexpr (Width == 16) {
        const int r = (row & ~1) | ((row & 1) ^ ((row >> 2) & 1));
        return r * Width + (col ^ (((row >> 1) & 1) * 8));
    }
    return row * Width + (col ^ (((row >> 1) & 3) * 8));
}

__device__ __forceinline__ void load_vector_tf32_a(const __nv_bfloat16* p, int r0, int k, int lane,
                                                   unsigned (&a)[4]) {
    unsigned low, high;
    common::ldmatrix_x2(
        low, high,
        common::smem_addr(p + vector_index(r0 + (lane & 7) + ((lane >> 3) & 1) * 8, k)));
    common::unpack_bf16x2_to_fp32_bits(low, a[0], a[2]);
    common::unpack_bf16x2_to_fp32_bits(high, a[1], a[3]);
}

// Q/K retain their native BF16 coordinates. TF32 A expands adjacent pairs;
// its FP32 B loads follow the corresponding even/odd inner-coordinate order.
__device__ __forceinline__ void load_vector_bf16_a(const __nv_bfloat16* p, int r0, int k, int lane,
                                                   unsigned (&a)[4]) {
    common::ldmatrix_x4(
        a[0], a[1], a[2], a[3],
        common::smem_addr(p + vector_index(r0 + (lane & 7) + ((lane >> 3) & 1) * 8,
                                           k + (lane >> 4) * 8)));
}

__device__ __forceinline__ void load_transposed_bf16_a(const __nv_bfloat16* p, int c0, int key,
                                                       int lane, unsigned (&a)[4]) {
    common::ldmatrix_x4_t(
        a[0], a[1], a[2], a[3],
        common::smem_addr(p + vector_index(c0 + (lane & 7) + (lane >> 4) * 8,
                                           key + ((lane >> 3) & 1) * 8)));
}

// Packed 10 KiB lower-triangular solve and mqk (20 KiB total) fit side-by-side inside the
// Step 1 overlay for every DV (including DV=8/16 under 48 KiB -> 2 CTAs/SM), hiding mqk
// loads behind Step 2 across all tiles.
struct ControlOverlay {
    alignas(256) float solve[kTriElements];
    alignas(256) float mqk[kTriElements];
};

template <int DV>
struct RecurrenceShared {
    alignas(256) __nv_bfloat16 k[kChunkSize * kStateDim];
    alignas(256) float delta[kChunkSize * DV];

    alignas(256) union {
        struct {
            alignas(256) __nv_bfloat16 q[kChunkSize * kStateDim];
            alignas(256) float snapshot[kStateDim * DV];
            alignas(256) __nv_bfloat16 value[kChunkSize * DV];
        } step1;

        ControlOverlay ctrl;
    } overlay;

    alignas(16) float prefix[kChunkSize];
    alignas(16) float suffix[kChunkSize];
};

static_assert(sizeof(RecurrenceShared<8>) <= 48 * 1024);
static_assert(sizeof(RecurrenceShared<16>) <= 48 * 1024);
static_assert(sizeof(RecurrenceShared<32>) <= 99 * 1024);
static_assert(sizeof(RecurrenceShared<64>) <= 99 * 1024);

struct SegmentPackets {
    const QkChunk* qk;
    const ControlChunk* control;
};

template <int DV, bool Packed>
__device__ __forceinline__ void
load_step1_qv(RecurrenceShared<DV>& sm, const RecurrenceOperands& args, const QkChunk* qk_workspace,
              int head, int value_start, int chunk, int tid, SegmentPackets packets) {
    const int qh          = head / (args.value_heads / args.qk_heads);
    const int chunks      = chunk_count(args.tokens);
    const QkChunk* qk_src = Packed ? packets.qk + chunk
                                   : qk_workspace + static_cast<std::int64_t>(qh) * chunks + chunk;
    const auto* q_src     = reinterpret_cast<const uint4*>(qk_src->q);
    auto* q_dst           = reinterpret_cast<uint4*>(sm.overlay.step1.q);
    constexpr int kVecs   = kChunkSize * kStateDim / 8;
#pragma unroll
    for (int i = tid; i < kVecs; i += kThreads<DV>) {
        common::cp_async<16, Cache::cg>(q_dst + i, q_src + i);
    }
    constexpr int vVecs = kChunkSize * DV / 8;
#pragma unroll
    for (int i = tid; i < vVecs; i += kThreads<DV>) {
        const int row         = i / (DV / 8);
        const int col         = (i % (DV / 8)) * 8;
        const int token       = chunk * kChunkSize + row;
        const int valid_token = token < args.tokens ? token : 0;
        const auto off =
            (static_cast<std::int64_t>(valid_token) * args.value_heads + head) * kStateDim +
            value_start + col;
        common::cp_async_zfill<16, Cache::cg>(sm.overlay.step1.value + row * DV + col, args.v + off,
                                              token < args.tokens ? 16 : 0);
    }
    common::cp_commit();
}

template <int DV, bool Packed>
__device__ __forceinline__ void
load_step1_k_ctrl(RecurrenceShared<DV>& sm, const RecurrenceOperands& args,
                  const QkChunk* qk_workspace, const ControlChunk* control_workspace, int head,
                  int chunk, int tid, SegmentPackets packets) {
    const int qh             = head / (args.value_heads / args.qk_heads);
    const int chunks         = chunk_count(args.tokens);
    const QkChunk* qk_src    = Packed ? packets.qk + chunk
                                      : qk_workspace + static_cast<std::int64_t>(qh) * chunks + chunk;
    const ControlChunk* ctrl = Packed ? packets.control + chunk
                                      : control_workspace + static_cast<std::int64_t>(head) * chunks +
                                            chunk;
    const auto* k_src = reinterpret_cast<const uint4*>(qk_src->k);
    auto* k_dst       = reinterpret_cast<uint4*>(sm.k);
    constexpr int kVecs = kChunkSize * kStateDim / 8;
#pragma unroll
    for (int i = tid; i < kVecs; i += kThreads<DV>) {
        common::cp_async<16, Cache::cg>(k_dst + i, k_src + i);
    }
    if (tid < kChunkSize / 4) {
        common::cp_async<16, Cache::cg>(reinterpret_cast<uint4*>(sm.prefix) + tid,
                                        reinterpret_cast<const uint4*>(ctrl->prefix) + tid);
        common::cp_async<16, Cache::cg>(reinterpret_cast<uint4*>(sm.suffix) + tid,
                                        reinterpret_cast<const uint4*>(ctrl->suffix) + tid);
    }
    common::cp_commit();
}

template <int DV>
__device__ __forceinline__ void load_matrix_async(float* dst, const float* src, int tid) {
    auto* d            = reinterpret_cast<uint4*>(dst);
    const auto* s      = reinterpret_cast<const uint4*>(src);
    constexpr int vecs = kTriElements / 4;
#pragma unroll
    for (int i = tid; i < vecs; i += kThreads<DV>) common::cp_async<16, Cache::cg>(d + i, s + i);
    common::cp_commit();
}

template <int DV>
__device__ __forceinline__ void store_residual(float* delta, const __nv_bfloat16* value,
                                               const float (&prediction)[4], const float* prefix,
                                               int r0, int n, int lane) {
    const int row = r0 + lane / 4, col = n * 8 + (lane & 3) * 2;
    const float2 v0 = __bfloat1622float2(common::load_vec<__nv_bfloat162>(value + row * DV + col));
    const float2 v1 =
        __bfloat1622float2(common::load_vec<__nv_bfloat162>(value + (row + 8) * DV + col));
    common::store_vec(
        delta + value_index<DV>(row, col),
        make_float2(v0.x - prefix[row] * prediction[0], v0.y - prefix[row] * prediction[1]));
    common::store_vec(delta + value_index<DV>(row + 8, col),
                      make_float2(v1.x - prefix[row + 8] * prediction[2],
                                  v1.y - prefix[row + 8] * prediction[3]));
}

template <int DV>
__device__ __forceinline__ void matrix_delta(float (&acc)[4], const float* matrix,
                                             const float* delta, int r0, int n, int lane) {
    const int g = lane / 4, t = lane & 3;
    // Both solve and mqk are strictly lower-triangular; skip zero upper-triangle K tiles.
    const int k_end = r0 + 16;
    for (int k = 0; k < k_end; k += 8) {
        unsigned af[4];
        common::ldmatrix_x4(
            af[0], af[1], af[2], af[3],
            common::smem_addr(
                matrix + tri_index(r0 + (lane & 7) + ((lane >> 3) & 1) * 8,
                                   k + (lane >> 4) * 4)));
        common::mma_tf32_bits(acc[0], acc[1], acc[2], acc[3], af[0], af[1], af[2], af[3],
                              __float_as_uint(delta[value_index<DV>(k + t, n * 8 + g)]),
                              __float_as_uint(delta[value_index<DV>(k + t + 4, n * 8 + g)]));
    }
}

__device__ __forceinline__ void store_output(const RecurrenceOperands& args, float (&acc)[4],
                                             int chunk, int head, int value_start, int r0, int n,
                                             int lane) {
    const int row = r0 + lane / 4, col = value_start + n * 8 + (lane & 3) * 2;
    const int t0  = chunk * kChunkSize + row;
    const auto o0 = (static_cast<std::int64_t>(t0) * args.value_heads + head) * kStateDim + col;
    if (t0 < args.tokens) {
        common::store_vec(args.out + o0,
                          __floats2bfloat162_rn(acc[0] * args.scale, acc[1] * args.scale));
    }
    if (t0 + 8 < args.tokens) {
        common::store_vec(args.out + o0 +
                              static_cast<std::int64_t>(8) * args.value_heads * kStateDim,
                          __floats2bfloat162_rn(acc[2] * args.scale, acc[3] * args.scale));
    }
}

template <int DV, class StateT, class... Metadata>
__global__ __launch_bounds__(kThreads<DV>, (DV <= 16 ? 2 : 1)) void chunk_recurrence_kernel(
    RecurrenceOperands base_args, const QkChunk* __restrict__ qk_workspace,
    const ControlChunk* __restrict__ control_workspace,
    const __grid_constant__ Metadata... metadata) {
    constexpr bool Packed = sizeof...(Metadata) != 0;
    constexpr int kWarps  = kThreads<DV> / 32;
    constexpr int NT      = DV / 8;
    constexpr int MW      = kWarps / NT;
    constexpr int MPW     = (kStateDim / 16) / MW;
    constexpr int kRowTiles = kChunkSize / 16;
    constexpr int O_NPW     = (kRowTiles * NT) / kWarps;
    static_assert(kWarps % NT == 0 && (kStateDim / 16) % MW == 0);
    static_assert((kRowTiles * NT) % kWarps == 0);

    extern __shared__ __align__(256) unsigned char backing[];
    auto& sm      = *reinterpret_cast<RecurrenceShared<DV>*>(backing);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int g = lane / 4, t = lane & 3;
    const int r_tile   = DV == 8 ? warp : warp / 2;
    const int r0       = r_tile * 16;
    const int n_base   = DV == 8 ? 0 : (warp & 1);
    const int n_stride = DV == 8 ? 1 : 2;
    const int n_start  = warp % NT;
    const int m_start  = warp / NT;

    const PackedChunks* packed = nullptr;
    if constexpr (Packed) packed = &(..., metadata);
    unsigned i = Packed ? blockIdx.y : 0;
    do {
        auto args = base_args;
        int head, value_start, chunks;
        SegmentPackets packets{};
        if constexpr (Packed) {
            constexpr int stripes = kStateDim / DV;
            head                  = gridDim.z == 1 ? blockIdx.x / stripes : blockIdx.x;
            value_start           = (gridDim.z == 1 ? blockIdx.x % stripes : blockIdx.z) * DV;
            const auto* index     = packed->index();
            const auto [s, first] = index[i];
            const auto start      = static_cast<std::int64_t>(packed->segments.cu_seqlens[s]) *
                               args.value_heads * kStateDim;
            // Use segment-local tokens in load_step1 and store_output, including their padding
            // predicates. Rebase the shared packets independently of the physical token rows.
            args.v += start;
            args.out += start;
            args.tokens = packed->segments.lengths[s];
            args.source_offset += s;
            args.destination_offset += s;
            const int end =
                i + 1 < packed->chunked_segments ? index[i + 1].first_chunk : packed->total_chunks;
            chunks       = end - first;
            const int qh = head / (args.value_heads / args.qk_heads);
            packets = {qk_workspace + static_cast<std::int64_t>(qh) * packed->total_chunks + first,
                       control_workspace + static_cast<std::int64_t>(head) * packed->total_chunks +
                           first};
        } else {
            head        = blockIdx.x / (kStateDim / DV);
            value_start = blockIdx.x % (kStateDim / DV) * DV;
            chunks      = chunk_count(args.tokens);
        }
        const auto state_base = static_cast<std::int64_t>(head) * kStateDim * kStateDim;
        const auto source_base =
            state_base +
            (args.source_offset ? *args.source_offset / std::int64_t(sizeof(StateT)) : 0);
        const auto destination_base =
            state_base +
            (args.destination_offset ? *args.destination_offset / std::int64_t(sizeof(StateT)) : 0);
        const auto* state_in = static_cast<const StateT*>(args.state_in);
        auto* state_out      = static_cast<StateT*>(args.state_out);

        // Pre-issue chunk 0 async loads so Q/K/V/prefix/suffix overlap initial state_in loads.
        if (chunks > 0) {
            load_step1_qv<DV, Packed>(sm, args, qk_workspace, head, value_start, 0, tid, packets);
            load_step1_k_ctrl<DV, Packed>(sm, args, qk_workspace, control_workspace, head, 0, tid,
                                          packets);
        }

        // MMA accumulators describe S^T[key,value]. External state remains [value,key].
        float state[MPW][4];
#pragma unroll
        for (int mi = 0; mi < MPW; ++mi) {
            const int key   = (m_start + mi * MW) * 16 + g;
            const int value = value_start + n_start * 8 + t * 2;
            state[mi][0] =
                common::load_state_scalar(state_in + source_base + value * kStateDim + key);
            state[mi][1] =
                common::load_state_scalar(state_in + source_base + (value + 1) * kStateDim + key);
            state[mi][2] =
                common::load_state_scalar(state_in + source_base + value * kStateDim + key + 8);
            state[mi][3] = common::load_state_scalar(
                state_in + source_base + (value + 1) * kStateDim + key + 8);
        }

        for (int chunk = 0; chunk < chunks; ++chunk) {
            // Overlap Q/K/V/prefix/suffix async loads with writing state -> snapshot.
#pragma unroll
            for (int mi = 0; mi < MPW; ++mi) {
                const int key = (m_start + mi * MW) * 16 + g;
                const int col = n_start * 8 + t * 2;
                common::store_vec(sm.overlay.step1.snapshot + snapshot_index<DV>(key, col),
                                  make_float2(state[mi][0], state[mi][1]));
                common::store_vec(sm.overlay.step1.snapshot + snapshot_index<DV>(key + 8, col),
                                  make_float2(state[mi][2], state[mi][3]));
            }
            common::cp_wait<0>();
            __syncthreads();

            // Step 1: prediction = K * S^T (TF32), history = Q * S^T (BF16), R = V - prefix*pred.
            float history[O_NPW][4]{};
            float prediction[O_NPW][4]{};
#pragma unroll
            for (int k = 0; k < kStateDim; k += 16) {
                unsigned ka0[4], ka1[4], qa[4];
                load_vector_tf32_a(sm.k, r0, k, lane, ka0);
                load_vector_tf32_a(sm.k, r0, k + 8, lane, ka1);
                load_vector_bf16_a(sm.overlay.step1.q, r0, k, lane, qa);
#pragma unroll
                for (int ni = 0; ni < O_NPW; ++ni) {
                    const int n = n_base + ni * n_stride;
                    const float b0 =
                        sm.overlay.step1.snapshot[snapshot_index<DV>(k + 2 * t, n * 8 + g)];
                    const float b1 =
                        sm.overlay.step1.snapshot[snapshot_index<DV>(k + 2 * t + 1, n * 8 + g)];
                    const float b2 =
                        sm.overlay.step1.snapshot[snapshot_index<DV>(k + 2 * t + 8, n * 8 + g)];
                    const float b3 =
                        sm.overlay.step1.snapshot[snapshot_index<DV>(k + 2 * t + 9, n * 8 + g)];
                    common::mma_tf32_bits(prediction[ni][0], prediction[ni][1], prediction[ni][2],
                                          prediction[ni][3], ka0[0], ka0[1], ka0[2], ka0[3],
                                          __float_as_uint(b0), __float_as_uint(b1));
                    common::mma_tf32_bits(prediction[ni][0], prediction[ni][1], prediction[ni][2],
                                          prediction[ni][3], ka1[0], ka1[1], ka1[2], ka1[3],
                                          __float_as_uint(b2), __float_as_uint(b3));
                    common::mma_bf16(history[ni][0], history[ni][1], history[ni][2], history[ni][3],
                                     qa[0], qa[1], qa[2], qa[3], common::pack_bf16x2(b0, b1),
                                     common::pack_bf16x2(b2, b3));
                }
            }
#pragma unroll
            for (int ni = 0; ni < O_NPW; ++ni) {
                store_residual<DV>(sm.delta, sm.overlay.step1.value, prediction[ni], sm.prefix, r0,
                                   n_base + ni * n_stride, lane);
            }
            __syncthreads();

            // Step 2: pipeline packed 10 KiB solve + mqk side-by-side into overlay for every DV,
            // hiding mqk global latency behind Step 2 (Delta = solve * R).
            const ControlChunk* ctrl =
                Packed ? packets.control + chunk
                       : control_workspace + static_cast<std::int64_t>(head) * chunks + chunk;
            load_matrix_async<DV>(sm.overlay.ctrl.solve, ctrl->solve, tid);
            load_matrix_async<DV>(sm.overlay.ctrl.mqk, ctrl->mqk, tid);
            common::cp_wait<1>();
            __syncthreads();

            float d_out[O_NPW][4]{};
#pragma unroll
            for (int ni = 0; ni < O_NPW; ++ni) {
                matrix_delta<DV>(d_out[ni], sm.overlay.ctrl.solve, sm.delta, r0,
                                 n_base + ni * n_stride, lane);
            }
            __syncthreads();

#pragma unroll
            for (int ni = 0; ni < O_NPW; ++ni) {
                const int col = (n_base + ni * n_stride) * 8 + t * 2;
                common::store_vec(sm.delta + value_index<DV>(r0 + g, col),
                                  make_float2(d_out[ni][0], d_out[ni][1]));
                common::store_vec(sm.delta + value_index<DV>(r0 + g + 8, col),
                                  make_float2(d_out[ni][2], d_out[ni][3]));
            }
            common::cp_wait<0>();
            __syncthreads();

            // Step 3: out = prefix * history + mqk * Delta (TF32), write BF16 outputs.
#pragma unroll
            for (int ni = 0; ni < O_NPW; ++ni) {
                const int n = n_base + ni * n_stride;
                history[ni][0] *= sm.prefix[r0 + g];
                history[ni][1] *= sm.prefix[r0 + g];
                history[ni][2] *= sm.prefix[r0 + g + 8];
                history[ni][3] *= sm.prefix[r0 + g + 8];
                matrix_delta<DV>(history[ni], sm.overlay.ctrl.mqk, sm.delta, r0, n, lane);
                store_output(args, history[ni], chunk, head, value_start, r0, n, lane);
            }

            // Step 4: S^T = gamma * S^T + K^T * diag(suffix) * Delta (master state stays FP32).
            // Overlap next chunk's Q and V async loads into overlay.step1 behind Step 4 MMAs.
            const float decay = sm.prefix[kChunkSize - 1];
            if (chunk + 1 < chunks) {
                __syncthreads();
                load_step1_qv<DV, Packed>(sm, args, qk_workspace, head, value_start, chunk + 1, tid,
                                          packets);
            }
#pragma unroll
            for (int mi = 0; mi < MPW; ++mi) {
                state[mi][0] *= decay;
                state[mi][1] *= decay;
                state[mi][2] *= decay;
                state[mi][3] *= decay;
            }
            const int state_col = n_start * 8 + g;
#pragma unroll
            for (int c0 = 0; c0 < kChunkSize; c0 += 16) {
                const unsigned db0 = common::pack_bf16x2(
                    sm.suffix[c0 + 2 * t] * sm.delta[value_index<DV>(c0 + 2 * t, state_col)],
                    sm.suffix[c0 + 2 * t + 1] *
                        sm.delta[value_index<DV>(c0 + 2 * t + 1, state_col)]);
                const unsigned db1 = common::pack_bf16x2(
                    sm.suffix[c0 + 2 * t + 8] *
                        sm.delta[value_index<DV>(c0 + 2 * t + 8, state_col)],
                    sm.suffix[c0 + 2 * t + 9] *
                        sm.delta[value_index<DV>(c0 + 2 * t + 9, state_col)]);
#pragma unroll
                for (int mi = 0; mi < MPW; ++mi) {
                    const int key_base = (m_start + mi * MW) * 16;
                    unsigned af[4];
                    load_transposed_bf16_a(sm.k, c0, key_base, lane, af);
                    common::mma_bf16(state[mi][0], state[mi][1], state[mi][2], state[mi][3], af[0],
                                     af[1], af[2], af[3], db0, db1);
                }
            }
            __syncthreads();
            if (chunk + 1 < chunks) {
                load_step1_k_ctrl<DV, Packed>(sm, args, qk_workspace, control_workspace, head,
                                              chunk + 1, tid, packets);
            }
        }

#pragma unroll
        for (int mi = 0; mi < MPW; ++mi) {
            const int key   = (m_start + mi * MW) * 16 + g;
            const int value = value_start + n_start * 8 + t * 2;
            common::store_state_scalar(state_out + destination_base + value * kStateDim + key,
                                       state[mi][0]);
            common::store_state_scalar(state_out + destination_base + (value + 1) * kStateDim + key,
                                       state[mi][1]);
            common::store_state_scalar(state_out + destination_base + value * kStateDim + key + 8,
                                       state[mi][2]);
            common::store_state_scalar(
                state_out + destination_base + (value + 1) * kStateDim + key + 8, state[mi][3]);
        }
        if constexpr (Packed) i += gridDim.y;
    } while (Packed && i < packed->chunked_segments);
}

template <int DV, class StateT, class... Metadata>
void opt_in_shared_memory() {
    constexpr int shared_bytes = sizeof(RecurrenceShared<DV>);
    if constexpr (shared_bytes > 48 * 1024) {
        static std::atomic<std::uint64_t> configured{0};
        int device;
        CUDA_CHECK(cudaGetDevice(&device));
        const auto bit = device < 64 ? std::uint64_t{1} << device : 0;
        if ((configured.load(std::memory_order_acquire) & bit) == 0) {
            CUDA_CHECK(cudaFuncSetAttribute(
                reinterpret_cast<const void*>(chunk_recurrence_kernel<DV, StateT, Metadata...>),
                cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
            if (bit) configured.fetch_or(bit, std::memory_order_release);
        }
    }
}

template <int DV, class StateT>
void launch_ragged(const RecurrenceOperands& args, const PackedChunks& packed, const QkChunk* qk,
                   const ControlChunk* control, cudaStream_t stream) {
    constexpr int stripes      = kStateDim / DV;
    constexpr int shared_bytes = sizeof(RecurrenceShared<DV>);
    opt_in_shared_memory<DV, StateT, PackedChunks>();
    const int segment_grid = std::min(packed.chunked_segments, common::kCudaGridYLimit);
    const dim3 grid        = args.value_heads <= INT_MAX / stripes
                                 ? dim3(args.value_heads * stripes, segment_grid)
                                 : dim3(args.value_heads, segment_grid, stripes);
    chunk_recurrence_kernel<DV, StateT, PackedChunks>
        <<<grid, kThreads<DV>, shared_bytes, stream>>>(args, qk, control, packed);
    CUDA_CHECK(cudaGetLastError());
}

template <int DV, class StateT>
void launch(const RecurrenceOperands& args, const QkChunk* qk, const ControlChunk* control,
            cudaStream_t stream) {
    constexpr int shared_bytes = sizeof(RecurrenceShared<DV>);
    opt_in_shared_memory<DV, StateT>();
    chunk_recurrence_kernel<DV, StateT>
        <<<args.value_heads*(kStateDim / DV), kThreads<DV>, shared_bytes, stream>>>(args, qk,
                                                                                    control);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_recurrence_ragged(const RecurrenceOperands& args, const PackedChunks& packed,
                              const QkChunk* qk, const ControlChunk* control, int value_tile,
                              cudaStream_t stream) {
    const auto dispatch = [&]<class StateT>() {
        switch (value_tile) {
        case 64:
            return launch_ragged<64, StateT>(args, packed, qk, control, stream);
        case 32:
            return launch_ragged<32, StateT>(args, packed, qk, control, stream);
        case 16:
            return launch_ragged<16, StateT>(args, packed, qk, control, stream);
        case 8:
            return launch_ragged<8, StateT>(args, packed, qk, control, stream);
        }
        throw std::logic_error("linear attention: invalid recurrence value tile");
    };
    if (args.state_dtype == DType::BF16)
        dispatch.template operator()<__nv_bfloat16>();
    else
        dispatch.template operator()<float>();
}

void launch_recurrence(const RecurrenceOperands& args, const QkChunk* qk,
                       const ControlChunk* control, int value_tile, cudaStream_t stream) {
    const auto dispatch = [&]<class StateT>() {
        switch (value_tile) {
        case 64:
            return launch<64, StateT>(args, qk, control, stream);
        case 32:
            return launch<32, StateT>(args, qk, control, stream);
        case 16:
            return launch<16, StateT>(args, qk, control, stream);
        case 8:
            return launch<8, StateT>(args, qk, control, stream);
        }
        throw std::logic_error("linear attention: invalid recurrence value tile");
    };
    if (args.state_dtype == DType::BF16)
        dispatch.template operator()<__nv_bfloat16>();
    else
        dispatch.template operator()<float>();
}

} // namespace ninfer::ops::detail::gated_delta_net::chunked
