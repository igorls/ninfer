#include "ninfer/ops/sliding_window_attention.h"

#include "core/device.h"
#include "core/layout.h"
#include "core/sycl_interop.h"
#include "ops/common/host/graph_profile.h"
#include "ops/common/host/operands.h"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kSubGroupSize         = 16;
constexpr int kHeadDim              = 128;
constexpr int kKeyBlock             = 16; // Matches SG16 1-to-1: 16 keys per tile -> parallel lane exp2!
constexpr int kPartialSgsPerWg      = 8;  // 128 work-items per partial WG
constexpr int kPartialWgThreads     = kPartialSgsPerWg * kSubGroupSize;
constexpr int kReduceSgsPerWg       = 4;  // 64 work-items per reduce WG
constexpr int kReduceWgThreads      = kReduceSgsPerWg * kSubGroupSize;
constexpr int kMaxSplits            = 32;
constexpr float kExpectedScale      = 0.08838834764831844055f;
constexpr float kLog2E              = 1.4426950408889634074f;
constexpr std::int32_t kMaxGridRows = 65535;

enum class WindowMode { Symmetric, Causal, Block };

template <WindowMode Mode>
constexpr const char* op_name = Mode == WindowMode::Block    ? "block_sliding_window_attention"
                                : Mode == WindowMode::Causal ? "causal_sliding_window_attention"
                                                             : "sliding_window_attention";

struct Plan {
    AttentionHeadGeometry geometry{};
    std::int32_t tokens         = 0;
    std::int32_t split_capacity = 1;
    std::int32_t max_context    = 0;
    std::int32_t window         = 0;
};

void validate_extent(ContextBucket bucket, int batch, int tokens, const char* op) {
    ContextBucketRange{bucket}.validate(ContextBucket::M1, op);
    if (tokens < 1 || tokens > 16 || batch < 1) {
        throw std::invalid_argument(std::string(op) + ": T must be 1..16 and B must be positive");
    }
}

template <WindowMode Mode>
Plan select_plan(AttentionHeadGeometry geometry, std::uint32_t window, ContextBucket bucket,
                 std::int32_t batch, std::int32_t tokens) {
    constexpr const char* op = op_name<Mode>;
    if constexpr (Mode == WindowMode::Symmetric) {
        const bool full =
            geometry.query_heads == 32 && geometry.kv_heads == 8 && (window == 2048 || window == 4096);
        const bool half = geometry.query_heads == 16 && geometry.kv_heads == 4 && window == 2048;
        if (geometry.head_dim != kHeadDim || (!full && !half)) {
            throw std::invalid_argument(
                "sliding_window_attention: unsupported head/window profile");
        }
    } else if constexpr (Mode == WindowMode::Causal) {
        if (geometry.head_dim != kHeadDim || geometry.query_heads != 16 || geometry.kv_heads != 2 ||
            window != 2048) {
            throw std::invalid_argument(
                "causal_sliding_window_attention: unsupported head/window profile");
        }
    } else {
        if (geometry.head_dim != kHeadDim || geometry.query_heads != 24 || geometry.kv_heads != 8 ||
            window != 1024) {
            throw std::invalid_argument(
                "block_sliding_window_attention: unsupported head/window profile");
        }
    }
    validate_extent(bucket, batch, tokens, op);

    // Target 128-256 WGs (1024-2048 SG16s) across Arc Pro B70's 32 Xe2 cores while keeping
    // split-reduce workspace traffic minimal.
    int splits = 1;
    if constexpr (Mode == WindowMode::Causal) {
        // Hkv = 2
        if (batch == 1)
            splits = 32;
        else if (batch == 2)
            splits = 16;
        else if (batch <= 4)
            splits = 8;
        else if (batch <= 8)
            splits = 4;
        else if (batch <= 16)
            splits = 2;
        else
            splits = 1;
    } else {
        // Hkv = 4 or 8
        if (batch == 1)
            splits = 16;
        else if (batch == 2)
            splits = 8;
        else if (batch <= 4)
            splits = 4;
        else if (batch <= 8)
            splits = 2;
        else
            splits = 1;
    }

    const auto bucket_tokens = context_bucket_tokens(bucket);
    const std::int32_t max_context =
        (Mode == WindowMode::Symmetric && bucket_tokens < window)
            ? static_cast<std::int32_t>(bucket_tokens)
            : std::numeric_limits<std::int32_t>::max();
    return {geometry, tokens, splits, max_context, static_cast<std::int32_t>(window)};
}

struct PartialWorkspace {
    Tensor acc;
    Tensor m;
    Tensor l;
};

template <class Allocator>
PartialWorkspace allocate_workspace(Allocator& workspace, AttentionHeadGeometry geometry,
                                    std::int32_t tokens, std::int32_t splits,
                                    std::int32_t batch_size) {
    if (splits <= 1) { return {}; }
    return {
        workspace.alloc(DType::FP32,
                        {kHeadDim, geometry.query_heads, tokens, splits * batch_size}),
        workspace.alloc(DType::FP32, {geometry.query_heads, tokens, splits * batch_size}),
        workspace.alloc(DType::FP32, {geometry.query_heads, tokens, splits * batch_size}),
    };
}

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

inline void unpack_u4_f16(sycl::uint4 packed, float (&out)[8]) noexcept {
    const auto hv = sycl::bit_cast<sycl::vec<sycl::half, 8>>(packed);
    const auto fv = hv.template convert<float>();
    out[0]        = fv[0];
    out[1]        = fv[1];
    out[2]        = fv[2];
    out[3]        = fv[3];
    out[4]        = fv[4];
    out[5]        = fv[5];
    out[6]        = fv[6];
    out[7]        = fv[7];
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

template <WindowMode Mode, int KVHeads, int Group, int RowsPerSg, bool Direct>
struct SlidingWindowPartialKernel;

template <WindowMode Mode, int KVHeads, int Group>
struct SlidingWindowReduceKernel;

// High-occupancy SIMT FlashDecoding kernel capped at RowsPerSg <= 2 (<= 32 float registers for
// Q+acc per lane -> 0 GRF spills and full 8-thread/XVE Xe2 occupancy).
template <WindowMode Mode, int KVHeads, int Group, int RowsPerSg, bool Direct>
void launch_partial(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                    const Tensor& sequence, const Tensor& valid_columns, float scale,
                    const ConstCyclicKVCacheLayerView& context, const Plan& plan,
                    Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l, Tensor& out,
                    sycl::queue& queue) {
    static constexpr int QHeads      = KVHeads * Group;
    static constexpr int VecsPerHead = kHeadDim / 8; // 16 uint4 vectors per 128-dim head
    static constexpr int RowsPerWg   = kPartialSgsPerWg * RowsPerSg;

    const int tokens         = plan.tokens;
    const int batch          = q.ne[3];
    const int row_count      = tokens * Group;
    const int query_tiles    = (row_count + RowsPerWg - 1) / RowsPerWg;
    const int split_capacity = Direct ? 1 : plan.split_capacity;
    const int window         = plan.window;
    const int window_mask    = window - 1;
    const int padded_context = static_cast<int>(context.padded_capacity);
    const int max_context    = plan.max_context;

    const auto* q_p        = static_cast<const std::uint16_t*>(q.data);
    const auto* qk_p       = static_cast<const std::uint16_t*>(query_k.data);
    const auto* qv_p       = static_cast<const std::uint16_t*>(query_v.data);
    const auto* seq_p      = static_cast<const std::int32_t*>(sequence.data);
    const auto* valid_p    = static_cast<const std::int32_t*>(valid_columns.data);
    const auto* k_off_p    = static_cast<const std::int64_t*>(context.k.records.byte_offsets.data);
    const auto* v_off_p    = static_cast<const std::int64_t*>(context.v.records.byte_offsets.data);
    const auto* ctx_k_base = common::operand::state_field_base<const std::uint16_t>(context.k);
    const auto* ctx_v_base = common::operand::state_field_base<const std::uint16_t>(context.v);

    auto* p_acc = Direct ? nullptr : static_cast<float*>(partial_acc.data);
    auto* p_m   = Direct ? nullptr : static_cast<float*>(partial_m.data);
    auto* p_l   = Direct ? nullptr : static_cast<float*>(partial_l.data);
    auto* out_p = static_cast<std::uint16_t*>(out.data);

    queue.submit([&](sycl::handler& cgh) {
        // 8 KiB total SLM per WG: 16 keys x 128 BF16 (4 KiB) + 16 vals x 128 FP16/BF16 (4 KiB).
        sycl::local_accessor<sycl::uint4, 1> k_slm(
            sycl::range<1>{static_cast<std::size_t>(kKeyBlock * VecsPerHead)}, cgh);
        sycl::local_accessor<sycl::uint4, 1> v_slm(
            sycl::range<1>{static_cast<std::size_t>(kKeyBlock * VecsPerHead)}, cgh);

        cgh.parallel_for<SlidingWindowPartialKernel<Mode, KVHeads, Group, RowsPerSg, Direct>>(
            sycl::nd_range<3>{
                sycl::range<3>{static_cast<std::size_t>(batch),
                               static_cast<std::size_t>(split_capacity),
                               static_cast<std::size_t>(KVHeads * query_tiles) * kPartialWgThreads},
                sycl::range<3>{1, 1, kPartialWgThreads}},
            [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                auto wg          = it.get_group();
                auto sg          = it.get_sub_group();
                const int b      = static_cast<int>(it.get_group(0));
                const int split  = static_cast<int>(it.get_group(1));
                const int blk_x  = static_cast<int>(it.get_group(2));
                const int kv_h   = blk_x % KVHeads;
                const int q_tile = blk_x / KVHeads;
                const int tid    = static_cast<int>(it.get_local_id(2));
                const int sg_id  = tid >> 4;
                const int lane   = tid & 15;

                const std::int64_t q_batch_elems  = static_cast<std::int64_t>(kHeadDim) * QHeads * tokens;
                const std::int64_t kv_batch_elems = static_cast<std::int64_t>(kHeadDim) * KVHeads * tokens;
                const std::int64_t stat_elems     = static_cast<std::int64_t>(QHeads) * tokens;

                const std::uint16_t* b_q  = q_p + q_batch_elems * b;
                const std::uint16_t* b_qk = qk_p + kv_batch_elems * b;
                const std::uint16_t* b_qv = qv_p + kv_batch_elems * b;
                std::uint16_t* b_out      = out_p + q_batch_elems * b;

                const int valid = valid_p[b];
                if (valid <= 0 || valid > tokens) {
                    if constexpr (Direct) {
                        const int row0 = q_tile * RowsPerWg + sg_id * RowsPerSg;
#pragma unroll
                        for (int r = 0; r < RowsPerSg; ++r) {
                            const int local_row = row0 + r;
                            if (local_row < row_count) {
                                const int tok = local_row / Group;
                                const int q_h = kv_h * Group + (local_row - tok * Group);
                                const std::int64_t off =
                                    (static_cast<std::int64_t>(tok) * QHeads + q_h) * kHeadDim +
                                    lane * 8;
                                *reinterpret_cast<sycl::uint4*>(b_out + off) = sycl::uint4(0u);
                            }
                        }
                    }
                    return;
                }

                const int length = (Mode == WindowMode::Block)
                                       ? seq_p[b]
                                       : seq_p[static_cast<std::int64_t>(b) * tokens];
                if (length < 0 || length > max_context) {
                    if constexpr (Direct) {
                        const int row0 = q_tile * RowsPerWg + sg_id * RowsPerSg;
#pragma unroll
                        for (int r = 0; r < RowsPerSg; ++r) {
                            const int local_row = row0 + r;
                            if (local_row < row_count) {
                                const int tok = local_row / Group;
                                const int q_h = kv_h * Group + (local_row - tok * Group);
                                const std::int64_t off =
                                    (static_cast<std::int64_t>(tok) * QHeads + q_h) * kHeadDim +
                                    lane * 8;
                                *reinterpret_cast<sycl::uint4*>(b_out + off) = sycl::uint4(0u);
                            }
                        }
                    }
                    return;
                }

                const int context_count =
                    (Mode == WindowMode::Block) ? sycl::min(length, window)
                                                : sycl::min(length, window_mask);
                const int context_start = length - context_count;
                const int context_tiles = (context_count + kKeyBlock - 1) / kKeyBlock;
                const int active_splits =
                    context_tiles > 0 ? sycl::min(context_tiles, split_capacity) : 1;
                if (split >= active_splits) { return; }

                int tile_begin         = split;
                int context_tile_count = context_tiles > 0 ? 1 : 0;
                if (context_tiles > active_splits) {
                    tile_begin         = context_tiles * split / active_splits;
                    const int tile_end = context_tiles * (split + 1) / active_splits;
                    context_tile_count = tile_end - tile_begin;
                }
                const bool owns_query = (split == active_splits - 1);

                const std::uint16_t* rec_k = nullptr;
                const std::uint16_t* rec_v = nullptr;
                if (context_tile_count > 0) {
                    rec_k = ctx_k_base + k_off_p[b] / 2 +
                            static_cast<std::int64_t>(kHeadDim) * padded_context * kv_h;
                    rec_v = ctx_v_base + v_off_p[b] / 2 +
                            static_cast<std::int64_t>(kHeadDim) * padded_context * kv_h;
                }

                float q_reg[RowsPerSg][8];
                float acc[RowsPerSg][8];
                float m_val[RowsPerSg];
                float l_val[RowsPerSg];
                int q_tok[RowsPerSg];
                int q_pos[RowsPerSg];
                bool q_live[RowsPerSg];

                const int row0 = q_tile * RowsPerWg + sg_id * RowsPerSg;
#pragma unroll
                for (int r = 0; r < RowsPerSg; ++r) {
                    const int local_row = row0 + r;
                    q_tok[r]            = local_row / Group;
                    q_live[r]           = (local_row < row_count) && (q_tok[r] < valid);
                    q_pos[r]            = q_live[r] ? (length + q_tok[r]) : 0;
                    m_val[r]            = -std::numeric_limits<float>::infinity();
                    l_val[r]            = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        q_reg[r][j] = 0.0f;
                        acc[r][j]   = 0.0f;
                    }
                    if (q_live[r]) {
                        const int q_h = kv_h * Group + (local_row - q_tok[r] * Group);
                        const std::int64_t q_off =
                            (static_cast<std::int64_t>(q_tok[r]) * QHeads + q_h) * kHeadDim +
                            lane * 8;
                        const sycl::uint4 raw_q =
                            *reinterpret_cast<const sycl::uint4*>(b_q + q_off);
                        unpack_u4_bf16(raw_q, q_reg[r]);
                        // Pre-multiply Q by attention scale so dot product yields scaled score directly.
#pragma unroll
                        for (int j = 0; j < 8; ++j) { q_reg[r][j] *= scale; }
                    }
                }

                // Hot context loop: FP16 context V, zero is_query branch inside inner loops.
                for (int iter = 0; iter < context_tile_count; ++iter) {
                    const int key0    = context_start + (tile_begin + iter) * kKeyBlock;
                    const int valid_k = sycl::min(kKeyBlock, length - key0);

                    // 2 coalesced uint4 loads per thread (128 threads x 2 = 256 vectors = 16 keys).
                    for (int chunk = tid; chunk < kKeyBlock * VecsPerHead;
                         chunk += kPartialWgThreads) {
                        const int k_row = chunk >> 4;
                        const int d_vec = chunk & 15;
                        if (k_row < valid_k) {
                            const int slot = (key0 + k_row) & window_mask;
                            const std::int64_t src =
                                static_cast<std::int64_t>(slot) * kHeadDim + d_vec * 8;
                            k_slm[chunk] = *reinterpret_cast<const sycl::uint4*>(rec_k + src);
                            v_slm[chunk] = *reinterpret_cast<const sycl::uint4*>(rec_v + src);
                        } else {
                            k_slm[chunk] = sycl::uint4(0u);
                            v_slm[chunk] = sycl::uint4(0u);
                        }
                    }
                    sycl::group_barrier(wg);

                    float my_score[RowsPerSg];
#pragma unroll
                    for (int r = 0; r < RowsPerSg; ++r) {
                        my_score[r] = -std::numeric_limits<float>::infinity();
                    }

                    for (int k = 0; k < valid_k; ++k) {
                        float kf[8];
                        unpack_u4_bf16(k_slm[k * VecsPerHead + lane], kf);
#pragma unroll
                        for (int r = 0; r < RowsPerSg; ++r) {
                            float dot = 0.0f;
#pragma unroll
                            for (int j = 0; j < 8; ++j) { dot = sycl::fma(q_reg[r][j], kf[j], dot); }
                            const float sum = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                            if (lane == k && q_live[r]) {
                                bool vis = true;
                                if constexpr (Mode != WindowMode::Block) {
                                    vis = ((key0 + k) >= q_pos[r] - window_mask);
                                }
                                my_score[r] = vis ? sum : -std::numeric_limits<float>::infinity();
                            }
                        }
                    }

                    float my_p[RowsPerSg];
#pragma unroll
                    for (int r = 0; r < RowsPerSg; ++r) {
                        const float tile_m =
                            sycl::reduce_over_group(sg, my_score[r], sycl::maximum<float>());
                        const float next_m = sycl::fmax(m_val[r], tile_m);
                        const float alpha =
                            (m_val[r] == -std::numeric_limits<float>::infinity())
                                ? 0.0f
                                : (next_m == m_val[r]
                                       ? 1.0f
                                       : sycl::exp2((m_val[r] - next_m) * kLog2E));
                        const float p =
                            (my_score[r] > -std::numeric_limits<float>::infinity())
                                ? sycl::exp2((my_score[r] - next_m) * kLog2E)
                                : 0.0f;
                        my_p[r]            = p;
                        const float tile_l = sycl::reduce_over_group(sg, p, sycl::plus<float>());
                        l_val[r]           = sycl::fma(l_val[r], alpha, tile_l);
                        m_val[r]           = next_m;
#pragma unroll
                        for (int j = 0; j < 8; ++j) { acc[r][j] *= alpha; }
                    }

                    for (int k = 0; k < valid_k; ++k) {
                        float vf[8];
                        unpack_u4_f16(v_slm[k * VecsPerHead + lane], vf);
#pragma unroll
                        for (int r = 0; r < RowsPerSg; ++r) {
                            const float p_rk = sycl::group_broadcast(sg, my_p[r], k);
#pragma unroll
                            for (int j = 0; j < 8; ++j) { acc[r][j] = sycl::fma(p_rk, vf[j], acc[r][j]); }
                        }
                    }

                    if (iter + 1 < context_tile_count || owns_query) { sycl::group_barrier(wg); }
                }

                // Single temporary query K/V tile (BF16 K and BF16 V) hoisted outside main loop.
                if (owns_query) {
                    for (int chunk = tid; chunk < kKeyBlock * VecsPerHead;
                         chunk += kPartialWgThreads) {
                        const int k_row = chunk >> 4;
                        const int d_vec = chunk & 15;
                        if (k_row < valid) {
                            const std::int64_t src =
                                (static_cast<std::int64_t>(k_row) * KVHeads + kv_h) * kHeadDim +
                                d_vec * 8;
                            k_slm[chunk] = *reinterpret_cast<const sycl::uint4*>(b_qk + src);
                            v_slm[chunk] = *reinterpret_cast<const sycl::uint4*>(b_qv + src);
                        } else {
                            k_slm[chunk] = sycl::uint4(0u);
                            v_slm[chunk] = sycl::uint4(0u);
                        }
                    }
                    sycl::group_barrier(wg);

                    float my_score[RowsPerSg];
#pragma unroll
                    for (int r = 0; r < RowsPerSg; ++r) {
                        my_score[r] = -std::numeric_limits<float>::infinity();
                    }

                    for (int k = 0; k < valid; ++k) {
                        float kf[8];
                        unpack_u4_bf16(k_slm[k * VecsPerHead + lane], kf);
#pragma unroll
                        for (int r = 0; r < RowsPerSg; ++r) {
                            float dot = 0.0f;
#pragma unroll
                            for (int j = 0; j < 8; ++j) { dot = sycl::fma(q_reg[r][j], kf[j], dot); }
                            const float sum = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                            if (lane == k && q_live[r]) {
                                bool vis = true;
                                if constexpr (Mode == WindowMode::Causal) { vis = (k <= q_tok[r]); }
                                my_score[r] = vis ? sum : -std::numeric_limits<float>::infinity();
                            }
                        }
                    }

                    float my_p[RowsPerSg];
#pragma unroll
                    for (int r = 0; r < RowsPerSg; ++r) {
                        const float tile_m =
                            sycl::reduce_over_group(sg, my_score[r], sycl::maximum<float>());
                        const float next_m = sycl::fmax(m_val[r], tile_m);
                        const float alpha =
                            (m_val[r] == -std::numeric_limits<float>::infinity())
                                ? 0.0f
                                : (next_m == m_val[r]
                                       ? 1.0f
                                       : sycl::exp2((m_val[r] - next_m) * kLog2E));
                        const float p =
                            (my_score[r] > -std::numeric_limits<float>::infinity())
                                ? sycl::exp2((my_score[r] - next_m) * kLog2E)
                                : 0.0f;
                        my_p[r]            = p;
                        const float tile_l = sycl::reduce_over_group(sg, p, sycl::plus<float>());
                        l_val[r]           = sycl::fma(l_val[r], alpha, tile_l);
                        m_val[r]           = next_m;
#pragma unroll
                        for (int j = 0; j < 8; ++j) { acc[r][j] *= alpha; }
                    }

                    for (int k = 0; k < valid; ++k) {
                        float vf[8];
                        unpack_u4_bf16(v_slm[k * VecsPerHead + lane], vf);
#pragma unroll
                        for (int r = 0; r < RowsPerSg; ++r) {
                            const float p_rk = sycl::group_broadcast(sg, my_p[r], k);
#pragma unroll
                            for (int j = 0; j < 8; ++j) { acc[r][j] = sycl::fma(p_rk, vf[j], acc[r][j]); }
                        }
                    }
                }

                // Store final output (Direct) or split partials (Split-K).
                if constexpr (Direct) {
#pragma unroll
                    for (int r = 0; r < RowsPerSg; ++r) {
                        const int local_row = row0 + r;
                        if (local_row < row_count) {
                            const int tok = q_tok[r];
                            const int q_h = kv_h * Group + (local_row - tok * Group);
                            const std::int64_t off =
                                (static_cast<std::int64_t>(tok) * QHeads + q_h) * kHeadDim +
                                lane * 8;
                            if (tok < valid) {
                                const float inv_l = l_val[r] > 0.0f ? (1.0f / l_val[r]) : 0.0f;
                                float out_f[8];
#pragma unroll
                                for (int j = 0; j < 8; ++j) { out_f[j] = acc[r][j] * inv_l; }
                                *reinterpret_cast<sycl::uint4*>(b_out + off) = pack_u4_bf16(out_f);
                            } else {
                                *reinterpret_cast<sycl::uint4*>(b_out + off) = sycl::uint4(0u);
                            }
                        }
                    }
                } else {
                    float* b_p_acc = p_acc + q_batch_elems * split_capacity * b;
                    float* b_p_m   = p_m + stat_elems * split_capacity * b;
                    float* b_p_l   = p_l + stat_elems * split_capacity * b;
#pragma unroll
                    for (int r = 0; r < RowsPerSg; ++r) {
                        const int local_row = row0 + r;
                        if (local_row < row_count && q_live[r]) {
                            const int tok = q_tok[r];
                            const int q_h = kv_h * Group + (local_row - tok * Group);
                            const std::int64_t stat_idx =
                                q_h + static_cast<std::int64_t>(QHeads) *
                                          (tok + static_cast<std::int64_t>(tokens) * split);
                            if (lane == 0) {
                                b_p_m[stat_idx] = m_val[r];
                                b_p_l[stat_idx] = l_val[r];
                            }
                            const std::int64_t acc_off = stat_idx * kHeadDim + lane * 8;
#pragma unroll
                            for (int j = 0; j < 8; ++j) { b_p_acc[acc_off + j] = acc[r][j]; }
                        }
                    }
                }
            });
    });
}

template <WindowMode Mode, int KVHeads, int Group>
void launch_reduce(const Tensor& sequence, const Tensor& valid_columns, const Plan& plan,
                   int batch, const Tensor& partial_acc, const Tensor& partial_m,
                   const Tensor& partial_l, Tensor& out, sycl::queue& queue) {
    static constexpr int QHeads = KVHeads * Group;
    const int tokens            = plan.tokens;
    const int split_capacity    = plan.split_capacity;
    const int window            = plan.window;
    const int window_mask       = window - 1;
    const int max_context       = plan.max_context;

    const auto* seq_p   = static_cast<const std::int32_t*>(sequence.data);
    const auto* valid_p = static_cast<const std::int32_t*>(valid_columns.data);
    const auto* p_acc   = static_cast<const float*>(partial_acc.data);
    const auto* p_m     = static_cast<const float*>(partial_m.data);
    const auto* p_l     = static_cast<const float*>(partial_l.data);
    auto* out_p         = static_cast<std::uint16_t*>(out.data);

    const int total_rows = QHeads * tokens;
    const int reduce_wgs = (total_rows + kReduceSgsPerWg - 1) / kReduceSgsPerWg;

    queue.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> weights_slm(
            sycl::range<1>{static_cast<std::size_t>(kReduceSgsPerWg * kMaxSplits)}, cgh);

        cgh.parallel_for<SlidingWindowReduceKernel<Mode, KVHeads, Group>>(
            sycl::nd_range<2>{
                sycl::range<2>{static_cast<std::size_t>(batch),
                               static_cast<std::size_t>(reduce_wgs) * kReduceWgThreads},
                sycl::range<2>{1, kReduceWgThreads}},
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                auto sg         = it.get_sub_group();
                const int b     = static_cast<int>(it.get_group(0));
                const int blk_x = static_cast<int>(it.get_group(1));
                const int tid   = static_cast<int>(it.get_local_id(1));
                const int sg_id = tid >> 4;
                const int lane  = tid & 15;

                const int row = blk_x * kReduceSgsPerWg + sg_id;
                if (row >= total_rows) { return; }
                const int tok = row / QHeads;
                const int q_h = row - tok * QHeads;

                const std::int64_t q_batch_elems = static_cast<std::int64_t>(kHeadDim) * QHeads * tokens;
                const std::int64_t stat_elems    = static_cast<std::int64_t>(QHeads) * tokens;
                std::uint16_t* b_out             = out_p + q_batch_elems * b;
                const std::int64_t out_off =
                    (static_cast<std::int64_t>(tok) * QHeads + q_h) * kHeadDim + lane * 8;

                const int valid = valid_p[b];
                if (valid <= 0 || valid > tokens || tok >= valid) {
                    *reinterpret_cast<sycl::uint4*>(b_out + out_off) = sycl::uint4(0u);
                    return;
                }
                const int length = (Mode == WindowMode::Block)
                                       ? seq_p[b]
                                       : seq_p[static_cast<std::int64_t>(b) * tokens];
                if (length < 0 || length > max_context) {
                    *reinterpret_cast<sycl::uint4*>(b_out + out_off) = sycl::uint4(0u);
                    return;
                }

                const int context_count =
                    (Mode == WindowMode::Block) ? sycl::min(length, window)
                                                : sycl::min(length, window_mask);
                const int context_tiles = (context_count + kKeyBlock - 1) / kKeyBlock;
                const int active_splits =
                    context_tiles > 0 ? sycl::min(context_tiles, split_capacity) : 1;

                const float* b_p_acc = p_acc + q_batch_elems * split_capacity * b;
                const float* b_p_m   = p_m + stat_elems * split_capacity * b;
                const float* b_p_l   = p_l + stat_elems * split_capacity * b;

                float local_m = -std::numeric_limits<float>::infinity();
                for (int s = lane; s < active_splits; s += kSubGroupSize) {
                    const std::int64_t idx =
                        q_h + static_cast<std::int64_t>(QHeads) *
                                  (tok + static_cast<std::int64_t>(tokens) * s);
                    local_m = sycl::fmax(local_m, b_p_m[idx]);
                }
                const float max_m = sycl::reduce_over_group(sg, local_m, sycl::maximum<float>());

                float local_l = 0.0f;
                for (int s = lane; s < active_splits; s += kSubGroupSize) {
                    const std::int64_t idx =
                        q_h + static_cast<std::int64_t>(QHeads) *
                                  (tok + static_cast<std::int64_t>(tokens) * s);
                    const float ms = b_p_m[idx];
                    const float w  = (ms > -std::numeric_limits<float>::infinity() &&
                                     max_m > -std::numeric_limits<float>::infinity())
                                         ? sycl::exp(ms - max_m)
                                         : 0.0f;
                    weights_slm[sg_id * kMaxSplits + s] = w;
                    local_l = sycl::fma(b_p_l[idx], w, local_l);
                }
                const float denom = sycl::reduce_over_group(sg, local_l, sycl::plus<float>());
                sycl::group_barrier(sg);

                float num[8] = {};
                for (int s = 0; s < active_splits; ++s) {
                    const float w = weights_slm[sg_id * kMaxSplits + s];
                    if (w == 0.0f) { continue; }
                    const std::int64_t acc_off =
                        (q_h + static_cast<std::int64_t>(QHeads) *
                                   (tok + static_cast<std::int64_t>(tokens) * s)) *
                            kHeadDim +
                        lane * 8;
#pragma unroll
                    for (int j = 0; j < 8; ++j) { num[j] = sycl::fma(b_p_acc[acc_off + j], w, num[j]); }
                }

                const float inv_denom = denom > 0.0f ? (1.0f / denom) : 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) { num[j] *= inv_denom; }
                *reinterpret_cast<sycl::uint4*>(b_out + out_off) = pack_u4_bf16(num);
            });
    });
}

template <WindowMode Mode, int KVHeads, int Group>
void dispatch_rows_and_direct(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                              const Tensor& sequence, const Tensor& valid_columns, float scale,
                              const ConstCyclicKVCacheLayerView& context, const Plan& plan,
                              Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l,
                              Tensor& out, sycl::queue& queue) {
    const int row_count = plan.tokens * Group;
    const bool direct   = (plan.split_capacity <= 1);
    const auto run      = [&]<int RowsPerSg>() {
        if (direct) {
            launch_partial<Mode, KVHeads, Group, RowsPerSg, true>(
                q, query_k, query_v, sequence, valid_columns, scale, context, plan, partial_acc,
                partial_m, partial_l, out, queue);
        } else {
            launch_partial<Mode, KVHeads, Group, RowsPerSg, false>(
                q, query_k, query_v, sequence, valid_columns, scale, context, plan, partial_acc,
                partial_m, partial_l, out, queue);
        }
    };
    if (row_count <= 8) {
        run.template operator()<1>();
    } else {
        // Capped at RowsPerSg = 2 to keep Q+acc <= 32 floats/lane -> 0 GRF spills & max Xe2 occupancy.
        run.template operator()<2>();
    }
    if (!direct) {
        launch_reduce<Mode, KVHeads, Group>(sequence, valid_columns, plan, q.ne[3], partial_acc,
                                            partial_m, partial_l, out, queue);
    }
}

void validate_context(const ConstCyclicKVCacheLayerView& context, AttentionHeadGeometry geometry,
                      std::uint32_t window, const char* op, Device device) {
    common::operand::device(context.device(), device, op, "cache");
    if (context.storage != KvCacheStorage::BFloat16 || context.num_kv_heads != geometry.kv_heads ||
        context.head_dim != kHeadDim || context.capacity != window ||
        context.padded_capacity < context.capacity || context.k.field.layers != 1 ||
        context.v.field.layers != 1) {
        throw std::invalid_argument(std::string(op) + ": invalid cyclic context");
    }
    if (context.padded_capacity >
        static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error(std::string(op) + ": padded capacity exceeds int32");
    }
    const auto padded = static_cast<std::int32_t>(context.padded_capacity);
    common::operand::state_field(context.k, DType::BF16, {kHeadDim, padded, geometry.kv_heads}, 16,
                                 op, "context K", device);
    common::operand::state_field(context.v, DType::FP16, {kHeadDim, padded, geometry.kv_heads}, 16,
                                 op, "context V", device);
}

template <WindowMode Mode>
OpGraphProfile graph_profile(AttentionHeadGeometry geometry, std::uint32_t window,
                             ContextBucket bucket, std::int32_t batch_size, std::int32_t tokens) {
    const auto plan = select_plan<Mode>(geometry, window, bucket, batch_size, tokens);
    const std::uint64_t words[]{
        static_cast<std::uint64_t>(Mode),
        static_cast<std::uint64_t>(geometry.head_dim),
        static_cast<std::uint64_t>(geometry.query_heads),
        static_cast<std::uint64_t>(geometry.kv_heads),
        static_cast<std::uint64_t>(batch_size),
        static_cast<std::uint64_t>(plan.tokens),
        static_cast<std::uint64_t>(plan.window),
        static_cast<std::uint64_t>(plan.split_capacity),
        static_cast<std::uint64_t>(plan.max_context),
    };
    return detail::make_op_graph_profile(words);
}

template <WindowMode Mode>
std::size_t workspace_capacity(AttentionHeadGeometry geometry, std::uint32_t window,
                               ContextBucketRange buckets, std::int32_t batch_size,
                               std::int32_t min_tokens, std::int32_t max_tokens) {
    buckets.validate(ContextBucket::M1, op_name<Mode>);
    if (min_tokens < 1 || max_tokens < min_tokens || max_tokens > 16 || batch_size < 1) {
        throw std::invalid_argument(std::string(op_name<Mode>) +
                                    ": invalid workspace B/T interval");
    }
    std::size_t capacity = 0;
    buckets.for_each([&](ContextBucket bucket) {
        for (int tokens = min_tokens; tokens <= max_tokens; ++tokens) {
            const auto plan = select_plan<Mode>(geometry, window, bucket, batch_size, tokens);
            WorkspaceLayoutBuilder layout;
            (void)allocate_workspace(layout, geometry, tokens, plan.split_capacity,
                                     std::min(batch_size, kMaxGridRows));
            capacity = std::max(capacity, layout.peak_bytes(1));
        }
    });
    return capacity;
}

template <WindowMode Mode>
void run_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                   const Tensor& sequence, const Tensor& valid_columns,
                   AttentionHeadGeometry geometry, std::uint32_t window, float scale,
                   const ConstCyclicKVCacheLayerView& context, ContextBucket bucket,
                   MemoryArena& workspace, Tensor& out, CudaExecutionView execution) {
    constexpr const char* op = op_name<Mode>;
    const std::int32_t tokens = q.ne[2];
    const std::int32_t batch  = q.ne[3];
    const Plan plan           = select_plan<Mode>(geometry, window, bucket, batch, tokens);
    if (!(scale > 0.0f) || !std::isfinite(scale) ||
        std::fabs(scale - kExpectedScale) > 1.0e-7f) {
        throw std::invalid_argument(std::string(op) + ": unsupported scale");
    }

    const Device dev = execution.device();
    using namespace common::operand;
    device(workspace.device(), dev, op, "workspace");
    tensor(q, DType::BF16, {kHeadDim, geometry.query_heads, tokens, batch}, 16, op, "q", dev);
    tensor(query_k, DType::BF16, {kHeadDim, geometry.kv_heads, tokens, batch}, 16, op, "query_k",
           dev);
    tensor(query_v, DType::BF16, {kHeadDim, geometry.kv_heads, tokens, batch}, 16, op, "query_v",
           dev);
    if constexpr (Mode == WindowMode::Block) {
        tensor(sequence, DType::I32, {batch}, 4, op, "context_lengths", dev);
    } else {
        tensor(sequence, DType::I32, {tokens, batch}, 4, op, "positions", dev);
    }
    tensor(valid_columns, DType::I32, {batch}, 4, op, "valid_columns", dev);
    tensor(out, DType::BF16, {kHeadDim, geometry.query_heads, tokens, batch}, 16, op, "out", dev);
    validate_context(context, geometry, window, op, dev);
    tensor(context.k.records.byte_offsets, DType::I64, {batch}, 8, op, "context K offsets", dev);
    tensor(context.v.records.byte_offsets, DType::I64, {batch}, 8, op, "context V offsets", dev);

    const std::int32_t chunk_batch = std::min(batch, kMaxGridRows);
    auto scope                     = workspace.scope();
    auto partials = allocate_workspace(workspace, geometry, tokens, plan.split_capacity, chunk_batch);

    std::array<Range, 13> ranges{};
    std::size_t n = 0;
    ranges[n++]   = range(q, op);
    ranges[n++]   = range(query_k, op);
    ranges[n++]   = range(query_v, op);
    ranges[n++]   = range(sequence, op);
    ranges[n++]   = range(valid_columns, op);
    ranges[n++]   = range(out, op);
    ranges[n++]   = range(context.k.records.storage.data, context.k.records.storage.bytes, op);
    if (context.v.records.storage.data != context.k.records.storage.data) {
        ranges[n++] = range(context.v.records.storage.data, context.v.records.storage.bytes, op);
    }
    ranges[n++] = range(context.k.records.byte_offsets, op);
    if (context.v.records.byte_offsets.data != context.k.records.byte_offsets.data) {
        ranges[n++] = range(context.v.records.byte_offsets, op);
    }
    if (plan.split_capacity > 1) {
        ranges[n++] = range(partials.acc, op);
        ranges[n++] = range(partials.m, op);
        ranges[n++] = range(partials.l, op);
    }
    disjoint(std::span<const Range>(ranges.data(), n), op);

    auto& queue = sycl_detail::queue_from(execution);
    for (std::int32_t base = 0; base < batch; base += kMaxGridRows) {
        const std::int32_t count = std::min(kMaxGridRows, batch - base);
        const Tensor cq          = q.slice(3, base, count);
        const Tensor cqk         = query_k.slice(3, base, count);
        const Tensor cqv         = query_v.slice(3, base, count);
        const Tensor cseq =
            (Mode == WindowMode::Block) ? sequence.slice(0, base, count) : sequence.slice(1, base, count);
        const Tensor cval        = valid_columns.slice(0, base, count);
        Tensor cout              = out.slice(3, base, count);
        ConstCyclicKVCacheLayerView cctx = context;
        cctx.k.records.byte_offsets      = context.k.records.byte_offsets.slice(0, base, count);
        cctx.v.records.byte_offsets      = context.v.records.byte_offsets.slice(0, base, count);

        if constexpr (Mode == WindowMode::Symmetric) {
            if (geometry.kv_heads == 8) {
                dispatch_rows_and_direct<WindowMode::Symmetric, 8, 4>(
                    cq, cqk, cqv, cseq, cval, scale, cctx, plan, partials.acc, partials.m,
                    partials.l, cout, queue);
            } else {
                dispatch_rows_and_direct<WindowMode::Symmetric, 4, 4>(
                    cq, cqk, cqv, cseq, cval, scale, cctx, plan, partials.acc, partials.m,
                    partials.l, cout, queue);
            }
        } else if constexpr (Mode == WindowMode::Causal) {
            dispatch_rows_and_direct<WindowMode::Causal, 2, 8>(
                cq, cqk, cqv, cseq, cval, scale, cctx, plan, partials.acc, partials.m, partials.l,
                cout, queue);
        } else {
            dispatch_rows_and_direct<WindowMode::Block, 8, 3>(
                cq, cqk, cqv, cseq, cval, scale, cctx, plan, partials.acc, partials.m, partials.l,
                cout, queue);
        }
    }
}

} // namespace

OpGraphProfile sliding_window_attention_graph_profile(AttentionHeadGeometry geometry,
                                                      std::uint32_t window, ContextBucket bucket,
                                                      std::int32_t batch_size,
                                                      std::int32_t tokens) {
    return graph_profile<WindowMode::Symmetric>(geometry, window, bucket, batch_size, tokens);
}

std::size_t sliding_window_attention_workspace_capacity_bytes(AttentionHeadGeometry geometry,
                                                              std::uint32_t window,
                                                              ContextBucketRange buckets,
                                                              std::int32_t batch_size,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens) {
    return workspace_capacity<WindowMode::Symmetric>(geometry, window, buckets, batch_size,
                                                     min_tokens, max_tokens);
}

void sliding_window_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                              const Tensor& positions, const Tensor& valid_columns,
                              AttentionHeadGeometry geometry, std::uint32_t window, float scale,
                              const ConstCyclicKVCacheLayerView& context, ContextBucket bucket,
                              MemoryArena& workspace, Tensor& out, CudaExecutionView execution) {
    run_attention<WindowMode::Symmetric>(q, query_k, query_v, positions, valid_columns, geometry,
                                         window, scale, context, bucket, workspace, out, execution);
}

OpGraphProfile causal_sliding_window_attention_graph_profile(AttentionHeadGeometry geometry,
                                                             std::uint32_t window,
                                                             ContextBucket bucket,
                                                             std::int32_t batch_size,
                                                             std::int32_t tokens) {
    return graph_profile<WindowMode::Causal>(geometry, window, bucket, batch_size, tokens);
}

std::size_t causal_sliding_window_attention_workspace_capacity_bytes(AttentionHeadGeometry geometry,
                                                                     std::uint32_t window,
                                                                     ContextBucketRange buckets,
                                                                     std::int32_t batch_size,
                                                                     std::int32_t min_tokens,
                                                                     std::int32_t max_tokens) {
    return workspace_capacity<WindowMode::Causal>(geometry, window, buckets, batch_size, min_tokens,
                                                  max_tokens);
}

void causal_sliding_window_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                                     const Tensor& positions, const Tensor& valid_columns,
                                     AttentionHeadGeometry geometry, std::uint32_t window,
                                     float scale, const ConstCyclicKVCacheLayerView& context,
                                     ContextBucket bucket, MemoryArena& workspace, Tensor& out,
                                     CudaExecutionView execution) {
    run_attention<WindowMode::Causal>(q, query_k, query_v, positions, valid_columns, geometry,
                                      window, scale, context, bucket, workspace, out, execution);
}

OpGraphProfile block_sliding_window_attention_graph_profile(AttentionHeadGeometry geometry,
                                                            std::uint32_t window,
                                                            ContextBucket bucket,
                                                            std::int32_t batch_size,
                                                            std::int32_t tokens) {
    return graph_profile<WindowMode::Block>(geometry, window, bucket, batch_size, tokens);
}

std::size_t block_sliding_window_attention_workspace_capacity_bytes(AttentionHeadGeometry geometry,
                                                                    std::uint32_t window,
                                                                    ContextBucketRange buckets,
                                                                    std::int32_t batch_size,
                                                                    std::int32_t min_tokens,
                                                                    std::int32_t max_tokens) {
    return workspace_capacity<WindowMode::Block>(geometry, window, buckets, batch_size, min_tokens,
                                                 max_tokens);
}

void block_sliding_window_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                                    const Tensor& context_lengths, const Tensor& valid_columns,
                                    AttentionHeadGeometry geometry, std::uint32_t window,
                                    float scale, const ConstCyclicKVCacheLayerView& context,
                                    ContextBucket bucket, MemoryArena& workspace, Tensor& out,
                                    CudaExecutionView execution) {
    run_attention<WindowMode::Block>(q, query_k, query_v, context_lengths, valid_columns, geometry,
                                     window, scale, context, bucket, workspace, out, execution);
}

} // namespace ninfer::ops
