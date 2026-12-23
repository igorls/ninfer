#include "ninfer/ops/linear_topk.h"

#include "core/layout.h"
#include "core/sycl_interop.h"
#include "ops/common/host/operands.h"

#include <sycl/sycl.hpp>

#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr int kPublic       = 202048;
constexpr int kPhysical     = 202112;
constexpr int kTopK         = 16;
constexpr int kSubGroupSize = 16;
constexpr int kSubGroups    = 16;
constexpr int kWgThreads    = kSubGroups * kSubGroupSize; // 256
constexpr int kElemsPerLane = 8;                          // 16B coalesced uint4 BF16x8
constexpr int kTile         = kWgThreads * kElemsPerLane; // 2048
// 25 WGs/col x 8192 contiguous elements/WG = 204800 >= 202048.
// Every WG's local offset fits in 13 bits (< 65536), enabling exact 32-bit compact keys
// (ordered_bf16 << 16) | (0xffff - local_offset) in Stage 1!
constexpr int kTilesPerWg = 4;
constexpr int kWgSlice    = kTilesPerWg * kTile;          // 8192
constexpr int kGroups     = (kPublic + kWgSlice - 1) / kWgSlice; // 25

inline float bf16_bits_to_f32(std::uint16_t bits) noexcept {
    return sycl::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

// Monotonically ordered 16-bit BF16 representation with bit-level -0.0 -> +0.0 canonicalization
// (100% immune to -fno-signed-zeros). Every finite BF16 maps to [0x0080, 0xff7f] (> 0).
inline std::uint16_t ordered_bf16(std::uint16_t bits) noexcept {
    if ((bits & 0x7fffu) == 0u) { bits = 0u; }
    return (bits & 0x8000u) != 0u ? static_cast<std::uint16_t>(~bits)
                                  : static_cast<std::uint16_t>(bits ^ 0x8000u);
}

inline std::uint32_t make_compact_key(std::uint16_t bits, int local_idx) noexcept {
    return (static_cast<std::uint32_t>(ordered_bf16(bits)) << 16) |
           static_cast<std::uint32_t>(0xffffu - static_cast<std::uint32_t>(local_idx));
}

inline std::uint64_t expand_compact_key(std::uint32_t ck, int wg_begin) noexcept {
    if (ck == 0u) { return 0ull; }
    const std::uint16_t ob   = static_cast<std::uint16_t>(ck >> 16);
    const std::uint32_t loc  = 0xffffu - (ck & 0xffffu);
    const std::int32_t id    = wg_begin + static_cast<std::int32_t>(loc);
    return (static_cast<std::uint64_t>(ob) << 48) |
           static_cast<std::uint32_t>(0xffffffffu - static_cast<std::uint32_t>(id));
}

inline float score_from_order_key(std::uint64_t key) noexcept {
    const std::uint16_t ob   = static_cast<std::uint16_t>(key >> 48);
    const std::uint16_t bits = (ob & 0x8000u) != 0u ? static_cast<std::uint16_t>(ob ^ 0x8000u)
                                                    : static_cast<std::uint16_t>(~ob);
    return bf16_bits_to_f32(bits);
}

inline std::int32_t id_from_order_key(std::uint64_t key) noexcept {
    if (key == 0ull) { return INT_MAX; }
    return static_cast<std::int32_t>(0xffffffffu - static_cast<std::uint32_t>(key));
}

template <typename KeyT>
inline KeyT bitonic_merge16_desc(sycl::sub_group sg, int lane, KeyT val) noexcept {
#pragma unroll
    for (int stride = 8; stride > 0; stride >>= 1) {
        const KeyT peer     = sycl::permute_group_by_xor(sg, val, stride);
        const bool keep_max = (lane & stride) == 0;
        val                 = keep_max ? (val > peer ? val : peer) : (val < peer ? val : peer);
    }
    return val;
}

template <bool Descending, typename KeyT>
inline KeyT bitonic_sort16(sycl::sub_group sg, int lane, KeyT val) noexcept {
#pragma unroll
    for (int size = 2; size <= 16; size <<= 1) {
        const bool dir = ((lane & size) == 0) == Descending;
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const KeyT peer     = sycl::permute_group_by_xor(sg, val, stride);
            const bool keep_max = ((lane & stride) == 0) == dir;
            val                 = keep_max ? (val > peer ? val : peer) : (val < peer ? val : peer);
        }
    }
    return val;
}

inline void merge_candidate_u32(sycl::sub_group sg, int lane, std::uint32_t cand,
                                std::uint32_t& top, std::uint32_t& thresh) noexcept {
    if (sycl::any_of_group(sg, cand > thresh)) {
        const std::uint32_t asc = bitonic_sort16<false>(sg, lane, cand);
        const std::uint32_t m   = top > asc ? top : asc;
        top                     = bitonic_merge16_desc(sg, lane, m);
        thresh                  = sycl::group_broadcast(sg, top, 15);
    }
}

struct VocabTop16ShortlistKernel;
struct VocabTop16MergeKernel;

template <class Arena>
Tensor allocate_partials(Arena& arena, int columns) {
    if (columns < 1 || columns > 120) {
        throw std::invalid_argument("vocabulary_top16: invalid columns");
    }
    return arena.alloc(DType::I64, {kTopK, kGroups, columns}, 256);
}

} // namespace

std::size_t vocabulary_top16_workspace_bytes(std::int32_t columns) {
    WorkspaceLayoutBuilder layout;
    (void)allocate_partials(layout, columns);
    return layout.peak_bytes(1);
}

void vocabulary_top16(const Tensor& logits, Tensor& ids, Tensor& scores, MemoryArena& workspace,
                      CudaExecutionView execution) {
    constexpr auto op = "vocabulary_top16";
    const int columns = logits.ne[1];
    using namespace common::operand;
    device(workspace.device(), execution.device(), op, "workspace");
    tensor(logits, DType::BF16, {kPhysical, columns}, 16, op, "logits", execution.device());
    tensor(ids, DType::I32, {kTopK, columns}, 16, op, "ids", execution.device());
    tensor(scores, DType::FP32, {kTopK, columns}, 16, op, "scores", execution.device());

    auto scope      = workspace.scope();
    Tensor partials = allocate_partials(workspace, columns);
    const std::array ranges{range(logits, op), range(ids, op), range(scores, op),
                            range(partials, op)};
    disjoint(ranges, op);

    auto& q              = sycl_detail::queue_from(execution);
    const auto* logits_p = static_cast<const std::uint16_t*>(logits.data);
    auto* partials_p     = static_cast<std::uint64_t*>(partials.data);
    auto* ids_p          = static_cast<std::int32_t*>(ids.data);
    auto* scores_p       = static_cast<float*>(scores.data);

    // Stage 1: 25 WGs/column scan contiguous 8192-element slices using compact 32-bit keys
    // (zero 64-bit math, zero dynamic array indexing, 16B coalesced uint4 loads).
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<std::uint32_t, 1> slm(sycl::range<1>{kSubGroups * kTopK}, cgh);

        cgh.parallel_for<VocabTop16ShortlistKernel>(
            sycl::nd_range<2>{
                sycl::range<2>{static_cast<std::size_t>(columns),
                               static_cast<std::size_t>(kGroups) * kWgThreads},
                sycl::range<2>{1, kWgThreads}},
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                auto wg         = it.get_group();
                auto sg         = it.get_sub_group();
                const int col   = static_cast<int>(it.get_group(0));
                const int grp   = static_cast<int>(it.get_group(1));
                const int tid   = static_cast<int>(it.get_local_id(1));
                const int sg_id = tid >> 4;
                const int lane  = tid & 15;

                const std::uint16_t* col_logits =
                    logits_p + static_cast<std::size_t>(col) * kPhysical;
                const int wg_begin    = grp * kWgSlice;
                const int sg_lane_off = sg_id * (kSubGroupSize * kElemsPerLane) + lane * kElemsPerLane;

                std::uint32_t top    = 0u;
                std::uint32_t thresh = 0u;

                for (int pass = 0; pass < kTilesPerWg; ++pass) {
                    const int loc_base = pass * kTile + sg_lane_off;
                    const int id_base  = wg_begin + loc_base;
                    if (wg_begin + pass * kTile >= kPublic) { break; }

                    std::uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
                    std::uint32_t k4 = 0u, k5 = 0u, k6 = 0u, k7 = 0u;

                    if (id_base + kElemsPerLane <= kPublic) {
                        const sycl::uint4 raw =
                            *reinterpret_cast<const sycl::uint4*>(col_logits + id_base);
                        k0 = make_compact_key(static_cast<std::uint16_t>(raw.x() & 0xffffu), loc_base + 0);
                        k1 = make_compact_key(static_cast<std::uint16_t>(raw.x() >> 16), loc_base + 1);
                        k2 = make_compact_key(static_cast<std::uint16_t>(raw.y() & 0xffffu), loc_base + 2);
                        k3 = make_compact_key(static_cast<std::uint16_t>(raw.y() >> 16), loc_base + 3);
                        k4 = make_compact_key(static_cast<std::uint16_t>(raw.z() & 0xffffu), loc_base + 4);
                        k5 = make_compact_key(static_cast<std::uint16_t>(raw.z() >> 16), loc_base + 5);
                        k6 = make_compact_key(static_cast<std::uint16_t>(raw.w() & 0xffffu), loc_base + 6);
                        k7 = make_compact_key(static_cast<std::uint16_t>(raw.w() >> 16), loc_base + 7);
                    } else {
                        if (id_base + 0 < kPublic) k0 = make_compact_key(col_logits[id_base + 0], loc_base + 0);
                        if (id_base + 1 < kPublic) k1 = make_compact_key(col_logits[id_base + 1], loc_base + 1);
                        if (id_base + 2 < kPublic) k2 = make_compact_key(col_logits[id_base + 2], loc_base + 2);
                        if (id_base + 3 < kPublic) k3 = make_compact_key(col_logits[id_base + 3], loc_base + 3);
                        if (id_base + 4 < kPublic) k4 = make_compact_key(col_logits[id_base + 4], loc_base + 4);
                        if (id_base + 5 < kPublic) k5 = make_compact_key(col_logits[id_base + 5], loc_base + 5);
                        if (id_base + 6 < kPublic) k6 = make_compact_key(col_logits[id_base + 6], loc_base + 6);
                        if (id_base + 7 < kPublic) k7 = make_compact_key(col_logits[id_base + 7], loc_base + 7);
                    }

                    // Order pairs descending so higher keys enter first (raises thresh immediately!).
                    auto sort2 = [](std::uint32_t& a, std::uint32_t& b) {
                        const std::uint32_t hi = a > b ? a : b;
                        const std::uint32_t lo = a > b ? b : a;
                        a                      = hi;
                        b                      = lo;
                    };
                    sort2(k0, k1);
                    sort2(k2, k3);
                    sort2(k4, k5);
                    sort2(k6, k7);
                    sort2(k0, k2);
                    sort2(k4, k6);
                    sort2(k0, k4); // k0 is now the exact max of all 8 elements in this lane!

                    if (pass == 0) {
                        top    = bitonic_sort16<true>(sg, lane, k0);
                        thresh = sycl::group_broadcast(sg, top, 15);
                    } else {
                        if (!sycl::any_of_group(sg, k0 > thresh)) { continue; }
                        merge_candidate_u32(sg, lane, k0, top, thresh);
                    }
                    // Remaining 7 elements are already partially ordered; check max of remaining!
                    const std::uint32_t r1 = k1 > k2 ? k1 : k2;
                    const std::uint32_t r2 = k3 > k4 ? k3 : k4;
                    const std::uint32_t r3 = k5 > k6 ? k5 : k6;
                    const std::uint32_t rmax =
                        sycl::max(sycl::max(r1, r2), sycl::max(r3, k7));
                    if (!sycl::any_of_group(sg, rmax > thresh)) { continue; }

                    merge_candidate_u32(sg, lane, k4, top, thresh);
                    merge_candidate_u32(sg, lane, k2, top, thresh);
                    merge_candidate_u32(sg, lane, k6, top, thresh);
                    merge_candidate_u32(sg, lane, k1, top, thresh);
                    merge_candidate_u32(sg, lane, k3, top, thresh);
                    merge_candidate_u32(sg, lane, k5, top, thresh);
                    merge_candidate_u32(sg, lane, k7, top, thresh);
                }

                slm[sg_id * kTopK + lane] = top;
                sycl::group_barrier(wg);

                // 4-step 32-bit SLM tree reduction across 16 sub-groups.
#pragma unroll
                for (int active = kSubGroups / 2; active >= 1; active >>= 1) {
                    if (sg_id < active) {
                        const std::uint32_t a = slm[(2 * sg_id) * kTopK + lane];
                        const std::uint32_t b = slm[(2 * sg_id + 1) * kTopK + (15 - lane)];
                        const std::uint32_t m = a > b ? a : b;
                        slm[sg_id * kTopK + lane] = bitonic_merge16_desc(sg, lane, m);
                    }
                    sycl::group_barrier(wg);
                }

                if (sg_id == 0) {
                    partials_p[(static_cast<std::size_t>(col) * kGroups + grp) * kTopK + lane] =
                        expand_compact_key(slm[lane], wg_begin);
                }
            });
    });

    // Stage 2: One WG per column merges all 25 sorted top-16 partials -> final top-16.
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<std::uint64_t, 1> slm(sycl::range<1>{kSubGroups * kTopK}, cgh);

        cgh.parallel_for<VocabTop16MergeKernel>(
            sycl::nd_range<1>{static_cast<std::size_t>(columns) * kWgThreads, kWgThreads},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                auto wg         = it.get_group();
                auto sg         = it.get_sub_group();
                const int col   = static_cast<int>(it.get_group_linear_id());
                const int tid   = static_cast<int>(it.get_local_linear_id());
                const int sg_id = tid >> 4;
                const int lane  = tid & 15;

                const std::uint64_t* col_partials =
                    partials_p + static_cast<std::size_t>(col) * kGroups * kTopK;

                std::uint64_t top = col_partials[sg_id * kTopK + lane];
                if (sg_id + kSubGroups < kGroups) {
                    const std::uint64_t b = col_partials[(sg_id + kSubGroups) * kTopK + (15 - lane)];
                    const std::uint64_t m = top > b ? top : b;
                    top                   = bitonic_merge16_desc(sg, lane, m);
                }

                slm[sg_id * kTopK + lane] = top;
                sycl::group_barrier(wg);

#pragma unroll
                for (int active = kSubGroups / 2; active >= 1; active >>= 1) {
                    if (sg_id < active) {
                        const std::uint64_t a = slm[(2 * sg_id) * kTopK + lane];
                        const std::uint64_t b = slm[(2 * sg_id + 1) * kTopK + (15 - lane)];
                        const std::uint64_t m = a > b ? a : b;
                        slm[sg_id * kTopK + lane] = bitonic_merge16_desc(sg, lane, m);
                    }
                    sycl::group_barrier(wg);
                }

                if (sg_id == 0) {
                    const std::uint64_t key = slm[lane];
                    const std::size_t out   = static_cast<std::size_t>(col) * kTopK + lane;
                    ids_p[out]              = id_from_order_key(key);
                    scores_p[out]           = score_from_order_key(key);
                }
            });
    });
}

} // namespace ninfer::ops
