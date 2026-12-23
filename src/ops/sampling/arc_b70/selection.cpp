#include "ninfer/ops/sampling.h"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/math.h"
#include "ops/sampling/arc_b70/common.h"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

using namespace arc_b70_sampling;
namespace operand = common::operand;

constexpr int kBlockThreads    = 256; // 16 SG16s
constexpr int kNumSubGroups    = kBlockThreads / kSubGroupSize;
constexpr int kSmallTile       = 2048; // 256 * 8
constexpr int kWideTile        = 4096; // 256 * 16
constexpr int kWideTileColumns = 4;
constexpr int kColumnSlab      = 65535;
constexpr int kMergeFanInSmall = (kBlockThreads * 8) / kSamplerCandidateCap;  // 102
constexpr int kMergeFanInLarge = (kBlockThreads * 16) / kSamplerCandidateCap; // 204
constexpr int kMaxSurvivors    = 512; // cap <= 20, Items <= 16 => <= 320 unique keys <= 512
constexpr const char* kOp      = "vocabulary_candidates";

struct Plan {
    int partials, tile;
    std::size_t first_bytes, second_bytes;

    std::size_t bytes() const noexcept { return first_bytes + second_bytes; }
};

Plan make_plan(int rows, std::int64_t columns, int cap, bool relative_lse) {
    if (rows <= 0 || columns <= 0 || (cap != 1 && cap != kSamplerCandidateCap)) {
        throw std::invalid_argument("vocabulary_candidates: invalid workspace profile");
    }
    columns            = std::min(columns, std::int64_t(kColumnSlab));
    const int tile     = rows > kSmallTile && columns >= kWideTileColumns ? kWideTile : kSmallTile;
    const int partials = (rows - 1) / tile + 1;
    const auto bytes   = [&](int lists) {
        return (std::size_t(lists) * static_cast<std::size_t>(columns) *
                    static_cast<std::size_t>(cap + relative_lse) * 8u +
                255u) &
               ~std::size_t(255u);
    };
    return {partials, tile, partials == 1 ? 0u : bytes(partials),
            cap == kSamplerCandidateCap && partials > kMergeFanInLarge
                ? bytes(common::div_up(partials, kMergeFanInLarge))
                : 0u};
}

std::size_t compute_capacity(int physical_rows, std::int64_t max_columns, int candidates,
                             bool relative_lse) {
    return std::max(make_plan(physical_rows, max_columns, candidates, relative_lse).bytes(),
                    make_plan(physical_rows, std::min<std::int64_t>(max_columns, kWideTileColumns - 1),
                              candidates, relative_lse)
                        .bytes());
}

inline void write_mass(float sum, std::uint64_t* output, bool final_stage) noexcept {
    const float value = final_stage && sum != 0.0f ? sycl::log(sum) : sum;
    *output           = static_cast<std::uint64_t>(sycl::bit_cast<std::uint32_t>(value));
}

inline SoftmaxMass read_mass(const std::uint64_t* record, int cap) noexcept {
    return record[0] != 0ull
               ? SoftmaxMass{score_from_order_key(record[0]),
                             sycl::bit_cast<float>(static_cast<std::uint32_t>(record[cap]))}
               : SoftmaxMass{};
}

template <int Tile>
inline std::uint32_t compact_bf16_key(std::uint16_t bits, int tile_index) noexcept {
    constexpr int kIdxBits       = std::countr_zero(static_cast<unsigned>(Tile));
    constexpr std::uint32_t kMask = static_cast<std::uint32_t>(Tile - 1);
    std::uint32_t b              = bits;
    if ((b & 0x7fffu) == 0u) b = 0u;
    const std::uint32_t ordered = (b & 0x8000u) != 0u ? ((~b) & 0xffffu) : (b ^ 0x8000u);
    return (ordered << kIdxBits) | (kMask - static_cast<std::uint32_t>(tile_index));
}

template <int Tile>
inline std::uint64_t expand_compact_bf16_key(std::uint32_t key, int tile_start) noexcept {
    if (key == 0u) return 0ull;
    constexpr int kIdxBits        = std::countr_zero(static_cast<unsigned>(Tile));
    constexpr std::uint32_t kMask = static_cast<std::uint32_t>(Tile - 1);
    const std::uint32_t ordered   = key >> kIdxBits;
    const std::uint32_t bits =
        (ordered & 0x8000u) != 0u ? (ordered ^ 0x8000u) : ((~ordered) & 0xffffu);
    const int token = tile_start + static_cast<int>(kMask) - static_cast<int>(key & kMask);
    return score_id_order_key(sycl::bit_cast<float>(bits << 16), token);
}

template <class Key>
inline Key block_reduce_max(sycl::nd_item<1> item, Key val, Key* slm_sg) noexcept {
    const auto sg   = item.get_sub_group();
    const int sg_id = static_cast<int>(sg.get_group_linear_id());
    const int lane  = static_cast<int>(sg.get_local_linear_id());
    val             = sycl::reduce_over_group(sg, val, sycl::maximum<Key>{});
    if (lane == 0) slm_sg[sg_id] = val;
    sycl::group_barrier(item.get_group());
    if (sg_id == 0) {
        val = lane < kNumSubGroups ? slm_sg[lane] : Key{0};
        val = sycl::reduce_over_group(sg, val, sycl::maximum<Key>{});
    }
    return val;
}

// Descending bitonic sort of 256 keys (one per thread in the 256-thread WG),
// using SG16 register permutes for j <= 8 and SLM for j >= 16.
template <class Key>
inline void bitonic_sort_256_desc(sycl::nd_item<1> item, Key val, Key* slm) noexcept {
    const auto group = item.get_group();
    const auto sg    = item.get_sub_group();
    const int tid    = static_cast<int>(item.get_local_linear_id());
    const int lane   = static_cast<int>(sg.get_local_linear_id());

    // Stages k = 2, 4, 8, 16 entirely in SG16 registers (0 barriers).
    for (int k = 2; k <= 16; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const Key other   = sycl::permute_group_by_xor(sg, val, static_cast<std::uint32_t>(j));
            const bool want_hi = ((tid & k) == 0) == ((lane & j) == 0);
            val = want_hi ? (val > other ? val : other) : (val < other ? val : other);
        }
    }
    slm[tid] = val;
    sycl::group_barrier(group);

    // Stages k = 32, 64, 128, 256.
    for (int k = 32; k <= 256; k <<= 1) {
        for (int j = k >> 1; j >= 16; j >>= 1) {
            const int ixj = tid ^ j;
            const Key a   = slm[tid];
            const Key b   = slm[ixj];
            const bool want_hi = ((tid & k) == 0) == (tid < ixj);
            const Key out      = want_hi ? (a > b ? a : b) : (a < b ? a : b);
            sycl::group_barrier(group);
            slm[tid] = out;
            sycl::group_barrier(group);
        }
        // Final j = 8, 4, 2, 1 in SG16 registers.
        Key v = slm[tid];
        for (int j = 8; j > 0; j >>= 1) {
            const Key other    = sycl::permute_group_by_xor(sg, v, static_cast<std::uint32_t>(j));
            const bool want_hi = ((tid & k) == 0) == ((lane & j) == 0);
            v = want_hi ? (v > other ? v : other) : (v < other ? v : other);
        }
        slm[tid] = v;
        sycl::group_barrier(group);
    }
}

// Descending bitonic sort of 512 keys in SLM using all 256 threads (1 pair per thread per step).
template <class Key>
inline void bitonic_sort_512_desc(sycl::nd_item<1> item, Key* slm) noexcept {
    const auto group = item.get_group();
    const int tid    = static_cast<int>(item.get_local_linear_id());
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int low  = tid & (j - 1);
            const int p    = ((tid & ~(j - 1)) << 1) | low;
            const int q    = p | j;
            const Key a    = slm[p];
            const Key b    = slm[q];
            const bool desc = (p & k) == 0;
            const bool swap = desc ? (a < b) : (a > b);
            if (swap) {
                slm[p] = b;
                slm[q] = a;
            }
            sycl::group_barrier(group);
        }
    }
}

// Exact Top-cap (cap in [1, 20]) over 256 threads x Items distinct non-zero keys.
// Leaves sorted descending top-cap keys in slm_out[0..cap-1] after barrier.
template <int Items, class Key>
inline void select_top_k(sycl::nd_item<1> item, const Key (&values)[Items], int cap,
                         Key* slm_sort, Key* slm_survivors, int* slm_count) noexcept {
    const auto group = item.get_group();
    const auto sg    = item.get_sub_group();
    const int tid    = static_cast<int>(item.get_local_linear_id());
    const int lane   = static_cast<int>(sg.get_local_linear_id());

    Key local_max = 0;
    for (int i = 0; i < Items; ++i) {
        if (values[i] > local_max) local_max = values[i];
    }

    if (cap == 1) {
        const Key best = block_reduce_max<Key>(item, local_max, slm_sort);
        if (tid == 0) slm_survivors[0] = best;
        sycl::group_barrier(group);
        return;
    }

    // The cap-th largest thread maximum is an exact lower bound on the global top-cap.
    bitonic_sort_256_desc<Key>(item, local_max, slm_sort);
    const Key lower = slm_sort[cap - 1];
    if (tid == 0) *slm_count = 0;
    sycl::group_barrier(group);

    // Compact all surviving keys (key != 0 && key >= lower) into slm_survivors.
    for (int i = 0; i < Items; ++i) {
        const Key key  = values[i];
        const int keep = (key != Key{0} && key >= lower) ? 1 : 0;
        const int rank = sycl::exclusive_scan_over_group(sg, keep, sycl::plus<int>{});
        const int tot  = sycl::reduce_over_group(sg, keep, sycl::plus<int>{});
        int base       = 0;
        if (tot > 0) {
            if (lane == 0) {
                base = sycl::atomic_ref<int, sycl::memory_order::relaxed,
                                        sycl::memory_scope::work_group,
                                        sycl::access::address_space::local_space>(*slm_count)
                           .fetch_add(tot);
            }
            base = sycl::group_broadcast(sg, base, 0);
            if (keep && (base + rank) < kMaxSurvivors) { slm_survivors[base + rank] = key; }
        }
    }
    sycl::group_barrier(group);

    const int count = *slm_count < kMaxSurvivors ? *slm_count : kMaxSurvivors;
    if (count <= 16) {
        // Fast SG0-only 16-element descending bitonic sort in registers.
        if (tid < 16) {
            Key v = tid < count ? slm_survivors[tid] : Key{0};
            for (int k = 2; k <= 16; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const Key other    = sycl::permute_group_by_xor(sg, v, static_cast<std::uint32_t>(j));
                    const bool want_hi = ((lane & k) == 0) == ((lane & j) == 0);
                    v = want_hi ? (v > other ? v : other) : (v < other ? v : other);
                }
            }
            slm_survivors[tid] = v;
        }
        if (tid >= 16 && tid < cap) slm_survivors[tid] = Key{0};
        sycl::group_barrier(group);
    } else if (count <= 256) {
        const Key v = tid < count ? slm_survivors[tid] : Key{0};
        bitonic_sort_256_desc<Key>(item, v, slm_sort);
        if (tid < cap) slm_survivors[tid] = slm_sort[tid];
        sycl::group_barrier(group);
    } else {
        if (tid + 256 >= count) slm_survivors[tid + 256] = Key{0};
        sycl::group_barrier(group);
        bitonic_sort_512_desc<Key>(item, slm_survivors);
    }
}

template <int Items, bool RelativeLse>
void launch_threshold_partial(sycl::queue& q, const std::uint16_t* logits, int rows, int begin,
                              int domain, const SamplingConfig* configs, const std::int32_t* valid,
                              TokenRows drafts, int tokens, std::int64_t column_offset,
                              std::uint64_t* output, int partials, int width, int capacity) {
    static_assert(Items % 8 == 0);
    constexpr int kTile      = kBlockThreads * Items;
    constexpr int kVecCount  = Items / 8;
    constexpr int kOverlayW  = kTile / 4;
    constexpr int kMaxPrefix = 255;

    const std::size_t total_groups =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(partials);
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<std::uint64_t, 1> slm_sort64(sycl::range<1>(kBlockThreads), cgh);
        sycl::local_accessor<std::uint64_t, 1> slm_surv64(sycl::range<1>(kMaxSurvivors), cgh);
        sycl::local_accessor<std::uint32_t, 1> slm_overlay(sycl::range<1>(kOverlayW), cgh);
        sycl::local_accessor<int, 1> slm_count(sycl::range<1>(1), cgh);
        sycl::local_accessor<float, 1> slm_max(sycl::range<1>(kNumSubGroups), cgh);
        sycl::local_accessor<float, 1> slm_sum(sycl::range<1>(kNumSubGroups), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_groups * kBlockThreads),
                              sycl::range<1>(kBlockThreads)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                const int gid       = static_cast<int>(item.get_group_linear_id());
                const int col_local = gid / partials;
                const int partial   = gid - col_local * partials;
                const int tid       = static_cast<int>(item.get_local_linear_id());
                const auto group    = item.get_group();

                const std::int64_t column = column_offset + col_local;
                const int b               = static_cast<int>(column / tokens);
                const int t               = static_cast<int>(column % tokens);
                const int record_width    = capacity + (RelativeLse ? 1 : 0);
                auto* result =
                    output + (static_cast<std::int64_t>(col_local) * partials + partial) * record_width;

                if (valid && t >= valid[b]) {
                    if (tid < record_width) result[tid] = 0ull;
                    return;
                }

                const int start      = partial * kTile;
                const auto base      = column * rows;
                const int origin     = static_cast<std::int64_t>(begin) + start < domain ? begin + start : 0;
                const auto remaining = static_cast<std::int64_t>(domain) - begin - start;
                const int available  = remaining > 0
                                           ? static_cast<int>(std::min<std::int64_t>(rows - start, remaining))
                                           : 0;
                const auto* row_ptr  = logits + base + start;
                const bool logits_aligned = (reinterpret_cast<std::uintptr_t>(row_ptr) & 15u) == 0u;

                SamplingConfig cfg{};
                if (configs) cfg = configs[b];
                const bool penalties =
                    configs != nullptr &&
                    (cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f ||
                     cfg.repetition_penalty != 1.0f);
                const int cap = (capacity == 1 || !configs || !(cfg.temperature > 0.0f))
                                    ? 1
                                    : sampling_candidate_cap(cfg, domain);
                const float temperature =
                    (configs && cfg.temperature > 0.0f) ? cfg.temperature : 1.0f;
                const std::uint32_t* mask_row =
                    (configs && cfg.mask.words)
                        ? cfg.mask.words + static_cast<std::int64_t>(t) * cfg.mask.stride
                        : nullptr;

                std::uint64_t* sort64_ptr = slm_sort64.get_multi_ptr<sycl::access::decorated::no>().get();
                std::uint64_t* surv64_ptr = slm_surv64.get_multi_ptr<sycl::access::decorated::no>().get();
                std::uint32_t* sort32_ptr = reinterpret_cast<std::uint32_t*>(sort64_ptr);
                std::uint32_t* surv32_ptr = reinterpret_cast<std::uint32_t*>(surv64_ptr);
                std::uint32_t* ov_ptr     = slm_overlay.get_multi_ptr<sycl::access::decorated::no>().get();
                int* count_ptr            = slm_count.get_multi_ptr<sycl::access::decorated::no>().get();

                SoftmaxMass mass;

                if (!penalties) {
                    if (cap == 1) {
                        std::uint32_t best = 0u;
                        for (int v = 0; v < kVecCount; ++v) {
                            const int chunk_base = (v * kBlockThreads + tid) * 8;
                            const int avail      = available - chunk_base;
                            if (avail > 0) {
                                std::uint16_t vals[8];
                                load_bf16x8(row_ptr + chunk_base, avail, logits_aligned, vals);
                                const std::uint32_t mask_bits =
                                    load_mask8(mask_row, origin + chunk_base, avail);
                                for (int j = 0; j < 8; ++j) {
                                    if ((mask_bits & (1u << j)) != 0u) {
                                        const std::uint32_t k =
                                            compact_bf16_key<kTile>(vals[j], chunk_base + j);
                                        if (k > best) best = k;
                                        if constexpr (RelativeLse) {
                                            mass.add(bf16_bits_to_f32(vals[j]), temperature);
                                        }
                                    }
                                }
                            }
                        }
                        best = block_reduce_max<std::uint32_t>(item, best, sort32_ptr);
                        if (tid == 0) result[0] = expand_compact_bf16_key<kTile>(best, origin);
                        else if (tid < capacity) result[tid] = 0ull;
                    } else {
                        std::uint32_t keys[Items];
                        for (int v = 0; v < kVecCount; ++v) {
                            const int chunk_base = (v * kBlockThreads + tid) * 8;
                            const int avail      = available - chunk_base;
                            if (avail > 0) {
                                std::uint16_t vals[8];
                                load_bf16x8(row_ptr + chunk_base, avail, logits_aligned, vals);
                                const std::uint32_t mask_bits =
                                    load_mask8(mask_row, origin + chunk_base, avail);
                                for (int j = 0; j < 8; ++j) {
                                    const bool ok = (mask_bits & (1u << j)) != 0u;
                                    keys[v * 8 + j] =
                                        ok ? compact_bf16_key<kTile>(vals[j], chunk_base + j) : 0u;
                                    if constexpr (RelativeLse) {
                                        if (ok) mass.add(bf16_bits_to_f32(vals[j]), temperature);
                                    }
                                }
                            } else {
                                for (int j = 0; j < 8; ++j) keys[v * 8 + j] = 0u;
                            }
                        }
                        select_top_k<Items, std::uint32_t>(item, keys, cap, sort32_ptr, surv32_ptr,
                                                           count_ptr);
                        if (tid < cap) {
                            result[tid] = expand_compact_bf16_key<kTile>(surv32_ptr[tid], origin);
                        } else if (tid < capacity) {
                            result[tid] = 0ull;
                        }
                    }
                } else {
                    const auto drafts_row       = drafts[b];
                    const bool use_tile_overlay = static_cast<bool>(drafts_row) && t <= kMaxPrefix;
                    if (use_tile_overlay) {
                        for (int i = tid; i < kOverlayW; i += kBlockThreads) ov_ptr[i] = 0u;
                        sycl::group_barrier(group);
                        for (int j = tid; j < t; j += kBlockThreads) {
                            const int local = drafts_row[j] - origin;
                            if (local >= 0 && local < kTile) {
                                sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                                                 sycl::memory_scope::work_group,
                                                 sycl::access::address_space::local_space>(
                                    ov_ptr[local >> 2])
                                    .fetch_add(1u << (8 * (local & 3)));
                            }
                        }
                        sycl::group_barrier(group);
                    }
                    const std::int32_t* counts_ptr =
                        cfg.token_counts ? cfg.token_counts + origin : nullptr;
                    const bool counts_aligned =
                        counts_ptr != nullptr &&
                        (reinterpret_cast<std::uintptr_t>(counts_ptr) & 15u) == 0u;

                    if (cap == 1) {
                        std::uint64_t best = 0ull;
                        for (int v = 0; v < kVecCount; ++v) {
                            const int chunk_base = (v * kBlockThreads + tid) * 8;
                            const int avail      = available - chunk_base;
                            if (avail > 0) {
                                std::uint16_t vals[8];
                                std::int32_t cnts[8];
                                load_bf16x8(row_ptr + chunk_base, avail, logits_aligned, vals);
                                load_i32x8(counts_ptr ? counts_ptr + chunk_base : nullptr, avail,
                                           counts_aligned, cnts);
                                const std::uint32_t mask_bits =
                                    load_mask8(mask_row, origin + chunk_base, avail);
                                for (int j = 0; j < 8; ++j) {
                                    if ((mask_bits & (1u << j)) != 0u) {
                                        const int local = chunk_base + j;
                                        const int token = origin + local;
                                        int count       = cnts[j];
                                        if (drafts_row) {
                                            if (use_tile_overlay) {
                                                count += static_cast<int>(
                                                    (ov_ptr[local >> 2] >> (8 * (local & 3))) & 255u);
                                            } else {
                                                for (int d = 0; d < t; ++d) {
                                                    count += (drafts_row[d] == token) ? 1 : 0;
                                                }
                                            }
                                        }
                                        const float score = sampling_penalized_logit(
                                            bf16_bits_to_f32(vals[j]), cfg, count, token);
                                        const std::uint64_t k = score_id_order_key(score, token);
                                        if (k > best) best = k;
                                        if constexpr (RelativeLse) mass.add(score, temperature);
                                    }
                                }
                            }
                        }
                        best = block_reduce_max<std::uint64_t>(item, best, sort64_ptr);
                        if (tid == 0) result[0] = best;
                        else if (tid < capacity) result[tid] = 0ull;
                    } else {
                        std::uint64_t keys[Items];
                        for (int v = 0; v < kVecCount; ++v) {
                            const int chunk_base = (v * kBlockThreads + tid) * 8;
                            const int avail      = available - chunk_base;
                            if (avail > 0) {
                                std::uint16_t vals[8];
                                std::int32_t cnts[8];
                                load_bf16x8(row_ptr + chunk_base, avail, logits_aligned, vals);
                                load_i32x8(counts_ptr ? counts_ptr + chunk_base : nullptr, avail,
                                           counts_aligned, cnts);
                                const std::uint32_t mask_bits =
                                    load_mask8(mask_row, origin + chunk_base, avail);
                                for (int j = 0; j < 8; ++j) {
                                    if ((mask_bits & (1u << j)) != 0u) {
                                        const int local = chunk_base + j;
                                        const int token = origin + local;
                                        int count       = cnts[j];
                                        if (drafts_row) {
                                            if (use_tile_overlay) {
                                                count += static_cast<int>(
                                                    (ov_ptr[local >> 2] >> (8 * (local & 3))) & 255u);
                                            } else {
                                                for (int d = 0; d < t; ++d) {
                                                    count += (drafts_row[d] == token) ? 1 : 0;
                                                }
                                            }
                                        }
                                        const float score = sampling_penalized_logit(
                                            bf16_bits_to_f32(vals[j]), cfg, count, token);
                                        keys[v * 8 + j] = score_id_order_key(score, token);
                                        if constexpr (RelativeLse) mass.add(score, temperature);
                                    } else {
                                        keys[v * 8 + j] = 0ull;
                                    }
                                }
                            } else {
                                for (int j = 0; j < 8; ++j) keys[v * 8 + j] = 0ull;
                            }
                        }
                        select_top_k<Items, std::uint64_t>(item, keys, cap, sort64_ptr, surv64_ptr,
                                                           count_ptr);
                        if (tid < cap) result[tid] = surv64_ptr[tid];
                        else if (tid < capacity) result[tid] = 0ull;
                    }
                }

                if constexpr (RelativeLse) {
                    sycl::group_barrier(group);
                    mass = block_softmax_mass<kBlockThreads>(
                        item, mass, temperature,
                        slm_max.get_multi_ptr<sycl::access::decorated::no>().get(),
                        slm_sum.get_multi_ptr<sycl::access::decorated::no>().get());
                    if (tid == 0) write_mass(mass.sum, result + capacity, partials == 1);
                }
            });
    });
}

template <bool RelativeLse>
void launch_merge_greedy(sycl::queue& q, const std::uint64_t* input, std::uint64_t* output,
                         int partials, int width, const SamplingConfig* configs,
                         const std::int32_t* valid, int tokens, std::int64_t column_offset) {
    constexpr int kMergeThreads = 128; // 8 SG16s
    constexpr int kMergeSgs     = kMergeThreads / kSubGroupSize;
    constexpr int rec_width     = 1 + (RelativeLse ? 1 : 0);

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<std::uint64_t, 1> slm_keys(sycl::range<1>(kMergeSgs), cgh);
        sycl::local_accessor<float, 1> slm_max(sycl::range<1>(kMergeSgs), cgh);
        sycl::local_accessor<float, 1> slm_sum(sycl::range<1>(kMergeSgs), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(width) * kMergeThreads),
                              sycl::range<1>(kMergeThreads)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                const int col_local = static_cast<int>(item.get_group_linear_id());
                const int tid       = static_cast<int>(item.get_local_linear_id());
                const auto sg       = item.get_sub_group();
                const int sg_id     = static_cast<int>(sg.get_group_linear_id());
                const int lane      = static_cast<int>(sg.get_local_linear_id());
                const auto* records =
                    input + static_cast<std::int64_t>(col_local) * partials * rec_width;
                auto* result = output + static_cast<std::int64_t>(col_local) * rec_width;

                float temperature = 1.0f;
                if (valid || (RelativeLse && configs)) {
                    const std::int64_t column = column_offset + col_local;
                    const int b               = static_cast<int>(column / tokens);
                    const int t               = static_cast<int>(column % tokens);
                    if (valid && t >= valid[b]) {
                        if (tid < rec_width) result[tid] = 0ull;
                        return;
                    }
                    if constexpr (RelativeLse) {
                        if (configs && configs[b].temperature > 0.0f) {
                            temperature = configs[b].temperature;
                        }
                    }
                }

                std::uint64_t key = 0ull;
                SoftmaxMass mass;
                for (int i = tid; i < partials; i += kMergeThreads) {
                    const auto* rec = records + static_cast<std::int64_t>(i) * rec_width;
                    if (rec[0] > key) key = rec[0];
                    if constexpr (RelativeLse) mass.merge(read_mass(rec, 1), temperature);
                }

                key = sycl::reduce_over_group(sg, key, sycl::maximum<std::uint64_t>{});
                if (lane == 0) slm_keys[sg_id] = key;
                sycl::group_barrier(item.get_group());
                if (sg_id == 0) {
                    key = lane < kMergeSgs ? slm_keys[lane] : 0ull;
                    key = sycl::reduce_over_group(sg, key, sycl::maximum<std::uint64_t>{});
                    if (lane == 0) result[0] = key;
                }
                if constexpr (RelativeLse) {
                    sycl::group_barrier(item.get_group());
                    mass = block_softmax_mass<kMergeThreads>(
                        item, mass, temperature,
                        slm_max.get_multi_ptr<sycl::access::decorated::no>().get(),
                        slm_sum.get_multi_ptr<sycl::access::decorated::no>().get());
                    if (tid == 0) write_mass(mass.sum, result + 1, true);
                }
            });
    });
}

template <int MergeItems, bool RelativeLse>
void launch_merge_topk(sycl::queue& q, const std::uint64_t* input, std::uint64_t* output,
                       int lists, int groups, int width, const SamplingConfig* configs, int tokens,
                       std::int64_t column_offset, const std::int32_t* valid) {
    constexpr int kFanIn    = (kBlockThreads * MergeItems) / kSamplerCandidateCap;
    constexpr int rec_width = kSamplerCandidateCap + (RelativeLse ? 1 : 0);
    const std::size_t total_groups =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(groups);

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<std::uint64_t, 1> slm_sort64(sycl::range<1>(kBlockThreads), cgh);
        sycl::local_accessor<std::uint64_t, 1> slm_surv64(sycl::range<1>(kMaxSurvivors), cgh);
        sycl::local_accessor<int, 1> slm_count(sycl::range<1>(1), cgh);
        sycl::local_accessor<float, 1> slm_max(sycl::range<1>(kNumSubGroups), cgh);
        sycl::local_accessor<float, 1> slm_sum(sycl::range<1>(kNumSubGroups), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(total_groups * kBlockThreads),
                              sycl::range<1>(kBlockThreads)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubGroupSize)]] {
                const int gid       = static_cast<int>(item.get_group_linear_id());
                const int col_local = gid / groups;
                const int grp       = gid - col_local * groups;
                const int tid       = static_cast<int>(item.get_local_linear_id());

                const std::int64_t column = column_offset + col_local;
                const int b               = static_cast<int>(column / tokens);
                auto* result =
                    output + (static_cast<std::int64_t>(col_local) * groups + grp) * rec_width;
                if (valid && static_cast<int>(column % tokens) >= valid[b]) {
                    if (tid < rec_width) result[tid] = 0ull;
                    return;
                }

                const int begin         = grp * kFanIn;
                const auto cfg          = configs[b];
                const int cap           = cfg.temperature > 0.0f
                                              ? sampling_candidate_cap(cfg, kSamplerCandidateCap)
                                              : 1;
                const float temperature = cfg.temperature > 0.0f ? cfg.temperature : 1.0f;
                const auto* records =
                    input + (static_cast<std::int64_t>(col_local) * lists + begin) * rec_width;
                const int count = (lists - begin) < kFanIn ? (lists - begin) : kFanIn;

                std::uint64_t* sort64_ptr =
                    slm_sort64.get_multi_ptr<sycl::access::decorated::no>().get();
                std::uint64_t* surv64_ptr =
                    slm_surv64.get_multi_ptr<sycl::access::decorated::no>().get();
                int* count_ptr = slm_count.get_multi_ptr<sycl::access::decorated::no>().get();

                if (cap == 1) {
                    std::uint64_t best = 0ull;
                    SoftmaxMass mass;
                    for (int i = tid; i < count; i += kBlockThreads) {
                        const auto* rec = records + static_cast<std::int64_t>(i) * rec_width;
                        if (rec[0] > best) best = rec[0];
                        if constexpr (RelativeLse) {
                            mass.merge(read_mass(rec, kSamplerCandidateCap), temperature);
                        }
                    }
                    best = block_reduce_max<std::uint64_t>(item, best, sort64_ptr);
                    if (tid == 0) result[0] = best;
                    else if (tid < kSamplerCandidateCap) result[tid] = 0ull;
                    if constexpr (RelativeLse) {
                        sycl::group_barrier(item.get_group());
                        mass = block_softmax_mass<kBlockThreads>(
                            item, mass, temperature,
                            slm_max.get_multi_ptr<sycl::access::decorated::no>().get(),
                            slm_sum.get_multi_ptr<sycl::access::decorated::no>().get());
                        if (tid == 0) write_mass(mass.sum, result + kSamplerCandidateCap, groups == 1);
                    }
                    return;
                }

                std::uint64_t keys[MergeItems];
                const int total = count * cap;
                for (int it = 0; it < MergeItems; ++it) {
                    const int idx = it * kBlockThreads + tid;
                    if (idx < total) {
                        const int list = idx / cap;
                        const int rank = idx - list * cap;
                        keys[it]       = records[static_cast<std::int64_t>(list) * rec_width + rank];
                    } else {
                        keys[it] = 0ull;
                    }
                }
                select_top_k<MergeItems, std::uint64_t>(item, keys, cap, sort64_ptr, surv64_ptr,
                                                        count_ptr);
                if (tid < cap) result[tid] = surv64_ptr[tid];
                else if (tid < kSamplerCandidateCap) result[tid] = 0ull;

                if constexpr (RelativeLse) {
                    sycl::group_barrier(item.get_group());
                    SoftmaxMass mass;
                    for (int i = tid; i < count; i += kBlockThreads) {
                        mass.merge(read_mass(records + static_cast<std::int64_t>(i) * rec_width,
                                             kSamplerCandidateCap),
                                   temperature);
                    }
                    mass = block_softmax_mass<kBlockThreads>(
                        item, mass, temperature,
                        slm_max.get_multi_ptr<sycl::access::decorated::no>().get(),
                        slm_sum.get_multi_ptr<sycl::access::decorated::no>().get());
                    if (tid == 0) write_mass(mass.sum, result + kSamplerCandidateCap, groups == 1);
                }
            });
    });
}

template <bool RelativeLse>
void select_candidates(const Tensor& logits, int token_begin, int token_domain,
                       const SamplingConfig* configs, const Tensor& valid_columns,
                       const Tensor& drafts, Tensor& out, MemoryArena& workspace,
                       CudaExecutionView execution) {
    const int rows = logits.ne[0], tokens = logits.ne[1], batch = logits.ne[2];
    if (tokens <= 0 || batch < 1 || token_begin < 0 || token_domain <= 0) {
        throw std::invalid_argument("vocabulary_candidates: invalid vocabulary or T/B");
    }
    if (out.ne[0] != 1 + (RelativeLse ? 1 : 0) &&
        out.ne[0] != kSamplerCandidateCap + (RelativeLse ? 1 : 0)) {
        throw std::invalid_argument("vocabulary_candidates: invalid record width");
    }
    const int cap = out.ne[0] - (RelativeLse ? 1 : 0);
    if (!configs && cap != 1) {
        throw std::invalid_argument("vocabulary_candidates: raw greedy requires K=1");
    }
    if (!configs && drafts.data) {
        throw std::invalid_argument("vocabulary_candidates: raw greedy forbids drafts");
    }
    if (configs && !operand::aligned(configs, alignof(SamplingConfig))) {
        throw std::invalid_argument("vocabulary_candidates: invalid configs");
    }

    const auto columns  = static_cast<std::int64_t>(tokens) * batch;
    const auto selected = make_plan(rows, columns, cap, RelativeLse);
    operand::tensor(logits, DType::BF16, {rows, tokens, batch}, 2, kOp, "logits",
                    execution.device());
    operand::tensor(out, DType::I64, {out.ne[0], tokens, batch}, 8, kOp, "out",
                    execution.device());
    if (valid_columns.data) {
        operand::tensor(valid_columns, DType::I32, {batch}, 4, kOp, "valid columns",
                        execution.device());
    }
    if (drafts.data) {
        operand::strided_tensor(drafts, DType::I32, {drafts.ne[0], batch}, 4, kOp, "drafts",
                                execution.device());
    }

    const auto destination = operand::range(out, kOp);
    for (const auto* input : {&logits, &valid_columns, &drafts}) {
        if (input->data) operand::disjoint(destination, operand::strided_range(*input, kOp), kOp);
    }
    operand::Range config_range{};
    if (configs) {
        config_range = operand::range(configs, sizeof(SamplingConfig) * batch, kOp);
        operand::disjoint(destination, config_range, kOp);
    }

    operand::device(workspace.device(), execution.device(), kOp, "workspace");
    auto scope                = workspace.scope();
    auto* output              = static_cast<std::uint64_t*>(out.data);
    std::uint64_t* first      = output;
    std::uint64_t* second     = nullptr;
    if (selected.bytes() != 0u) {
        const auto scratch = workspace.alloc_bytes(selected.bytes());
        const auto range   = operand::range(scratch.data, scratch.bytes, kOp);
        operand::disjoint(range, destination, kOp);
        if (configs) operand::disjoint(range, config_range, kOp);
        for (const auto* input : {&logits, &valid_columns, &drafts}) {
            if (input->data) operand::disjoint(range, operand::strided_range(*input, kOp), kOp);
        }
        first  = static_cast<std::uint64_t*>(scratch.data);
        second = reinterpret_cast<std::uint64_t*>(static_cast<char*>(scratch.data) +
                                                  selected.first_bytes);
    }

    const auto* valid_ptr = static_cast<const std::int32_t*>(valid_columns.data);
    const auto draft_rows = make_token_rows(drafts);
    sycl::queue& q        = sycl_detail::queue_from(execution);
    const auto* logits_p  = static_cast<const std::uint16_t*>(logits.data);

    for (std::int64_t offset = 0; offset < columns; offset += kColumnSlab) {
        const int width = static_cast<int>(std::min(columns - offset, std::int64_t(kColumnSlab)));
        auto* result    = output + offset * out.ne[0];
        auto* partial   = selected.partials == 1 ? result : first;
        if (selected.tile == kWideTile) {
            launch_threshold_partial<16, RelativeLse>(q, logits_p, rows, token_begin, token_domain,
                                                      configs, valid_ptr, draft_rows, tokens,
                                                      offset, partial, selected.partials, width,
                                                      cap);
        } else {
            launch_threshold_partial<8, RelativeLse>(q, logits_p, rows, token_begin, token_domain,
                                                     configs, valid_ptr, draft_rows, tokens, offset,
                                                     partial, selected.partials, width, cap);
        }

        if (cap == 1) {
            if (selected.partials > 1) {
                launch_merge_greedy<RelativeLse>(q, partial, result, selected.partials, width,
                                                 configs, valid_ptr, tokens, offset);
            }
        } else {
            auto* next = second;
            for (int lists = selected.partials; lists > 1;) {
                if (lists <= kMergeFanInSmall) {
                    launch_merge_topk<8, RelativeLse>(q, partial, result, lists, 1, width, configs,
                                                      tokens, offset, valid_ptr);
                    break;
                }
                const int groups = common::div_up(lists, kMergeFanInLarge);
                auto* dst        = groups == 1 ? result : next;
                launch_merge_topk<16, RelativeLse>(q, partial, dst, lists, groups, width, configs,
                                                   tokens, offset, valid_ptr);
                std::swap(partial, next);
                lists = groups;
            }
        }
    }
}

} // namespace

std::size_t vocabulary_candidates_workspace_capacity_bytes(std::int32_t physical_rows,
                                                           std::int64_t max_columns,
                                                           std::int32_t candidates,
                                                           CandidateFormat format) {
    return compute_capacity(physical_rows, max_columns, candidates,
                            format == CandidateFormat::KeysWithLse);
}

void vocabulary_candidates(const Tensor& logits, std::int32_t token_begin,
                           std::int32_t token_domain, const SamplingConfig* configs,
                           const Tensor& valid_columns, const Tensor& drafts,
                           CandidateFormat format, Tensor& out, MemoryArena& workspace,
                           CudaExecutionView execution) {
    if (format == CandidateFormat::KeysWithLse) {
        select_candidates<true>(logits, token_begin, token_domain, configs, valid_columns, drafts,
                                out, workspace, execution);
    } else {
        select_candidates<false>(logits, token_begin, token_domain, configs, valid_columns, drafts,
                                 out, workspace, execution);
    }
}

} // namespace ninfer::ops
