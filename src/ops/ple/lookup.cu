#include "ninfer/ops/ple.h"
#include "ops/common/host/operands.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::ops {
namespace {
namespace operand         = common::operand;
constexpr const char* kOp = "ngram_embedding_lookup";
constexpr int kHeads      = 16;

struct Shard {
    const std::uint8_t* primary;    // NF4 pages or U4Z8 codes.
    const std::uint16_t* secondary; // NF4 decode LUT or U4Z8 FP16 scales.
    std::uint32_t begin, rows;
};

struct HashHead {
    std::uint64_t reciprocal;
    std::uint32_t vocab, offset;
    int first, last;
};

struct Arguments {
    const int *ids, *valid, *tail;
    const std::int64_t* state_offsets;
    std::uint32_t* out;
    std::int64_t id_stride;
    int tokens, batch, eos;
    std::uint64_t multipliers[3];
    HashHead heads[kHeads];
    Shard shards[128];
    const std::int32_t *cu_seqlens = nullptr, *token_to_seq = nullptr;
    const PleEngramDeviceSlot* engram_slots = nullptr;
    const RowOverlayBinding* row_bindings   = nullptr;
};

static_assert(sizeof(Arguments) <= 4096);

void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(std::string(kOp) + ": " + message);
}

int resolve_width(const Tensor& out) {
    const int features = out.ne[0];
    require(features == 2048 || features == 2560, "unsupported embedding width");
    return features / kHeads;
}

template <class ShardDescriptor>
Arguments arguments(const Tensor& ids, const Tensor& valid, const NgramTokenTailView& before,
                    const NgramHashParameters& hash, int eos,
                    std::span<const ShardDescriptor> shards, Tensor& out,
                    CudaExecutionView execution, int& width_out,
                    const RaggedSequenceView* ragged = nullptr,
                    const PleEngramOverlayView* engram = nullptr) {
    const int width   = resolve_width(out);
    width_out         = width;
    const int tokens  = ids.ne[0], batch = ids.ne[1];
    const int rows    = ragged ? ragged->num_seqs() : batch;
    const auto device = execution.device();
    require(tokens > 0 && batch >= 1, "invalid T/B");
    require(eos >= 0 && shards.size() <= 128, "invalid EOS or shard count");
    operand::slotted_tensor(ids, DType::I32, {tokens, batch}, 1, 4, kOp, "token IDs", device);
    require(before.token_ids.field.layers == 1, "tail layer");
    operand::state_field(before.token_ids, DType::I32, {2}, 4, kOp, "tail IDs", device);
    if (!ragged) operand::tensor(valid, DType::I32, {batch}, 4, kOp, "valid columns", device);
    operand::shape(before.token_ids.records.byte_offsets, {rows, 1, 1, 1}, kOp,
                   "tail byte offsets");
    operand::tensor(out, DType::BF16, {kHeads * width, tokens, batch}, 16, kOp, "embedding",
                    device);
    const auto destination = operand::range(out, kOp);
    for (const auto* input : {&ids, &valid, &before.token_ids.records.byte_offsets})
        require(!operand::overlaps(operand::blocks(*input, kOp), destination), "output alias");

    Arguments a{};
    a.ids           = static_cast<const int*>(ids.data);
    a.valid         = static_cast<const int*>(valid.data);
    a.tail          = operand::state_field_base<const int>(before.token_ids);
    a.state_offsets = static_cast<const std::int64_t*>(before.token_ids.records.byte_offsets.data);
    a.out           = static_cast<std::uint32_t*>(out.data);
    a.id_stride     = ids.nb[1] / 4;
    a.tokens        = tokens;
    a.batch         = batch;
    a.eos           = eos;
    if (ragged) {
        a.cu_seqlens   = static_cast<const std::int32_t*>(ragged->cu_seqlens.data);
        a.token_to_seq = static_cast<const std::int32_t*>(ragged->token_to_seq.data);
    }
    if (engram && engram->slots && engram->bindings) {
        a.engram_slots = engram->slots;
        a.row_bindings = engram->bindings;
    }
    std::copy(hash.multipliers.begin(), hash.multipliers.end(), a.multipliers);
    std::uint64_t previous_end = 0;
    const int row_bytes        = width / 2 + width / 16;
    const int rows_per_page    = 4096 / row_bytes;
    for (std::size_t i = 0; i < shards.size(); ++i) {
        const auto& shard = shards[i];
        const auto end    = std::uint64_t(shard.row_begin) + shard.rows;
        require(shard.rows && shard.row_begin >= previous_end && end <= (1ULL << 32),
                "overlapping or invalid shard rows");
        previous_end = end;
        if constexpr (std::is_same_v<ShardDescriptor, Nf4EmbeddingShard>) {
            operand::device(shard.pages.device, device, kOp, "row pages");
            const auto bytes =
                ((std::uint64_t(shard.rows) + rows_per_page - 1) / rows_per_page) * 4096;
            require(shard.pages.data && shard.pages.bytes >= bytes, "truncated row pages");
            operand::tensor(shard.decode, DType::BF16, {16, 128}, 2, kOp, "decode table", device);
            operand::disjoint(destination, operand::range(shard.pages.data, shard.pages.bytes, kOp),
                              kOp);
            operand::disjoint(destination, operand::range(shard.decode, kOp), kOp);
            a.shards[i] = {static_cast<const std::uint8_t*>(shard.pages.data),
                           static_cast<const std::uint16_t*>(shard.decode.data), shard.row_begin,
                           shard.rows};
        } else {
            operand::device(shard.codes.device, device, kOp, "U4Z8 codes");
            operand::device(shard.scales.device, device, kOp, "U4Z8 scales");
            const auto code_bytes  = std::uint64_t(shard.rows) * (width / 2);
            const auto scale_bytes = std::uint64_t(shard.rows) * (width / 16) * 2;
            require(shard.codes.data && shard.codes.bytes >= code_bytes, "truncated U4Z8 codes");
            require(shard.scales.data && operand::aligned(shard.scales.data, 2) &&
                        shard.scales.bytes >= scale_bytes,
                    "truncated or unaligned U4Z8 scales");
            operand::disjoint(destination, operand::range(shard.codes.data, shard.codes.bytes, kOp),
                              kOp);
            operand::disjoint(destination,
                              operand::range(shard.scales.data, shard.scales.bytes, kOp), kOp);
            a.shards[i] = {static_cast<const std::uint8_t*>(shard.codes.data),
                           static_cast<const std::uint16_t*>(shard.scales.data), shard.row_begin,
                           shard.rows};
        }
    }
    for (int h = 0; h < kHeads; ++h) {
        const auto vocab = hash.vocab_sizes[h], offset = hash.offsets[h];
        const auto end = std::uint64_t(offset) + vocab;
        require(vocab && end <= (1ULL << 32), "invalid hash row domain");
        auto& head  = a.heads[h];
        head.vocab  = vocab;
        head.offset = offset;
        // floor(2^64/vocab), with divisor one handled separately by the kernel.
        const auto maximum = std::numeric_limits<std::uint64_t>::max();
        head.reciprocal    = vocab == 1 ? 0 : maximum / vocab + (maximum % vocab == vocab - 1);
        head.first         = int(shards.size());
        head.last          = head.first;
        for (int i = 0; i < int(shards.size()); ++i) {
            const auto& shard = a.shards[i];
            if (std::uint64_t(shard.begin) + shard.rows > offset && shard.begin < end) {
                head.first = std::min(head.first, i);
                head.last  = i + 1;
            }
        }
    }
    return a;
}

__device__ std::uint32_t hash_row(std::uint64_t word, const HashHead& head) {
    const bool negative     = (word >> 63) != 0;
    const auto magnitude    = negative ? 0ULL - word : word;
    std::uint64_t remainder = 0;
    if (head.vocab != 1) {
        const auto quotient = __umul64hi(magnitude, head.reciprocal);
        remainder           = magnitude - quotient * head.vocab;
        if (remainder >= head.vocab) remainder -= head.vocab;
        if (negative && remainder) remainder = head.vocab - remainder;
    }
    return head.offset + static_cast<std::uint32_t>(remainder);
}

template <int Width, bool U4z8, int Warps, bool Ragged>
__global__ __launch_bounds__(Warps * 32) void lookup_kernel(const __grid_constant__ Arguments a) {
    constexpr int kCodeBytes   = Width / 2;
    constexpr int kScaleCount  = Width / 16;
    constexpr int kRowBytes    = kCodeBytes + kScaleCount;
    constexpr int kRowsPerPage = 4096 / kRowBytes;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const auto tasks = std::int64_t(a.tokens) * a.batch * kHeads;
    for (std::int64_t task = std::int64_t(blockIdx.x) * Warps + warp; task < tasks;
         task += std::int64_t(gridDim.x) * Warps) {
        const int head_index = task % kHeads;
        const auto column    = task / kHeads;
        int b = 0, t = 0;
        if constexpr (!Ragged) {
            b = column / a.tokens;
            t = column % a.tokens;
        }
        const auto& head    = a.heads[head_index];
        int owner           = -1;
        std::uint32_t row   = 0;
        int engram_row_idx  = -1;
        int engram_slot     = -1;
        float engram_scale  = 0.0F;
        if (lane == 0 && head.first < head.last && (Ragged || t < a.valid[b])) {
            const int* ids;
            if constexpr (Ragged) {
                b   = a.token_to_seq[column];
                t   = column - a.cu_seqlens[b];
                ids = a.ids + column - t;
            } else {
                ids = a.ids + b * a.id_stride;
            }
            const auto offset   = t < 2 ? a.state_offsets[b] : 0;
            const auto* tail    = a.tail + offset / 4;
            const auto current  = std::uint64_t(ids[t]);
            const auto previous = std::uint64_t(t ? ids[t - 1] : tail[1]);
            const auto older    = std::uint64_t(previous == std::uint64_t(a.eos) ? a.eos
                                                : t >= 2                         ? ids[t - 2]
                                                : t == 1                         ? tail[1]
                                                                                 : tail[0]);
            auto word           = current * a.multipliers[0] ^ previous * a.multipliers[1];
            if (head_index >= 8) word ^= older * a.multipliers[2];
            row       = hash_row(word, head);
            int first = head.first, last = head.last;
            while (first < last) {
                const int middle = (first + last) / 2;
                if (a.shards[middle].begin <= row)
                    first = middle + 1;
                else
                    last = middle;
            }
            const int candidate = first - 1;
            if (candidate >= head.first &&
                row - a.shards[candidate].begin < a.shards[candidate].rows) {
                owner = candidate;
                if constexpr (!U4z8 && Width == 128) {
                    if (a.engram_slots != nullptr && a.row_bindings != nullptr) {
                        const auto& binding = a.row_bindings[b];
                        const int eslot     = binding.engram_slot;
                        const float escale  = binding.engram_scale;
                        if (eslot >= 0 && eslot < static_cast<int>(kMaxOverlaySlots) &&
                            escale != 0.0F) {
                            const auto& tbl = a.engram_slots[eslot];
                            if (tbl.num_rows > 0 && tbl.keys != nullptr &&
                                tbl.val_idx != nullptr && tbl.nf4_rows != nullptr) {
                                std::uint32_t idx =
                                    ple_engram_hash_slot(static_cast<std::uint64_t>(row), tbl.mask);
                                for (std::uint32_t probe = 0; probe <= tbl.mask; ++probe) {
                                    const std::uint64_t k = __ldg(tbl.keys + idx);
                                    if (k == static_cast<std::uint64_t>(row)) {
                                        engram_row_idx = static_cast<int>(__ldg(tbl.val_idx + idx));
                                        engram_slot    = eslot;
                                        engram_scale   = escale;
                                        break;
                                    }
                                    if (k == 0xFFFFFFFFFFFFFFFFULL) break;
                                    idx = (idx + 1U) & tbl.mask;
                                }
                            }
                        }
                    }
                }
            }
        }
        owner                       = __shfl_sync(0xffffffffU, owner, 0);
        row                         = __shfl_sync(0xffffffffU, row, 0);
        if constexpr (!U4z8 && Width == 128) {
            engram_row_idx = __shfl_sync(0xffffffffU, engram_row_idx, 0);
            engram_slot    = __shfl_sync(0xffffffffU, engram_slot, 0);
            engram_scale   = __shfl_sync(0xffffffffU, engram_scale, 0);
        }
        const std::uint8_t* primary  = nullptr;
        const std::uint8_t* ov_row   = nullptr;
        const std::uint16_t* second  = nullptr;
        if (owner >= 0) {
            const auto& shard = a.shards[owner];
            const auto local  = row - shard.begin;
            if constexpr (!U4z8) {
                primary = shard.primary + std::uint64_t(local / kRowsPerPage) * 4096 +
                          (local % kRowsPerPage) * kRowBytes;
                second = shard.secondary;
                if constexpr (Width == 128) {
                    if (engram_row_idx >= 0) {
                        const auto* replacement = a.engram_slots[engram_slot].nf4_rows +
                                                  std::uint64_t(engram_row_idx) * 72U;
                        if (engram_scale == 1.0F) {
                            primary = replacement;
                        } else {
                            ov_row = replacement;
                        }
                    }
                }
            } else {
                primary = shard.primary + std::uint64_t(local) * kCodeBytes;
                second  = shard.secondary + std::uint64_t(local) * kScaleCount;
            }
        }
        if constexpr (Width == 128) {
            auto* out2 = reinterpret_cast<uint2*>(a.out) + task * 32;
            if (owner < 0) {
                out2[lane] = make_uint2(0U, 0U);
            } else if (!U4z8 && ov_row != nullptr) {
                const auto decode4 = [&](const std::uint8_t* row_ptr, float (&vals)[4]) {
                    const std::uint16_t packed =
                        ((reinterpret_cast<std::uintptr_t>(row_ptr) & 1U) == 0U)
                            ? __ldg(reinterpret_cast<const std::uint16_t*>(row_ptr) + lane)
                            : static_cast<std::uint16_t>(
                                  std::uint16_t(row_ptr[2 * lane]) |
                                  (std::uint16_t(row_ptr[2 * lane + 1]) << 8U));
                    const unsigned c0     = packed & 15U;
                    const unsigned c1     = (packed >> 4) & 15U;
                    const unsigned c2     = (packed >> 8) & 15U;
                    const unsigned c3     = (packed >> 12) & 15U;
                    const unsigned s_lane = lane < 8 ? unsigned(__ldg(row_ptr + 64 + lane)) : 0U;
                    const unsigned s      = __shfl_sync(0xffffffffU, s_lane, lane >> 2) * 16U;
                    vals[0] = __bfloat162float(__ushort_as_bfloat16(__ldg(second + s + c0)));
                    vals[1] = __bfloat162float(__ushort_as_bfloat16(__ldg(second + s + c1)));
                    vals[2] = __bfloat162float(__ushort_as_bfloat16(__ldg(second + s + c2)));
                    vals[3] = __bfloat162float(__ushort_as_bfloat16(__ldg(second + s + c3)));
                };
                float base_v[4], ov_v[4];
                decode4(primary, base_v);
                decode4(ov_row, ov_v);
                const auto w0 = __bfloat16_as_ushort(
                    __float2bfloat16_rn(fmaf(engram_scale, ov_v[0] - base_v[0], base_v[0])));
                const auto w1 = __bfloat16_as_ushort(
                    __float2bfloat16_rn(fmaf(engram_scale, ov_v[1] - base_v[1], base_v[1])));
                const auto w2 = __bfloat16_as_ushort(
                    __float2bfloat16_rn(fmaf(engram_scale, ov_v[2] - base_v[2], base_v[2])));
                const auto w3 = __bfloat16_as_ushort(
                    __float2bfloat16_rn(fmaf(engram_scale, ov_v[3] - base_v[3], base_v[3])));
                uint2 vec;
                vec.x      = std::uint32_t(w0) | (std::uint32_t(w1) << 16);
                vec.y      = std::uint32_t(w2) | (std::uint32_t(w3) << 16);
                out2[lane] = vec;
            } else if ((reinterpret_cast<std::uintptr_t>(primary) & 1U) == 0U) {
                const std::uint16_t packed =
                    __ldg(reinterpret_cast<const std::uint16_t*>(primary) + lane);
                const unsigned c0 = packed & 15U;
                const unsigned c1 = (packed >> 4) & 15U;
                const unsigned c2 = (packed >> 8) & 15U;
                const unsigned c3 = (packed >> 12) & 15U;
                uint2 vec;
                if constexpr (!U4z8) {
                    const unsigned s_lane = lane < 8 ? unsigned(__ldg(primary + 64 + lane)) : 0U;
                    const unsigned s      = __shfl_sync(0xffffffffU, s_lane, lane >> 2) * 16U;
                    vec.x = std::uint32_t(__ldg(second + s + c0)) |
                            (std::uint32_t(__ldg(second + s + c1)) << 16);
                    vec.y = std::uint32_t(__ldg(second + s + c2)) |
                            (std::uint32_t(__ldg(second + s + c3)) << 16);
                } else {
                    const unsigned s_lane = lane < 8 ? unsigned(__ldg(second + lane)) : 0U;
                    const float scale     = __half2float(
                        __ushort_as_half(static_cast<std::uint16_t>(
                            __shfl_sync(0xffffffffU, s_lane, lane >> 2))));
                    const auto w0 = __bfloat16_as_ushort(__float2bfloat16_rn(float(int(c0) - 8) * scale));
                    const auto w1 = __bfloat16_as_ushort(__float2bfloat16_rn(float(int(c1) - 8) * scale));
                    const auto w2 = __bfloat16_as_ushort(__float2bfloat16_rn(float(int(c2) - 8) * scale));
                    const auto w3 = __bfloat16_as_ushort(__float2bfloat16_rn(float(int(c3) - 8) * scale));
                    vec.x = std::uint32_t(w0) | (std::uint32_t(w1) << 16);
                    vec.y = std::uint32_t(w2) | (std::uint32_t(w3) << 16);
                }
                out2[lane] = vec;
            } else {
                for (int pair = lane; pair < kCodeBytes; pair += 32) {
                    const auto codes = primary[pair];
                    std::uint32_t value;
                    if constexpr (!U4z8) {
                        const auto scale = primary[kCodeBytes + pair / 8];
                        value            = second[scale * 16 + (codes & 15)] |
                                (std::uint32_t(second[scale * 16 + (codes >> 4)]) << 16);
                    } else {
                        const float scale = __half2float(__ushort_as_half(second[pair / 8]));
                        const auto lo     = __bfloat16_as_ushort(
                            __float2bfloat16_rn(float(int(codes & 15) - 8) * scale));
                        const auto hi = __bfloat16_as_ushort(
                            __float2bfloat16_rn(float(int(codes >> 4) - 8) * scale));
                        value = std::uint32_t(lo) | (std::uint32_t(hi) << 16);
                    }
                    a.out[task * kCodeBytes + pair] = value;
                }
            }
        } else {
            for (int pair = lane; pair < kCodeBytes; pair += 32) {
                std::uint32_t value = 0;
                if (owner >= 0) {
                    const auto codes = primary[pair];
                    if constexpr (!U4z8) {
                        const auto scale = primary[kCodeBytes + pair / 8];
                        value            = second[scale * 16 + (codes & 15)] |
                                (std::uint32_t(second[scale * 16 + (codes >> 4)]) << 16);
                    } else {
                        const float scale = __half2float(__ushort_as_half(second[pair / 8]));
                        const auto lo     = __bfloat16_as_ushort(
                            __float2bfloat16_rn(float(int(codes & 15) - 8) * scale));
                        const auto hi = __bfloat16_as_ushort(
                            __float2bfloat16_rn(float(int(codes >> 4) - 8) * scale));
                        value = std::uint32_t(lo) | (std::uint32_t(hi) << 16);
                    }
                }
                a.out[task * kCodeBytes + pair] = value;
            }
        }
    }
}

template <int Width, bool U4z8, bool Ragged>
void launch_lookup_width(const Arguments& a, CudaExecutionView execution) {
    const auto columns = std::int64_t(a.tokens) * a.batch;
    const auto tasks   = columns * kHeads;
    if (columns <= 24) {
        lookup_kernel<Width, U4z8, 1, Ragged><<<int(tasks), 32, 0, execution.stream()>>>(a);
    } else {
        const int blocks =
            int(std::min((tasks + 7) / 8, std::int64_t(execution.multiprocessor_count()) * 16));
        lookup_kernel<Width, U4z8, 8, Ragged><<<blocks, 256, 0, execution.stream()>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool U4z8, bool Ragged>
void launch_lookup(int width, const Arguments& a, CudaExecutionView execution) {
    if (width == 128)
        launch_lookup_width<128, U4z8, Ragged>(a, execution);
    else
        launch_lookup_width<160, U4z8, Ragged>(a, execution);
}

template <class ShardDescriptor>
void dispatch_dense(const Tensor& token_ids, const Tensor& valid_columns,
                    const NgramTokenTailView& before, const NgramHashParameters& hash,
                    std::int32_t eos, std::span<const ShardDescriptor> shards, Tensor& embedding,
                    CudaExecutionView execution, const PleEngramOverlayView* engram = nullptr) {
    int width = 0;
    const auto a = arguments(token_ids, valid_columns, before, hash, eos, shards, embedding,
                             execution, width, nullptr, engram);
    launch_lookup<std::is_same_v<ShardDescriptor, U4z8EmbeddingShard>, false>(width, a, execution);
}

template <class ShardDescriptor>
void dispatch_ragged(const Tensor& token_ids, const RaggedSequenceView& ragged,
                     const NgramTokenTailView& before, const NgramHashParameters& hash,
                     std::int32_t eos, std::span<const ShardDescriptor> shards, Tensor& embedding,
                     CudaExecutionView execution, const PleEngramOverlayView* engram = nullptr) {
    const auto device = execution.device();
    operand::ragged_sequence(ragged, kOp, device);
    const int width = resolve_width(embedding);
    const int n = ragged.total_tokens(), rows = ragged.num_seqs();
    operand::tensor(token_ids, DType::I32, {n}, 4, kOp, "token IDs", device);
    operand::tensor(embedding, DType::BF16, {kHeads * width, n}, 16, kOp, "embedding", device);
    const auto destination = operand::range(embedding, kOp);
    for (const auto* input : {&ragged.cu_seqlens, &ragged.seq_lengths, &ragged.token_to_seq})
        operand::disjoint(destination, operand::range(*input, kOp), kOp);
    const auto ids = token_ids.view({n, 1});
    if (rows == 1) {
        auto out = embedding.view({kHeads * width, n, 1});
        dispatch_dense(ids, ragged.seq_lengths, before, hash, eos, shards, out, execution, engram);
        return;
    }
    int resolved = 0;
    const auto a = arguments(ids, ragged.seq_lengths, before, hash, eos, shards, embedding,
                             execution, resolved, &ragged, engram);
    launch_lookup<std::is_same_v<ShardDescriptor, U4z8EmbeddingShard>, true>(resolved, a,
                                                                             execution);
}

template <bool Scatter>
__global__ void ple_copy_rows_72_kernel(const std::uint64_t* __restrict__ row_ptrs,
                                        std::uint64_t* __restrict__ packed, std::uint32_t count) {
    const std::uint64_t idx   = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t total = std::uint64_t(count) * 9ULL;
    if (idx >= total) return;
    const std::uint64_t row  = idx / 9ULL;
    const std::uint32_t word = static_cast<std::uint32_t>(idx - row * 9ULL);
    auto* remote             = reinterpret_cast<std::uint64_t*>(row_ptrs[row]);
    if constexpr (Scatter) {
        remote[word] = packed[idx];
    } else {
        packed[idx] = remote[word];
    }
}

void validate_copy_rows_72(ConstMemorySpan device_pointers, ConstMemorySpan packed_rows,
                           std::uint32_t count, CudaExecutionView execution, const char* op) {
    const auto device    = execution.device();
    const auto ptr_bytes = std::size_t(count) * sizeof(std::uint64_t);
    const auto row_bytes = std::size_t(count) * 72U;
    operand::device(device_pointers.device, device, op, "device_pointers");
    operand::device(packed_rows.device, device, op, "packed_rows");
    if (!device_pointers.data || device_pointers.bytes < ptr_bytes ||
        !operand::aligned(device_pointers.data, 8)) {
        throw std::invalid_argument(std::string(op) + ": invalid device_pointers span");
    }
    if (!packed_rows.data || packed_rows.bytes < row_bytes ||
        !operand::aligned(packed_rows.data, 8)) {
        throw std::invalid_argument(std::string(op) + ": invalid packed_rows span");
    }
    operand::disjoint(operand::range(device_pointers.data, ptr_bytes, op),
                      operand::range(packed_rows.data, row_bytes, op), op);
}

} // namespace

void ngram_embedding_lookup(const Tensor& token_ids, const Tensor& valid_columns,
                            const NgramTokenTailView& before, const NgramHashParameters& hash,
                            std::int32_t eos, std::span<const Nf4EmbeddingShard> shards,
                            Tensor& embedding, CudaExecutionView execution,
                            const PleEngramOverlayView* engram) {
    dispatch_dense(token_ids, valid_columns, before, hash, eos, shards, embedding, execution,
                   engram);
}

void ngram_embedding_lookup(const Tensor& token_ids, const Tensor& valid_columns,
                            const NgramTokenTailView& before, const NgramHashParameters& hash,
                            std::int32_t eos, std::span<const U4z8EmbeddingShard> shards,
                            Tensor& embedding, CudaExecutionView execution) {
    dispatch_dense(token_ids, valid_columns, before, hash, eos, shards, embedding, execution);
}

void ngram_embedding_lookup(const Tensor& token_ids, const RaggedSequenceView& ragged,
                            const NgramTokenTailView& before, const NgramHashParameters& hash,
                            std::int32_t eos, std::span<const Nf4EmbeddingShard> shards,
                            Tensor& embedding, CudaExecutionView execution,
                            const PleEngramOverlayView* engram) {
    dispatch_ragged(token_ids, ragged, before, hash, eos, shards, embedding, execution, engram);
}

void ngram_embedding_lookup(const Tensor& token_ids, const RaggedSequenceView& ragged,
                            const NgramTokenTailView& before, const NgramHashParameters& hash,
                            std::int32_t eos, std::span<const U4z8EmbeddingShard> shards,
                            Tensor& embedding, CudaExecutionView execution) {
    dispatch_ragged(token_ids, ragged, before, hash, eos, shards, embedding, execution);
}

void ple_gather_rows_72(ConstMemorySpan device_pointers, MemorySpan packed_rows,
                        std::uint32_t count, CudaExecutionView execution) {
    if (count == 0) return;
    validate_copy_rows_72(device_pointers, packed_rows, count, execution, "ple_gather_rows_72");
    constexpr std::uint64_t kThreads = 128;
    const auto blocks =
        static_cast<unsigned>((std::uint64_t(count) * 9ULL + kThreads - 1) / kThreads);
    ple_copy_rows_72_kernel<false><<<blocks, kThreads, 0, execution.stream()>>>(
        static_cast<const std::uint64_t*>(device_pointers.data),
        static_cast<std::uint64_t*>(packed_rows.data), count);
    CUDA_CHECK(cudaGetLastError());
}

void ple_scatter_rows_72(ConstMemorySpan device_pointers, ConstMemorySpan packed_rows,
                         std::uint32_t count, CudaExecutionView execution) {
    if (count == 0) return;
    validate_copy_rows_72(device_pointers, packed_rows, count, execution, "ple_scatter_rows_72");
    constexpr std::uint64_t kThreads = 128;
    const auto blocks =
        static_cast<unsigned>((std::uint64_t(count) * 9ULL + kThreads - 1) / kThreads);
    ple_copy_rows_72_kernel<true><<<blocks, kThreads, 0, execution.stream()>>>(
        static_cast<const std::uint64_t*>(device_pointers.data),
        const_cast<std::uint64_t*>(static_cast<const std::uint64_t*>(packed_rows.data)), count);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
