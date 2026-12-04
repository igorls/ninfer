#pragma once

#include "options.h"
#include "core/nf4.h"
#include "ninfer/ops/ple.h"

#include <bit>
#include <bitset>
#include <optional>
#include <unordered_set>

namespace ninfer::bench::ple {
namespace lookup {
inline constexpr int kShardCount = 128;

inline __host__ __device__ std::uint8_t encoded_byte(std::size_t index, int shard, int row_bytes,
                                                     int rows_per_page, int code_bytes) {
    const int in_page = index % 4096, in_row = in_page % row_bytes;
    const auto value = fixture::bits(index, 1009 + shard);
    return in_page < rows_per_page * row_bytes && in_row >= code_bytes ? value % 127 : value & 255;
}

__global__ void fill_pages(std::uint8_t* data, std::size_t bytes, int shard, int row_bytes,
                           int rows_per_page, int code_bytes) {
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < bytes;
         i += std::size_t(gridDim.x) * blockDim.x)
        data[i] = encoded_byte(i, shard, row_bytes, rows_per_page, code_bytes);
}

__global__ void fill_u4z8(std::uint8_t* codes, std::uint16_t* scales, std::size_t code_bytes,
                          std::size_t scale_count, int shard) {
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < code_bytes;
         i += std::size_t(gridDim.x) * blockDim.x)
        codes[i] = std::uint8_t(fixture::bits(i, 1009 + shard) & 255);
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < scale_count;
         i += std::size_t(gridDim.x) * blockDim.x)
        scales[i] = 0x3555U; // ~0.333 FP16
}

struct Table {
    int features, head_width, code_bytes, scale_count, row_bytes, rows_per_page, shard_rows;
    bool u4z8;
    std::size_t page_bytes, u4z8_code_bytes, u4z8_scale_bytes;
    std::vector<DeviceBuffer> pages, decode;
    std::vector<ops::Nf4EmbeddingShard> shards;
    std::vector<ops::U4z8EmbeddingShard> u4z8_shards;
    std::array<bool, kShardCount> owned{};
    ops::NgramHashParameters hash;

    Table(const std::string& placement, const std::string& format, int width, int rows_per_shard)
        : features(width), head_width(width / 16), code_bytes(head_width / 2),
          scale_count(head_width / 16), row_bytes(code_bytes + scale_count),
          rows_per_page(4096 / row_bytes), shard_rows(rows_per_shard), u4z8(format == "u4z8"),
          page_bytes(((std::size_t(shard_rows) + rows_per_page - 1) / rows_per_page) * 4096ULL),
          u4z8_code_bytes(std::size_t(shard_rows) * code_bytes),
          u4z8_scale_bytes(std::size_t(shard_rows) * scale_count * 2ULL) {
        hash.multipliers = {0xd6e8feb86659fd93ULL, 0xa5a3564e27f8862bULL, 0x9e3779b97f4a7c15ULL};
        for (int h = 0; h < 16; ++h) {
            hash.vocab_sizes[h] = 8 * shard_rows - h * 2 - 1;
            hash.offsets[h]     = h * 8 * shard_rows;
        }
        for (int s = 0; s < kShardCount; ++s) {
            owned[s] = placement == "all" || (placement == "lower" && s < 64) ||
                       (placement == "upper" && s >= 64) ||
                       (placement == "alternating" && s % 2 == 0);
            if (!owned[s]) continue;
            if (!u4z8) {
                pages.push_back(make_buffer(page_bytes));
                decode.push_back(make_buffer(4096));
                fill_pages<<<256, 256>>>(static_cast<std::uint8_t*>(pages.back().data()),
                                         page_bytes, s, row_bytes, rows_per_page, code_bytes);
                CUDA_CHECK(cudaGetLastError());
                const auto lut = make_nf4_bf16_lut(0.75F + s * 0.03125F);
                decode.back().copy_from_host(lut.words.data(), 4096);
                shards.push_back({pages.back().span(),
                                  Tensor(decode.back().span(), DType::BF16, {16, 128}),
                                  std::uint32_t(s * shard_rows), std::uint32_t(shard_rows)});
            } else {
                pages.push_back(make_buffer(u4z8_code_bytes));
                decode.push_back(make_buffer(u4z8_scale_bytes));
                fill_u4z8<<<256, 256>>>(static_cast<std::uint8_t*>(pages.back().data()),
                                        static_cast<std::uint16_t*>(decode.back().data()),
                                        u4z8_code_bytes, std::size_t(shard_rows) * scale_count, s);
                CUDA_CHECK(cudaGetLastError());
                u4z8_shards.push_back({pages.back().span(), decode.back().span(),
                                       std::uint32_t(s * shard_rows), std::uint32_t(shard_rows)});
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    std::size_t table_bytes() const {
        return pages.size() * (u4z8 ? (u4z8_code_bytes + u4z8_scale_bytes) : page_bytes);
    }
};
} // namespace lookup

struct LookupFixture {
    DeviceBuffer ids, valid, tail, state_offsets, output;
    Tensor input, counts_view, embedding;
    ops::NgramTokenTailView before;
    const lookup::Table& table;
    const std::optional<ops::RaggedSequenceView> seq;
    std::vector<int> counts;
    std::uint64_t bytes = 0, selected_rows = 0, unique_rows = 0, lookup_bytes = 0;

    LookupFixture(const Options& options, int tokens, const lookup::Table& weights,
                  std::optional<ops::RaggedSequenceView> ragged_view = std::nullopt)
        : table(weights), seq(ragged_view) {
        const auto device  = device_context().device();
        const auto rows    = seq ? seq->num_seqs() : options.batch;
        const auto offsets = ragged::make_state_offsets(rows, options.state_form, 8, 4);
        if (seq) {
            for (int s = 0; s < rows; ++s) counts.push_back(seq->segment_length(s));
        } else {
            counts      = extents(options.valid, tokens, rows);
            valid       = measurement::make_i32(counts);
            counts_view = Tensor(valid.span(), DType::I32, {rows});
        }
        std::vector<int> host(std::size_t(tokens) * options.batch);
        std::vector<int> history(offsets.source_bytes() / sizeof(int));
        for (std::size_t t = 0; t < host.size(); ++t) host[t] = fixture::bits(t, 721) % 248000;
        for (std::size_t r = 0; r < offsets.num_source_records; ++r) {
            history[2 * r]     = 11 + r % 248000;
            history[2 * r + 1] = 19 + r % 248000;
        }
        std::unordered_set<std::uint32_t> visited;
        std::array<std::bitset<2048>, lookup::kShardCount> used_lut;
        for (int b = 0; b < rows; ++b) {
            if (!counts[b]) continue;
            const auto start = seq ? std::size_t(seq->segment_begin(b)) : std::size_t(b) * tokens;
            const auto* input_ids = host.data() + start;
            const auto* tail_ids  = history.data() + offsets.source_offsets_host[b] / sizeof(int);
            bytes += std::uint64_t(counts[b]) * 4 + sizeof(std::int64_t);
            if (!seq) bytes += 8;
            for (int t = 0; t < counts[b]; ++t) {
                const auto previous = std::uint64_t(t ? input_ids[t - 1] : tail_ids[1]);
                const auto older    = std::uint64_t(previous == 7 ? 7
                                                    : t >= 2      ? input_ids[t - 2]
                                                                  : tail_ids[t == 1]);
                const auto pair     = std::uint64_t(input_ids[t]) * weights.hash.multipliers[0] ^
                                  previous * weights.hash.multipliers[1];
                for (int h = 0; h < 16; ++h) {
                    const auto word    = h < 8 ? pair : pair ^ older * weights.hash.multipliers[2];
                    const auto modulus = weights.hash.vocab_sizes[h];
                    auto index         = std::bit_cast<std::int64_t>(word) % std::int64_t(modulus);
                    if (index < 0) index += modulus;
                    const auto row  = std::uint32_t(index + weights.hash.offsets[h]);
                    const int shard = row / weights.shard_rows;
                    if (!weights.owned[shard]) continue;
                    ++selected_rows;
                    if (!visited.insert(row).second) continue;
                    if (!weights.u4z8) {
                        const auto local   = row % weights.shard_rows;
                        const auto address = std::size_t(local / weights.rows_per_page) * 4096 +
                                             (local % weights.rows_per_page) * weights.row_bytes;
                        for (int pair_index = 0; pair_index < weights.code_bytes; ++pair_index) {
                            const auto code = lookup::encoded_byte(
                                address + pair_index, shard, weights.row_bytes,
                                weights.rows_per_page, weights.code_bytes);
                            const auto scale = lookup::encoded_byte(
                                address + weights.code_bytes + pair_index / 8, shard,
                                weights.row_bytes, weights.rows_per_page, weights.code_bytes);
                            used_lut[shard].set(scale * 16 + (code & 15));
                            used_lut[shard].set(scale * 16 + (code >> 4));
                        }
                    }
                }
            }
        }
        unique_rows  = visited.size();
        lookup_bytes = unique_rows * (weights.u4z8 ? (weights.code_bytes + weights.scale_count * 2)
                                                   : weights.row_bytes);
        if (seq) bytes += offsets.num_source_records * 8;
        ids           = ragged::upload(device, std::span<const int>(host));
        tail          = ragged::upload(device, std::span<const int>(history));
        state_offsets = ragged::upload_offsets(device, offsets.source_offsets_host);
        output        = make_buffer(host.size() * std::size_t(weights.features) * 2);
        input         = seq ? Tensor(ids.span(), DType::I32, {tokens})
                            : Tensor(ids.span(), DType::I32, {tokens, rows});
        embedding     = seq ? Tensor(output.span(), DType::BF16, {weights.features, tokens})
                            : Tensor(output.span(), DType::BF16, {weights.features, tokens, rows});
        before        = {{{tail.span(), ragged::offset_tensor(state_offsets)},
                          {{{0, 8, 4}, DType::I32, {2, 1, 1, 1}}, 1, 8}}};
        bytes += output.size() + std::uint64_t(rows) * sizeof(int) + lookup_bytes;
        for (const auto& lut : used_lut) bytes += lut.count() * 2;
    }

    void launch(CudaExecutionView execution) {
        if (table.u4z8) {
            if (seq)
                ops::ngram_embedding_lookup(input, *seq, before, table.hash, 7, table.u4z8_shards,
                                            embedding, execution);
            else
                ops::ngram_embedding_lookup(input, counts_view, before, table.hash, 7,
                                            table.u4z8_shards, embedding, execution);
            return;
        }
        if (seq)
            ops::ngram_embedding_lookup(input, *seq, before, table.hash, 7, table.shards, embedding,
                                        execution);
        else
            ops::ngram_embedding_lookup(input, counts_view, before, table.hash, 7, table.shards,
                                        embedding, execution);
    }

    void restore(CudaExecutionView) {}

    std::uint64_t logical_bytes() const { return bytes; }
};
} // namespace ninfer::bench::ple
