#include "ops/suite.h"
#include "fixture.h"
#include "cuda_fixture.h"
#include "core/decode_graph.h"
#include "core/nf4.h"
#include "core/u4z8.h"
#include "ninfer/ops/ple.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <set>

namespace {
using namespace ninfer;
using namespace ninfer::test;

std::uint32_t row_id(const ops::NgramHashParameters& hash, int h, int x, int previous, int older,
                     int eos) {
    if (previous == eos) older = eos;
    auto word =
        std::uint64_t(x) * hash.multipliers[0] ^ std::uint64_t(previous) * hash.multipliers[1];
    if (h >= 8) word ^= std::uint64_t(older) * hash.multipliers[2];
    auto row = std::bit_cast<std::int64_t>(word) % std::int64_t(hash.vocab_sizes[h]);
    if (row < 0) row += hash.vocab_sizes[h];
    return std::uint32_t(row + hash.offsets[h]);
}

struct Shard {
    int width, code_bytes, scale_bytes, row_bytes, rows_per_page;
    std::uint32_t first, rows;
    std::vector<std::uint8_t> bytes;
    std::vector<std::uint16_t> lut;
    GuardedDeviceBuffer pages, decode;
    Tensor decode_view;
    int leading;

    Shard(std::uint32_t begin, std::uint32_t count, int number, bool unaligned, int w = 160)
        : width(w), code_bytes(w / 2), scale_bytes(w / 16), row_bytes(w / 2 + w / 16),
          rows_per_page(4096 / (w / 2 + w / 16)), first(begin), rows(count),
          bytes(((std::uint64_t(count) + rows_per_page - 1) / rows_per_page) * 4096 + unaligned,
                0xa5),
          lut(2048 + unaligned, 0x3f80), pages(bytes.size()), decode(lut.size() * 2),
          leading(unaligned) {
        const auto table = make_nf4_bf16_lut(0.75F + number * 0.03125F);
        std::copy(table.words.begin(), table.words.end(), lut.begin() + leading);
        for (std::uint32_t r = 0; r < count; ++r) {
            auto* p = bytes.data() + leading + (r / rows_per_page) * 4096 +
                      (r % rows_per_page) * row_bytes;
            for (int c = 0; c < code_bytes; ++c) p[c] = (r * 71 + c * 29 + number * 13) & 255;
            for (int g = 0; g < scale_bytes; ++g)
                p[code_bytes + g] = g ? (r * 17 + g * 13 + number) % 127 : 0;
            p[0] = 0x80; // The first word pair contains -0 and +0.
        }
        pages.copy_from_host(bytes.data(), bytes.size());
        decode.copy_from_host(lut.data(), lut.size() * 2);
        decode_view = Tensor(decode.span().subspan(leading * 2, 4096), DType::BF16, {16, 128});
    }

    ops::Nf4EmbeddingShard view() const {
        return {pages.span().subspan(leading), decode_view, first, rows};
    }

    std::uint16_t at(std::uint32_t row, int feature) const {
        const auto r      = row - first;
        const auto base   = leading + (r / rows_per_page) * 4096 + (r % rows_per_page) * row_bytes;
        const auto packed = bytes[base + feature / 2];
        const auto code   = (packed >> (4 * (feature % 2))) & 15;
        return lut[leading + bytes[base + code_bytes + feature / 16] * 16 + code];
    }

    int preserved() const {
        return verify_exact("lookup pages", from_device<std::uint8_t>(pages.data(), bytes.size()),
                            bytes) +
               verify_exact("lookup LUT", from_device<std::uint16_t>(decode.data(), lut.size()),
                            lut) +
               pages.verify_guards("lookup pages") + decode.verify_guards("lookup LUT");
    }
};

struct U4z8Shard {
    int width, code_bytes, scale_count;
    std::uint32_t first, rows;
    std::vector<std::uint8_t> codes_host;
    std::vector<std::uint16_t> scales_host;
    GuardedDeviceBuffer codes_dev, scales_dev;
    int leading_codes, leading_scales;

    U4z8Shard(std::uint32_t begin, std::uint32_t count, int number, bool unaligned, int w = 128)
        : width(w), code_bytes(w / 2), scale_count(w / 16), first(begin), rows(count),
          codes_host(std::size_t(count) * (w / 2) + (unaligned ? 1 : 0), 0xa5),
          scales_host(std::size_t(count) * (w / 16) + (unaligned ? 1 : 0), 0x3c00),
          codes_dev(codes_host.size()), scales_dev(scales_host.size() * 2),
          leading_codes(unaligned ? 1 : 0), leading_scales(unaligned ? 1 : 0) {
        // Nonnegative finite FP16 scales covering zero, subnormals, and normal magnitudes.
        constexpr std::uint16_t kSampleScales[]{
            0x0000, 0x0001, 0x02a5, 0x0400, 0x2c00, 0x3555, 0x3c00, 0x4200, 0x47ff, 0x5123};
        for (std::uint32_t r = 0; r < count; ++r) {
            auto* c = codes_host.data() + leading_codes + std::size_t(r) * code_bytes;
            auto* s = scales_host.data() + leading_scales + std::size_t(r) * scale_count;
            for (int g = 0; g < scale_count; ++g) {
                const auto scale = kSampleScales[(r + g + number) % 10];
                s[g]             = scale;
                for (int b = 0; b < 8; ++b) {
                    // Zero scale requires zero-point codes (8) per decode_u4z8_row contract.
                    c[g * 8 + b] =
                        scale == 0 ? 0x88
                                   : static_cast<std::uint8_t>((r * 37 + g * 19 + b * 11 + number) &
                                                               255);
                }
            }
        }
        codes_dev.copy_from_host(codes_host.data(), codes_host.size());
        scales_dev.copy_from_host(scales_host.data(), scales_host.size() * 2);
    }

    ops::U4z8EmbeddingShard view() const {
        return {codes_dev.span().subspan(leading_codes),
                scales_dev.span().subspan(leading_scales * 2), first, rows};
    }

    std::vector<std::uint16_t> decode_row_oracle(std::uint32_t row) const {
        const auto r = row - first;
        std::vector<std::byte> packed(code_bytes + scale_count * 2);
        std::memcpy(packed.data(), codes_host.data() + leading_codes + std::size_t(r) * code_bytes,
                    code_bytes);
        std::memcpy(packed.data() + code_bytes,
                    scales_host.data() + leading_scales + std::size_t(r) * scale_count,
                    scale_count * 2);
        std::vector<std::uint16_t> out(width);
        decode_u4z8_row(packed, out);
        return out;
    }

    int preserved() const {
        return verify_exact("u4z8 codes",
                            from_device<std::uint8_t>(codes_dev.data(), codes_host.size()),
                            codes_host) +
               verify_exact("u4z8 scales",
                            from_device<std::uint16_t>(scales_dev.data(), scales_host.size()),
                            scales_host) +
               codes_dev.verify_guards("u4z8 codes") + scales_dev.verify_guards("u4z8 scales");
    }
};

struct Fixture {
    int width, features, t, b, stride, tail_stride, slots, eos = 7;
    std::vector<int> ids, tail, valid, selected;
    GuardedDeviceBuffer d_ids, d_tail, d_valid, d_selected, output;
    Tensor input, counts, result;
    ops::NgramTokenTailView before;
    ops::NgramHashParameters hash;
    std::vector<std::unique_ptr<Shard>> table;

    Fixture(int tokens, int batch, bool padded, bool wide = false, int w = 160)
        : width(w), features(w * 16), t(tokens), b(batch), stride(t + (padded ? 3 : 0)),
          tail_stride(padded ? 5 : 2), slots(b + 2), ids(stride * b), tail(tail_stride * slots),
          valid(b), selected(b), d_ids(ids.size() * 4), d_tail(tail.size() * 4), d_valid(b * 4),
          d_selected(b * 8), output(std::size_t(features) * t * b * 2),
          input(d_ids.span(), DType::I32, {t, b}), counts(d_valid.span(), DType::I32, {b}),
          result(output.span(), DType::BF16, {features, t, b}),
          before{{{d_tail.span(), Tensor(d_selected.span(), DType::I64, {b})},
                  {{{0, 8, 4}, DType::I32, {2, 1, 1, 1}}, 1, 8}}} {
        input.nb[1]      = stride * 4;
        hash.multipliers = {0xd6e8feb86659fd93ULL, 0xa5a3564e27f8862bULL, 0x9e3779b97f4a7c15ULL};
        if (wide) {
            hash.multipliers = {UINT64_MAX, 1ULL << 63, 3};
            constexpr std::uint32_t moduli[]{1,     2,     UINT32_MAX, 1U << 31,
                                             65535, 65536, 65537,      1234567};
            for (int h = 0; h < 16; ++h) {
                hash.vocab_sizes[h] = moduli[h % 8];
                hash.offsets[h]     = h % 8 == 2 ? 1 : 0;
            }
            std::set<std::uint32_t> needed;
            for (int phase = 0; phase < 2; ++phase) {
                reset(phase, true);
                for (int col = 0; col < t; ++col)
                    for (int h = 0; h < 16; ++h) needed.insert(hash_for(h, col, 0));
            }
            int number = 0;
            for (auto row : needed)
                table.push_back(std::make_unique<Shard>(row, 1, number++, padded, width));
        } else {
            for (int h = 0; h < 16; ++h) {
                hash.vocab_sizes[h] = 701 - h * 2;
                hash.offsets[h]     = h * 744;
            }
            for (int i = 0; i < 128; ++i)
                table.push_back(std::make_unique<Shard>(i * 93, 93, i, padded, width));
        }
        reset(0, wide);
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }

    void reset(int phase, bool wide = false) {
        std::fill(ids.begin(), ids.end(), -777);
        std::fill(tail.begin(), tail.end(), -999);
        for (int s = 0; s < slots; ++s) {
            tail[s * tail_stride]     = (s * 13 + phase) % 251;
            tail[s * tail_stride + 1] = s % 2 ? eos : 19;
        }
        for (int row = 0; row < b; ++row) {
            valid[row]    = row == 0 && b > 1 && phase == 0 ? 0 : std::max(1, t - row % t);
            selected[row] = valid[row] ? (b - row + phase) % slots : -1;
            for (int col = 0; col < valid[row]; ++col)
                ids[row * stride + col] =
                    col % 4 == 1 ? eos : (col * 97 + row * 17 + phase * 33) % 251;
        }
        if (wide) {
            valid[0]    = t;
            selected[0] = 0;
            tail[0]     = phase ? INT32_MAX : 0;
            tail[1]     = phase ? 1 : 0;
            const int values[2][3]{{1, 0, INT32_MAX}, {INT32_MAX, 7, 1}};
            std::copy_n(values[phase], t, ids.begin());
        }
        d_ids.copy_from_host(ids.data(), ids.size() * 4);
        d_tail.copy_from_host(tail.data(), tail.size() * 4);
        d_valid.copy_from_host(valid.data(), valid.size() * 4);
        const auto offsets = selected_offsets();
        d_selected.copy_from_host(offsets.data(), offsets.size() * 8);
        CUDA_CHECK(cudaMemset(output.data(), 0xa5, output.bytes()));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }

    std::vector<std::int64_t> selected_offsets() const {
        std::vector<std::int64_t> offsets;
        for (int index : selected)
            offsets.push_back(index < 0 ? -1 : std::int64_t(index) * tail_stride * 4);
        return offsets;
    }

    std::uint32_t hash_for(int h, int col, int row) const {
        const int slot     = selected[row];
        const int previous = col ? ids[row * stride + col - 1] : tail[slot * tail_stride + 1];
        const int older =
            col > 1 ? ids[row * stride + col - 2] : tail[slot * tail_stride + (col == 1)];
        return row_id(hash, h, ids[row * stride + col], previous, older, eos);
    }

    std::vector<ops::Nf4EmbeddingShard> views(int partition) const {
        std::vector<ops::Nf4EmbeddingShard> out;
        for (std::size_t i = 0; i < table.size(); ++i) {
            const bool take = partition == 0 || (partition == 1 && i < table.size() / 2) ||
                              (partition == 2 && i >= table.size() / 2) ||
                              (partition == 3 && i % 2 == 0);
            if (take) out.push_back(table[i]->view());
        }
        return out;
    }

    std::vector<std::uint16_t> reference(std::span<const ops::Nf4EmbeddingShard> local) const {
        std::vector<std::uint16_t> out(std::size_t(features) * t * b);
        for (int row = 0; row < b; ++row)
            for (int col = 0; col < valid[row]; ++col)
                for (int h = 0; h < 16; ++h) {
                    const auto index   = hash_for(h, col, row);
                    const Shard* owner = nullptr;
                    for (const auto& shard : local)
                        if (std::uint64_t(index) >= shard.row_begin &&
                            std::uint64_t(index) < std::uint64_t(shard.row_begin) + shard.rows) {
                            for (const auto& candidate : table)
                                if (candidate->first == shard.row_begin) owner = candidate.get();
                            break;
                        }
                    if (owner)
                        for (int c = 0; c < width; ++c)
                            out[(std::size_t(row) * t + col) * features + h * width + c] =
                                owner->at(index, c);
                }
        return out;
    }

    int verify(std::span<const ops::Nf4EmbeddingShard> local) const {
        int failures = verify_exact(
            "ngram embedding",
            from_device<std::uint16_t>(output.data(), std::size_t(features) * t * b),
            reference(local));
        failures += output.verify_guards("embedding") + d_ids.verify_guards("IDs") +
                    d_tail.verify_guards("tail") + d_valid.verify_guards("counts") +
                    d_selected.verify_guards("slots");
        failures += verify_exact("IDs preserved", from_device<int>(d_ids.data(), ids.size()), ids);
        failures +=
            verify_exact("tail preserved", from_device<int>(d_tail.data(), tail.size()), tail);
        failures +=
            verify_exact("counts preserved", from_device<int>(d_valid.data(), valid.size()), valid);
        failures += verify_exact("slots preserved",
                                 from_device<std::int64_t>(d_selected.data(), selected.size()),
                                 selected_offsets());
        for (const auto& shard : table) failures += shard->preserved();
        return failures;
    }

    void launch(std::span<const ops::Nf4EmbeddingShard> local, CudaExecutionView execution) {
        ops::ngram_embedding_lookup(input, counts, before, hash, eos, local, result, execution);
    }
};

struct U4z8Fixture {
    int width, features, t, b, stride, tail_stride, slots, eos = 7;
    std::vector<int> ids, tail, valid, selected;
    GuardedDeviceBuffer d_ids, d_tail, d_valid, d_selected, output;
    Tensor input, counts, result;
    ops::NgramTokenTailView before;
    ops::NgramHashParameters hash;
    std::vector<std::unique_ptr<U4z8Shard>> table;

    U4z8Fixture(int tokens, int batch, bool padded, int w = 128)
        : width(w), features(w * 16), t(tokens), b(batch), stride(t + (padded ? 3 : 0)),
          tail_stride(padded ? 5 : 2), slots(b + 2), ids(stride * b), tail(tail_stride * slots),
          valid(b), selected(b), d_ids(ids.size() * 4), d_tail(tail.size() * 4), d_valid(b * 4),
          d_selected(b * 8), output(std::size_t(features) * t * b * 2),
          input(d_ids.span(), DType::I32, {t, b}), counts(d_valid.span(), DType::I32, {b}),
          result(output.span(), DType::BF16, {features, t, b}),
          before{{{d_tail.span(), Tensor(d_selected.span(), DType::I64, {b})},
                  {{{0, 8, 4}, DType::I32, {2, 1, 1, 1}}, 1, 8}}} {
        input.nb[1]      = stride * 4;
        hash.multipliers = {0xd6e8feb86659fd93ULL, 0xa5a3564e27f8862bULL, 0x9e3779b97f4a7c15ULL};
        for (int h = 0; h < 16; ++h) {
            hash.vocab_sizes[h] = 701 - h * 2;
            hash.offsets[h]     = h * 744;
        }
        for (int i = 0; i < 128; ++i)
            table.push_back(std::make_unique<U4z8Shard>(i * 93, 93, i, padded, width));
        reset(0);
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }

    void reset(int phase) {
        std::fill(ids.begin(), ids.end(), -777);
        std::fill(tail.begin(), tail.end(), -999);
        for (int s = 0; s < slots; ++s) {
            tail[s * tail_stride]     = (s * 13 + phase) % 251;
            tail[s * tail_stride + 1] = s % 2 ? eos : 19;
        }
        for (int row = 0; row < b; ++row) {
            valid[row]    = row == 0 && b > 1 && phase == 0 ? 0 : std::max(1, t - row % t);
            selected[row] = valid[row] ? (b - row + phase) % slots : -1;
            for (int col = 0; col < valid[row]; ++col)
                ids[row * stride + col] =
                    col % 4 == 1 ? eos : (col * 97 + row * 17 + phase * 33) % 251;
        }
        d_ids.copy_from_host(ids.data(), ids.size() * 4);
        d_tail.copy_from_host(tail.data(), tail.size() * 4);
        d_valid.copy_from_host(valid.data(), valid.size() * 4);
        const auto offsets = selected_offsets();
        d_selected.copy_from_host(offsets.data(), offsets.size() * 8);
        CUDA_CHECK(cudaMemset(output.data(), 0xa5, output.bytes()));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }

    std::vector<std::int64_t> selected_offsets() const {
        std::vector<std::int64_t> offsets;
        for (int index : selected)
            offsets.push_back(index < 0 ? -1 : std::int64_t(index) * tail_stride * 4);
        return offsets;
    }

    std::uint32_t hash_for(int h, int col, int row) const {
        const int slot     = selected[row];
        const int previous = col ? ids[row * stride + col - 1] : tail[slot * tail_stride + 1];
        const int older =
            col > 1 ? ids[row * stride + col - 2] : tail[slot * tail_stride + (col == 1)];
        return row_id(hash, h, ids[row * stride + col], previous, older, eos);
    }

    std::vector<ops::U4z8EmbeddingShard> views(int partition) const {
        std::vector<ops::U4z8EmbeddingShard> out;
        for (std::size_t i = 0; i < table.size(); ++i) {
            const bool take = partition == 0 || (partition == 1 && i < table.size() / 2) ||
                              (partition == 2 && i >= table.size() / 2) ||
                              (partition == 3 && i % 2 == 0);
            if (take) out.push_back(table[i]->view());
        }
        return out;
    }

    std::vector<std::uint16_t> reference(std::span<const ops::U4z8EmbeddingShard> local) const {
        std::vector<std::uint16_t> out(std::size_t(features) * t * b);
        for (int row = 0; row < b; ++row)
            for (int col = 0; col < valid[row]; ++col)
                for (int h = 0; h < 16; ++h) {
                    const auto index       = hash_for(h, col, row);
                    const U4z8Shard* owner = nullptr;
                    for (const auto& shard : local)
                        if (std::uint64_t(index) >= shard.row_begin &&
                            std::uint64_t(index) < std::uint64_t(shard.row_begin) + shard.rows) {
                            for (const auto& candidate : table)
                                if (candidate->first == shard.row_begin) owner = candidate.get();
                            break;
                        }
                    if (owner) {
                        const auto decoded = owner->decode_row_oracle(index);
                        std::copy_n(decoded.begin(), width,
                                    out.begin() + (std::size_t(row) * t + col) * features +
                                        h * width);
                    }
                }
        return out;
    }

    int verify(std::span<const ops::U4z8EmbeddingShard> local) const {
        int failures = verify_exact(
            "u4z8 ngram embedding",
            from_device<std::uint16_t>(output.data(), std::size_t(features) * t * b),
            reference(local));
        failures += output.verify_guards("u4z8 embedding") + d_ids.verify_guards("u4z8 IDs") +
                    d_tail.verify_guards("u4z8 tail") + d_valid.verify_guards("u4z8 counts") +
                    d_selected.verify_guards("u4z8 slots");
        for (const auto& shard : table) failures += shard->preserved();
        return failures;
    }

    void launch(std::span<const ops::U4z8EmbeddingShard> local, CudaExecutionView execution) {
        ops::ngram_embedding_lookup(input, counts, before, hash, eos, local, result, execution);
    }
};

int run(int tokens, int batch, int partition, bool padded, bool wide = false, int width = 160) {
    Fixture f(tokens, batch, padded, wide, width);
    auto& device     = cuda_environment().context;
    const auto local = f.views(partition);
    DecodeGraphDefinition definition;
    definition.capture(device.stream(), [&] { f.launch(local, device.execution_view()); });
    DecodeGraphExecutable graph;
    graph.instantiate(definition);
    int failures = 0;
    for (int phase = 0; phase < 2; ++phase) {
        f.reset(phase, wide);
        graph.launch(device.stream());
        device.synchronize();
        failures += f.verify(local);
    }
    return failures;
}

int run_u4z8(int tokens, int batch, int partition, bool padded, int width) {
    U4z8Fixture f(tokens, batch, padded, width);
    auto& device     = cuda_environment().context;
    const auto local = f.views(partition);
    DecodeGraphDefinition definition;
    definition.capture(device.stream(), [&] { f.launch(local, device.execution_view()); });
    DecodeGraphExecutable graph;
    graph.instantiate(definition);
    int failures = 0;
    for (int phase = 0; phase < 2; ++phase) {
        f.reset(phase);
        graph.launch(device.stream());
        device.synchronize();
        failures += f.verify(local);
    }
    return failures;
}

int ragged_lookup(std::vector<int> lengths, bool graph, bool permuted_ids = false,
                  int width = 160) {
    const int features = width * 16;
    RaggedFixture ragged(std::move(lengths));
    const int n = ragged.tokens(), rows = ragged.segments();
    Fixture f(*std::max_element(ragged.lengths.begin(), ragged.lengths.end()), rows, true, false,
              width);
    const auto local = f.views(3);
    GuardedDeviceBuffer ids(n * sizeof(int));
    GuardedDeviceBuffer output(std::size_t(features) * n * 2ULL);
    const auto input = permuted_ids ? Tensor(ids.span(), DType::I32, {1, n}).permute({1, 0, 2, 3})
                                    : Tensor(ids.span(), DType::I32, {n});
    Tensor result(output.span(), DType::BF16, {features, n});
    auto& device      = cuda_environment().context;
    const auto launch = [&] {
        ops::ngram_embedding_lookup(input, ragged.view, f.before, f.hash, f.eos, local, result,
                                    device.execution_view());
    };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable executable;
    int failures = 0;
    for (int phase = 0; phase < (graph ? 2 : 1); ++phase) {
        if (phase) ple::rotate_replay_partition(ragged);
        f.reset(phase);
        f.valid = ragged.lengths;
        for (int s = 0; s < rows; ++s) {
            // Permute the record order and share the first source with the final segment.
            f.selected[s] = (rows - 1 - s + phase) % f.slots;
            for (int t = 0; t < f.valid[s]; ++t)
                f.ids[s * f.stride + t] = t % 4 == (s + phase) % 2
                                              ? f.eos
                                              : INT32_MAX - ((t * 97 + s * 31 + phase) % 1009);
        }
        f.selected.back()     = f.selected.front();
        const auto offsets    = f.selected_offsets();
        const auto packed_ids = ragged.pack(f.ids, f.stride, 1);
        f.d_selected.copy_from_host(offsets.data(), offsets.size() * sizeof(std::int64_t));
        ids.copy_from_host(packed_ids.data(), packed_ids.size() * sizeof(int));
        CUDA_CHECK(cudaMemset(output.data(), 0xa5, output.bytes()));
        cuda_synchronize();
        if (graph && phase == 0) {
            definition.capture(device.stream(), launch);
            executable.instantiate(definition);
        }
        if (graph)
            executable.launch(device.stream());
        else
            launch();
        device.synchronize();
        const auto expected = ragged.pack(f.reference(local), f.t, features);
        failures += verify_exact(
            "ragged lookup", from_device<std::uint16_t>(output.data(), expected.size()), expected);
        bool hit = false, miss = false;
        for (std::size_t i = 0; i < expected.size(); i += width) {
            hit |= expected[i] == 0x8000;
            miss |= expected[i] == 0;
        }
        failures += !hit + !miss;
        failures += verify_exact("ragged lookup IDs", from_device<int>(ids.data(), n), packed_ids);
        failures += verify_exact("ragged lookup tails",
                                 from_device<int>(f.d_tail.data(), f.tail.size()), f.tail);
        failures += verify_exact("ragged lookup tail offsets",
                                 from_device<std::int64_t>(f.d_selected.data(), rows), offsets);
    }
    for (const auto& shard : f.table) failures += shard->preserved();
    return failures + output.verify_guards("ragged lookup") + ids.verify_guards("ragged IDs") +
           f.d_tail.verify_guards("token tails") + f.d_selected.verify_guards("tail offsets");
}

int ragged_u4z8_lookup(std::vector<int> lengths, bool graph, int width) {
    const int features = width * 16;
    RaggedFixture ragged(std::move(lengths));
    const int n = ragged.tokens(), rows = ragged.segments();
    U4z8Fixture f(*std::max_element(ragged.lengths.begin(), ragged.lengths.end()), rows, true,
                  width);
    const auto local = f.views(3);
    GuardedDeviceBuffer ids(n * sizeof(int));
    GuardedDeviceBuffer output(std::size_t(features) * n * 2ULL);
    const auto input  = Tensor(ids.span(), DType::I32, {n});
    Tensor result(output.span(), DType::BF16, {features, n});
    auto& device      = cuda_environment().context;
    const auto launch = [&] {
        ops::ngram_embedding_lookup(input, ragged.view, f.before, f.hash, f.eos, local, result,
                                    device.execution_view());
    };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable executable;
    int failures = 0;
    for (int phase = 0; phase < (graph ? 2 : 1); ++phase) {
        if (phase) ple::rotate_replay_partition(ragged);
        f.reset(phase);
        f.valid = ragged.lengths;
        for (int s = 0; s < rows; ++s) {
            f.selected[s] = (rows - 1 - s + phase) % f.slots;
            for (int t = 0; t < f.valid[s]; ++t)
                f.ids[s * f.stride + t] = t % 4 == (s + phase) % 2
                                              ? f.eos
                                              : INT32_MAX - ((t * 97 + s * 31 + phase) % 1009);
        }
        f.selected.back()     = f.selected.front();
        const auto offsets    = f.selected_offsets();
        const auto packed_ids = ragged.pack(f.ids, f.stride, 1);
        f.d_selected.copy_from_host(offsets.data(), offsets.size() * sizeof(std::int64_t));
        ids.copy_from_host(packed_ids.data(), packed_ids.size() * sizeof(int));
        CUDA_CHECK(cudaMemset(output.data(), 0xa5, output.bytes()));
        cuda_synchronize();
        if (graph && phase == 0) {
            definition.capture(device.stream(), launch);
            executable.instantiate(definition);
        }
        if (graph)
            executable.launch(device.stream());
        else
            launch();
        device.synchronize();
        const auto expected = ragged.pack(f.reference(local), f.t, features);
        failures += verify_exact("ragged u4z8 lookup",
                                 from_device<std::uint16_t>(output.data(), expected.size()),
                                 expected);
    }
    for (const auto& shard : f.table) failures += shard->preserved();
    return failures + output.verify_guards("ragged u4z8 lookup") + ids.verify_guards("u4z8 IDs");
}

int combine(int width = 160) {
    Fixture f(6, 4, true, false, width);
    auto& device     = cuda_environment().context;
    const auto first = f.views(1), second = f.views(2);
    f.launch(first, device.execution_view());
    device.synchronize();
    auto a = from_device<std::uint16_t>(f.output.data(), std::size_t(f.features) * f.t * f.b);
    f.launch(second, device.execution_view());
    device.synchronize();
    auto b              = from_device<std::uint16_t>(f.output.data(), a.size());
    const auto expected = f.reference(f.views(0));
    int failures = 0, signed_zeros = 0;
    for (std::size_t i = 0; i < a.size(); i += 2) {
        const auto pack = [i](const auto& words) {
            return std::uint32_t(words[i]) | (std::uint32_t(words[i + 1]) << 16);
        };
        failures += pack(a) + pack(b) != pack(expected);
        signed_zeros += expected[i] == 0x8000;
    }
    return failures + (signed_zeros == 0);
}

int invalid() {
    Fixture f(1, 1, false);
    auto local         = f.views(0);
    const auto cuda    = cuda_environment().context.execution_view();
    const auto rejects = [&](auto change) {
        auto copy = local;
        change(copy);
        try {
            f.launch(copy, cuda);
        } catch (const std::invalid_argument&) { return 0; }
        return 1;
    };
    int failures = rejects([](auto& views) { views[1].row_begin = 1; }) +
                   rejects([](auto& views) { views[0].pages.bytes = 4096; }) +
                   rejects([](auto& views) { views[0].decode.ne[0] = 8; });
    // Unsupported embedding width (1024).
    Tensor bad_out = f.result;
    bad_out.ne[0]  = 1024;
    try {
        ops::ngram_embedding_lookup(f.input, f.counts, f.before, f.hash, f.eos, local, bad_out,
                                    cuda);
        ++failures;
    } catch (const std::invalid_argument&) {}

    // U4Z8 contract validation (truncated codes, truncated scales, unaligned scales, overlap).
    U4z8Fixture uf(1, 1, false, 128);
    auto uviews        = uf.views(0);
    const auto ureject = [&](auto change) {
        auto copy = uviews;
        change(copy);
        try {
            uf.launch(copy, cuda);
        } catch (const std::invalid_argument&) { return 0; }
        return 1;
    };
    failures += ureject([](auto& views) { views[0].codes.bytes -= 1; });
    failures += ureject([](auto& views) { views[0].scales.bytes -= 2; });
    failures += ureject([](auto& views) {
        views[0].scales.data = static_cast<const std::byte*>(views[0].scales.data) + 1;
    });
    failures += ureject([&](auto& views) { views[0].codes.data = uf.result.data; });
    return failures;
}

int invalid_ragged() {
    const RaggedFixture ragged({1, 1});
    Fixture f(1, 2, false);
    f.reset(1);
    const auto input   = f.input.view({2});
    auto result        = f.result.view({2560, 2});
    const auto cuda    = cuda_environment().context.execution_view();
    auto local         = f.views(0);
    const auto rejects = [&](int eos, auto before, const auto& hash) {
        try {
            ops::ngram_embedding_lookup(input, ragged.view, before, hash, eos, local, result, cuda);
        } catch (const std::invalid_argument&) { return 0; }
        cuda_synchronize();
        return 1;
    };
    int failures                  = rejects(-1, f.before, f.hash);
    auto before                   = f.before;
    before.token_ids.field.layers = 2;
    failures += rejects(f.eos, before, f.hash);
    auto hash               = f.hash;
    hash.vocab_sizes.back() = 0;
    failures += rejects(f.eos, f.before, hash);
    local.back().decode.data = result.data;
    return failures + rejects(f.eos, f.before, f.hash);
}
int gather_scatter_rows_72_roundtrip() {
    auto exec = cuda_environment().context.execution_view();
    Fixture f(4, 2, false, false, 128);
    auto local = f.views(0);

    // Select a diverse set of rows spanning page boundaries (56 rows/page) + hashed lookup rows.
    std::vector<std::pair<std::size_t, std::uint32_t>> targets;
    std::set<std::uint64_t> seen_global;
    const auto add_target = [&](std::size_t shard_idx, std::uint32_t local_row) {
        const auto& s = *f.table[shard_idx];
        if (local_row >= s.rows) return;
        const std::uint64_t g = std::uint64_t(s.first) + local_row;
        if (seen_global.insert(g).second) targets.emplace_back(shard_idx, local_row);
    };
    for (std::size_t si = 0; si < f.table.size(); ++si) {
        for (std::uint32_t r : {0U, 1U, 55U, 56U, 57U, 111U, 112U}) add_target(si, r);
    }
    for (int h = 0; h < 16; ++h) {
        const std::uint32_t g = f.hash_for(h, 0, 0);
        for (std::size_t si = 0; si < f.table.size(); ++si) {
            const auto& s = *f.table[si];
            if (g >= s.first && g - s.first < s.rows) {
                add_target(si, g - s.first);
                break;
            }
        }
    }

    const std::size_t n = targets.size();
    std::vector<std::uint64_t> ptrs(n);
    std::vector<std::uint8_t> expected_orig(n * 72);
    std::vector<std::uint8_t> patched_rows(n * 72);
    for (std::size_t i = 0; i < n; ++i) {
        const auto [si, r] = targets[i];
        const auto& s      = *f.table[si];
        const std::uint64_t off =
            std::uint64_t(r / 56U) * 4096ULL + std::uint64_t(r % 56U) * 72ULL;
        ptrs[i] = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(
            static_cast<const std::byte*>(s.pages.data()) + s.leading + off));
        std::memcpy(expected_orig.data() + i * 72, s.bytes.data() + s.leading + off, 72);
        for (int b = 0; b < 64; ++b)
            patched_rows[i * 72 + b] = static_cast<std::uint8_t>((i * 41 + b * 17 + 9) & 0xffU);
        for (int g = 0; g < 8; ++g)
            patched_rows[i * 72 + 64 + g] = static_cast<std::uint8_t>((i * 13 + g * 19 + 5) % 127);
    }

    // Capture a CUDA Graph of ngram_embedding_lookup BEFORE patching to verify graph-invariance.
    DecodeGraphDefinition graph_def;
    DecodeGraphExecutable graph_exec;
    graph_def.capture(exec.stream(), [&] { f.launch(local, exec); });
    graph_exec.instantiate(graph_def);
    graph_exec.launch(exec.stream());
    cuda_synchronize(exec.stream());
    const auto before_emb =
        from_device<std::uint16_t>(f.output.data(), std::size_t(f.features) * f.t * f.b);

    int failures = verify_exact("pre-patch graph lookup", before_emb, f.reference(local));

    GuardedDeviceBuffer d_ptrs(n * sizeof(std::uint64_t));
    GuardedDeviceBuffer d_rows(n * 72);
    d_ptrs.copy_from_host(ptrs.data(), n * sizeof(std::uint64_t));

    // 1. Gather original rows and verify byte-exact match against host shard pages.
    ops::ple_gather_rows_72(d_ptrs.span(), d_rows.span(), static_cast<std::uint32_t>(n), exec);
    cuda_synchronize(exec.stream());
    const auto gathered = from_device<std::uint8_t>(d_rows.data(), n * 72);
    failures += verify_exact("ple_gather_rows_72", gathered, expected_orig);

    // 2. Scatter patched rows, update host oracle mirror, and replay the SAME CUDA Graph!
    d_rows.copy_from_host(patched_rows.data(), n * 72);
    ops::ple_scatter_rows_72(d_ptrs.span(), d_rows.span(), static_cast<std::uint32_t>(n), exec);
    graph_exec.launch(exec.stream());
    cuda_synchronize(exec.stream());
    for (std::size_t i = 0; i < n; ++i) {
        const auto [si, r] = targets[i];
        auto& s            = *f.table[si];
        const std::uint64_t off =
            std::uint64_t(r / 56U) * 4096ULL + std::uint64_t(r % 56U) * 72ULL;
        std::memcpy(s.bytes.data() + s.leading + off, patched_rows.data() + i * 72, 72);
    }
    const auto patched_emb =
        from_device<std::uint16_t>(f.output.data(), std::size_t(f.features) * f.t * f.b);
    failures += verify_exact("post-patch graph lookup", patched_emb, f.reference(local));
    for (const auto& shard : f.table) failures += shard->preserved();

    // 3. Scatter gathered originals back and verify bit-exact restoration via graph replay.
    d_rows.copy_from_host(gathered.data(), n * 72);
    ops::ple_scatter_rows_72(d_ptrs.span(), d_rows.span(), static_cast<std::uint32_t>(n), exec);
    graph_exec.launch(exec.stream());
    cuda_synchronize(exec.stream());
    for (std::size_t i = 0; i < n; ++i) {
        const auto [si, r] = targets[i];
        auto& s            = *f.table[si];
        const std::uint64_t off =
            std::uint64_t(r / 56U) * 4096ULL + std::uint64_t(r % 56U) * 72ULL;
        std::memcpy(s.bytes.data() + s.leading + off, expected_orig.data() + i * 72, 72);
    }
    const auto restored_emb =
        from_device<std::uint16_t>(f.output.data(), std::size_t(f.features) * f.t * f.b);
    failures += verify_exact("post-revert graph lookup", restored_emb, before_emb);
    for (const auto& shard : f.table) failures += shard->preserved();
    failures += d_ptrs.verify_guards("d_ptrs") + d_rows.verify_guards("d_rows");
    return failures;
}

} // namespace

void add_ple_lookup_cases(ninfer::test::OpSuite& suite) {
    for (auto [t, b] :
         {std::pair{1, 1}, {1, 8}, {6, 4}, {7, 1}, {8, 1}, {9, 1}, {17, 8}, {128, 1}, {4096, 1}})
        for (int partition : {0, 1, 3, 4})
            suite.add("ngram_embedding_lookup/t" + std::to_string(t) + "/b" + std::to_string(b) +
                          "/partition" + std::to_string(partition),
                      [=] { return run(t, b, partition, t % 2); },
                      {{"format", "nf4"}, {"execution", "graph"}});
    suite.add("ngram_embedding_lookup/t3/b17", [] { return run(3, 17, 3, true); },
              {{"format", "nf4"}, {"execution", "graph"}, {"suite", "concurrency"}});
    suite.add("ngram_embedding_lookup/wide_hash", [] { return run(3, 1, 0, true, true); },
              {{"format", "nf4"}, {"execution", "graph"}});
    suite.add("ngram_embedding_lookup/ragged/single", [] { return ragged_lookup({9}, false); });
    suite.add("ngram_embedding_lookup/ragged/permuted_ids",
              [] { return ragged_lookup({1, 1}, false, true); });
    suite.add("ngram_embedding_lookup/ragged/small", [] { return ragged_lookup({1, 2, 4}, true); },
              {{"execution", "graph"}});
    suite.add("ngram_embedding_lookup/ragged/varied",
              [] { return ragged_lookup({1, 2, 3, 17, 65}, true); }, {{"execution", "graph"}});
    suite.add("ngram_embedding_lookup/ragged/short_last",
              [] { return ragged_lookup({4095, 1}, false); });
    suite.add("ngram_embedding_lookup/ragged/short_first",
              [] { return ragged_lookup({1, 4095}, false); });
    suite.add("ngram_embedding_lookup/combine_words", [] { return combine(160); },
              {{"format", "nf4"}});

    // Qwen4-35B-A3B width=128 (H=2048) NF4 RowPagedG16_4K (56 rows/page, 72 B/row) coverage.
    for (auto [t, b] : {std::pair{1, 1}, {1, 8}, {6, 4}, {9, 1}, {128, 1}})
        for (int partition : {0, 1, 3})
            suite.add("ngram_embedding_lookup/w128/nf4/t" + std::to_string(t) + "/b" +
                          std::to_string(b) + "/partition" + std::to_string(partition),
                      [=] { return run(t, b, partition, t % 2, false, 128); },
                      {{"format", "nf4"}, {"width", "128"}, {"execution", "graph"}});
    suite.add("ngram_embedding_lookup/w128/nf4/wide_hash",
              [] { return run(3, 1, 0, true, true, 128); },
              {{"format", "nf4"}, {"width", "128"}, {"execution", "graph"}});
    suite.add("ngram_embedding_lookup/w128/nf4/ragged",
              [] { return ragged_lookup({1, 2, 3, 17, 65}, true, false, 128); },
              {{"format", "nf4"}, {"width", "128"}, {"execution", "graph"}});
    suite.add("ngram_embedding_lookup/w128/nf4/combine_words", [] { return combine(128); },
              {{"format", "nf4"}, {"width", "128"}});
    suite.add("ngram_embedding_lookup/w128/nf4/gather_scatter_rows_72",
              gather_scatter_rows_72_roundtrip,
              {{"format", "nf4"}, {"width", "128"}, {"execution", "graph"}});

    // U4Z8 split-plane PackedU4G16 GPU lookup coverage for both width=128 (H=2048) & width=160.
    for (int width : {128, 160}) {
        for (auto [t, b] : {std::pair{1, 1}, {1, 8}, {6, 4}, {9, 1}, {128, 1}})
            for (int partition : {0, 3})
                suite.add("ngram_embedding_lookup/w" + std::to_string(width) + "/u4z8/t" +
                              std::to_string(t) + "/b" + std::to_string(b) + "/partition" +
                              std::to_string(partition),
                          [=] { return run_u4z8(t, b, partition, t % 2, width); },
                          {{"format", "u4z8"},
                           {"width", std::to_string(width)},
                           {"execution", "graph"}});
        suite.add("ngram_embedding_lookup/w" + std::to_string(width) + "/u4z8/ragged",
                  [=] { return ragged_u4z8_lookup({1, 2, 3, 17, 65}, true, width); },
                  {{"format", "u4z8"}, {"width", std::to_string(width)}, {"execution", "graph"}});
        suite.add("ngram_embedding_lookup/w" + std::to_string(width) + "/u4z8/ragged_single",
                  [=] { return ragged_u4z8_lookup({9}, false, width); },
                  {{"format", "u4z8"}, {"width", std::to_string(width)}});
    }

    suite.add("ngram_embedding_lookup/contract", invalid, {{"format", "nf4"}});
    suite.add("ngram_embedding_lookup/ragged/contract", invalid_ragged, {{"format", "nf4"}});
    suite.add(
        "ple_rows_72/gather_scatter_roundtrip",
        [] {
            auto& env    = cuda_environment();
            auto exec    = env.context.execution_view();
            const int n  = 168; // 3 full 4096-byte pages at 56 rows/page
            const int rb = 72;
            const int rpp = 56;
            std::vector<std::uint8_t> initial_pages(std::size_t(3) * 4096, 0xa5);
            for (int r = 0; r < n; ++r) {
                const std::size_t off = std::size_t(r / rpp) * 4096 + std::size_t(r % rpp) * rb;
                for (int b = 0; b < rb; ++b) {
                    initial_pages[off + b] = static_cast<std::uint8_t>((r * 37 + b * 13 + 7) & 0xff);
                }
            }
            GuardedDeviceBuffer d_pages(initial_pages.size());
            d_pages.copy_from_host(initial_pages.data(), initial_pages.size());

            const std::vector<int> targets{0, 1, 55, 56, 57, 111, 112, 167};
            const std::uint32_t count = static_cast<std::uint32_t>(targets.size());
            std::vector<std::uint64_t> ptrs(count);
            std::vector<std::uint8_t> expected_orig(std::size_t(count) * rb);
            std::vector<std::uint8_t> patched_rows(std::size_t(count) * rb);
            std::vector<std::uint8_t> expected_after = initial_pages;
            for (std::uint32_t i = 0; i < count; ++i) {
                const std::size_t off =
                    std::size_t(targets[i] / rpp) * 4096 + std::size_t(targets[i] % rpp) * rb;
                ptrs[i] = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(
                    static_cast<const std::uint8_t*>(d_pages.data()) + off));
                for (int b = 0; b < rb; ++b) {
                    expected_orig[std::size_t(i) * rb + b] = initial_pages[off + b];
                    const auto v = static_cast<std::uint8_t>((i * 53 + b * 19 + 3) & 0xff);
                    patched_rows[std::size_t(i) * rb + b] = v;
                    expected_after[off + b]               = v;
                }
            }

            GuardedDeviceBuffer d_ptrs(ptrs.size() * sizeof(std::uint64_t));
            GuardedDeviceBuffer d_gathered(std::size_t(count) * rb);
            GuardedDeviceBuffer d_patched(std::size_t(count) * rb);
            d_ptrs.copy_from_host(ptrs.data(), ptrs.size() * sizeof(std::uint64_t));
            d_patched.copy_from_host(patched_rows.data(), patched_rows.size());

            // 1. Gather original 72-byte rows.
            ops::ple_gather_rows_72(d_ptrs.span(), d_gathered.span(), count, exec);
            cuda_synchronize(exec.stream());
            int failures = verify_exact("ple_gather_rows_72",
                                        from_device<std::uint8_t>(d_gathered.data(),
                                                                  expected_orig.size()),
                                        expected_orig);

            // 2. Scatter patched 72-byte rows and verify exact page state (untouched rows intact).
            ops::ple_scatter_rows_72(d_ptrs.span(), d_patched.span(), count, exec);
            cuda_synchronize(exec.stream());
            failures += verify_exact("ple_scatter_rows_72 apply",
                                     from_device<std::uint8_t>(d_pages.data(),
                                                               expected_after.size()),
                                     expected_after);

            // 3. Scatter gathered snapshot back and verify bit-exact restoration.
            ops::ple_scatter_rows_72(d_ptrs.span(), d_gathered.span(), count, exec);
            cuda_synchronize(exec.stream());
            failures += verify_exact("ple_scatter_rows_72 revert",
                                     from_device<std::uint8_t>(d_pages.data(),
                                                               initial_pages.size()),
                                     initial_pages);

            // 4. Zero-count no-op & contract rejections.
            ops::ple_gather_rows_72({}, {}, 0, exec);
            ops::ple_scatter_rows_72({}, {}, 0, exec);
            bool rejected_alias = false;
            try {
                ops::ple_scatter_rows_72(d_ptrs.span(), d_ptrs.span(), 1, exec);
            } catch (const std::invalid_argument&) { rejected_alias = true; }
            if (!rejected_alias) ++failures;

            failures += d_pages.verify_guards("pages") + d_ptrs.verify_guards("ptrs") +
                        d_gathered.verify_guards("gathered") + d_patched.verify_guards("patched");
            return failures;
        },
        {{"format", "nf4"}, {"width", "128"}});

    suite.add(
        "ngram_embedding_lookup/w128/nf4/engram_overlay",
        [] {
            auto& env     = cuda_environment();
            auto exec     = env.context.execution_view();
            Fixture f(4, 4, false, false, 128);
            std::vector<ops::Nf4EmbeddingShard> shards;
            shards.reserve(f.table.size());
            for (const auto& s : f.table) shards.push_back(s->view());

            // Collect 12 distinct global rows hit by row 1 & row 2 to override in slot 3.
            std::set<std::uint32_t> target_set;
            for (int b = 1; b <= 2; ++b) {
                for (int t = 0; t < f.valid[b]; ++t) {
                    for (int h = 0; h < 16; h += 4) target_set.insert(f.hash_for(h, t, b));
                }
            }
            std::vector<std::uint32_t> target_rows(target_set.begin(), target_set.end());
            const std::uint32_t num_rows = static_cast<std::uint32_t>(target_rows.size());
            std::uint32_t cap            = 16;
            while (cap < num_rows * 4U) cap <<= 1U;
            const std::uint32_t mask = cap - 1U;

            std::vector<std::uint64_t> h_keys(cap, UINT64_MAX);
            std::vector<std::uint32_t> h_vals(cap, 0U);
            std::vector<std::uint8_t> h_nf4(std::size_t(num_rows) * 72U);
            std::map<std::uint32_t, std::uint32_t> row_to_idx;
            for (std::uint32_t i = 0; i < num_rows; ++i) {
                const std::uint64_t key = target_rows[i];
                row_to_idx[target_rows[i]] = i;
                std::uint32_t idx = ops::ple_engram_hash_slot(key, mask);
                while (h_keys[idx] != UINT64_MAX) idx = (idx + 1U) & mask;
                h_keys[idx] = key;
                h_vals[idx] = i;
                auto* dst   = h_nf4.data() + std::size_t(i) * 72U;
                for (int c = 0; c < 64; ++c)
                    dst[c] = static_cast<std::uint8_t>((i * 43 + c * 17 + 9) & 255);
                for (int g = 0; g < 8; ++g)
                    dst[64 + g] = static_cast<std::uint8_t>((i * 11 + g * 7 + 5) % 127);
            }

            GuardedDeviceBuffer d_keys(h_keys.size() * sizeof(std::uint64_t));
            GuardedDeviceBuffer d_vals(h_vals.size() * sizeof(std::uint32_t));
            GuardedDeviceBuffer d_nf4(h_nf4.size());
            d_keys.copy_from_host(h_keys.data(), d_keys.bytes());
            d_vals.copy_from_host(h_vals.data(), d_vals.bytes());
            d_nf4.copy_from_host(h_nf4.data(), d_nf4.bytes());

            std::vector<ops::PleEngramDeviceSlot> slots(ops::kMaxOverlaySlots);
            slots[3].keys     = static_cast<const std::uint64_t*>(d_keys.data());
            slots[3].val_idx  = static_cast<const std::uint32_t*>(d_vals.data());
            slots[3].nf4_rows = static_cast<const std::uint8_t*>(d_nf4.data());
            slots[3].mask     = mask;
            slots[3].num_rows = num_rows;
            GuardedDeviceBuffer d_slots(slots.size() * sizeof(ops::PleEngramDeviceSlot));
            d_slots.copy_from_host(slots.data(), d_slots.bytes());

            // Row 0: Stock (-1), Row 1: Slot 3 @ 1.0 (exact swap), Row 2: Slot 3 @ 0.5 (blend), Row 3: Slot 3 @ 0.0 (Stock)
            std::array<ops::RowOverlayBinding, 4> bindings{};
            bindings[0] = {.engram_slot = -1, .engram_scale = 0.0F};
            bindings[1] = {.engram_slot = 3, .engram_scale = 1.0F};
            bindings[2] = {.engram_slot = 3, .engram_scale = 0.5F};
            bindings[3] = {.engram_slot = 3, .engram_scale = 0.0F};
            GuardedDeviceBuffer d_bindings(bindings.size() * sizeof(ops::RowOverlayBinding));
            d_bindings.copy_from_host(bindings.data(), d_bindings.bytes());

            const ops::PleEngramOverlayView ov{
                static_cast<const ops::PleEngramDeviceSlot*>(d_slots.data()),
                static_cast<const ops::RowOverlayBinding*>(d_bindings.data())};

            ops::ngram_embedding_lookup(f.input, f.counts, f.before, f.hash, f.eos, shards,
                                        f.result, exec, &ov);
            cuda_synchronize(exec.stream());

            const auto got = from_device<std::uint16_t>(f.output.data(), f.features * f.t * f.b);
            std::vector<std::uint16_t> expected(got.size(), 0);
            for (int b = 0; b < f.b; ++b) {
                const int eslot  = bindings[b].engram_slot;
                const float esca = bindings[b].engram_scale;
                for (int t = 0; t < f.valid[b]; ++t) {
                    for (int h = 0; h < 16; ++h) {
                        const auto row = f.hash_for(h, t, b);
                        const Shard* owner = nullptr;
                        for (const auto& s : f.table) {
                            if (row >= s->first && row - s->first < s->rows) {
                                owner = s.get();
                                break;
                            }
                        }
                        if (!owner) continue;
                        const auto it       = row_to_idx.find(row);
                        const bool hit      = (eslot == 3 && esca != 0.0F && it != row_to_idx.end());
                        const std::size_t o = (std::size_t(b) * f.t + t) * f.features + h * 128;
                        for (int feat = 0; feat < 128; ++feat) {
                            const std::uint16_t base_w = owner->at(row, feat);
                            if (!hit) {
                                expected[o + feat] = base_w;
                            } else {
                                const std::uint8_t* ovp =
                                    h_nf4.data() + std::size_t(it->second) * 72U;
                                const auto packed = ovp[feat / 2];
                                const auto code   = (packed >> (4 * (feat % 2))) & 15;
                                const std::uint16_t ov_w =
                                    owner->lut[owner->leading + ovp[64 + feat / 16] * 16 + code];
                                if (esca == 1.0F) {
                                    expected[o + feat] = ov_w;
                                } else {
                                    const float bf = bf16_to_f32(base_w);
                                    const float of = bf16_to_f32(ov_w);
                                    expected[o + feat] = f32_to_bf16(std::fma(esca, of - bf, bf));
                                }
                            }
                        }
                    }
                }
            }
            int failures = verify_exact("ngram_embedding_lookup engram_overlay", got, expected);
            for (const auto& s : f.table) failures += s->preserved();
            failures += d_keys.verify_guards("keys") + d_vals.verify_guards("vals") +
                        d_nf4.verify_guards("nf4") + d_slots.verify_guards("slots") +
                        d_bindings.verify_guards("bindings") + f.output.verify_guards("output");
            return failures;
        },
        {{"format", "nf4"}, {"width", "128"}});
}
