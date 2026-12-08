#pragma once

#include "artifact/schema.h"
#include "core/weight_view.h"

#include <array>
#include <span>

namespace ninfer::artifact {
class Reader;
}

namespace ninfer::models::qwen4_exp::ple {

enum class Placement { Disk, Host, Device };

inline constexpr std::uint32_t kHeads             = 16;
inline constexpr std::uint32_t kRowElements       = 160;
inline constexpr std::uint32_t kEmbeddingElements = kHeads * kRowElements;
inline constexpr std::size_t kEmbeddingBytes      = kEmbeddingElements * sizeof(std::uint16_t);

struct HashGeometry {
    std::uint32_t ngram_size, heads_per_ngram;
};

struct HashControls {
    std::array<std::int64_t, 3> multipliers;
    std::array<std::int64_t, kHeads> vocab_sizes;
    std::array<std::int64_t, kHeads> offsets;
};

struct TableShard {
    artifact::ObjectHandle object;
    WeightGeometry geometry;
    std::uint64_t row_end;
    float divisor;
};

// Immutable lookup parameters in binding order. Representation and logical rows do not
// prescribe residency. Object handles belong to the Reader used to load these parameters.
struct LookupParameters {
    HashControls hash;
    std::vector<TableShard> shards;
    std::uint64_t rows;
    std::uint32_t row_elements = kRowElements;

    [[nodiscard]] std::uint32_t embedding_elements() const noexcept {
        return kHeads * row_elements;
    }

    [[nodiscard]] std::size_t embedding_bytes() const noexcept {
        return std::size_t(embedding_elements()) * sizeof(std::uint16_t);
    }

    [[nodiscard]] std::size_t nf4_row_bytes() const noexcept {
        return std::size_t(row_elements) / 2 + std::size_t(row_elements) / 16;
    }

    [[nodiscard]] std::size_t u4z8_row_bytes() const noexcept {
        return std::size_t(row_elements) / 2 + std::size_t(row_elements) / 8;
    }
};

// Reads controls and divisors, without materializing table rows or opening direct-I/O backing.
// Supported representations are complete NF4 paged or U4Z8 split-plane shards of width 128 or 160.
[[nodiscard]] LookupParameters load_lookup_parameters(const artifact::Reader&,
                                                      const artifact::Binding& table,
                                                      std::span<const std::byte> controls,
                                                      HashGeometry);

} // namespace ninfer::models::qwen4_exp::ple
