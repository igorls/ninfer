#pragma once

#include "models/qwen4_exp/ple/parameters.h"
#include "core/buffer.h"
#include "core/device.h"
#include "core/nf4.h"
#include "ninfer/ops/ple.h"

#include <cstdlib>
#include <memory>
#include <variant>
#include <vector>

namespace ninfer::models::qwen4_exp::ple::host {

// Minimum free Host RAM preserved for the OS/desktop when admitting Host-resident PLE.
inline constexpr std::size_t kHostReserveBytes = 8ULL << 30;

// Owns compact NF4 or U4Z8 PLE rows in ordinary Host RAM. Construction borrows the Reader
// for sequential loading. Concurrent lookup only reads the table and writes the caller's
// destination.
struct RowRequest {
    std::uint32_t destination, row;
};

class Table {
public:
    Table(const artifact::Reader&, const LookupParameters&);
    // Direct D2H construction from GPU-resident PLE shards (zero disk I/O).
    Table(const LookupParameters&, std::span<const ops::Nf4EmbeddingShard>, CudaExecutionView);
    Table(const LookupParameters&, std::span<const ops::U4z8EmbeddingShard>, CudaExecutionView);
    Table(Table&&) noexcept            = default;
    Table& operator=(Table&&) noexcept = default;
    Table(const Table&)                = delete;
    Table& operator=(const Table&)     = delete;

    // Direct H2D upload from Host RAM PLE into a freshly allocated DeviceBuffer (zero disk I/O).
    void upload_to_device(
        const LookupParameters&, DeviceContext&, DeviceBuffer& pages_out, DeviceBuffer& decode_out,
        std::variant<std::vector<ops::Nf4EmbeddingShard>, std::vector<ops::U4z8EmbeddingShard>>&
            shards_out) const;

    [[nodiscard]] static std::size_t device_backing_bytes(const LookupParameters&);

    [[nodiscard]] std::uint32_t row_elements() const noexcept { return row_elements_; }

    [[nodiscard]] std::uint32_t embedding_elements() const noexcept {
        return kHeads * row_elements_;
    }

    [[nodiscard]] std::size_t embedding_bytes() const noexcept {
        return std::size_t(embedding_elements()) * sizeof(std::uint16_t);
    }

    [[nodiscard]] const HashControls& hash() const noexcept { return hash_; }

    [[nodiscard]] std::size_t memory_bytes() const noexcept { return bytes_; }

    [[nodiscard]] std::uint64_t read_bytes() const noexcept { return read_bytes_; }

    [[nodiscard]] static std::size_t memory_bytes(const LookupParameters&);
    void decode_row(std::uint32_t global_row, std::span<std::uint16_t> output) const;

private:
    friend class RowDecoder;

    struct Shard {
        struct Free {
            void operator()(std::byte* ptr) const noexcept;
        };

        std::unique_ptr<std::byte, Free> rows;
        Nf4Bf16Lut lut;
        QType format          = QType::NF4_G16_E4M3FN;
        std::size_t row_bytes = 0;
        std::uint64_t end     = 0;
    };

    struct Row {
        const Shard* shard;
        const std::byte* encoded;
    };

    [[nodiscard]] Row locate(std::uint32_t global_row) const;
    void decode_located(const Row& row, std::span<std::uint16_t> output) const;
    void decode_rows(std::span<const RowRequest>, std::span<std::uint16_t> output) const;

    std::uint32_t row_elements_ = 0;
    HashControls hash_;
    std::vector<Shard> shards_;
    std::uint64_t rows_ = 0, uniform_shard_rows_ = 0, read_bytes_ = 0;
    std::size_t bytes_ = 0;
};

} // namespace ninfer::models::qwen4_exp::ple::host
