#include "models/qwen4_exp/ple/host/table.h"

#include "artifact/reader.h"
#include "core/u4z8.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <new>
#include <stdexcept>

#if defined(_WIN32)
#    include <malloc.h>
#else
#    include <sys/mman.h>
#endif

#if defined(_MSC_VER) && defined(_M_X64)
#    include <immintrin.h>
#elif defined(__x86_64__)
#    include <immintrin.h>
#endif

namespace ninfer::models::qwen4_exp::ple::host {
namespace {

constexpr std::size_t kArtifactPage   = 4096;
constexpr std::size_t kHugeAlignment  = 2U << 20;

std::size_t shard_row_bytes(const LookupParameters& params, const TableShard& shard) {
    if (shard.geometry.format == QType::NF4_G16_E4M3FN &&
        shard.geometry.layout == QuantLayout::RowPagedG16_4K)
        return params.nf4_row_bytes();
    if (shard.geometry.format == QType::U4Z8_G16_FP16 &&
        shard.geometry.layout == QuantLayout::PackedU4G16)
        return params.u4z8_row_bytes();
    throw std::invalid_argument("unsupported PLE Host shard representation");
}

std::size_t packed_bytes(const LookupParameters& params) {
    std::size_t total = 0;
    for (const auto& shard : params.shards) {
        const auto rb = shard_row_bytes(params, shard);
        total = artifact::checked_add(
            total, artifact::checked_mul(shard.geometry.shape[0], rb, "PLE Host shard rows"),
            "PLE Host rows");
    }
    return total;
}

std::byte* allocate_aligned(std::size_t size) {
    void* address = nullptr;
#if defined(_WIN32)
    address = _aligned_malloc(size, kHugeAlignment);
    if (!address) throw std::bad_alloc();
#else
    if (posix_memalign(&address, kHugeAlignment, size) != 0) throw std::bad_alloc();
    // Advisory only. The immutable backing stays pageable on kernels without THP.
    (void)madvise(address, size, MADV_HUGEPAGE);
#endif
    return static_cast<std::byte*>(address);
}

void prefetch_read(const void* ptr) noexcept {
#if (defined(_MSC_VER) && defined(_M_X64)) || defined(__x86_64__)
    _mm_prefetch(static_cast<const char*>(ptr), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 3);
#else
    (void)ptr;
#endif
}

void validate_u4z8_row(const std::uint8_t* codes, const std::uint8_t* scales,
                       std::uint32_t row_elements) {
    const std::size_t groups = row_elements / 16;
    for (std::size_t g = 0; g < groups; ++g) {
        const auto s = static_cast<std::uint16_t>(scales[2 * g]) |
                       static_cast<std::uint16_t>(std::uint16_t(scales[2 * g + 1]) << 8);
        if ((s & 0x8000U) || (s & 0x7c00U) == 0x7c00U)
            throw std::invalid_argument("U4Z8 requires nonnegative finite FP16 scales");
        if (!s) {
            for (std::size_t j = 0; j < 8; ++j)
                if (codes[g * 8 + j] != 0x88U)
                    throw std::invalid_argument("zero U4Z8 scale requires zero-point codes");
        }
    }
}

} // namespace

void Table::Shard::Free::operator()(std::byte* ptr) const noexcept {
    if (!ptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

std::size_t Table::memory_bytes(const LookupParameters& params) {
    if (params.shards.empty() || (params.row_elements != 128 && params.row_elements != 160))
        throw std::invalid_argument("invalid PLE Host table geometry");
    using artifact::checked_add;
    using artifact::checked_mul;
    return checked_add(
        packed_bytes(params),
        checked_add(sizeof(Table),
                    checked_mul(params.shards.size(), sizeof(Shard), "PLE Host LUTs"),
                    "PLE Host metadata"),
        "PLE Host table");
}

Table::Table(const artifact::Reader& reader, const LookupParameters& params)
    : row_elements_(params.row_elements), hash_(params.hash), rows_(params.rows),
      uniform_shard_rows_(0), bytes_(memory_bytes(params)) {
    uniform_shard_rows_ = params.shards.front().geometry.shape[0];
    constexpr std::size_t kNf4BlockPages = 512;
    constexpr std::uint64_t kU4ChunkRows = 8192;
    std::unique_ptr<std::byte[]> nf4_scratch;
    std::vector<std::byte> u4_code_scratch;
    std::vector<std::byte> u4_scale_scratch;

    shards_.reserve(params.shards.size());
    for (const auto& shard : params.shards) {
        const auto& tensor   = reader.directory().tensor(shard.object);
        const auto& geometry = shard.geometry;
        const auto rows      = geometry.shape[0];
        if (rows != uniform_shard_rows_) uniform_shard_rows_ = 0;
        const auto rb   = shard_row_bytes(params, shard);
        const auto size = artifact::checked_mul(rows, rb, "PLE Host shard");
        std::unique_ptr<std::byte, Shard::Free> data(allocate_aligned(size));
        try {
            if (geometry.format == QType::NF4_G16_E4M3FN) {
                if (!nf4_scratch)
                    nf4_scratch =
                        std::make_unique_for_overwrite<std::byte[]>(kNf4BlockPages * kArtifactPage);
                const auto lut          = make_nf4_bf16_lut(shard.divisor);
                const auto pages        = geometry.page_count;
                const std::size_t scales = std::size_t(row_elements_) / 16;
                for (std::uint64_t first = 0; first < pages; first += kNf4BlockPages) {
                    const auto count = std::min<std::uint64_t>(kNf4BlockPages, pages - first);
                    const auto bytes = count * kArtifactPage;
                    reader.read_into(tensor.offset + first * kArtifactPage,
                                     {nf4_scratch.get(), bytes});
                    read_bytes_ += bytes;
                    for (std::uint64_t p = 0; p < count; ++p) {
                        const auto row = (first + p) * geometry.rows_per_page;
                        const auto valid =
                            std::min<std::uint64_t>(rows - row, geometry.rows_per_page);
                        const auto* encoded = nf4_scratch.get() + p * kArtifactPage;
                        for (std::size_t r = 0; r < valid; ++r) {
                            const auto* end = encoded + (r + 1) * rb;
                            if (std::any_of(end - scales, end,
                                            [](std::byte s) { return s >= std::byte{127}; }))
                                throw std::invalid_argument("invalid NF4 scale word");
                        }
                        std::memcpy(data.get() + row * rb, encoded, valid * rb);
                    }
                }
                shards_.push_back({std::move(data), lut, QType::NF4_G16_E4M3FN, rb, shard.row_end});
            } else {
                const auto code_bytes  = std::size_t(row_elements_) / 2;
                const auto scale_bytes = std::size_t(row_elements_) / 8;
                const auto chunk       = std::min<std::uint64_t>(kU4ChunkRows, rows);
                if (u4_code_scratch.size() < chunk * code_bytes)
                    u4_code_scratch.resize(chunk * code_bytes);
                if (u4_scale_scratch.size() < chunk * scale_bytes)
                    u4_scale_scratch.resize(chunk * scale_bytes);
                for (std::uint64_t first = 0; first < rows; first += chunk) {
                    const auto count = std::min<std::uint64_t>(chunk, rows - first);
                    const auto cbytes = count * code_bytes;
                    const auto sbytes = count * scale_bytes;
                    reader.read_into(tensor.offset + first * geometry.code_bytes_per_row,
                                     {u4_code_scratch.data(), cbytes});
                    reader.read_into(tensor.offset + geometry.scale_offset +
                                         first * geometry.scale_row_bytes,
                                     {u4_scale_scratch.data(), sbytes});
                    read_bytes_ += cbytes + sbytes;
                    for (std::uint64_t r = 0; r < count; ++r) {
                        const auto* csrc = u4_code_scratch.data() + r * code_bytes;
                        const auto* ssrc = u4_scale_scratch.data() + r * scale_bytes;
                        validate_u4z8_row(reinterpret_cast<const std::uint8_t*>(csrc),
                                          reinterpret_cast<const std::uint8_t*>(ssrc),
                                          row_elements_);
                        auto* dst = data.get() + (first + r) * rb;
                        std::memcpy(dst, csrc, code_bytes);
                        std::memcpy(dst + code_bytes, ssrc, scale_bytes);
                    }
                }
                shards_.push_back({std::move(data), {}, QType::U4Z8_G16_FP16, rb, shard.row_end});
            }
        } catch (const std::exception& e) {
            throw artifact::ArtifactError(tensor.id + ": " + e.what());
        }
    }
}

Table::Row Table::locate(std::uint32_t global_row) const {
    if (global_row >= rows_) throw std::out_of_range("PLE global row exceeds table");
    const auto index =
        uniform_shard_rows_
            ? std::size_t(global_row / uniform_shard_rows_)
            : std::size_t(
                  std::upper_bound(shards_.begin(), shards_.end(), global_row,
                                   [](auto row, const Shard& shard) { return row < shard.end; }) -
                  shards_.begin());
    const auto local  = global_row - (index ? shards_[index - 1].end : 0);
    const auto& shard = shards_[index];
    return {&shard, shard.rows.get() + local * shard.row_bytes};
}

void Table::decode_located(const Row& row, std::span<std::uint16_t> output) const {
    const auto& shard = *row.shard;
    if (shard.format == QType::NF4_G16_E4M3FN) {
        decode_nf4_row_validated({row.encoded, shard.row_bytes}, shard.lut, output);
    } else {
        decode_u4z8_row({row.encoded, shard.row_bytes}, output);
    }
}

void Table::decode_row(std::uint32_t global_row, std::span<std::uint16_t> output) const {
    if (output.size() != row_elements_) throw std::invalid_argument("invalid PLE Host row width");
    decode_located(locate(global_row), output);
}

void Table::decode_rows(std::span<const RowRequest> requests,
                        std::span<std::uint16_t> output) const {
    // Issue independent cache misses for one token's heads before resolving its scales.
    std::array<Row, kHeads> batch;
    while (!requests.empty()) {
        const auto count = std::min(requests.size(), batch.size());
        for (std::size_t i = 0; i < count; ++i) {
            batch[i] = locate(requests[i].row);
            prefetch_read(batch[i].encoded);
            prefetch_read(batch[i].encoded + batch[i].shard->row_bytes - 1);
        }
        for (std::size_t i = 0; i < count; ++i)
            decode_located(
                batch[i], output.subspan(std::size_t(requests[i].destination) * row_elements_,
                                         row_elements_));
        requests = requests.subspan(count);
    }
}

} // namespace ninfer::models::qwen4_exp::ple::host
