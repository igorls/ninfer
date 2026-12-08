#include "models/qwen4_exp/ple/host/table.h"

#include "artifact/reader.h"
#include "core/transfer.h"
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

namespace {
constexpr std::size_t kDeviceShardAlign = 256;

std::size_t align_up_256(std::size_t v) {
    return (v + (kDeviceShardAlign - 1)) & ~(kDeviceShardAlign - 1);
}
} // namespace

std::size_t Table::device_backing_bytes(const LookupParameters& params) {
    if (params.shards.empty() || (params.row_elements != 128 && params.row_elements != 160))
        throw std::invalid_argument("invalid PLE Device table geometry");
    const auto format = params.shards.front().geometry.format;
    std::size_t total = 0;
    for (const auto& shard : params.shards) {
        if (shard.geometry.format != format)
            throw std::invalid_argument("Device PLE requires homogeneous shard representation");
        if (format == QType::NF4_G16_E4M3FN) {
            total = align_up_256(total);
            total = artifact::checked_add(
                total,
                artifact::checked_mul(shard.geometry.page_count, kArtifactPage, "PLE Device pages"),
                "PLE Device backing");
        } else if (format == QType::U4Z8_G16_FP16) {
            total = align_up_256(total);
            const auto code_bytes = artifact::checked_mul(
                shard.geometry.shape[0], shard.geometry.code_bytes_per_row, "PLE U4Z8 codes");
            const auto scale_bytes = artifact::checked_mul(
                shard.geometry.shape[0], shard.geometry.scale_row_bytes, "PLE U4Z8 scales");
            total = artifact::checked_add(total, align_up_256(code_bytes), "PLE U4Z8 code span");
            total = artifact::checked_add(total, scale_bytes, "PLE U4Z8 scale span");
        } else {
            throw std::invalid_argument("unsupported PLE Device shard representation");
        }
    }
    if (format == QType::NF4_G16_E4M3FN)
        total = artifact::checked_add(total, params.shards.size() * sizeof(Nf4Bf16Lut),
                                      "PLE Device LUTs");
    return total;
}

Table::Table(const LookupParameters& params, std::span<const ops::Nf4EmbeddingShard> device_shards,
             CudaExecutionView transfer)
    : row_elements_(params.row_elements), hash_(params.hash), rows_(params.rows),
      uniform_shard_rows_(0), bytes_(memory_bytes(params)) {
    if (device_shards.size() != params.shards.size())
        throw std::invalid_argument("Device NF4 PLE shard count differs from lookup parameters");
    uniform_shard_rows_ = params.shards.front().geometry.shape[0];
    constexpr std::uint64_t kChunkPages = 4096; // 16 MiB pinned staging
    PinnedHostBuffer staging(kChunkPages * kArtifactPage);
    shards_.reserve(params.shards.size());
    for (std::size_t s = 0; s < params.shards.size(); ++s) {
        const auto& shard    = params.shards[s];
        const auto& geometry = shard.geometry;
        if (geometry.format != QType::NF4_G16_E4M3FN ||
            geometry.layout != QuantLayout::RowPagedG16_4K)
            throw std::invalid_argument("expected paged NF4 PLE shard for D2H eviction");
        const auto rows = geometry.shape[0];
        if (rows != uniform_shard_rows_) uniform_shard_rows_ = 0;
        const auto rb   = params.nf4_row_bytes();
        const auto size = artifact::checked_mul(rows, rb, "PLE Host shard");
        std::unique_ptr<std::byte, Shard::Free> data(allocate_aligned(size));
        const auto lut   = make_nf4_bf16_lut(shard.divisor);
        const auto pages = geometry.page_count;
        const auto& dev  = device_shards[s];
        for (std::uint64_t first = 0; first < pages; first += kChunkPages) {
            const auto count = std::min<std::uint64_t>(kChunkPages, pages - first);
            const auto bytes = count * kArtifactPage;
            copy_bytes(staging.span().subspan(0, bytes),
                       dev.pages.subspan(first * kArtifactPage, bytes), transfer);
            const auto* src = static_cast<const std::byte*>(staging.data());
            for (std::uint64_t p = 0; p < count; ++p) {
                const auto row   = (first + p) * geometry.rows_per_page;
                const auto valid = std::min<std::uint64_t>(rows - row, geometry.rows_per_page);
                std::memcpy(data.get() + row * rb, src + p * kArtifactPage, valid * rb);
            }
        }
        shards_.push_back({std::move(data), lut, QType::NF4_G16_E4M3FN, rb, shard.row_end});
    }
}

Table::Table(const LookupParameters& params, std::span<const ops::U4z8EmbeddingShard> device_shards,
             CudaExecutionView transfer)
    : row_elements_(params.row_elements), hash_(params.hash), rows_(params.rows),
      uniform_shard_rows_(0), bytes_(memory_bytes(params)) {
    if (device_shards.size() != params.shards.size())
        throw std::invalid_argument("Device U4Z8 PLE shard count differs from lookup parameters");
    uniform_shard_rows_ = params.shards.front().geometry.shape[0];
    const auto code_bytes  = std::size_t(row_elements_) / 2;
    const auto scale_bytes = std::size_t(row_elements_) / 8;
    const auto rb          = params.u4z8_row_bytes();
    constexpr std::uint64_t kChunkRows = 65536;
    PinnedHostBuffer code_stage(kChunkRows * code_bytes);
    PinnedHostBuffer scale_stage(kChunkRows * scale_bytes);
    shards_.reserve(params.shards.size());
    for (std::size_t s = 0; s < params.shards.size(); ++s) {
        const auto& shard    = params.shards[s];
        const auto& geometry = shard.geometry;
        if (geometry.format != QType::U4Z8_G16_FP16 || geometry.layout != QuantLayout::PackedU4G16)
            throw std::invalid_argument("expected split-plane U4Z8 PLE shard for D2H eviction");
        const auto rows = geometry.shape[0];
        if (rows != uniform_shard_rows_) uniform_shard_rows_ = 0;
        const auto size = artifact::checked_mul(rows, rb, "PLE Host shard");
        std::unique_ptr<std::byte, Shard::Free> data(allocate_aligned(size));
        const auto& dev = device_shards[s];
        for (std::uint64_t first = 0; first < rows; first += kChunkRows) {
            const auto count  = std::min<std::uint64_t>(kChunkRows, rows - first);
            const auto cbytes = count * code_bytes;
            const auto sbytes = count * scale_bytes;
            copy_bytes(code_stage.span().subspan(0, cbytes),
                       dev.codes.subspan(first * code_bytes, cbytes), transfer);
            copy_bytes(scale_stage.span().subspan(0, sbytes),
                       dev.scales.subspan(first * scale_bytes, sbytes), transfer);
            const auto* csrc = static_cast<const std::byte*>(code_stage.data());
            const auto* ssrc = static_cast<const std::byte*>(scale_stage.data());
            for (std::uint64_t r = 0; r < count; ++r) {
                auto* dst = data.get() + (first + r) * rb;
                std::memcpy(dst, csrc + r * code_bytes, code_bytes);
                std::memcpy(dst + code_bytes, ssrc + r * scale_bytes, scale_bytes);
            }
        }
        shards_.push_back({std::move(data), {}, QType::U4Z8_G16_FP16, rb, shard.row_end});
    }
}

void Table::upload_to_device(
    const LookupParameters& params, DeviceContext& device, DeviceBuffer& pages_out,
    DeviceBuffer& decode_out,
    std::variant<std::vector<ops::Nf4EmbeddingShard>, std::vector<ops::U4z8EmbeddingShard>>&
        shards_out) const {
    if (shards_.size() != params.shards.size() || shards_.empty())
        throw std::invalid_argument("Host PLE table differs from lookup parameters");
    const auto format = shards_.front().format;
    for (const auto& shard : shards_)
        if (shard.format != format)
            throw std::invalid_argument("Device PLE reclaim requires homogeneous shard format");

    const auto total_with_lut = device_backing_bytes(params);
    const auto lut_bytes =
        format == QType::NF4_G16_E4M3FN ? params.shards.size() * sizeof(Nf4Bf16Lut) : 0;
    const auto pages_bytes = total_with_lut - lut_bytes;
    DeviceBuffer pages(device.device(), pages_bytes);
    DeviceBuffer decode;
    auto transfer = device.transfer_view();

    if (format == QType::NF4_G16_E4M3FN) {
        decode = DeviceBuffer(device.device(), lut_bytes);
        std::vector<ops::Nf4EmbeddingShard> out;
        out.reserve(shards_.size());
        constexpr std::uint64_t kChunkPages = 4096; // 16 MiB
        PinnedHostBuffer staging(kChunkPages * kArtifactPage);
        std::size_t cursor = 0;
        for (std::size_t s = 0; s < shards_.size(); ++s) {
            cursor               = align_up_256(cursor);
            const auto& param    = params.shards[s];
            const auto& geometry = param.geometry;
            const auto rows      = geometry.shape[0];
            const auto pages_cnt = geometry.page_count;
            const auto span_len  = pages_cnt * kArtifactPage;
            const auto rb        = shards_[s].row_bytes;
            const auto* src      = shards_[s].rows.get();
            for (std::uint64_t first = 0; first < pages_cnt; first += kChunkPages) {
                const auto count = std::min<std::uint64_t>(kChunkPages, pages_cnt - first);
                const auto bytes = count * kArtifactPage;
                auto* dst        = static_cast<std::byte*>(staging.data());
                std::memset(dst, 0, bytes);
                for (std::uint64_t p = 0; p < count; ++p) {
                    const auto row   = (first + p) * geometry.rows_per_page;
                    const auto valid = std::min<std::uint64_t>(rows - row, geometry.rows_per_page);
                    std::memcpy(dst + p * kArtifactPage, src + row * rb, valid * rb);
                }
                copy_bytes(pages.span().subspan(cursor + first * kArtifactPage, bytes),
                           staging.span().subspan(0, bytes), transfer);
            }
            const auto lut_off = s * sizeof(Nf4Bf16Lut);
            decode.copy_from_host(&shards_[s].lut, sizeof(Nf4Bf16Lut), lut_off);
            out.push_back(
                {pages.span().subspan(cursor, span_len),
                 Tensor(decode.span().subspan(lut_off, sizeof(Nf4Bf16Lut)), DType::BF16, {16, 128}),
                 static_cast<std::uint32_t>(param.row_end - rows),
                 static_cast<std::uint32_t>(rows)});
            cursor += span_len;
        }
        pages_out  = std::move(pages);
        decode_out = std::move(decode);
        shards_out = std::move(out);
        return;
    }

    if (format == QType::U4Z8_G16_FP16) {
        std::vector<ops::U4z8EmbeddingShard> out;
        out.reserve(shards_.size());
        const auto code_bytes  = std::size_t(row_elements_) / 2;
        const auto scale_bytes = std::size_t(row_elements_) / 8;
        constexpr std::uint64_t kChunkRows = 65536;
        PinnedHostBuffer code_stage(kChunkRows * code_bytes);
        PinnedHostBuffer scale_stage(kChunkRows * scale_bytes);
        std::size_t cursor = 0;
        for (std::size_t s = 0; s < shards_.size(); ++s) {
            cursor               = align_up_256(cursor);
            const auto& param    = params.shards[s];
            const auto rows      = param.geometry.shape[0];
            const auto ctotal    = rows * code_bytes;
            const auto stotal    = rows * scale_bytes;
            const auto c_offset  = cursor;
            const auto s_offset  = align_up_256(c_offset + ctotal);
            const auto rb        = shards_[s].row_bytes;
            const auto* src      = shards_[s].rows.get();
            for (std::uint64_t first = 0; first < rows; first += kChunkRows) {
                const auto count  = std::min<std::uint64_t>(kChunkRows, rows - first);
                const auto cbytes = count * code_bytes;
                const auto sbytes = count * scale_bytes;
                auto* cdst        = static_cast<std::byte*>(code_stage.data());
                auto* sdst        = static_cast<std::byte*>(scale_stage.data());
                for (std::uint64_t r = 0; r < count; ++r) {
                    const auto* row = src + (first + r) * rb;
                    std::memcpy(cdst + r * code_bytes, row, code_bytes);
                    std::memcpy(sdst + r * scale_bytes, row + code_bytes, scale_bytes);
                }
                copy_bytes(pages.span().subspan(c_offset + first * code_bytes, cbytes),
                           code_stage.span().subspan(0, cbytes), transfer);
                copy_bytes(pages.span().subspan(s_offset + first * scale_bytes, sbytes),
                           scale_stage.span().subspan(0, sbytes), transfer);
            }
            out.push_back({pages.span().subspan(c_offset, ctotal),
                           pages.span().subspan(s_offset, stotal),
                           static_cast<std::uint32_t>(param.row_end - rows),
                           static_cast<std::uint32_t>(rows)});
            cursor = s_offset + stotal;
        }
        pages_out  = std::move(pages);
        decode_out = {};
        shards_out = std::move(out);
        return;
    }
    throw std::invalid_argument("unsupported Host PLE shard representation for Device upload");
}

} // namespace ninfer::models::qwen4_exp::ple::host
