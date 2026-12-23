#include "core/transfer.h"
#include "core/device.h"
#include "core/sycl_interop.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer {
namespace {

enum class CopyKind { HostToDevice, DeviceToHost, DeviceToDevice };

CopyKind validate_copy(MemorySpan destination, ConstMemorySpan source, Device device,
                       bool asynchronous) {
    validate_memory(destination);
    validate_memory(source);
    if (destination.bytes != source.bytes) {
        throw std::invalid_argument("copy spans must have equal byte lengths");
    }
    for (const auto memory : {static_cast<ConstMemorySpan>(destination), source}) {
        if (memory.device != Device::cpu() && memory.device != device) {
            throw std::invalid_argument("copy memory does not belong to the execution device");
        }
        if (asynchronous && memory.device == Device::cpu() && !memory.host_pinned) {
            throw std::invalid_argument("asynchronous copy requires pinned host memory");
        }
    }
    if (source.device == Device::cpu() && destination.device == Device::cpu()) {
        throw std::invalid_argument("use CPU copy for host-to-host transfer");
    }
    if (source.device == destination.device) {
        const auto src = reinterpret_cast<std::uintptr_t>(source.data);
        const auto dst = reinterpret_cast<std::uintptr_t>(destination.data);
        if (src != dst && (src < dst ? dst - src : src - dst) < source.bytes) {
            throw std::invalid_argument("device copy spans must not partially overlap");
        }
        return CopyKind::DeviceToDevice;
    }
    return source.device == Device::cpu() ? CopyKind::HostToDevice : CopyKind::DeviceToHost;
}

void validate_host_copy(MemorySpan destination, CudaHostView source, Device device) {
    validate_memory(destination);
    validate_memory(source.host);
    if (destination.device != device || source.cuda_device != device ||
        source.host.device != Device::cpu() || !source.host.host_pinned ||
        (source.host.bytes && !source.device_address)) {
        throw std::invalid_argument("H2D copy requires a pinned/registered source for its device");
    }
}

template <std::size_t ElemBytes>
struct Copy2dD2dKernel {};

template <typename Elem>
void enqueue_copy_2d_typed(sycl::queue& q, Elem* dst, std::size_t dst_pitch_elems,
                           const Elem* src, std::size_t src_pitch_elems, std::size_t width_elems,
                           std::size_t rows) {
    constexpr std::size_t kWg      = 64;
    constexpr std::size_t kMaxRows = 65535;
    const std::size_t col_groups   = (width_elems + kWg - 1) / kWg;
    const std::size_t row_groups   = rows < kMaxRows ? rows : kMaxRows;
    q.parallel_for<Copy2dD2dKernel<sizeof(Elem)>>(
        sycl::nd_range<2>(sycl::range<2>(row_groups, col_groups * kWg), sycl::range<2>(1, kWg)),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::size_t col = item.get_global_id(1);
            if (col >= width_elems) { return; }
            for (std::size_t row = item.get_global_id(0); row < rows; row += row_groups) {
                dst[row * dst_pitch_elems + col] = src[row * src_pitch_elems + col];
            }
        });
}

void enqueue_copy_2d_d2d(sycl::queue& q, std::byte* dst, std::size_t dst_pitch,
                         const std::byte* src, std::size_t src_pitch, std::size_t width,
                         std::size_t rows) {
    const std::uintptr_t align_mask = reinterpret_cast<std::uintptr_t>(dst) |
                                      reinterpret_cast<std::uintptr_t>(src) | dst_pitch |
                                      src_pitch | width;

    if ((align_mask & 15U) == 0) {
        enqueue_copy_2d_typed(q, reinterpret_cast<sycl::uint4*>(dst), dst_pitch / 16,
                              reinterpret_cast<const sycl::uint4*>(src), src_pitch / 16,
                              width / 16, rows);
        return;
    }

    if ((align_mask & 3U) == 0) {
        enqueue_copy_2d_typed(q, reinterpret_cast<std::uint32_t*>(dst), dst_pitch / 4,
                              reinterpret_cast<const std::uint32_t*>(src), src_pitch / 4,
                              width / 4, rows);
        return;
    }

    enqueue_copy_2d_typed(q, dst, dst_pitch, src, src_pitch, width, rows);
}

} // namespace

void copy_bytes_async(MemorySpan destination, ConstMemorySpan source, CudaExecutionView execution) {
    (void)validate_copy(destination, source, execution.device(), true);
    if (source.bytes == 0 || source.data == destination.data) { return; }
    try {
        sycl_detail::queue_from(execution).memcpy(destination.data, source.data, source.bytes);
    } catch (const sycl::exception& err) {
        throw std::runtime_error(std::string("SYCL copy failed: ") + err.what());
    }
}

void fill_bytes_async(MemorySpan destination, std::uint8_t value, CudaExecutionView execution) {
    validate_memory(destination);
    if (destination.device != execution.device()) {
        throw std::invalid_argument("asynchronous fill requires destination on execution device");
    }
    if (destination.bytes == 0) { return; }
    try {
        sycl_detail::queue_from(execution).memset(destination.data, static_cast<int>(value),
                                                  destination.bytes);
    } catch (const sycl::exception& err) {
        throw std::runtime_error(std::string("SYCL fill failed: ") + err.what());
    }
}

void copy_rows_async(MemorySpan destination, std::size_t destination_pitch, ConstMemorySpan source,
                     std::size_t source_pitch, std::size_t width, std::size_t rows,
                     CudaExecutionView execution) {
    validate_memory(destination);
    validate_memory(source);
    if (!width || !rows) { return; }
    const auto fits = [&](std::size_t bytes, std::size_t pitch) {
        return width <= pitch && width <= bytes && rows - 1 <= (bytes - width) / pitch;
    };
    if (!fits(destination.bytes, destination_pitch) || !fits(source.bytes, source_pitch)) {
        throw std::out_of_range("pitched copy exceeds backing");
    }
    const auto kind = validate_copy(destination.subspan(0, width), source.subspan(0, width),
                                    execution.device(), true);
    if (destination.device == source.device) {
        const auto dst       = reinterpret_cast<std::uintptr_t>(destination.data);
        const auto src       = reinterpret_cast<std::uintptr_t>(source.data);
        const auto dst_bytes = (rows - 1) * destination_pitch + width;
        const auto src_bytes = (rows - 1) * source_pitch + width;
        if (src <= dst ? dst - src < src_bytes : src - dst < dst_bytes) {
            throw std::invalid_argument("pitched copy spans overlap");
        }
    }

    auto& q = sycl_detail::queue_from(execution);
    try {
        if (rows == 1 || (destination_pitch == width && source_pitch == width)) {
            q.memcpy(destination.data, source.data, width * rows);
            return;
        }
        auto* dst_bytes       = static_cast<std::byte*>(destination.data);
        const auto* src_bytes = static_cast<const std::byte*>(source.data);
        if (kind == CopyKind::DeviceToDevice) {
            enqueue_copy_2d_d2d(q, dst_bytes, destination_pitch, src_bytes, source_pitch, width,
                                rows);
            return;
        }
        for (std::size_t row = 0; row < rows; ++row) {
            q.memcpy(dst_bytes + row * destination_pitch, src_bytes + row * source_pitch, width);
        }
    } catch (const sycl::exception& err) {
        throw std::runtime_error(std::string("SYCL 2D copy failed: ") + err.what());
    }
}

void copy_bytes(MemorySpan destination, ConstMemorySpan source, CudaExecutionView execution) {
    (void)validate_copy(destination, source, execution.device(), false);
    if (source.bytes == 0 || source.data == destination.data) { return; }
    try {
        sycl_detail::queue_from(execution)
            .memcpy(destination.data, source.data, source.bytes)
            .wait_and_throw();
    } catch (const sycl::exception& err) {
        throw std::runtime_error(std::string("SYCL synchronous copy failed: ") + err.what());
    }
}

void copy_host_2d_async(MemorySpan destination, std::size_t destination_pitch, CudaHostView source,
                        std::size_t source_pitch, std::size_t width, std::size_t rows,
                        CudaExecutionView execution) {
    validate_host_copy(destination, source, execution.device());
    if (!width || !rows) { return; }
    const auto fits = [&](std::size_t bytes, std::size_t pitch) {
        return width <= pitch && width <= bytes && rows - 1 <= (bytes - width) / pitch;
    };
    if (!fits(destination.bytes, destination_pitch) || !fits(source.host.bytes, source_pitch)) {
        throw std::out_of_range("pitched H2D copy exceeds backing");
    }
    auto& q = sycl_detail::queue_from(execution);
    try {
        if (rows == 1 || (destination_pitch == width && source_pitch == width)) {
            q.memcpy(destination.data, source.host.data, width * rows);
            return;
        }
        auto* dst_bytes       = static_cast<std::byte*>(destination.data);
        const auto* src_bytes = static_cast<const std::byte*>(source.host.data);
        for (std::size_t row = 0; row < rows; ++row) {
            q.memcpy(dst_bytes + row * destination_pitch, src_bytes + row * source_pitch, width);
        }
    } catch (const sycl::exception& err) {
        throw std::runtime_error(std::string("SYCL pitched H2D copy failed: ") + err.what());
    }
}

CudaCopyBatch::CudaCopyBatch(Device device, std::size_t capacity)
    : device_(device), source_spans_(capacity), destination_spans_(capacity), sources_(capacity),
      destinations_(capacity), sizes_(capacity) {
    if (!device.is_gpu() || capacity == 0) {
        throw std::invalid_argument("copy batch requires a GPU device and positive capacity");
    }
}

bool CudaCopyBatch::try_append(MemorySpan destination, ConstMemorySpan source) {
    (void)validate_copy(destination, source, device_, true);
    if (source.bytes == 0 || source.data == destination.data) { return true; }
    const auto overlaps = [](ConstMemorySpan left, ConstMemorySpan right) {
        if (left.device != right.device) { return false; }
        const auto l = reinterpret_cast<std::uintptr_t>(left.data);
        const auto r = reinterpret_cast<std::uintptr_t>(right.data);
        return l <= r ? r - l < left.bytes : l - r < right.bytes;
    };
    for (std::size_t i = 0; i < count_; ++i) {
        if (overlaps(destination, source_spans_[i]) ||
            overlaps(destination, destination_spans_[i]) ||
            overlaps(source, destination_spans_[i])) {
            return false;
        }
    }
    if (count_) {
        const auto last                  = count_ - 1;
        const auto& previous_source      = source_spans_[last];
        const auto& previous_destination = destination_spans_[last];
        if (previous_source.device == source.device &&
            previous_destination.device == destination.device &&
            static_cast<const std::byte*>(previous_source.data) + previous_source.bytes ==
                source.data &&
            static_cast<const std::byte*>(previous_destination.data) + previous_destination.bytes ==
                destination.data) {
            source_spans_[last].bytes += source.bytes;
            destination_spans_[last].bytes += destination.bytes;
            sizes_[last] += source.bytes;
            return true;
        }
    }
    if (count_ == sources_.size()) { return false; }
    source_spans_[count_]      = source;
    destination_spans_[count_] = destination;
    sources_[count_]           = source.data;
    destinations_[count_]      = destination.data;
    sizes_[count_++]           = source.bytes;
    return true;
}

void CudaCopyBatch::submit(CudaExecutionView execution) const {
    if (execution.device() != device_ || !execution.stream()) {
        throw std::invalid_argument("copy batch requires its device and an explicit stream");
    }
    if (count_ == 0) { return; }
    auto& q = sycl_detail::queue_from(execution);
    try {
        for (std::size_t i = 0; i < count_; ++i) {
            q.memcpy(destinations_[i], sources_[i], sizes_[i]);
        }
    } catch (const sycl::exception& err) {
        throw std::runtime_error(std::string("SYCL batch copy failed: ") + err.what());
    }
}

CudaHostCopyBatch::CudaHostCopyBatch(Device device, std::size_t capacity)
    : device_(device), sources_(capacity), destinations_(capacity), sizes_(capacity) {
    if (!device.is_gpu()) {
        throw std::invalid_argument("H2D batch requires a GPU destination device");
    }
}

void CudaHostCopyBatch::append(MemorySpan destination, CudaHostView source) {
    validate_host_copy(destination, source, device_);
    if (destination.bytes != source.host.bytes) {
        throw std::invalid_argument("H2D copy spans must have equal byte lengths");
    }
    if (!source.host.bytes) { return; }
    if (count_ == capacity()) { throw std::length_error("H2D batch descriptor capacity exceeded"); }
    destinations_[count_] = destination.data;
    sources_[count_]      = source.host.data;
    sizes_[count_++]      = source.host.bytes;
}

void CudaHostCopyBatch::submit(CudaExecutionView execution) const {
    if (execution.device() != device_ || !execution.stream()) {
        throw std::invalid_argument("H2D batch requires its device and an explicit stream");
    }
    if (!count_) { return; }
    auto& q = sycl_detail::queue_from(execution);
    try {
        for (std::size_t i = 0; i < count_; ++i) {
            q.memcpy(destinations_[i], sources_[i], sizes_[i]);
        }
    } catch (const sycl::exception& err) {
        throw std::runtime_error(std::string("SYCL host batch copy failed: ") + err.what());
    }
}

} // namespace ninfer
