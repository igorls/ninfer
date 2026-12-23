#include "core/buffer.h"
#include "core/device.h"
#include "core/device_memory.h"
#include "core/sycl_interop.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer {
namespace {

constexpr std::size_t kUsmAlignment = 256;

void release_device(void* data, Device device) noexcept {
    if (data == nullptr || !device.is_gpu()) { return; }
    try {
        sycl::free(data, sycl_detail::shared_context());
    } catch (const std::exception& err) {
        std::fprintf(stderr, "SYCL device allocation cleanup failed: %s\n", err.what());
    } catch (...) {}
}

void release_pinned(void* data) noexcept {
    if (data == nullptr) { return; }
    try {
        sycl::free(data, sycl_detail::shared_context());
    } catch (const std::exception& err) {
        std::fprintf(stderr, "SYCL pinned host allocation cleanup failed: %s\n", err.what());
    } catch (...) {}
}

} // namespace

CudaHostRegistration::CudaHostRegistration(ConstMemorySpan host, Device gpu_device) {
    validate_memory(host);
    if (host.device != Device::cpu() || host.host_pinned) {
        throw std::invalid_argument("host registration requires ordinary Host backing");
    }
    if (!gpu_device.is_gpu()) {
        throw std::invalid_argument("host registration requires a GPU device");
    }
    if (host.bytes != 0) {
        throw std::logic_error(
            "ordinary host memory registration is not supported on arc_b70 (expert offload disabled)");
    }
    view_ = {{host.data, 0, Device::cpu(), true}, nullptr, gpu_device};
}

CudaHostRegistration::~CudaHostRegistration() = default;

CudaHostRegistration::CudaHostRegistration(CudaHostRegistration&& other) noexcept
    : view_(std::exchange(other.view_, {})) {}

CudaHostRegistration& CudaHostRegistration::operator=(CudaHostRegistration&& other) noexcept {
    if (this != &other) { view_ = std::exchange(other.view_, {}); }
    return *this;
}

DeviceBuffer::DeviceBuffer(Device device, std::size_t bytes) : bytes_(bytes), device_(device) {
    if (device.type() != DeviceType::SYCL) {
        throw std::invalid_argument("DeviceBuffer requires a SYCL device");
    }
    if (bytes != 0) {
        if (runtime_desktop_reserve_floor() > 0) {
            std::string detail;
            if (!check_runtime_desktop_reserve(device.index(), bytes, &detail)) {
                throw DeviceReserveBreach(detail);
            }
        }
        try {
            const auto& dev = sycl_detail::device_at(device.index());
            const auto& ctx = sycl_detail::shared_context();
            data_           = sycl::aligned_alloc_device(kUsmAlignment, bytes, dev, ctx);
        } catch (const sycl::exception&) {
            data_ = nullptr;
        }
        if (data_ == nullptr) {
            throw DeviceAllocationError("sycl::aligned_alloc_device", bytes);
        }
    }
}

DeviceBuffer::~DeviceBuffer() { release_device(data_, device_); }

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), bytes_(std::exchange(other.bytes_, 0)),
      device_(std::exchange(other.device_, {})) {}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
        release_device(data_, device_);
        data_   = std::exchange(other.data_, nullptr);
        bytes_  = std::exchange(other.bytes_, 0);
        device_ = std::exchange(other.device_, {});
    }
    return *this;
}

void DeviceBuffer::fill(int byte_value) {
    if (bytes_ == 0) { return; }
    try {
        sycl_detail::utility_queue(device_.index()).memset(data_, byte_value, bytes_).wait_and_throw();
    } catch (const sycl::exception& err) {
        throw std::runtime_error(std::string("SYCL buffer fill failed: ") + err.what());
    }
}

void DeviceBuffer::copy_from_host(const void* source, std::size_t count, std::size_t offset) {
    const auto destination = span().subspan(offset, count);
    if (count == 0) { return; }
    if (source == nullptr) { throw std::invalid_argument("upload source is null"); }
    try {
        sycl_detail::utility_queue(device_.index())
            .memcpy(destination.data, source, count)
            .wait_and_throw();
    } catch (const sycl::exception& err) {
        throw std::runtime_error(std::string("SYCL buffer upload failed: ") + err.what());
    }
}

void DeviceBuffer::copy_to_host(void* destination, std::size_t count, std::size_t offset) const {
    const auto source = span().subspan(offset, count);
    if (count == 0) { return; }
    if (destination == nullptr) { throw std::invalid_argument("readback destination is null"); }
    try {
        sycl_detail::utility_queue(device_.index())
            .memcpy(destination, source.data, count)
            .wait_and_throw();
    } catch (const sycl::exception& err) {
        throw std::runtime_error(std::string("SYCL buffer readback failed: ") + err.what());
    }
}

PinnedHostBuffer::PinnedHostBuffer(std::size_t bytes) : bytes_(bytes) {
    if (bytes != 0) {
        try {
            data_ = sycl::aligned_alloc_host(kUsmAlignment, bytes, sycl_detail::shared_context());
        } catch (const sycl::exception& err) {
            throw std::runtime_error(std::string("sycl::aligned_alloc_host failed: ") + err.what());
        }
        if (data_ == nullptr) {
            throw std::runtime_error("sycl::aligned_alloc_host returned null for " +
                                     std::to_string(bytes) + " bytes");
        }
    }
}

PinnedHostBuffer::~PinnedHostBuffer() { release_pinned(data_); }

PinnedHostBuffer::PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), bytes_(std::exchange(other.bytes_, 0)) {}

PinnedHostBuffer& PinnedHostBuffer::operator=(PinnedHostBuffer&& other) noexcept {
    if (this != &other) {
        release_pinned(data_);
        data_  = std::exchange(other.data_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
}

CudaHostView PinnedHostBuffer::cuda_view(Device gpu_device) const {
    if (!gpu_device.is_gpu()) {
        throw std::invalid_argument("PinnedHostBuffer::cuda_view requires a GPU device");
    }
    // SYCL USM host memory shares the exact same virtual address on host and GPU.
    return {span(), bytes_ != 0 ? data_ : nullptr, gpu_device};
}

} // namespace ninfer
