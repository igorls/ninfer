#include "core/device.h"
#include "core/sycl_interop.h"

#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/ext/oneapi/experimental/profiling_tag.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer {

struct SyclEventHandle {
    sycl::event event;
    bool recorded = false;
};

struct SyclTimerHandle {
    GpuStreamHandle stream = nullptr;
    sycl::event start_event;
    sycl::event stop_event;
    std::chrono::steady_clock::time_point host_start{};
    std::chrono::steady_clock::time_point host_stop{};
    bool has_start = false;
    bool has_stop  = false;
};

namespace {

class SyclRuntimeRegistry {
public:
    static SyclRuntimeRegistry& instance() {
        // Intentionally never destroyed at process exit: DeviceBuffer / PinnedHostBuffer
        // destructors or Windows DllMain(DLL_PROCESS_DETACH) must never tear down Level Zero
        // contexts while other statics are still releasing USM allocations.
        static auto* registry = new SyclRuntimeRegistry();
        return *registry;
    }

    int device_count() {
        std::lock_guard<std::mutex> lock(mutex_);
        ensure_initialized_locked();
        return static_cast<int>(devices_.size());
    }

    const sycl::device& device_at(int device_id) {
        std::lock_guard<std::mutex> lock(mutex_);
        ensure_initialized_locked();
        if (device_id < 0 || static_cast<std::size_t>(device_id) >= devices_.size()) {
            throw std::invalid_argument("invalid SYCL device id: " + std::to_string(device_id));
        }
        return devices_[static_cast<std::size_t>(device_id)];
    }

    const sycl::context& shared_context() {
        std::lock_guard<std::mutex> lock(mutex_);
        ensure_initialized_locked();
        return *context_;
    }

    sycl::queue& utility_queue(int device_id) {
        std::lock_guard<std::mutex> lock(mutex_);
        ensure_initialized_locked();
        if (device_id < 0 || static_cast<std::size_t>(device_id) >= devices_.size()) {
            throw std::invalid_argument("invalid SYCL device id: " + std::to_string(device_id));
        }
        auto& slot = utility_queues_[static_cast<std::size_t>(device_id)];
        if (!slot) {
            slot = std::make_unique<sycl::queue>(sycl_detail::make_in_order_queue(
                devices_[static_cast<std::size_t>(device_id)], *context_, false));
        }
        return *slot;
    }

private:
    void ensure_initialized_locked() {
        if (initialized_) { return; }
        std::vector<sycl::device> all_gpus;
        try {
            all_gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
        } catch (const sycl::exception& err) {
            throw std::runtime_error(std::string("SYCL GPU enumeration failed: ") + err.what());
        }

        // Prefer Level Zero GPU devices so we never duplicate the same physical Arc GPU
        // across both OpenCL and Level Zero backends.
        std::vector<sycl::device> l0_gpus;
        for (const auto& dev : all_gpus) {
            if (dev.get_backend() == sycl::backend::ext_oneapi_level_zero) {
                l0_gpus.push_back(dev);
            }
        }
        devices_ = l0_gpus.empty() ? std::move(all_gpus) : std::move(l0_gpus);
        if (devices_.empty()) {
            throw std::runtime_error("no SYCL GPU devices available");
        }
        context_ = std::make_unique<sycl::context>(devices_);
        utility_queues_.resize(devices_.size());
        initialized_ = true;
    }

    std::mutex mutex_;
    bool initialized_ = false;
    std::vector<sycl::device> devices_;
    std::unique_ptr<sycl::context> context_;
    std::vector<std::unique_ptr<sycl::queue>> utility_queues_;
};

std::string format_intel_compiler_version() {
#if defined(__INTEL_LLVM_COMPILER)
    const int ver   = __INTEL_LLVM_COMPILER;
    const int major = ver / 10000;
    const int minor = (ver / 100) % 100;
    const int patch = ver % 100;
    return std::to_string(major) + '.' + std::to_string(minor) + '.' + std::to_string(patch);
#else
    return {};
#endif
}

std::string format_uuid_bytes(const std::array<unsigned char, 16>& bytes) {
    std::ostringstream out;
    out << "GPU-" << std::hex << std::setfill('0');
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) { out << '-'; }
        out << std::setw(2) << static_cast<unsigned int>(bytes[i]);
    }
    return out.str();
}

int query_compute_units(const sycl::device& dev) noexcept {
    try {
#if defined(SYCL_EXT_INTEL_DEVICE_INFO) && (SYCL_EXT_INTEL_DEVICE_INFO >= 4)
        if (dev.has(sycl::aspect::ext_intel_gpu_slices) &&
            dev.has(sycl::aspect::ext_intel_gpu_subslices_per_slice)) {
            const auto slices = dev.get_info<sycl::ext::intel::info::device::gpu_slices>();
            const auto subslices =
                dev.get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>();
            const auto xe_cores = slices * subslices;
            if (xe_cores > 0) { return static_cast<int>(xe_cores); }
        }
#endif
        return static_cast<int>(dev.get_info<sycl::info::device::max_compute_units>());
    } catch (...) { return 0; }
}

DeviceProperties populate_device_properties(const sycl::device& dev) {
    DeviceProperties props{};
    try {
        const std::string name = dev.get_info<sycl::info::device::name>();
        const std::size_t len  = std::min(name.size(), sizeof(props.name) - 1);
        std::memcpy(props.name, name.data(), len);
        props.name[len]        = '\0';
        props.totalGlobalMem   = static_cast<std::size_t>(
            dev.get_info<sycl::info::device::global_mem_size>());
        props.multiProcessorCount = query_compute_units(dev);
    } catch (...) {}
    return props;
}

void destroy_queue_handle(GpuStreamHandle& handle) noexcept {
    if (handle != nullptr) {
        try {
            handle->queue.wait();
        } catch (const std::exception& err) {
            std::fprintf(stderr, "SYCL queue cleanup failed: %s\n", err.what());
        } catch (...) {}
        delete handle;
        handle = nullptr;
    }
}

void destroy_context_handle(SyclContextHandle*& handle) noexcept {
    delete handle;
    handle = nullptr;
}

sycl::event submit_timer_event(sycl::queue& q) {
    if (q.has_property<sycl::property::queue::enable_profiling>()) {
        return q.ext_oneapi_submit_barrier();
    }
    if (q.get_device().has(sycl::aspect::ext_oneapi_queue_profiling_tag)) {
        return sycl::ext::oneapi::experimental::submit_profiling_tag(q);
    }
    return q.ext_oneapi_submit_barrier();
}

} // namespace

namespace sycl_detail {

int device_count() { return SyclRuntimeRegistry::instance().device_count(); }

const sycl::device& device_at(int device_id) {
    return SyclRuntimeRegistry::instance().device_at(device_id);
}

const sycl::context& shared_context() {
    return SyclRuntimeRegistry::instance().shared_context();
}

sycl::queue& utility_queue(int device_id) {
    return SyclRuntimeRegistry::instance().utility_queue(device_id);
}

sycl::queue& queue_from(GpuStreamHandle stream) {
    if (stream == nullptr) { throw std::invalid_argument("SYCL queue handle is null"); }
    return stream->queue;
}

sycl::queue& queue_from(CudaExecutionView execution) { return queue_from(execution.stream()); }

sycl::queue make_in_order_queue(const sycl::device& dev, const sycl::context& ctx,
                                bool enable_profiling) {
    auto async_handler = [](sycl::exception_list exceptions) {
        for (const auto& ep : exceptions) {
            try {
                if (ep) { std::rethrow_exception(ep); }
            } catch (const std::exception& err) {
                std::fprintf(stderr, "SYCL asynchronous exception: %s\n", err.what());
            }
        }
    };

#if defined(SYCL_EXT_INTEL_QUEUE_IMMEDIATE_COMMAND_LIST)
    if (dev.get_backend() == sycl::backend::ext_oneapi_level_zero) {
        try {
            if (enable_profiling) {
                return sycl::queue(
                    ctx, dev, async_handler,
                    sycl::property_list{
                        sycl::property::queue::in_order{},
                        sycl::property::queue::enable_profiling{},
                        sycl::ext::intel::property::queue::immediate_command_list{},
                    });
            }
            return sycl::queue(
                ctx, dev, async_handler,
                sycl::property_list{
                    sycl::property::queue::in_order{},
                    sycl::ext::intel::property::queue::immediate_command_list{},
                });
        } catch (const sycl::exception&) {
            // Fall through to standard in-order queue if the runtime rejects explicit
            // immediate_command_list property.
        }
    }
#endif
    if (enable_profiling) {
        return sycl::queue(
            ctx, dev, async_handler,
            sycl::property_list{
                sycl::property::queue::in_order{},
                sycl::property::queue::enable_profiling{},
            });
    }
    return sycl::queue(ctx, dev, async_handler,
                       sycl::property_list{sycl::property::queue::in_order{}});
}

void record_event_now(SyclEventHandle* event, GpuStreamHandle stream) {
    if (event == nullptr || stream == nullptr) {
        throw std::logic_error("SYCL completion event is not recordable");
    }
    try {
        event->event    = stream->queue.ext_oneapi_submit_barrier();
        event->recorded = true;
    } catch (const sycl::exception& err) {
        throw std::runtime_error(std::string("SYCL event record failed: ") + err.what());
    }
}

void wait_event_now(const SyclEventHandle* event, GpuStreamHandle stream) {
    if (event == nullptr || stream == nullptr) {
        throw std::logic_error("SYCL completion event is not waitable");
    }
    if (!event->recorded) { return; }
    try {
        (void)stream->queue.ext_oneapi_submit_barrier({event->event});
    } catch (const sycl::exception& err) {
        throw std::runtime_error(std::string("SYCL stream wait event failed: ") + err.what());
    }
}

void timer_start_now(SyclTimerHandle* timer, GpuStreamHandle stream) {
    if (timer == nullptr || stream == nullptr) {
        throw std::logic_error("SYCL event timer is empty");
    }
    timer->start_event = submit_timer_event(stream->queue);
    timer->host_start  = std::chrono::steady_clock::now();
    timer->has_start   = true;
    timer->has_stop    = false;
}

void timer_stop_now(SyclTimerHandle* timer, GpuStreamHandle stream) {
    if (timer == nullptr || stream == nullptr) {
        throw std::logic_error("SYCL event timer is empty");
    }
    timer->stop_event = submit_timer_event(stream->queue);
    timer->host_stop  = std::chrono::steady_clock::now();
    timer->has_stop   = true;
}

} // namespace sycl_detail

DeviceAllocationError::DeviceAllocationError(const char* operation, std::size_t requested_bytes)
    : std::runtime_error(std::string(operation) + ": insufficient Device memory"),
      requested_bytes_(requested_bytes) {}

DeviceRuntimeInfo query_device_runtime_info(int device_id) {
    DeviceRuntimeInfo info;
    info.backend_name    = "sycl_level_zero";
    info.compile_version = format_intel_compiler_version();
    try {
        const auto& dev                = sycl_detail::device_at(device_id);
        info.runtime_version           = dev.get_platform().get_info<sycl::info::platform::version>();
        info.driver_version            = dev.get_info<sycl::info::device::driver_version>();
        info.gpu_name                  = dev.get_info<sycl::info::device::name>();
        info.total_device_memory_bytes = static_cast<std::size_t>(
            dev.get_info<sycl::info::device::global_mem_size>());
#if defined(SYCL_EXT_INTEL_DEVICE_INFO) && (SYCL_EXT_INTEL_DEVICE_INFO >= 2)
        if (dev.has(sycl::aspect::ext_intel_device_info_uuid)) {
            const auto uuid = dev.get_info<sycl::ext::intel::info::device::uuid>();
            info.gpu_uuid   = format_uuid_bytes(uuid);
        }
#endif
    } catch (...) {}
    return info;
}

void stream_synchronize(GpuStreamHandle stream) {
    if (stream == nullptr) { throw std::invalid_argument("SYCL queue handle is null"); }
    try {
        stream->queue.wait_and_throw();
    } catch (const sycl::exception& err) {
        throw std::runtime_error(std::string("SYCL queue synchronization failed: ") + err.what());
    }
}

void stream_synchronize_noexcept(GpuStreamHandle stream) noexcept {
    if (stream == nullptr) { return; }
    try {
        stream->queue.wait();
    } catch (const std::exception& err) {
        std::fprintf(stderr, "SYCL queue cleanup sync failed: %s\n", err.what());
    } catch (...) {}
}

void stream_synchronize(CudaExecutionView execution) { stream_synchronize(execution.stream()); }

void profiler_start() {}

void profiler_stop() {}

void profiler_stop_noexcept() noexcept {}

bool decode_graphs_supported() noexcept { return true; }

DeviceContext::DeviceContext(int device_id) : device_(Device::sycl(device_id)) {
    const int count = sycl_detail::device_count();
    if (count <= 0) { throw std::runtime_error("no SYCL GPU devices available"); }
    if (device_id >= count) { throw std::invalid_argument("invalid SYCL device id"); }

    const auto& dev = sycl_detail::device_at(device_id);
    const auto& ctx = sycl_detail::shared_context();
    props_          = populate_device_properties(dev);

    auto* ctx_handle = new SyclContextHandle{dev, ctx, device_id};
    GpuStreamHandle compute = nullptr;
    GpuStreamHandle load    = nullptr;
    try {
        // Leave enable_profiling off on the hot compute/transfer queues: live Arc Pro B70
        // measurements show enable_profiling adds +15.6% eager and +12.4% graph-replay overhead.
        // CudaEventTimer uses sycl::ext::oneapi::experimental::submit_profiling_tag on demand.
        compute = new SyclQueueHandle{sycl_detail::make_in_order_queue(dev, ctx, false), device_};
        load    = new SyclQueueHandle{sycl_detail::make_in_order_queue(dev, ctx, false), device_};
    } catch (...) {
        destroy_queue_handle(load);
        destroy_queue_handle(compute);
        destroy_context_handle(ctx_handle);
        throw;
    }

    context_         = ctx_handle;
    stream_          = compute;
    transfer_stream_ = load;
}

DeviceContext::~DeviceContext() {
    destroy_queue_handle(transfer_stream_);
    destroy_queue_handle(stream_);
    destroy_context_handle(context_);
}

DeviceContext::DeviceContext(DeviceContext&& other) noexcept
    : device_(other.device_), context_(std::exchange(other.context_, nullptr)),
      stream_(std::exchange(other.stream_, nullptr)),
      transfer_stream_(std::exchange(other.transfer_stream_, nullptr)), props_(other.props_),
      max_persisting_l2_cache_size_(other.max_persisting_l2_cache_size_),
      max_access_policy_window_size_(other.max_access_policy_window_size_) {}

DeviceContext& DeviceContext::operator=(DeviceContext&& other) noexcept {
    if (this == &other) { return *this; }
    destroy_queue_handle(transfer_stream_);
    destroy_queue_handle(stream_);
    destroy_context_handle(context_);

    device_                        = other.device_;
    context_                       = std::exchange(other.context_, nullptr);
    stream_                        = std::exchange(other.stream_, nullptr);
    transfer_stream_               = std::exchange(other.transfer_stream_, nullptr);
    props_                         = other.props_;
    max_persisting_l2_cache_size_  = other.max_persisting_l2_cache_size_;
    max_access_policy_window_size_ = other.max_access_policy_window_size_;
    return *this;
}

void DeviceContext::bind_to_current_thread() const {}

void DeviceContext::bind_to_current_thread_noexcept() const noexcept {}

int DeviceContext::compute_capability() const noexcept { return props_.major * 10 + props_.minor; }

int DeviceContext::multiprocessor_count() const noexcept { return props_.multiProcessorCount; }

void DeviceContext::set_persisting_l2_cache_size(std::size_t) {}

void DeviceContext::set_stream_access_policy_window(const AccessPolicyWindow&) {}

void DeviceContext::reset_stream_access_policy_window() {}

CudaExecutionView DeviceContext::execution_view() const noexcept {
    return {device(), stream_, multiprocessor_count()};
}

CudaExecutionView DeviceContext::transfer_view() const noexcept {
    return {device(), transfer_stream_, multiprocessor_count()};
}

CudaExecutionView DeviceContext::execution_view(GpuStreamHandle borrowed_stream) const {
    if (borrowed_stream == nullptr) {
        throw std::invalid_argument("SYCL borrowed stream handle is null");
    }
    if (sycl_detail::is_stream_capturing(borrowed_stream) ||
        borrowed_stream->queue.ext_oneapi_get_state() ==
            sycl::ext::oneapi::experimental::queue_state::recording) {
        throw std::logic_error("cannot admit a borrowed stream while it is capturing");
    }
    if (borrowed_stream->device != device_) {
        throw std::invalid_argument("stream belongs to another device");
    }
    return {device(), borrowed_stream, multiprocessor_count()};
}

std::size_t DeviceContext::total_vram() const noexcept { return props_.totalGlobalMem; }

const char* DeviceContext::sync_mode() const { return "level_zero_in_order"; }

void DeviceContext::synchronize() const { stream_synchronize(stream_); }

void DeviceContext::synchronize_transfer() const { stream_synchronize(transfer_stream_); }

CudaDeviceScope::CudaDeviceScope(Device device) {
    if (!device.is_gpu()) {
        throw std::invalid_argument("GPU operation requires a GPU device");
    }
}

CudaDeviceScope::~CudaDeviceScope() = default;

CudaStream::CudaStream(const DeviceContext& device) : device_(device.device()) {
    const auto& dev = sycl_detail::device_at(device_.index());
    const auto& ctx = sycl_detail::shared_context();
    stream_ = new SyclQueueHandle{sycl_detail::make_in_order_queue(dev, ctx, false), device_};
}

CudaStream::~CudaStream() { destroy_queue_handle(stream_); }

CudaEventTimer::CudaEventTimer(const DeviceContext& ctx) : CudaEventTimer(ctx, ctx.stream()) {}

CudaEventTimer::CudaEventTimer(const DeviceContext&, GpuStreamHandle stream) {
    if (stream == nullptr) { throw std::invalid_argument("SYCL timer stream is null"); }
    impl_         = new SyclTimerHandle{};
    impl_->stream = stream;
}

CudaEventTimer::~CudaEventTimer() {
    delete impl_;
    impl_ = nullptr;
}

CudaEventTimer::CudaEventTimer(CudaEventTimer&& other) noexcept
    : impl_(std::exchange(other.impl_, nullptr)) {}

CudaEventTimer& CudaEventTimer::operator=(CudaEventTimer&& other) noexcept {
    if (this == &other) { return *this; }
    delete impl_;
    impl_ = std::exchange(other.impl_, nullptr);
    return *this;
}

void CudaEventTimer::start() {
    if (impl_ == nullptr || impl_->stream == nullptr) {
        throw std::logic_error("SYCL event timer is empty");
    }
    sycl_detail::timer_start_now(impl_, impl_->stream);
}

void CudaEventTimer::record_stop() {
    if (impl_ == nullptr || impl_->stream == nullptr) {
        throw std::logic_error("SYCL event timer is empty");
    }
    sycl_detail::timer_stop_now(impl_, impl_->stream);
}

void CudaEventTimer::start_external() {
    if (impl_ == nullptr || impl_->stream == nullptr) {
        throw std::logic_error("SYCL event timer is empty");
    }
    if (sycl_detail::record_external_timer_if_capturing(impl_->stream, impl_, true)) { return; }
    start();
}

void CudaEventTimer::record_stop_external() {
    if (impl_ == nullptr || impl_->stream == nullptr) {
        throw std::logic_error("SYCL event timer is empty");
    }
    if (sycl_detail::record_external_timer_if_capturing(impl_->stream, impl_, false)) { return; }
    record_stop();
}

float CudaEventTimer::elapsed_ms() const {
    if (impl_ == nullptr || !impl_->has_start || !impl_->has_stop) { return 0.0f; }
    try {
        const auto t0 =
            impl_->start_event.get_profiling_info<sycl::info::event_profiling::command_end>();
        const auto t1 =
            impl_->stop_event.get_profiling_info<sycl::info::event_profiling::command_end>();
        if (t1 >= t0) {
            return static_cast<float>(static_cast<double>(t1 - t0) * 1.0e-6);
        }
    } catch (const sycl::exception&) {
        // Fall back to monotonic host timing if the barrier event carries no device timestamp.
    }
    const auto elapsed =
        std::chrono::duration<double, std::milli>(impl_->host_stop - impl_->host_start).count();
    return elapsed > 0.0 ? static_cast<float>(elapsed) : 0.0f;
}

float CudaEventTimer::stop_ms() {
    record_stop();
    if (impl_ != nullptr && impl_->has_stop) {
        impl_->stop_event.wait_and_throw();
        impl_->host_stop = std::chrono::steady_clock::now();
    }
    return elapsed_ms();
}

CudaCompletionEvent::CudaCompletionEvent(const DeviceContext&)
    : event_(new SyclEventHandle{}) {}

CudaCompletionEvent::CudaCompletionEvent(CudaExecutionView)
    : event_(new SyclEventHandle{}) {}

CudaCompletionEvent::~CudaCompletionEvent() {
    delete event_;
    event_ = nullptr;
}

CudaCompletionEvent::CudaCompletionEvent(CudaCompletionEvent&& other) noexcept
    : event_(std::exchange(other.event_, nullptr)) {}

CudaCompletionEvent& CudaCompletionEvent::operator=(CudaCompletionEvent&& other) noexcept {
    if (this == &other) { return *this; }
    delete event_;
    event_ = std::exchange(other.event_, nullptr);
    return *this;
}

void CudaCompletionEvent::record(GpuStreamHandle stream) {
    sycl_detail::record_event_now(event_, stream);
}

void CudaCompletionEvent::record_external(GpuStreamHandle stream) {
    if (event_ == nullptr || stream == nullptr) {
        throw std::logic_error("SYCL completion event is not recordable");
    }
    if (sycl_detail::record_external_event_if_capturing(stream, event_)) { return; }
    record(stream);
}

void CudaCompletionEvent::wait(GpuStreamHandle stream) const {
    sycl_detail::wait_event_now(event_, stream);
}

void CudaCompletionEvent::wait_external(GpuStreamHandle stream) const {
    if (event_ == nullptr || stream == nullptr) {
        throw std::logic_error("SYCL completion event is not waitable");
    }
    if (sycl_detail::wait_external_event_if_capturing(stream, event_)) { return; }
    wait(stream);
}

bool CudaCompletionEvent::ready() const {
    if (event_ == nullptr) { throw std::logic_error("SYCL completion event is empty"); }
    if (!event_->recorded) { return true; }
    try {
        const auto status =
            event_->event.get_info<sycl::info::event::command_execution_status>();
        return status == sycl::info::event_command_status::complete;
    } catch (const sycl::exception& err) {
        throw std::runtime_error(std::string("SYCL event query failed: ") + err.what());
    }
}

void CudaCompletionEvent::synchronize() const {
    if (event_ == nullptr) { throw std::logic_error("SYCL completion event is empty"); }
    if (!event_->recorded) { return; }
    try {
        event_->event.wait_and_throw();
    } catch (const sycl::exception& err) {
        throw std::runtime_error(std::string("SYCL event synchronize failed: ") + err.what());
    }
}

} // namespace ninfer
