#pragma once

#include "core/memory.h"
#include "core/device_memory.h"
#include "core/platform.h"

#if NINFER_BACKEND_CUDA
#    include <cuda_runtime.h>
#endif

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer {

#if NINFER_BACKEND_CUDA
using GpuStreamHandle    = cudaStream_t;
using DeviceProperties   = cudaDeviceProp;
using AccessPolicyWindow = cudaAccessPolicyWindow;
#elif NINFER_BACKEND_SYCL
struct SyclContextHandle;
struct SyclQueueHandle;
struct SyclEventHandle;
struct SyclTimerHandle;

using GpuStreamHandle = SyclQueueHandle*;

struct DeviceProperties {
    char name[256]             = {};
    std::size_t totalGlobalMem = 0;
    int major                  = 0;
    int minor                  = 0;
    int multiProcessorCount    = 0;
};

struct AccessPolicyWindow {};
#endif

struct DeviceRuntimeInfo {
    std::string backend_name;
    std::string compile_version;
    std::string runtime_version;
    std::string driver_version;
    std::string gpu_name;
    std::string gpu_uuid;
    std::size_t total_device_memory_bytes = 0;
    int compute_capability_major          = 0;
    int compute_capability_minor          = 0;
};

[[nodiscard]] DeviceRuntimeInfo query_device_runtime_info(int device);

// Only Device allocations use this error; pinned Host allocation failures are distinct.
class DeviceAllocationError : public std::runtime_error {
public:
    DeviceAllocationError(const char* operation, std::size_t requested_bytes = 0);

    [[nodiscard]] std::size_t requested_bytes() const noexcept { return requested_bytes_; }

private:
    std::size_t requested_bytes_;
};

[[nodiscard]] DeviceMemorySnapshot device_memory_snapshot(Device);
[[nodiscard]] std::int64_t device_memory_growth(DeviceMemorySnapshot before,
                                                DeviceMemorySnapshot after);

#if NINFER_BACKEND_CUDA
void cuda_check(cudaError_t err, const char* expr, const char* file, int line);

#    define CUDA_CHECK(expr) ::ninfer::cuda_check((expr), #expr, __FILE__, __LINE__)
#endif

// Borrowed execution context. Its stream and device facts have one owning source.
class CudaExecutionView {
public:
    [[nodiscard]] Device device() const noexcept { return device_; }

    [[nodiscard]] GpuStreamHandle stream() const noexcept { return stream_; }

    [[nodiscard]] int multiprocessor_count() const noexcept { return multiprocessor_count_; }

private:
    friend struct DeviceContext;

    CudaExecutionView(Device device, GpuStreamHandle stream, int multiprocessor_count) noexcept
        : device_(device), stream_(stream), multiprocessor_count_(multiprocessor_count) {}

    Device device_;
    GpuStreamHandle stream_;
    int multiprocessor_count_;
};

using ExecutionView = CudaExecutionView;

void stream_synchronize(GpuStreamHandle stream);
void stream_synchronize_noexcept(GpuStreamHandle stream) noexcept;
void stream_synchronize(CudaExecutionView execution);
void profiler_start();
void profiler_stop();
void profiler_stop_noexcept() noexcept;
[[nodiscard]] bool decode_graphs_supported() noexcept;

struct DeviceContext {
    explicit DeviceContext(int device_id = 0);
    ~DeviceContext();

    DeviceContext(const DeviceContext&)            = delete;
    DeviceContext& operator=(const DeviceContext&) = delete;
    DeviceContext(DeviceContext&& other) noexcept;
    DeviceContext& operator=(DeviceContext&& other) noexcept;

    void bind_to_current_thread() const;
    void bind_to_current_thread_noexcept() const noexcept;
    int compute_capability() const noexcept;
    int multiprocessor_count() const noexcept;

    [[nodiscard]] Device device() const noexcept { return device_; }

    [[nodiscard]] GpuStreamHandle stream() const noexcept { return stream_; }

    [[nodiscard]] GpuStreamHandle transfer_stream() const noexcept { return transfer_stream_; }

    [[nodiscard]] const DeviceProperties& properties() const noexcept { return props_; }

    [[nodiscard]] std::size_t max_persisting_l2_cache_size() const noexcept {
        return max_persisting_l2_cache_size_;
    }

    [[nodiscard]] std::size_t max_access_policy_window_size() const noexcept {
        return max_access_policy_window_size_;
    }

    void set_persisting_l2_cache_size(std::size_t bytes);
    void set_stream_access_policy_window(const AccessPolicyWindow& window);
    void reset_stream_access_policy_window();

    CudaExecutionView execution_view() const noexcept;
    CudaExecutionView transfer_view() const noexcept;
    // Admit non-capturing borrowed streams at their owner, before entering execution or capture.
    // nullptr denotes this device's legacy default stream on CUDA; callers still bind the device.
    CudaExecutionView execution_view(GpuStreamHandle borrowed_stream) const;
    std::size_t total_vram() const noexcept;
    const char* sync_mode() const;
    // Waits for the owned compute stream, not the transfer or borrowed streams.
    void synchronize() const;
    // Waits for the owned transfer stream, not the compute or borrowed streams.
    void synchronize_transfer() const;

private:
    Device device_;
#if NINFER_BACKEND_SYCL
    SyclContextHandle* context_ = nullptr;
#endif
    GpuStreamHandle stream_                     = nullptr;
    GpuStreamHandle transfer_stream_            = nullptr;
    DeviceProperties props_{};
    std::size_t max_persisting_l2_cache_size_   = 0;
    std::size_t max_access_policy_window_size_  = 0;
#if NINFER_BACKEND_CUDA
    std::size_t active_persisting_l2_size_      = 0;
    cudaAccessPolicyWindow active_access_policy_window_{
        nullptr, 0, 0.0F, cudaAccessPropertyNormal, cudaAccessPropertyNormal};
#endif
};

// Allocation and transfer boundaries temporarily select their recorded device. Op launches
// run on a thread already bound by DeviceContext, without a per-launch device query.
class CudaDeviceScope {
public:
    explicit CudaDeviceScope(Device device);
    ~CudaDeviceScope();
    CudaDeviceScope(const CudaDeviceScope&)            = delete;
    CudaDeviceScope& operator=(const CudaDeviceScope&) = delete;

private:
    int previous_ = -1;
    bool changed_ = false;
};

// An additional nonblocking stream. Its owner orders and completes borrowed buffer uses.
class CudaStream {
public:
    explicit CudaStream(const DeviceContext& device);
    ~CudaStream();
    CudaStream(const CudaStream&)            = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    [[nodiscard]] GpuStreamHandle stream() const noexcept { return stream_; }

private:
    Device device_;
    GpuStreamHandle stream_ = nullptr;
};

class CudaEventTimer {
public:
    explicit CudaEventTimer(const DeviceContext& ctx);
    CudaEventTimer(const DeviceContext& ctx, GpuStreamHandle stream);
    ~CudaEventTimer();

    CudaEventTimer(const CudaEventTimer&)            = delete;
    CudaEventTimer& operator=(const CudaEventTimer&) = delete;
    CudaEventTimer(CudaEventTimer&& other) noexcept;
    CudaEventTimer& operator=(CudaEventTimer&& other) noexcept;

    void start();
    void record_stop();
    // Records externally observable timing nodes inside a Graph capture.
    void start_external();
    void record_stop_external();
    [[nodiscard]] float elapsed_ms() const;
    float stop_ms();

private:
#if NINFER_BACKEND_CUDA
    cudaStream_t stream_ = nullptr;
    cudaEvent_t start_   = nullptr;
    cudaEvent_t stop_    = nullptr;
#elif NINFER_BACKEND_SYCL
    SyclTimerHandle* impl_ = nullptr;
#endif
};

// Reusable non-timing event for worker-driven asynchronous control transactions. The owning
// component records it after enqueueing one transfer batch and polls it from later boundaries.
class CudaCompletionEvent {
public:
    explicit CudaCompletionEvent(const DeviceContext& ctx);
    explicit CudaCompletionEvent(CudaExecutionView execution);
    ~CudaCompletionEvent();

    CudaCompletionEvent(const CudaCompletionEvent&)            = delete;
    CudaCompletionEvent& operator=(const CudaCompletionEvent&) = delete;
    CudaCompletionEvent(CudaCompletionEvent&& other) noexcept;
    CudaCompletionEvent& operator=(CudaCompletionEvent&& other) noexcept;

    void record(GpuStreamHandle stream);
    // Capture a record node observable by the host while later graph nodes are still running.
    // Only call during stream capture; this event must outlive every graph referencing it.
    void record_external(GpuStreamHandle stream);
    void wait(GpuStreamHandle stream) const;
    // Capture an external dependency. Record the current producer generation before replay.
    void wait_external(GpuStreamHandle stream) const;
    [[nodiscard]] bool ready() const;
    void synchronize() const;

private:
#if NINFER_BACKEND_CUDA
    cudaEvent_t event_ = nullptr;
#elif NINFER_BACKEND_SYCL
    SyclEventHandle* event_ = nullptr;
#endif
};

} // namespace ninfer
