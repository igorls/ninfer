#pragma once

#include "core/device.h"

#if !NINFER_BACKEND_SYCL
#    error "core/sycl_interop.h is private to SYCL backend translation units"
#endif

#include <sycl/sycl.hpp>

namespace ninfer {

struct SyclContextHandle {
    sycl::device device;
    sycl::context context;
    int device_id = 0;
};

struct SyclQueueHandle {
    sycl::queue queue;
    Device device;
};

namespace sycl_detail {

[[nodiscard]] int device_count();
[[nodiscard]] const sycl::device& device_at(int device_id);
[[nodiscard]] const sycl::context& shared_context();
[[nodiscard]] sycl::queue& utility_queue(int device_id);
[[nodiscard]] sycl::queue& queue_from(GpuStreamHandle stream);
[[nodiscard]] sycl::queue& queue_from(CudaExecutionView execution);
[[nodiscard]] sycl::queue make_in_order_queue(const sycl::device& dev, const sycl::context& ctx,
                                              bool enable_profiling);

// Internal hooks connecting device events/timers with active SYCL DecodeGraphCapture instances.
[[nodiscard]] bool is_stream_capturing(GpuStreamHandle stream) noexcept;
[[nodiscard]] bool record_external_event_if_capturing(GpuStreamHandle stream,
                                                      SyclEventHandle* event);
[[nodiscard]] bool wait_external_event_if_capturing(GpuStreamHandle stream,
                                                    const SyclEventHandle* event);
[[nodiscard]] bool record_external_timer_if_capturing(GpuStreamHandle stream,
                                                      SyclTimerHandle* timer, bool is_start);

void record_event_now(SyclEventHandle* event, GpuStreamHandle stream);
void wait_event_now(const SyclEventHandle* event, GpuStreamHandle stream);
void timer_start_now(SyclTimerHandle* timer, GpuStreamHandle stream);
void timer_stop_now(SyclTimerHandle* timer, GpuStreamHandle stream);

} // namespace sycl_detail
} // namespace ninfer
