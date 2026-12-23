#include "core/device.h"
#include "core/buffer.h"
#include "core/decode_graph.h"
#include "core/transfer.h"

#if NINFER_BACKEND_CUDA
#    include <cuda_runtime.h>
#endif

#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace {

int fail(const char* message) {
    std::cerr << message << '\n';
    return 1;
}

#if NINFER_BACKEND_CUDA
bool cuda_unavailable(cudaError_t err) {
    return err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver;
}
#endif

int expect_throws_device(int device_id) {
    try {
        ninfer::DeviceContext invalid(device_id);
    } catch (const std::invalid_argument&) { return 0; }
    std::cerr << "DeviceContext(" << device_id << ") did not throw\n";
    return 1;
}

int check_context(const ninfer::DeviceContext& ctx, const char* label) {
    int failures = 0;
    if (ctx.stream() == nullptr) {
        std::cerr << label << " compute stream is null\n";
        ++failures;
    }
    if (ctx.transfer_stream() == nullptr) {
        std::cerr << label << " load stream is null\n";
        ++failures;
    }
#if NINFER_BACKEND_CUDA
    if (ctx.compute_capability() <= 0) {
        std::cerr << label << " compute capability is not positive\n";
        ++failures;
    }
#else
    if (ctx.multiprocessor_count() <= 0) {
        std::cerr << label << " multiprocessor count is not positive\n";
        ++failures;
    }
#endif
    if (ctx.total_vram() == 0) {
        std::cerr << label << " total_vram is zero\n";
        ++failures;
    }
    return failures;
}

} // namespace

int main(int argc, char** argv) {
#if NINFER_BACKEND_CUDA
    if (argc == 2 && std::string_view(argv[1]) == "--invalid-sync") {
        try {
            ninfer::DeviceContext ctx(0);
        } catch (const std::invalid_argument& error) {
            return std::string_view(error.what()).find("NINFER_CUDA_SYNC") != std::string_view::npos
                       ? 0
                       : fail("invalid sync setting has no configuration diagnostic");
        }
        return fail("invalid sync setting did not fail before CUDA initialization");
    }
    const unsigned int expected_flags =
        argc == 2 ? static_cast<unsigned int>(std::stoul(argv[1])) : cudaDeviceScheduleBlockingSync;
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (cuda_unavailable(count_err)) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    if (count_err != cudaSuccess) {
        std::cerr << "cudaGetDeviceCount failed: " << cudaGetErrorString(count_err) << '\n';
        return 1;
    }
    if (count == 0) {
        std::cout << "SKIP: no CUDA devices\n";
        return 77;
    }

    int failures = 0;

    ninfer::DeviceContext ctx(0);
    unsigned int actual_flags = 0;
    CUDA_CHECK(cudaGetDeviceFlags(&actual_flags));
    if ((actual_flags & cudaDeviceScheduleMask) != expected_flags) {
        return fail("CUDA did not apply the requested synchronization schedule");
    }
    if (ctx.device().index() != 0) {
        ++failures;
        std::cerr << "ctx.device().index() expected 0, got " << ctx.device().index() << '\n';
    }
    failures += check_context(ctx, "ctx");
    // WSL can admit allocations larger than physical VRAM. Exceed addressable storage instead.
    constexpr auto impossible_bytes = std::numeric_limits<std::size_t>::max() / 2 + 1;
    try {
        ninfer::DeviceBuffer impossible(ctx.device(), impossible_bytes);
        failures += fail("oversized Device allocation did not fail");
    } catch (const ninfer::DeviceAllocationError& error) {
        if (error.requested_bytes() != impossible_bytes)
            failures += fail("Device allocation error lost the requested size");
    }
    if (cudaPeekAtLastError() != cudaSuccess)
        failures += fail("handled allocation failure left a CUDA error pending");
    int* device_value = nullptr;
    int* host_value   = nullptr;
    CUDA_CHECK(cudaMalloc(&device_value, sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&host_value, sizeof(int)));
    *host_value = 0;
    CUDA_CHECK(cudaMemsetAsync(device_value, 0x5a, sizeof(int), ctx.stream()));
    CUDA_CHECK(cudaMemcpyAsync(host_value, device_value, sizeof(int), cudaMemcpyDeviceToHost,
                               ctx.stream()));
    ctx.synchronize();
    const bool transfer_complete = *host_value == 0x5a5a5a5a;
    CUDA_CHECK(cudaFreeHost(host_value));
    CUDA_CHECK(cudaFree(device_value));
    if (!transfer_complete) {
        return fail("stream synchronization returned before transfer completed");
    }

    const cudaStream_t original_stream = ctx.stream();
    ninfer::DeviceContext moved(std::move(ctx));
    if (ctx.stream() != nullptr || ctx.transfer_stream() != nullptr) {
        ++failures;
        std::cerr << "move construction did not null source streams\n";
    }
    if (moved.stream() != original_stream) {
        ++failures;
        std::cerr << "move construction did not transfer compute stream\n";
    }
    failures += check_context(moved, "moved");

    {
        ninfer::PinnedHostBuffer input(64), output(128);
        auto* values = static_cast<std::int32_t*>(input.data());
        for (int i = 0; i < 16; ++i) values[i] = i + 1;
        ninfer::DeviceBuffer source(moved.device(), 64), destination(moved.device(), 128);
        const auto execution = moved.execution_view();
        ninfer::copy_bytes_async(source.span(), input.span(), execution);
        CUDA_CHECK(cudaMemsetAsync(destination.data(), 0x5a, destination.size(), moved.stream()));
        ninfer::copy_rows_async(destination.span().subspan(4), 32, source.span().subspan(8), 16, 8,
                                4, execution);
        ninfer::copy_bytes_async(output.span(), destination.span(), execution);
        moved.synchronize();
        const auto* copied = static_cast<const std::int32_t*>(output.data());
        for (int row = 0; row < 4; ++row)
            for (int column = 0; column < 8; ++column) {
                const auto expected =
                    column == 1 || column == 2 ? values[row * 4 + column + 1] : 0x5a5a5a5a;
                if (copied[row * 8 + column] != expected)
                    return fail("pitched copy changed a row or its padding");
            }
        try {
            ninfer::copy_rows_async(destination.span(), 32, source.span(), 16, 8, 5, execution);
            return fail("pitched copy accepted an out-of-bounds row");
        } catch (const std::out_of_range&) {}
    }

    failures += expect_throws_device(count);
    failures += expect_throws_device(-1);

    ninfer::CudaEventTimer timer(moved);
    timer.start();
    moved.synchronize();
    const float elapsed_ms = timer.stop_ms();
    if (elapsed_ms < 0.0f) {
        ++failures;
        std::cerr << "timer elapsed time was negative\n";
    }

    ninfer::DeviceBuffer timed_work(moved.device(), 1 << 20);
    cudaGraph_t graph          = nullptr;
    cudaGraphExec_t executable = nullptr;
    ninfer::CudaStream borrowed(moved);
    const auto borrowed_view = moved.execution_view(borrowed.stream());
    if (borrowed_view.stream() != borrowed.stream())
        return fail("admitted borrowed stream lost its handle");
    CUDA_CHECK(cudaStreamBeginCapture(moved.stream(), cudaStreamCaptureModeThreadLocal));
    // Already-owned execution views remain usable during capture; admitting a capturing stream
    // is rejected without invalidating the active capture.
    if (moved.execution_view().stream() != moved.stream() ||
        moved.transfer_view().stream() != moved.transfer_stream())
        return fail("owned execution views changed during stream capture");
    bool rejected_capturing_stream = false;
    try {
        (void)moved.execution_view(moved.stream());
    } catch (const std::logic_error&) { rejected_capturing_stream = true; }
    if (!rejected_capturing_stream)
        return fail("execution_view(stream) admitted a stream while it was capturing");
    timer.start_external();
    CUDA_CHECK(cudaMemsetAsync(timed_work.data(), 0, timed_work.size(), moved.stream()));
    timer.record_stop_external();
    CUDA_CHECK(cudaStreamEndCapture(moved.stream(), &graph));
    CUDA_CHECK(cudaGraphInstantiate(&executable, graph, 0));
    for (int replay = 0; replay < 2; ++replay) {
        CUDA_CHECK(cudaGraphLaunch(executable, moved.stream()));
        moved.synchronize();
        if (timer.elapsed_ms() < 0) return fail("Graph timing events lost their replay interval");
    }
    CUDA_CHECK(cudaGraphExecDestroy(executable));
    CUDA_CHECK(cudaGraphDestroy(graph));

    return failures == 0 ? 0 : fail("device test failed");
#elif NINFER_BACKEND_SYCL
    (void)argc;
    (void)argv;
    int failures = 0;

    std::unique_ptr<ninfer::DeviceContext> ctx_owner;
    try {
        ctx_owner = std::make_unique<ninfer::DeviceContext>(0);
    } catch (const std::runtime_error& error) {
        if (std::string_view(error.what()).find("no SYCL GPU devices available") !=
            std::string_view::npos) {
            std::cout << "SKIP: no usable SYCL GPU device\n";
            return 77;
        }
        std::cerr << "DeviceContext(0) failed: " << error.what() << '\n';
        return 1;
    }
    ninfer::DeviceContext& ctx = *ctx_owner;

    if (ctx.device().type() != ninfer::DeviceType::SYCL || ctx.device().index() != 0) {
        ++failures;
        std::cerr << "ctx.device() expected SYCL:0, got index " << ctx.device().index() << '\n';
    }
    if (std::string_view(ctx.sync_mode()) != "level_zero_in_order") {
        failures += fail("SYCL sync_mode mismatch");
    }
    if (!ninfer::decode_graphs_supported()) {
        failures += fail("arc_b70 SYCL backend must report decode_graphs_supported() == true");
    }
    failures += check_context(ctx, "ctx");

    const auto runtime_info = ninfer::query_device_runtime_info(0);
    if (runtime_info.backend_name != "sycl_level_zero" || runtime_info.gpu_name.empty() ||
        runtime_info.total_device_memory_bytes == 0) {
        failures += fail("query_device_runtime_info(0) returned incomplete SYCL metadata");
    }

    constexpr auto impossible_bytes = std::numeric_limits<std::size_t>::max() / 2 + 1;
    try {
        ninfer::DeviceBuffer impossible(ctx.device(), impossible_bytes);
        failures += fail("oversized Device allocation did not fail");
    } catch (const ninfer::DeviceAllocationError& error) {
        if (error.requested_bytes() != impossible_bytes)
            failures += fail("Device allocation error lost the requested size");
    }

    {
        ninfer::DeviceBuffer device_value(ctx.device(), sizeof(int));
        ninfer::PinnedHostBuffer host_value(sizeof(int));
        *static_cast<int*>(host_value.data()) = 0;
        ninfer::fill_bytes_async(device_value.span(), 0x5a, ctx.execution_view());
        ninfer::copy_bytes_async(host_value.span(), device_value.span(), ctx.execution_view());
        ctx.synchronize();
        if (*static_cast<int*>(host_value.data()) != 0x5a5a5a5a) {
            return fail("stream synchronization returned before transfer completed");
        }
    }

    const ninfer::GpuStreamHandle original_stream = ctx.stream();
    ninfer::DeviceContext moved(std::move(ctx));
    if (ctx.stream() != nullptr || ctx.transfer_stream() != nullptr) {
        ++failures;
        std::cerr << "move construction did not null source streams\n";
    }
    if (moved.stream() != original_stream) {
        ++failures;
        std::cerr << "move construction did not transfer compute stream\n";
    }
    failures += check_context(moved, "moved");

    {
        ninfer::PinnedHostBuffer input(64), output(128);
        auto* values = static_cast<std::int32_t*>(input.data());
        for (int i = 0; i < 16; ++i) values[i] = i + 1;
        ninfer::DeviceBuffer source(moved.device(), 64), destination(moved.device(), 128);
        const auto execution = moved.execution_view();
        ninfer::copy_bytes_async(source.span(), input.span(), execution);
        ninfer::fill_bytes_async(destination.span(), 0x5a, execution);
        ninfer::copy_rows_async(destination.span().subspan(4), 32, source.span().subspan(8), 16, 8,
                                4, execution);
        ninfer::copy_bytes_async(output.span(), destination.span(), execution);
        moved.synchronize();
        const auto* copied = static_cast<const std::int32_t*>(output.data());
        for (int row = 0; row < 4; ++row)
            for (int column = 0; column < 8; ++column) {
                const auto expected =
                    column == 1 || column == 2 ? values[row * 4 + column + 1] : 0x5a5a5a5a;
                if (copied[row * 8 + column] != expected)
                    return fail("pitched aligned D2D copy changed a row or its padding");
            }

        // Also exercise the unaligned byte-granular SYCL 2D D2D kernel path.
        ninfer::PinnedHostBuffer byte_in(30), byte_out(40);
        auto* in_bytes = static_cast<std::uint8_t*>(byte_in.data());
        for (int i = 0; i < 30; ++i) in_bytes[i] = static_cast<std::uint8_t>(i + 10);
        ninfer::DeviceBuffer dev_byte_src(moved.device(), 30), dev_byte_dst(moved.device(), 40);
        ninfer::copy_bytes_async(dev_byte_src.span(), byte_in.span(), execution);
        ninfer::fill_bytes_async(dev_byte_dst.span(), 0xee, execution);
        ninfer::copy_rows_async(dev_byte_dst.span().subspan(1), 10, dev_byte_src.span().subspan(1),
                                9, 5, 3, execution);
        ninfer::copy_bytes_async(byte_out.span(), dev_byte_dst.span(), execution);
        moved.synchronize();
        const auto* out_bytes = static_cast<const std::uint8_t*>(byte_out.data());
        for (int row = 0; row < 3; ++row)
            for (int col = 0; col < 10; ++col) {
                const std::uint8_t expected =
                    (col >= 1 && col < 6) ? in_bytes[1 + row * 9 + (col - 1)] : 0xee;
                if (out_bytes[row * 10 + col] != expected)
                    return fail("pitched unaligned D2D copy changed a row or its padding");
            }

        try {
            ninfer::copy_rows_async(destination.span(), 32, source.span(), 16, 8, 5, execution);
            return fail("pitched copy accepted an out-of-bounds row");
        } catch (const std::out_of_range&) {}
    }

    failures += expect_throws_device(999);
    failures += expect_throws_device(-1);

    ninfer::CudaEventTimer timer(moved);
    timer.start();
    moved.synchronize();
    const float elapsed_ms = timer.stop_ms();
    if (elapsed_ms < 0.0f) {
        ++failures;
        std::cerr << "timer elapsed time was negative\n";
    }

    ninfer::CudaStream borrowed(moved);
    const auto borrowed_view = moved.execution_view(borrowed.stream());
    if (borrowed_view.stream() != borrowed.stream())
        return fail("admitted borrowed stream lost its handle");

    ninfer::DeviceBuffer timed_work(moved.device(), 1 << 20);
    ninfer::DecodeGraphDefinition timed_def;
    {
        ninfer::DecodeGraphCapture capture(moved.stream());
        if (moved.execution_view().stream() != moved.stream() ||
            moved.transfer_view().stream() != moved.transfer_stream()) {
            return fail("owned execution views changed during stream capture");
        }
        bool rejected_capturing_stream = false;
        try {
            (void)moved.execution_view(moved.stream());
        } catch (const std::logic_error&) { rejected_capturing_stream = true; }
        if (!rejected_capturing_stream) {
            return fail("execution_view(stream) admitted a stream while it was capturing");
        }
        timer.start_external();
        ninfer::fill_bytes_async(timed_work.span(), 0, moved.execution_view());
        timer.record_stop_external();
        timed_def = capture.finish();
    }
    ninfer::DecodeGraphExecutable timed_exec;
    timed_exec.instantiate(timed_def);
    for (int replay = 0; replay < 2; ++replay) {
        timed_exec.launch(moved.stream());
        moved.synchronize();
        if (timer.elapsed_ms() < 0.0f) {
            return fail("Graph timing events lost their replay interval");
        }
    }

    return failures == 0 ? 0 : fail("device test failed");
#endif
}
