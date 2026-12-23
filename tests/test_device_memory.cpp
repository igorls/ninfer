#include "core/device_memory.h"
#include "core/memory.h"
#include "core/platform.h"

#include <cassert>
#include <iostream>
#include <string>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

} // namespace

int main() {
    int failures = 0;

    std::cout << "[test_device_memory] Running byte formatting tests...\n";
    failures += check(ninfer::format_device_memory_bytes(0) == "0 B", "format 0 B");
    failures += check(ninfer::format_device_memory_bytes(1024) == "1.00 KiB", "format 1 KiB");
    failures += check(ninfer::format_device_memory_bytes(1048576) == "1.00 MiB", "format 1 MiB");
    failures +=
        check(ninfer::format_device_memory_bytes(8ULL * 1024ULL * 1024ULL * 1024ULL) == "8.00 GiB",
              "format 8 GiB");

    std::cout
        << "[test_device_memory] Running insufficient memory error message formatting test...\n";
    ninfer::DeviceMemorySnapshot mock_snap{
        .free_bytes  = 24ULL * 1024ULL * 1024ULL * 1024ULL,
        .total_bytes = 96ULL * 1024ULL * 1024ULL * 1024ULL,
        .used_bytes  = 72ULL * 1024ULL * 1024ULL * 1024ULL,
#if NINFER_BACKEND_CUDA
        .is_nvml     = true,
        .device_name = "NVIDIA RTX PRO 6000 Blackwell",
        .pci_bus_id  = "00000000:01:00.0",
#else
        .is_nvml          = false,
        .telemetry_source = "ze_sysman",
        .device_name      = "Intel(R) Arc(TM) Pro B70 Graphics",
        .pci_bus_id       = "0000:03:00.0",
#endif
        .warning = "",
        .compute_processes =
            {
                ninfer::ProcessMemoryInfo{.pid        = 14788,
                                          .used_bytes = 70ULL * 1024ULL * 1024ULL * 1024ULL},
            },
    };

    const std::string err_msg = ninfer::format_insufficient_memory_error(
        mock_snap, 0, 71ULL * 1024ULL * 1024ULL * 1024ULL, 8ULL * 1024ULL * 1024ULL * 1024ULL);
    std::cout << "Generated Error Message Preview:\n" << err_msg << "\n\n";

    failures +=
        check(err_msg.find("Another process or OS component holds 72.00 GiB") != std::string::npos,
              "error message reports other process usage");
    failures += check(
        err_msg.find(
            "requires at least 79.00 GiB (71.00 GiB model weights + 8.00 GiB desktop reserve)") !=
            std::string::npos,
        "error message reports required weights + reserve");
    failures +=
        check(err_msg.find("only 24.00 GiB of 96.00 GiB total device memory is available") !=
                  std::string::npos,
              "error message reports free of total memory");
    failures += check(err_msg.find("deficit: 55.00 GiB") != std::string::npos,
                      "error message reports exact deficit");
    failures += check(err_msg.find("PID 14788") != std::string::npos,
                      "error message reports competing PID");
#if NINFER_BACKEND_CUDA
    failures += check(err_msg.find("NVML device-wide query") != std::string::npos,
                      "error message reports NVML telemetry source");
#else
    failures += check(err_msg.find("Telemetry source: ze_sysman") != std::string::npos,
                      "error message reports SYCL telemetry source");
#endif

    std::cout << "[test_device_memory] Querying live device memory on device 0...\n";
    ninfer::DeviceMemorySnapshot live_snap = ninfer::query_device_memory(0);
    std::cout << "  Device name:  " << live_snap.device_name << '\n';
    std::cout << "  PCI bus ID:   " << live_snap.pci_bus_id << '\n';
    std::cout << "  Source:       " << live_snap.telemetry_source << '\n';
    std::cout << "  Total VRAM:   " << ninfer::format_device_memory_bytes(live_snap.total_bytes)
              << '\n';
    std::cout << "  Free VRAM:    " << ninfer::format_device_memory_bytes(live_snap.free_bytes)
              << '\n';
    std::cout << "  Used VRAM:    " << ninfer::format_device_memory_bytes(live_snap.used_bytes)
              << '\n';
    std::cout << "  Active procs: " << live_snap.compute_processes.size() << '\n';
    for (const auto& proc : live_snap.compute_processes) {
        std::cout << "    PID " << proc.pid
                  << " (used: " << ninfer::format_device_memory_bytes(proc.used_bytes) << ")\n";
    }

    failures += check(live_snap.total_bytes > 0, "total VRAM > 0");
    failures += check(live_snap.free_bytes <= live_snap.total_bytes, "free VRAM <= total VRAM");
#if NINFER_BACKEND_CUDA
    failures += check(live_snap.is_nvml, "live query resolved via NVML");
#else
    failures += check(!live_snap.device_name.empty(), "device_name populated");
    failures += check(live_snap.telemetry_source == "ze_sysman" ||
                          live_snap.telemetry_source == "dxgi" ||
                          live_snap.telemetry_source == "sycl",
                      "live query resolved via Level Zero Sysman, DXGI, or SYCL fallback");
    const auto phys = ninfer::physical_memory_snapshot(ninfer::Device::sycl(0));
    failures += check(phys.cuda_total_bytes == live_snap.total_bytes &&
                          phys.system_total_bytes > 0 && phys.system_available_bytes > 0 &&
                          !phys.shared_physical_memory,
                      "physical_memory_snapshot populated GPU and host memory");
#endif

    if (failures == 0) {
        std::cout << "\nALL TESTS PASSED.\n";
        return 0;
    }
    std::cerr << "\nTESTS FAILED with " << failures << " errors.\n";
    return 1;
}
