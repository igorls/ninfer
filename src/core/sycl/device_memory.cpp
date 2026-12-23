#include "core/device.h"
#include "core/device_memory.h"
#include "core/platform.h"
#include "core/sycl_interop.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    include <dxgi1_4.h>
#    include <wrl/client.h>
#else
#    include <dlfcn.h>
#endif

#if __has_include(<level_zero/zes_api.h>)
#    include <level_zero/zes_api.h>
#    define NINFER_HAS_ZES_HEADERS 1
#else
#    define NINFER_HAS_ZES_HEADERS 0
#endif

namespace ninfer {
namespace {

#if !NINFER_HAS_ZES_HEADERS
// Minimal ABI-stable Level Zero 1.x Sysman declarations so dynamic loading of
// ze_loader.dll / libze_loader.so.1 works even without standalone level_zero headers.
using ze_result_t = std::int32_t;
using ze_bool_t   = std::uint8_t;
constexpr ze_result_t ZE_RESULT_SUCCESS = 0;

using zes_init_flags_t    = std::uint32_t;
using zes_driver_handle_t = struct _zes_driver_handle_t*;
using zes_device_handle_t = struct _zes_device_handle_t*;
using zes_mem_handle_t    = struct _zes_mem_handle_t*;

using zes_structure_type_t = std::uint32_t;
constexpr zes_structure_type_t ZES_STRUCTURE_TYPE_PCI_PROPERTIES = 0x2;
constexpr zes_structure_type_t ZES_STRUCTURE_TYPE_MEM_PROPERTIES = 0xb;
constexpr zes_structure_type_t ZES_STRUCTURE_TYPE_PROCESS_STATE  = 0x16;
constexpr zes_structure_type_t ZES_STRUCTURE_TYPE_MEM_STATE      = 0x1e;

using zes_mem_loc_t = std::uint32_t;
constexpr zes_mem_loc_t ZES_MEM_LOC_SYSTEM = 0;
constexpr zes_mem_loc_t ZES_MEM_LOC_DEVICE = 1;

struct zes_pci_address_t {
    std::uint32_t domain;
    std::uint32_t bus;
    std::uint32_t device;
    std::uint32_t function;
};

struct zes_pci_speed_t {
    std::int32_t gen;
    std::int32_t width;
    std::int64_t maxBandwidth;
};

struct zes_pci_properties_t {
    zes_structure_type_t stype;
    void* pNext;
    zes_pci_address_t address;
    zes_pci_speed_t maxSpeed;
    ze_bool_t haveBandwidthCounters;
    ze_bool_t havePacketCounters;
    ze_bool_t haveReplayCounters;
};

struct zes_mem_properties_t {
    zes_structure_type_t stype;
    void* pNext;
    std::uint32_t type;
    ze_bool_t onSubdevice;
    std::uint32_t subdeviceId;
    zes_mem_loc_t location;
    std::uint64_t physicalSize;
    std::int32_t busWidth;
    std::int32_t numChannels;
};

struct zes_mem_state_t {
    zes_structure_type_t stype;
    void* pNext;
    std::uint32_t health;
    std::uint64_t free;
    std::uint64_t size;
};

struct zes_process_state_t {
    zes_structure_type_t stype;
    void* pNext;
    std::uint32_t processId;
    std::uint64_t memSize;
    std::uint64_t sharedSize;
    std::uint32_t engines;
};
#endif

using FnZesInit                    = ze_result_t (*)(zes_init_flags_t);
using FnZesDriverGet               = ze_result_t (*)(std::uint32_t*, zes_driver_handle_t*);
using FnZesDeviceGet               = ze_result_t (*)(zes_driver_handle_t, std::uint32_t*,
                                                     zes_device_handle_t*);
using FnZesDevicePciGetProperties  = ze_result_t (*)(zes_device_handle_t, zes_pci_properties_t*);
using FnZesDeviceEnumMemoryModules = ze_result_t (*)(zes_device_handle_t, std::uint32_t*,
                                                     zes_mem_handle_t*);
using FnZesMemoryGetProperties     = ze_result_t (*)(zes_mem_handle_t, zes_mem_properties_t*);
using FnZesMemoryGetState          = ze_result_t (*)(zes_mem_handle_t, zes_mem_state_t*);
using FnZesDeviceProcessesGetState = ze_result_t (*)(zes_device_handle_t, std::uint32_t*,
                                                     zes_process_state_t*);

std::string normalize_bdf(std::string bdf) {
    for (char& ch : bdf) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return bdf;
}

std::string format_pci_address(const zes_pci_address_t& addr) {
    char buf[32] = {};
    std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%x", addr.domain, addr.bus, addr.device,
                  addr.function);
    return buf;
}

std::string query_sycl_pci_bdf(const sycl::device& dev) {
    try {
#if defined(SYCL_EXT_INTEL_DEVICE_INFO)
        if (dev.has(sycl::aspect::ext_intel_pci_address)) {
            return normalize_bdf(dev.get_info<sycl::ext::intel::info::device::pci_address>());
        }
#endif
    } catch (...) {}
    return {};
}

class ZeSysmanLoader {
public:
    static ZeSysmanLoader& instance() {
        static ZeSysmanLoader loader;
        return loader;
    }

    const std::string& init_warning() const noexcept { return init_warning_; }

    bool query_device(int device_index, const std::string& target_bdf,
                      const std::string& sycl_device_name, DeviceMemorySnapshot& snapshot) {
        if (!available_) { return false; }

        std::uint32_t driver_count = 0;
        if (fn_driver_get_(&driver_count, nullptr) != ZE_RESULT_SUCCESS || driver_count == 0) {
            return false;
        }
        std::vector<zes_driver_handle_t> drivers(driver_count);
        if (fn_driver_get_(&driver_count, drivers.data()) != ZE_RESULT_SUCCESS) { return false; }

        std::vector<zes_device_handle_t> devices;
        for (const auto driver : drivers) {
            std::uint32_t count = 0;
            if (fn_device_get_(driver, &count, nullptr) != ZE_RESULT_SUCCESS || count == 0) {
                continue;
            }
            const std::size_t base = devices.size();
            devices.resize(base + count);
            if (fn_device_get_(driver, &count, devices.data() + base) != ZE_RESULT_SUCCESS) {
                devices.resize(base);
            }
        }
        if (devices.empty()) { return false; }

        zes_device_handle_t matched = nullptr;
        std::string matched_bdf;
        if (!target_bdf.empty() && fn_pci_props_ != nullptr) {
            for (const auto dev : devices) {
                zes_pci_properties_t pci{};
                pci.stype = ZES_STRUCTURE_TYPE_PCI_PROPERTIES;
                if (fn_pci_props_(dev, &pci) == ZE_RESULT_SUCCESS) {
                    const auto bdf = normalize_bdf(format_pci_address(pci.address));
                    if (bdf == target_bdf) {
                        matched     = dev;
                        matched_bdf = bdf;
                        break;
                    }
                }
            }
        }
        if (matched == nullptr) {
            if (device_index < 0 || static_cast<std::size_t>(device_index) >= devices.size()) {
                return false;
            }
            matched = devices[static_cast<std::size_t>(device_index)];
            if (fn_pci_props_ != nullptr) {
                zes_pci_properties_t pci{};
                pci.stype = ZES_STRUCTURE_TYPE_PCI_PROPERTIES;
                if (fn_pci_props_(matched, &pci) == ZE_RESULT_SUCCESS) {
                    matched_bdf = format_pci_address(pci.address);
                }
            }
        }

        std::uint32_t mem_count = 0;
        if (fn_enum_mem_(matched, &mem_count, nullptr) != ZE_RESULT_SUCCESS || mem_count == 0) {
            return false;
        }
        std::vector<zes_mem_handle_t> modules(mem_count);
        if (fn_enum_mem_(matched, &mem_count, modules.data()) != ZE_RESULT_SUCCESS) {
            return false;
        }

        // Avoid double-counting when a driver exposes both root (onSubdevice == 0)
        // and per-subdevice (onSubdevice != 0) device memory modules.
        struct ModuleReading {
            bool on_subdevice = false;
            std::uint64_t total = 0;
            std::uint64_t free  = 0;
        };
        std::vector<ModuleReading> readings;
        bool has_root_module = false;
        for (const auto mod : modules) {
            zes_mem_properties_t props{};
            props.stype = ZES_STRUCTURE_TYPE_MEM_PROPERTIES;
            if (fn_mem_props_(mod, &props) != ZE_RESULT_SUCCESS ||
                props.location != ZES_MEM_LOC_DEVICE) {
                continue;
            }
            const bool on_subdevice = props.onSubdevice != 0;
            zes_mem_state_t state{};
            state.stype = ZES_STRUCTURE_TYPE_MEM_STATE;
            if (fn_mem_state_(mod, &state) != ZE_RESULT_SUCCESS) { continue; }
            const std::uint64_t mod_total =
                state.size != 0 ? state.size : props.physicalSize;
            if (mod_total == 0) { continue; }
            if (!on_subdevice) { has_root_module = true; }
            readings.push_back({on_subdevice, mod_total, std::min(state.free, mod_total)});
        }

        std::size_t total_device_bytes = 0;
        std::size_t free_device_bytes  = 0;
        bool found_device_module       = false;
        for (const auto& r : readings) {
            if (has_root_module && r.on_subdevice) { continue; }
            total_device_bytes += static_cast<std::size_t>(r.total);
            free_device_bytes += static_cast<std::size_t>(r.free);
            found_device_module = true;
        }
        if (!found_device_module || total_device_bytes == 0) { return false; }

        snapshot.total_bytes      = total_device_bytes;
        snapshot.free_bytes       = free_device_bytes;
        snapshot.used_bytes       = total_device_bytes > free_device_bytes
                                        ? (total_device_bytes - free_device_bytes)
                                        : 0;
        snapshot.is_nvml          = false;
        snapshot.telemetry_source = "ze_sysman";
        snapshot.device_name      = sycl_device_name;
        snapshot.pci_bus_id       = !matched_bdf.empty() ? matched_bdf : target_bdf;

        if (fn_proc_state_ != nullptr) {
            std::uint32_t proc_count = 0;
            if (fn_proc_state_(matched, &proc_count, nullptr) == ZE_RESULT_SUCCESS &&
                proc_count > 0) {
                std::vector<zes_process_state_t> procs(proc_count);
                for (auto& p : procs) { p.stype = ZES_STRUCTURE_TYPE_PROCESS_STATE; }
                if (fn_proc_state_(matched, &proc_count, procs.data()) == ZE_RESULT_SUCCESS) {
                    snapshot.compute_processes.reserve(proc_count);
                    for (std::uint32_t i = 0; i < proc_count; ++i) {
                        snapshot.compute_processes.push_back(ProcessMemoryInfo{
                            .pid        = procs[i].processId,
                            .used_bytes = procs[i].memSize,
                        });
                    }
                }
            }
        }
        return true;
    }

private:
    ZeSysmanLoader() { init_library(); }

    ~ZeSysmanLoader() {
#if defined(_WIN32)
        // Never call FreeLibrary() during static destruction (Windows Loader Lock safety).
#else
        if (so_handle_ != nullptr) { dlclose(so_handle_); }
#endif
    }

    void init_library() {
#if defined(_WIN32)
        dll_module_ = LoadLibraryExW(L"ze_loader.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (dll_module_ == nullptr) { dll_module_ = LoadLibraryW(L"ze_loader.dll"); }
        if (dll_module_ == nullptr) {
            init_warning_ = "Level Zero loader (ze_loader.dll) not found";
            return;
        }
        auto resolve = [this](const char* sym) {
            return reinterpret_cast<void*>(GetProcAddress(dll_module_, sym));
        };
#else
        so_handle_ = dlopen("libze_loader.so.1", RTLD_NOW);
        if (so_handle_ == nullptr) { so_handle_ = dlopen("libze_loader.so", RTLD_NOW); }
        if (so_handle_ == nullptr) {
            init_warning_ = "Level Zero loader (libze_loader.so.1) not found";
            return;
        }
        auto resolve = [this](const char* sym) { return dlsym(so_handle_, sym); };
#endif

        fn_init_       = reinterpret_cast<FnZesInit>(resolve("zesInit"));
        fn_driver_get_ = reinterpret_cast<FnZesDriverGet>(resolve("zesDriverGet"));
        fn_device_get_ = reinterpret_cast<FnZesDeviceGet>(resolve("zesDeviceGet"));
        fn_pci_props_ =
            reinterpret_cast<FnZesDevicePciGetProperties>(resolve("zesDevicePciGetProperties"));
        fn_enum_mem_ =
            reinterpret_cast<FnZesDeviceEnumMemoryModules>(resolve("zesDeviceEnumMemoryModules"));
        fn_mem_props_ =
            reinterpret_cast<FnZesMemoryGetProperties>(resolve("zesMemoryGetProperties"));
        fn_mem_state_ = reinterpret_cast<FnZesMemoryGetState>(resolve("zesMemoryGetState"));
        fn_proc_state_ =
            reinterpret_cast<FnZesDeviceProcessesGetState>(resolve("zesDeviceProcessesGetState"));

        if (!fn_init_ || !fn_driver_get_ || !fn_device_get_ || !fn_enum_mem_ || !fn_mem_props_ ||
            !fn_mem_state_) {
            init_warning_ = "Level Zero loader missing required Sysman (zes*) entry points";
            return;
        }
        if (fn_init_(0) != ZE_RESULT_SUCCESS) {
            init_warning_ = "zesInit(0) failed; Level Zero Sysman unavailable";
            return;
        }
        available_ = true;
    }

#if defined(_WIN32)
    HMODULE dll_module_ = nullptr;
#else
    void* so_handle_ = nullptr;
#endif
    bool available_ = false;
    std::string init_warning_;

    FnZesInit fn_init_                             = nullptr;
    FnZesDriverGet fn_driver_get_                  = nullptr;
    FnZesDeviceGet fn_device_get_                  = nullptr;
    FnZesDevicePciGetProperties fn_pci_props_      = nullptr;
    FnZesDeviceEnumMemoryModules fn_enum_mem_      = nullptr;
    FnZesMemoryGetProperties fn_mem_props_         = nullptr;
    FnZesMemoryGetState fn_mem_state_              = nullptr;
    FnZesDeviceProcessesGetState fn_proc_state_    = nullptr;
};

#if defined(_WIN32)
std::string wide_to_utf8(const wchar_t* wide) {
    if (wide == nullptr || wide[0] == L'\0') { return {}; }
    const int needed = WideCharToMultiByte(CP_UTF8, 0, wide, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 1) { return {}; }
    std::string out(static_cast<std::size_t>(needed - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide, -1, out.data(), needed, nullptr, nullptr);
    return out;
}

bool query_dxgi_intel_memory(int device_index, const std::string& sycl_device_name,
                             const std::string& sysman_warning, DeviceMemorySnapshot& snapshot) {
    if (device_index < 0) { return false; }
    using Microsoft::WRL::ComPtr;
    ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) { return false; }

    struct IntelAdapter {
        ComPtr<IDXGIAdapter1> adapter;
        DXGI_ADAPTER_DESC1 desc{};
    };

    constexpr UINT kIntelVendorId             = 0x8086;
    constexpr std::size_t kDiscreteMinBytes   = 512ULL * 1024ULL * 1024ULL;
    std::vector<LUID> seen_luids;
    std::vector<IntelAdapter> all_intel;
    std::vector<IntelAdapter> discrete_intel;
    for (UINT idx = 0;; ++idx) {
        ComPtr<IDXGIAdapter1> adapter;
        if (factory->EnumAdapters1(idx, &adapter) == DXGI_ERROR_NOT_FOUND) { break; }
        DXGI_ADAPTER_DESC1 desc{};
        if (FAILED(adapter->GetDesc1(&desc))) { continue; }
        if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0) { continue; }
        if (desc.VendorId != kIntelVendorId) { continue; }
        const bool duplicate_luid = std::any_of(
            seen_luids.begin(), seen_luids.end(), [&](const LUID& seen) {
                return seen.LowPart == desc.AdapterLuid.LowPart &&
                       seen.HighPart == desc.AdapterLuid.HighPart;
            });
        if (duplicate_luid) { continue; }
        seen_luids.push_back(desc.AdapterLuid);
        IntelAdapter entry{adapter, desc};
        if (static_cast<std::size_t>(desc.DedicatedVideoMemory) >= kDiscreteMinBytes) {
            discrete_intel.push_back(entry);
        }
        all_intel.push_back(std::move(entry));
    }

    auto& candidates = discrete_intel.empty() ? all_intel : discrete_intel;
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const IntelAdapter& a, const IntelAdapter& b) {
                         return a.desc.DedicatedVideoMemory > b.desc.DedicatedVideoMemory;
                     });
    if (static_cast<std::size_t>(device_index) >= candidates.size()) { return false; }

    const auto& chosen = candidates[static_cast<std::size_t>(device_index)];
    ComPtr<IDXGIAdapter3> adapter3;
    if (FAILED(chosen.adapter.As(&adapter3))) { return false; }
    DXGI_QUERY_VIDEO_MEMORY_INFO mem_info{};
    if (FAILED(adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mem_info))) {
        return false;
    }
    const std::size_t total  = static_cast<std::size_t>(chosen.desc.DedicatedVideoMemory);
    const std::size_t used   = static_cast<std::size_t>(mem_info.CurrentUsage);
    const std::size_t budget = static_cast<std::size_t>(mem_info.Budget);
    const std::size_t free_b =
        budget > used ? std::min<std::size_t>(budget - used, total) : 0;

    snapshot.total_bytes      = total;
    snapshot.used_bytes       = std::min(used, total);
    snapshot.free_bytes       = free_b;
    snapshot.is_nvml          = false;
    snapshot.telemetry_source = "dxgi";
    snapshot.device_name =
        !sycl_device_name.empty() ? sycl_device_name : wide_to_utf8(chosen.desc.Description);
    snapshot.warning = sysman_warning.empty()
                           ? "Using DXGI WDDM local video memory budget fallback"
                           : sysman_warning + "; using DXGI WDDM local video memory budget";
    return true;
}
#endif

struct HostMemoryInfo {
    std::size_t available_bytes = 0;
    std::size_t total_bytes     = 0;
};

HostMemoryInfo query_host_memory() {
    HostMemoryInfo info;
#if defined(_WIN32)
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    if (!GlobalMemoryStatusEx(&memory)) {
        throw std::runtime_error("cannot read system memory availability");
    }
    info.available_bytes = static_cast<std::size_t>(memory.ullAvailPhys);
    info.total_bytes     = static_cast<std::size_t>(memory.ullTotalPhys);
#else
    std::ifstream input("/proc/meminfo");
    std::string key, rest;
    std::uint64_t kib = 0;
    while (input >> key >> kib) {
        std::getline(input, rest);
        if (key == "MemAvailable:") { info.available_bytes = kib * 1024; }
        if (key == "MemTotal:") { info.total_bytes = kib * 1024; }
        if (info.available_bytes && info.total_bytes) { break; }
    }
    if (!info.available_bytes || !info.total_bytes) {
        throw std::runtime_error("cannot read system memory availability");
    }
#endif
    return info;
}

} // namespace

DeviceMemorySnapshot query_device_memory(int device_index) {
    DeviceMemorySnapshot snapshot;
    std::string sycl_name;
    std::string sycl_bdf;
    const sycl::device* sycl_dev = nullptr;

    try {
        sycl_dev  = &sycl_detail::device_at(device_index);
        sycl_name = sycl_dev->get_info<sycl::info::device::name>();
        sycl_bdf  = query_sycl_pci_bdf(*sycl_dev);
    } catch (...) {}

    // 1. Level Zero Sysman (true device-wide physical VRAM & active compute processes)
    if (ZeSysmanLoader::instance().query_device(device_index, sycl_bdf, sycl_name, snapshot)) {
        return snapshot;
    }
    const std::string& sysman_warn = ZeSysmanLoader::instance().init_warning();

    // 2. Windows DXGI WDDM local memory budget fallback
#if defined(_WIN32)
    if (query_dxgi_intel_memory(device_index, sycl_name, sysman_warn, snapshot)) {
        if (snapshot.pci_bus_id.empty()) { snapshot.pci_bus_id = sycl_bdf; }
        return snapshot;
    }
#endif

    // 3. SYCL device info fallback
    if (sycl_dev != nullptr) {
        try {
            const std::size_t total = static_cast<std::size_t>(
                sycl_dev->get_info<sycl::info::device::global_mem_size>());
            std::size_t free_bytes = total;
            bool has_free_query    = false;
#if defined(SYCL_EXT_INTEL_DEVICE_INFO)
            if (sycl_dev->has(sycl::aspect::ext_intel_free_memory)) {
                free_bytes = static_cast<std::size_t>(
                    sycl_dev->get_info<sycl::ext::intel::info::device::free_memory>());
                free_bytes     = std::min(free_bytes, total);
                has_free_query = true;
            }
#endif
            snapshot.total_bytes      = total;
            snapshot.free_bytes       = free_bytes;
            snapshot.used_bytes       = total > free_bytes ? (total - free_bytes) : 0;
            snapshot.is_nvml          = false;
            snapshot.telemetry_source = "sycl";
            snapshot.device_name      = sycl_name;
            snapshot.pci_bus_id       = sycl_bdf;
            snapshot.warning          = has_free_query
                                            ? (sysman_warn + "; using SYCL ext_intel_free_memory")
                                            : (sysman_warn +
                                               "; free VRAM query unavailable, reporting total");
        } catch (...) {}
    }
    return snapshot;
}

PhysicalMemorySnapshot physical_memory_snapshot(Device device) {
    if (!device.is_gpu()) {
        throw std::invalid_argument("physical_memory_snapshot requires a GPU device");
    }
    PhysicalMemorySnapshot snapshot;
    const auto mem                  = query_device_memory(device.index());
    const auto host                 = query_host_memory();
    snapshot.cuda_total_bytes       = mem.total_bytes;
    snapshot.cuda_free_bytes        = mem.free_bytes;
    snapshot.system_available_bytes = host.available_bytes;
    snapshot.system_total_bytes     = host.total_bytes;
    snapshot.shared_physical_memory = NINFER_SHARED_PHYSICAL_MEMORY != 0;
    return snapshot;
}

DeviceMemorySnapshot device_memory_snapshot(Device device) {
    if (!device.is_gpu()) {
        throw std::invalid_argument("device_memory_snapshot requires a GPU device");
    }
    auto snapshot                   = query_device_memory(device.index());
    const auto host                 = query_host_memory();
    snapshot.system_available_bytes = host.available_bytes;
    snapshot.shared_physical_memory = NINFER_SHARED_PHYSICAL_MEMORY != 0;
    return snapshot;
}

std::int64_t device_memory_growth(DeviceMemorySnapshot before, DeviceMemorySnapshot after) {
    return static_cast<std::int64_t>(before.available_bytes()) -
           static_cast<std::int64_t>(after.available_bytes());
}

std::string format_device_memory_bytes(std::size_t bytes) {
    constexpr double kKiB = 1024.0;
    constexpr double kMiB = 1024.0 * kKiB;
    constexpr double kGiB = 1024.0 * kMiB;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    if (bytes >= static_cast<std::size_t>(kGiB)) {
        oss << static_cast<double>(bytes) / kGiB << " GiB";
    } else if (bytes >= static_cast<std::size_t>(kMiB)) {
        oss << static_cast<double>(bytes) / kMiB << " MiB";
    } else if (bytes >= static_cast<std::size_t>(kKiB)) {
        oss << static_cast<double>(bytes) / kKiB << " KiB";
    } else {
        oss << bytes << " B";
    }
    return oss.str();
}

std::string format_insufficient_memory_error(const DeviceMemorySnapshot& mem, int device_index,
                                             std::size_t weight_bytes,
                                             std::size_t desktop_reserve_bytes,
                                             std::size_t additional_required_bytes) {
    const std::size_t total_required =
        weight_bytes + desktop_reserve_bytes + additional_required_bytes;
    const std::size_t deficit =
        total_required > mem.free_bytes ? (total_required - mem.free_bytes) : 0;

    std::ostringstream oss;
    oss << "Insufficient device memory: Another process or OS component holds "
        << format_device_memory_bytes(mem.used_bytes) << " on device " << device_index;
    if (!mem.device_name.empty()) { oss << " (" << mem.device_name << ")"; }
    oss << ".\nThis configuration requires at least " << format_device_memory_bytes(total_required)
        << " (" << format_device_memory_bytes(weight_bytes) << " model weights";
    if (desktop_reserve_bytes > 0) {
        oss << " + " << format_device_memory_bytes(desktop_reserve_bytes) << " desktop reserve";
    }
    if (additional_required_bytes > 0) {
        oss << " + " << format_device_memory_bytes(additional_required_bytes)
            << " minimum runtime capacity";
    }
    oss << "), but only " << format_device_memory_bytes(mem.free_bytes) << " of "
        << format_device_memory_bytes(mem.total_bytes)
        << " total device memory is available (deficit: " << format_device_memory_bytes(deficit)
        << ").\n";

    if (!mem.compute_processes.empty()) {
        oss << "Active compute processes detected on device: ";
        for (std::size_t i = 0; i < mem.compute_processes.size(); ++i) {
            if (i > 0) { oss << ", "; }
            oss << "PID " << mem.compute_processes[i].pid;
            if (mem.compute_processes[i].used_bytes > 0) {
                oss << " (" << format_device_memory_bytes(mem.compute_processes[i].used_bytes)
                    << ")";
            }
        }
        oss << ".\n";
    }

    oss << "Telemetry source: "
        << (mem.telemetry_source.empty() ? "unknown" : mem.telemetry_source) << ".";
    return oss.str();
}

namespace {
std::atomic<std::size_t> g_runtime_desktop_reserve_floor{0};
} // namespace

void set_runtime_desktop_reserve_floor(std::size_t floor_bytes) noexcept {
    g_runtime_desktop_reserve_floor.store(floor_bytes, std::memory_order_relaxed);
}

std::size_t runtime_desktop_reserve_floor() noexcept {
    return g_runtime_desktop_reserve_floor.load(std::memory_order_relaxed);
}

bool check_runtime_desktop_reserve(int device_index, std::size_t additional_bytes,
                                   std::string* error_detail) {
    const std::size_t floor = runtime_desktop_reserve_floor();
    if (floor == 0) { return true; }
    const DeviceMemorySnapshot mem = query_device_memory(device_index);
    if (mem.free_bytes < floor || mem.free_bytes - floor < additional_bytes) {
        if (error_detail != nullptr) {
            std::ostringstream oss;
            oss << "Device memory allocation of " << format_device_memory_bytes(additional_bytes)
                << " would breach runtime desktop reserve floor of "
                << format_device_memory_bytes(floor)
                << " (available: " << format_device_memory_bytes(mem.free_bytes)
                << ", remaining after allocation: "
                << (mem.free_bytes > additional_bytes
                        ? format_device_memory_bytes(mem.free_bytes - additional_bytes)
                        : "0 B")
                << ").";
            *error_detail = oss.str();
        }
        return false;
    }
    return true;
}

} // namespace ninfer
