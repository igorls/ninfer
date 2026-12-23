#pragma once

// Device-wide memory through one Intel Level Zero Sysman session held for the
// supervisor's lifetime. ze_loader.dll (Windows) or libze_loader.so.1 (Linux) is
// resolved at runtime with zero link or SDK header dependency, matching
// nvml_memory.hpp. When Level Zero is unavailable, callers fall back to WDDM
// adapter counters on Windows rather than spawning nvidia-smi.

#include "logic.hpp"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#include <fstream>
#include <map>
#include <nlohmann/json.hpp>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace ninfer::supervisor {

namespace detail::l0 {

#ifdef _WIN32
#define NINFER_ZE_APICALL __cdecl
#else
#define NINFER_ZE_APICALL
#endif

using ze_result_t                 = std::uint32_t;
using ze_bool_t                   = std::uint8_t;
using zes_init_flags_t            = std::uint32_t;
using ze_structure_type_t         = std::uint32_t;
using zes_structure_type_t        = std::uint32_t;
using ze_device_type_t            = std::uint32_t;
using zes_device_type_t           = std::uint32_t;
using ze_device_property_flags_t  = std::uint32_t;
using zes_device_property_flags_t = std::uint32_t;
using zes_mem_type_t              = std::uint32_t;
using zes_mem_loc_t               = std::uint32_t;
using zes_mem_health_t            = std::uint32_t;
using zes_engine_type_flags_t     = std::uint32_t;

struct zes_driver_handle_st;
struct zes_device_handle_st;
struct zes_mem_handle_st;
using zes_driver_handle_t = zes_driver_handle_st*;
using zes_device_handle_t = zes_device_handle_st*;
using zes_mem_handle_t    = zes_mem_handle_st*;

inline constexpr ze_result_t kResultSuccess                 = 0x0u;
inline constexpr ze_result_t kResultErrorDeviceLost         = 0x70000001u;
inline constexpr ze_result_t kResultErrorUnsupportedFeature = 0x78000003u;
inline constexpr ze_result_t kResultErrorInvalidSize        = 0x78000008u;

inline constexpr zes_structure_type_t kStypeDeviceProperties    = 0x1u;
inline constexpr zes_structure_type_t kStypeMemProperties       = 0xbu;
inline constexpr zes_structure_type_t kStypeProcessState        = 0x16u;
inline constexpr zes_structure_type_t kStypeMemState            = 0x1eu;
inline constexpr zes_structure_type_t kStypeDeviceExtProperties = 0x2du;

inline constexpr ze_device_type_t kDeviceTypeGpu                      = 1u;
inline constexpr ze_device_property_flags_t kDevicePropertyIntegrated = 1u << 0;
inline constexpr zes_mem_loc_t kMemLocDevice                          = 1u;

inline constexpr std::size_t kMaxDeviceUuidSize  = 16;
inline constexpr std::size_t kMaxDeviceName      = 256;
inline constexpr std::size_t kStringPropertySize = 64;

struct ze_device_uuid_t {
    std::uint8_t id[kMaxDeviceUuidSize];
};

struct ze_device_properties_t {
    ze_structure_type_t stype;
    void* pNext;
    ze_device_type_t type;
    std::uint32_t vendorId;
    std::uint32_t deviceId;
    ze_device_property_flags_t flags;
    std::uint32_t subdeviceId;
    std::uint32_t coreClockRate;
    std::uint64_t maxMemAllocSize;
    std::uint32_t maxHardwareContexts;
    std::uint32_t maxCommandQueuePriority;
    std::uint32_t numThreadsPerEU;
    std::uint32_t physicalEUSimdWidth;
    std::uint32_t numEUsPerSubslice;
    std::uint32_t numSubslicesPerSlice;
    std::uint32_t numSlices;
    std::uint64_t timerResolution;
    std::uint32_t timestampValidBits;
    std::uint32_t kernelTimestampValidBits;
    ze_device_uuid_t uuid;
    char name[kMaxDeviceName];
};

struct zes_device_properties_t {
    zes_structure_type_t stype;
    void* pNext;
    ze_device_properties_t core;
    std::uint32_t numSubdevices;
    char serialNumber[kStringPropertySize];
    char boardNumber[kStringPropertySize];
    char brandName[kStringPropertySize];
    char modelName[kStringPropertySize];
    char vendorName[kStringPropertySize];
    char driverVersion[kStringPropertySize];
};

struct zes_device_ext_properties_t {
    zes_structure_type_t stype;
    void* pNext;
    ze_device_uuid_t uuid;
    zes_device_type_t type;
    zes_device_property_flags_t flags;
};

struct zes_mem_properties_t {
    zes_structure_type_t stype;
    void* pNext;
    zes_mem_type_t type;
    ze_bool_t onSubdevice;
    std::uint32_t subdeviceId;
    zes_mem_loc_t location;
    std::uint64_t physicalSize;
    std::int32_t busWidth;
    std::int32_t numChannels;
};

struct zes_mem_state_t {
    zes_structure_type_t stype;
    const void* pNext;
    zes_mem_health_t health;
    std::uint64_t free;
    std::uint64_t size;
};

struct zes_process_state_t {
    zes_structure_type_t stype;
    const void* pNext;
    std::uint32_t processId;
    std::uint64_t memSize;
    std::uint64_t sharedSize;
    zes_engine_type_flags_t engines;
};

using FnZesInit = ze_result_t(NINFER_ZE_APICALL*)(zes_init_flags_t);
using FnZesDriverGet =
    ze_result_t(NINFER_ZE_APICALL*)(std::uint32_t*, zes_driver_handle_t*);
using FnZesDeviceGet =
    ze_result_t(NINFER_ZE_APICALL*)(zes_driver_handle_t, std::uint32_t*, zes_device_handle_t*);
using FnZesDeviceGetProperties =
    ze_result_t(NINFER_ZE_APICALL*)(zes_device_handle_t, zes_device_properties_t*);
using FnZesDeviceEnumMemoryModules =
    ze_result_t(NINFER_ZE_APICALL*)(zes_device_handle_t, std::uint32_t*, zes_mem_handle_t*);
using FnZesMemoryGetProperties =
    ze_result_t(NINFER_ZE_APICALL*)(zes_mem_handle_t, zes_mem_properties_t*);
using FnZesMemoryGetState =
    ze_result_t(NINFER_ZE_APICALL*)(zes_mem_handle_t, zes_mem_state_t*);
using FnZesDeviceProcessesGetState =
    ze_result_t(NINFER_ZE_APICALL*)(zes_device_handle_t, std::uint32_t*, zes_process_state_t*);

#undef NINFER_ZE_APICALL

} // namespace detail::l0

class LevelZeroMemory {
public:
    LevelZeroMemory() = default;
    LevelZeroMemory(const LevelZeroMemory&)            = delete;
    LevelZeroMemory& operator=(const LevelZeroMemory&) = delete;

    // ok=false with `error` set when Level Zero Sysman is unavailable or cannot read VRAM.
    [[nodiscard]] NvidiaMemory query(int device, std::uint32_t preferred_device_id = 0) {
        NvidiaMemory out;
        std::lock_guard lock(mu_);
        if (!ensure_session(out.error)) { return out; }
        if (device < 0) {
            out.error = "Level Zero device index is negative";
            return out;
        }
        CachedDevice* entry = resolve_device_locked(device, preferred_device_id, out.error);
        if (entry == nullptr) { return out; }

        if (!sample_device_locked(*entry, out)) {
            if (entry->lost) {
                // Re-enumerate once after a driver reset / device-lost event.
                devices_.clear();
                devices_loaded_ = false;
                entry = resolve_device_locked(device, preferred_device_id, out.error);
                if (entry == nullptr || !sample_device_locked(*entry, out)) { return out; }
            } else {
                return out;
            }
        }
        out.ok     = true;
        out.index  = device;
        out.source = "level_zero";
        return out;
    }

#ifndef _WIN32
    nlohmann::json processes(int device, std::uint32_t preferred_device_id = 0) {
        nlohmann::json result = {{"ok", false}, {"apps", nlohmann::json::array()}};
        std::lock_guard lock(mu_);
        std::string err;
        if (!ensure_session(err)) {
            result["error"] = err;
            return result;
        }
        if (device_processes_ == nullptr) {
            result["error"] = "Level Zero per-process memory unavailable";
            return result;
        }
        if (device < 0) {
            result["error"] = "Level Zero device index is negative";
            return result;
        }
        CachedDevice* entry = resolve_device_locked(device, preferred_device_id, err);
        if (entry == nullptr) {
            result["error"] = err;
            return result;
        }
        std::uint32_t count = 0;
        detail::l0::ze_result_t rc = device_processes_(entry->handle, &count, nullptr);
        if (rc == detail::l0::kResultErrorUnsupportedFeature) {
            result["error"] = "Level Zero per-process memory unsupported by driver";
            return result;
        }
        if (rc != detail::l0::kResultSuccess) {
            result["error"] = error_text("zesDeviceProcessesGetState", rc);
            return result;
        }
        std::vector<detail::l0::zes_process_state_t> rows;
        if (count > 0) {
            std::uint32_t cap = count + 8;
            for (int attempt = 0; attempt < 3; ++attempt) {
                rows.assign(cap, detail::l0::zes_process_state_t{});
                for (auto& r : rows) { r.stype = detail::l0::kStypeProcessState; }
                count = cap;
                rc    = device_processes_(entry->handle, &count, rows.data());
                if (rc == detail::l0::kResultSuccess) { break; }
                if (rc == detail::l0::kResultErrorInvalidSize) {
                    cap = std::max(cap * 2u, count + 8u);
                    continue;
                }
                result["error"] = error_text("zesDeviceProcessesGetState", rc);
                return result;
            }
            if (rc != detail::l0::kResultSuccess) {
                result["error"] = error_text("zesDeviceProcessesGetState", rc);
                return result;
            }
        }
        std::map<std::uint32_t, std::uint64_t> usage;
        for (std::uint32_t i = 0; i < count && i < rows.size(); ++i) {
            if (rows[i].memSize > 0) { usage[rows[i].processId] += rows[i].memSize; }
        }
        for (const auto& [pid, bytes] : usage) {
            std::string name;
            std::ifstream comm("/proc/" + std::to_string(pid) + "/comm");
            if (!std::getline(comm, name)) { name = "Process " + std::to_string(pid); }
            result["apps"].push_back({{"pid", pid}, {"name", name}, {"dedicated_bytes", bytes}});
        }
        result["ok"] = true;
        return result;
    }
#endif

    [[nodiscard]] bool available() {
        std::lock_guard lock(mu_);
        std::string ignored;
        return ensure_session(ignored);
    }

private:
    struct CachedMemoryModule {
        detail::l0::zes_mem_handle_t handle = nullptr;
        bool device_local                   = false;
        bool on_subdevice                   = false;
        std::uint64_t physical_size_bytes   = 0;
    };

    struct CachedDevice {
        detail::l0::zes_device_handle_t handle = nullptr;
        std::uint32_t vendor_id                = 0;
        std::uint32_t device_id                = 0;
        bool integrated                        = false;
        std::string name;
        std::vector<CachedMemoryModule> modules;
        bool modules_loaded = false;
        bool lost           = false;
    };

#ifdef _WIN32
    HMODULE library_ = nullptr;
    auto lookup(const char* name) const { return GetProcAddress(library_, name); }
#else
    void* library_ = nullptr;
    void* lookup(const char* name) const { return dlsym(library_, name); }
#endif

    static constexpr auto kRetry = std::chrono::minutes(10);

    static std::string error_text(const char* fn, detail::l0::ze_result_t rc) {
        char buf[32]{};
        std::snprintf(buf, sizeof(buf), "0x%x", static_cast<unsigned>(rc));
        return std::string(fn) + " failed (" + buf + ")";
    }

    static std::string sanitize_prop_string(const char* raw, std::size_t max_len) {
        if (raw == nullptr) { return {}; }
        std::size_t len = 0;
        while (len < max_len && raw[len] != '\0') { ++len; }
        const std::string_view sv = trim_sv(std::string_view(raw, len));
        if (sv.empty() || sv == "unknown" || sv == "Unknown") { return {}; }
        return std::string(sv);
    }

    static std::string pick_device_name(const detail::l0::zes_device_properties_t& props) {
        if (auto model = sanitize_prop_string(props.modelName, detail::l0::kStringPropertySize);
            !model.empty()) {
            return model;
        }
        if (auto core = sanitize_prop_string(props.core.name, detail::l0::kMaxDeviceName);
            !core.empty()) {
            return core;
        }
        return sanitize_prop_string(props.brandName, detail::l0::kStringPropertySize);
    }

    bool ensure_session(std::string& error) {
        if (initialized_) { return true; }
        const auto now = std::chrono::steady_clock::now();
        if (attempted_ && now - failed_at_ < kRetry) {
            error = failure_;
            return false;
        }
        attempted_ = true;
        failed_at_ = now;
        if (library_ == nullptr) {
#ifdef _WIN32
            library_ = LoadLibraryExW(L"ze_loader.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
            library_ = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_LOCAL);
#endif
        }
        if (library_ == nullptr) {
            failure_ = "Intel Level Zero loader library not found";
            error    = failure_;
            return false;
        }
        const auto init = reinterpret_cast<detail::l0::FnZesInit>(lookup("zesInit"));
        driver_get_     = reinterpret_cast<detail::l0::FnZesDriverGet>(lookup("zesDriverGet"));
        device_get_     = reinterpret_cast<detail::l0::FnZesDeviceGet>(lookup("zesDeviceGet"));
        device_props_ =
            reinterpret_cast<detail::l0::FnZesDeviceGetProperties>(lookup("zesDeviceGetProperties"));
        enum_mem_ = reinterpret_cast<detail::l0::FnZesDeviceEnumMemoryModules>(
            lookup("zesDeviceEnumMemoryModules"));
        mem_props_ =
            reinterpret_cast<detail::l0::FnZesMemoryGetProperties>(lookup("zesMemoryGetProperties"));
        mem_state_ =
            reinterpret_cast<detail::l0::FnZesMemoryGetState>(lookup("zesMemoryGetState"));
        device_processes_ = reinterpret_cast<detail::l0::FnZesDeviceProcessesGetState>(
            lookup("zesDeviceProcessesGetState"));

        if (init == nullptr || driver_get_ == nullptr || device_get_ == nullptr ||
            device_props_ == nullptr || enum_mem_ == nullptr || mem_props_ == nullptr ||
            mem_state_ == nullptr) {
            failure_ = "Level Zero loader lacks the required Sysman entry points";
            error    = failure_;
            return false;
        }
        const detail::l0::ze_result_t rc = init(0);
        if (rc != detail::l0::kResultSuccess) {
            failure_ = error_text("zesInit", rc);
            error    = failure_;
            return false;
        }
        initialized_ = true; // never shut down: the session lives as long as the supervisor
        return true;
    }

    bool ensure_devices_locked(std::string& error) {
        if (devices_loaded_) {
            if (devices_.empty()) {
                error = "no Level Zero GPU devices found";
                return false;
            }
            return true;
        }
        std::uint32_t drv_count = 0;
        detail::l0::ze_result_t rc = driver_get_(&drv_count, nullptr);
        if (rc != detail::l0::kResultSuccess) {
            error = error_text("zesDriverGet", rc);
            return false;
        }
        if (drv_count == 0) {
            error = "no Level Zero Sysman drivers found";
            return false;
        }
        std::vector<detail::l0::zes_driver_handle_t> drivers(drv_count, nullptr);
        rc = driver_get_(&drv_count, drivers.data());
        if (rc != detail::l0::kResultSuccess) {
            error = error_text("zesDriverGet", rc);
            return false;
        }

        std::vector<CachedDevice> discovered;
        for (std::uint32_t d = 0; d < drv_count; ++d) {
            std::uint32_t dev_count = 0;
            if (device_get_(drivers[d], &dev_count, nullptr) != detail::l0::kResultSuccess ||
                dev_count == 0) {
                continue;
            }
            std::vector<detail::l0::zes_device_handle_t> devs(dev_count, nullptr);
            if (device_get_(drivers[d], &dev_count, devs.data()) != detail::l0::kResultSuccess) {
                continue;
            }
            for (std::uint32_t i = 0; i < dev_count; ++i) {
                detail::l0::zes_device_properties_t props{};
                props.stype = detail::l0::kStypeDeviceProperties;
                detail::l0::zes_device_ext_properties_t ext{};
                ext.stype   = detail::l0::kStypeDeviceExtProperties;
                props.pNext = &ext;
                if (device_props_(devs[i], &props) != detail::l0::kResultSuccess) { continue; }
                const detail::l0::ze_device_type_t dev_type =
                    ext.type != 0 ? ext.type : props.core.type;
                if (dev_type != detail::l0::kDeviceTypeGpu) { continue; }
                const detail::l0::ze_device_property_flags_t flags =
                    ext.type != 0 ? ext.flags : props.core.flags;
                CachedDevice dev;
                dev.handle     = devs[i];
                dev.vendor_id  = props.core.vendorId;
                dev.device_id  = props.core.deviceId;
                dev.integrated = (flags & detail::l0::kDevicePropertyIntegrated) != 0;
                dev.name       = pick_device_name(props);
                discovered.push_back(std::move(dev));
            }
        }
        // Prefer discrete GPUs ahead of integrated GPUs, preserving enumeration order on ties.
        std::stable_sort(discovered.begin(), discovered.end(),
                         [](const CachedDevice& a, const CachedDevice& b) {
                             return !a.integrated && b.integrated;
                         });
        devices_        = std::move(discovered);
        devices_loaded_ = true;
        if (devices_.empty()) {
            error = "no Level Zero GPU devices found";
            return false;
        }
        return true;
    }

    CachedDevice* resolve_device_locked(int device, std::uint32_t preferred_device_id,
                                        std::string& error) {
        if (!ensure_devices_locked(error)) { return nullptr; }
        const std::size_t idx = static_cast<std::size_t>(device);
        if (preferred_device_id != 0) {
            bool any_has_device_id = false;
            std::size_t seen       = 0;
            for (auto& d : devices_) {
                if (d.device_id != 0) { any_has_device_id = true; }
                if (d.device_id == preferred_device_id) {
                    if (seen++ == idx) { return &d; }
                }
            }
            if (any_has_device_id) {
                error = "Level Zero GPU matching DXGI device id not found at index " +
                        std::to_string(device);
                return nullptr;
            }
        }
        if (idx >= devices_.size()) {
            error = "Level Zero GPU index " + std::to_string(device) + " out of range";
            return nullptr;
        }
        return &devices_[idx];
    }

    bool ensure_modules_locked(CachedDevice& dev, std::string& error) {
        if (dev.modules_loaded) {
            if (dev.modules.empty()) {
                error = "Level Zero memory module properties unavailable";
                return false;
            }
            return true;
        }
        std::uint32_t mem_count = 0;
        detail::l0::ze_result_t rc = enum_mem_(dev.handle, &mem_count, nullptr);
        if (rc != detail::l0::kResultSuccess) {
            if (rc == detail::l0::kResultErrorDeviceLost) { dev.lost = true; }
            error = error_text("zesDeviceEnumMemoryModules", rc);
            return false;
        }
        if (mem_count == 0) {
            error = "Level Zero device exposes no Sysman memory modules";
            return false;
        }
        std::vector<detail::l0::zes_mem_handle_t> handles(mem_count, nullptr);
        rc = enum_mem_(dev.handle, &mem_count, handles.data());
        if (rc != detail::l0::kResultSuccess) {
            if (rc == detail::l0::kResultErrorDeviceLost) { dev.lost = true; }
            error = error_text("zesDeviceEnumMemoryModules", rc);
            return false;
        }
        dev.modules.clear();
        dev.modules.reserve(mem_count);
        for (std::uint32_t m = 0; m < mem_count; ++m) {
            detail::l0::zes_mem_properties_t mp{};
            mp.stype = detail::l0::kStypeMemProperties;
            if (mem_props_(handles[m], &mp) != detail::l0::kResultSuccess) { continue; }
            CachedMemoryModule mod;
            mod.handle              = handles[m];
            mod.device_local        = (mp.location == detail::l0::kMemLocDevice);
            mod.on_subdevice        = (mp.onSubdevice != 0);
            mod.physical_size_bytes = mp.physicalSize;
            dev.modules.push_back(mod);
        }
        dev.modules_loaded = true;
        if (dev.modules.empty()) {
            error = "Level Zero memory module properties unavailable";
            return false;
        }
        return true;
    }

    bool sample_device_locked(CachedDevice& dev, NvidiaMemory& out) {
        dev.lost = false;
        if (!ensure_modules_locked(dev, out.error)) { return false; }
        std::vector<LevelZeroMemoryModule> readings;
        readings.reserve(dev.modules.size());
        for (const auto& mod : dev.modules) {
            if (!mod.device_local) { continue; }
            detail::l0::zes_mem_state_t ms{};
            ms.stype = detail::l0::kStypeMemState;
            const detail::l0::ze_result_t rc = mem_state_(mod.handle, &ms);
            if (rc != detail::l0::kResultSuccess) {
                if (rc == detail::l0::kResultErrorDeviceLost) { dev.lost = true; }
                out.error = error_text("zesMemoryGetState", rc);
                return false;
            }
            LevelZeroMemoryModule reading;
            reading.device_local        = mod.device_local;
            reading.on_subdevice        = mod.on_subdevice;
            reading.physical_size_bytes = mod.physical_size_bytes;
            reading.size_bytes          = ms.size;
            reading.free_bytes          = ms.free;
            readings.push_back(reading);
        }
        std::uint64_t total_bytes = 0;
        std::uint64_t free_bytes  = 0;
        if (!aggregate_level_zero_memory(readings, total_bytes, free_bytes)) {
            out.error = "Level Zero reported no device-local VRAM";
            return false;
        }
        const std::uint64_t used_bytes = total_bytes >= free_bytes ? (total_bytes - free_bytes) : 0;
        out.name      = dev.name;
        out.used_mib  = used_bytes / (1024ull * 1024ull);
        out.total_mib = total_bytes / (1024ull * 1024ull);
        out.error.clear();
        return true;
    }

    std::mutex mu_;
    detail::l0::FnZesDriverGet driver_get_               = nullptr;
    detail::l0::FnZesDeviceGet device_get_               = nullptr;
    detail::l0::FnZesDeviceGetProperties device_props_   = nullptr;
    detail::l0::FnZesDeviceEnumMemoryModules enum_mem_   = nullptr;
    detail::l0::FnZesMemoryGetProperties mem_props_      = nullptr;
    detail::l0::FnZesMemoryGetState mem_state_           = nullptr;
    detail::l0::FnZesDeviceProcessesGetState device_processes_ = nullptr;
    bool initialized_    = false;
    bool attempted_      = false;
    bool devices_loaded_ = false;
    std::chrono::steady_clock::time_point failed_at_{};
    std::string failure_;
    std::vector<CachedDevice> devices_;
};

} // namespace ninfer::supervisor
