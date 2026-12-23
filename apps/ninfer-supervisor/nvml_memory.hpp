#pragma once

#include "logic.hpp"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#include <fstream>
#include <map>
#include <vector>
#include <nlohmann/json.hpp>
#endif
#if defined(__has_include)
#if __has_include(<nvml.h>)
#define NINFER_SUPERVISOR_HAS_NVML_H 1
#endif
#endif

#if defined(NINFER_SUPERVISOR_HAS_NVML_H)
#include <nvml.h>
#else
// Minimal ABI-stable NVML C declarations so the supervisor builds on non-CUDA
// toolchains (e.g. Intel SYCL hosts) while keeping runtime nvml.dll / libnvidia-ml
// loading intact.
typedef struct nvmlDevice_st* nvmlDevice_t;
typedef enum nvmlReturn_enum {
    NVML_SUCCESS                 = 0,
    NVML_ERROR_NOT_SUPPORTED     = 3,
    NVML_ERROR_INSUFFICIENT_SIZE = 7,
} nvmlReturn_t;
typedef struct nvmlMemory_st {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
} nvmlMemory_t;
typedef struct nvmlProcessInfo_st {
    unsigned int pid;
    unsigned long long usedGpuMemory;
    unsigned int gpuInstanceId;
    unsigned int computeInstanceId;
} nvmlProcessInfo_t;
inline constexpr unsigned int NVML_DEVICE_NAME_V2_BUFFER_SIZE = 96;
inline constexpr unsigned long long NVML_VALUE_NOT_AVAILABLE  = ~0ULL;
#endif

#include <chrono>
#include <mutex>
#include <string>
#include <unordered_map>

namespace ninfer::supervisor {

// Device-wide memory through one NVML session held for the supervisor's lifetime.
// nvidia-smi was spawned once per second before: ~51 ms of process start per sample, a
// window-station-dependent child that fails with 0xc0000142 during logoff, and one new NVML
// session per call. Opening NVML once and reusing the device handle costs a few microseconds
// per sample. nvml.dll is resolved from System32 at runtime, so the binary keeps no link
// dependency on it; when it cannot load, the caller falls back to nvidia-smi.
class NvmlMemory {
public:
    NvmlMemory() = default;
    NvmlMemory(const NvmlMemory&)            = delete;
    NvmlMemory& operator=(const NvmlMemory&) = delete;

    // ok=false with `error` set when NVML is unavailable or the device cannot be read.
    [[nodiscard]] NvidiaMemory query(int device) {
        NvidiaMemory out;
        std::lock_guard lock(mu_);
        if (!ensure_session(out.error)) { return out; }
        nvmlDevice_t handle = nullptr;
        if (auto it = handles_.find(device); it != handles_.end()) {
            handle = it->second;
        } else {
            const nvmlReturn_t rc = get_handle_(static_cast<unsigned>(device), &handle);
            if (rc != NVML_SUCCESS) {
                out.error = "nvmlDeviceGetHandleByIndex: " + error_text(rc);
                return out;
            }
            handles_.emplace(device, handle);
        }
        nvmlMemory_t memory{};
        const nvmlReturn_t rc = get_memory_(handle, &memory);
        if (rc != NVML_SUCCESS) {
            out.error = "nvmlDeviceGetMemoryInfo: " + error_text(rc);
            return out;
        }
        if (get_name_) {
            char name[NVML_DEVICE_NAME_V2_BUFFER_SIZE]{};
            if (get_name_(handle, name, sizeof(name)) == NVML_SUCCESS) out.name = name;
        }
        out.ok        = true;
        out.index     = device;
        out.source    = "nvml";
        out.used_mib  = memory.used / (1024ull * 1024ull);
        out.total_mib = memory.total / (1024ull * 1024ull);
        return out;
    }

#ifndef _WIN32
    nlohmann::json processes(int device) {
        nlohmann::json result = {{"ok", false}, {"apps", nlohmann::json::array()}};
        std::lock_guard lock(mu_);
        // query() resolved this device during this sample.
        const auto it = handles_.find(device);
        if (it == handles_.end()) {
            result["error"] = "NVML device unavailable";
            return result;
        }
        using Query = nvmlReturn_t (*)(nvmlDevice_t, unsigned*, nvmlProcessInfo_t*);
        std::map<unsigned, std::optional<unsigned long long>> usage;
        bool supported = false;
        for (auto symbol : {"nvmlDeviceGetComputeRunningProcesses_v3", "nvmlDeviceGetGraphicsRunningProcesses_v3"}) {
            auto query = reinterpret_cast<Query>(lookup(symbol));
            if (!query) continue;
            std::vector<nvmlProcessInfo_t> rows(16);
            unsigned count;
            nvmlReturn_t rc;
            do {
                count = static_cast<unsigned>(rows.size());
                rc = query(it->second, &count, rows.data());
                if (rc == NVML_ERROR_INSUFFICIENT_SIZE) rows.resize(count + 8);
            } while (rc == NVML_ERROR_INSUFFICIENT_SIZE);
            if (rc == NVML_ERROR_NOT_SUPPORTED) continue;
            if (rc != NVML_SUCCESS) {
                result["error"] = error_text(rc);
                return result;
            }
            supported = true;
            for (unsigned i = 0; i < count; ++i) {
                const auto& row = rows[i];
                auto& bytes = usage[row.pid];
                if (row.usedGpuMemory != static_cast<unsigned long long>(NVML_VALUE_NOT_AVAILABLE))
                    bytes = std::max(bytes.value_or(0), row.usedGpuMemory);
            }
        }
        for (const auto& [pid, bytes] : usage) {
            std::string name;
            std::ifstream comm("/proc/" + std::to_string(pid) + "/comm");
            if (!std::getline(comm, name)) name = "Process " + std::to_string(pid);
            result["apps"].push_back({{"pid", pid}, {"name", name}, {"dedicated_bytes", bytes ? nlohmann::json(*bytes) : nlohmann::json(nullptr)}});
        }
        result["ok"] = supported;
        if (!supported) result["error"] = "NVML per-process memory unavailable";
        return result;
    }
#endif

    [[nodiscard]] bool available() {
        std::lock_guard lock(mu_);
        std::string ignored;
        return ensure_session(ignored);
    }

private:
    using FnInit      = nvmlReturn_t (*)();
    using FnHandle    = nvmlReturn_t (*)(unsigned int, nvmlDevice_t*);
    using FnMemory    = nvmlReturn_t (*)(nvmlDevice_t, nvmlMemory_t*);
    using FnName      = nvmlReturn_t (*)(nvmlDevice_t, char*, unsigned int);
    using FnErrorText = const char* (*)(nvmlReturn_t);

#ifdef _WIN32
    HMODULE library_ = nullptr;
    auto lookup(const char* name) const { return GetProcAddress(library_, name); }
#else
    void* library_ = nullptr;
    void* lookup(const char* name) const { return dlsym(library_, name); }
#endif
    FnName get_name_ = nullptr;
    static constexpr auto kRetry = std::chrono::minutes(10); // every attempt opens a session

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
            library_ = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
            library_ = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
#endif
        }
        if (library_ == nullptr) {
            failure_ = "NVML driver library not found";
            error    = failure_;
            return false;
        }
        get_name_ = reinterpret_cast<decltype(get_name_)>(lookup("nvmlDeviceGetName"));
        const auto init = reinterpret_cast<FnInit>(lookup("nvmlInit_v2"));
        get_handle_ = reinterpret_cast<FnHandle>(lookup("nvmlDeviceGetHandleByIndex_v2"));
        get_memory_ = reinterpret_cast<FnMemory>(lookup("nvmlDeviceGetMemoryInfo"));
        error_text_ = reinterpret_cast<FnErrorText>(lookup("nvmlErrorString"));
        if (init == nullptr || get_handle_ == nullptr || get_memory_ == nullptr) {
            failure_ = "NVML lacks the required entry points";
            error    = failure_;
            return false;
        }
        const nvmlReturn_t rc = init();
        if (rc != NVML_SUCCESS) {
            failure_ = "nvmlInit: " + error_text(rc);
            error    = failure_;
            return false;
        }
        initialized_ = true; // never shut down: the session lives as long as the supervisor
        return true;
    }

    std::string error_text(nvmlReturn_t rc) const {
        if (error_text_ != nullptr) {
            if (const char* text = error_text_(rc)) { return text; }
        }
        return "NVML error " + std::to_string(static_cast<int>(rc));
    }

    std::mutex mu_;
    FnHandle get_handle_     = nullptr;
    FnMemory get_memory_     = nullptr;
    FnErrorText error_text_  = nullptr;
    bool initialized_        = false;
    bool attempted_          = false;
    std::chrono::steady_clock::time_point failed_at_{};
    std::string failure_;
    std::unordered_map<int, nvmlDevice_t> handles_;
};

} // namespace ninfer::supervisor
