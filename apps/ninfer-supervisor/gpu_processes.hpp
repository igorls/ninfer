#pragma once

#include "dxgi_query.hpp"
#include <pdh.h>
#include <pdhmsg.h>
#include <tlhelp32.h>
#include <nlohmann/json.hpp>
#include <map>
#include <mutex>
#include <vector>
#include <cstdio>

namespace ninfer::supervisor {

// Device-wide dedicated VRAM usage from Windows WDDM PDH adapter counters, matched
// by the DXGI adapter LUID and paired with DXGI DedicatedVideoMemory. Used as a
// zero-dependency fallback when vendor APIs (e.g. Level Zero Sysman) are unavailable.
class GpuAdapterMemorySource {
public:
    GpuAdapterMemorySource() = default;
    ~GpuAdapterMemorySource() {
        std::lock_guard lock(mu_);
        if (query_) { PdhCloseQuery(query_); }
    }
    GpuAdapterMemorySource(const GpuAdapterMemorySource&)            = delete;
    GpuAdapterMemorySource& operator=(const GpuAdapterMemorySource&) = delete;

    [[nodiscard]] NvidiaMemory sample(const DxgiSnapshot& adapter, int device_index) {
        NvidiaMemory out;
        std::lock_guard lock(mu_);
        if (!adapter.ok) {
            out.error = "Graphics card identification unavailable.";
            return out;
        }
        if (adapter.dedicated_video_memory_bytes == 0) {
            out.error = "Graphics card reports zero dedicated video memory.";
            return out;
        }
        if (!query_) {
            if (PdhOpenQueryW(nullptr, 0, &query_) != ERROR_SUCCESS ||
                PdhAddEnglishCounterW(query_, L"\\GPU Adapter Memory(*)\\Dedicated Usage", 0,
                                      &counter_) != ERROR_SUCCESS) {
                if (query_) { PdhCloseQuery(query_); }
                query_   = nullptr;
                counter_ = nullptr;
                out.error = "Windows GPU adapter memory counters are unavailable.";
                return out;
            }
        }
        if (PdhCollectQueryData(query_) != ERROR_SUCCESS) {
            out.error = "Windows GPU adapter memory sample unavailable.";
            return out;
        }
        DWORD bytes = 0, count = 0;
        const auto size_status =
            PdhGetFormattedCounterArrayW(counter_, PDH_FMT_LARGE, &bytes, &count, nullptr);
        if (size_status != PDH_MORE_DATA) {
            out.error = "Waiting for Windows GPU adapter memory counters.";
            return out;
        }
        std::vector<unsigned char> storage(bytes);
        auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(storage.data());
        if (PdhGetFormattedCounterArrayW(counter_, PDH_FMT_LARGE, &bytes, &count, items) !=
            ERROR_SUCCESS) {
            out.error = "GPU adapter memory counters changed; retrying.";
            return out;
        }
        bool matched            = false;
        std::uint64_t used_bytes = 0;
        for (DWORD i = 0; i < count; ++i) {
            unsigned high = 0, low = 0, physical = 0;
            const auto& value = items[i].FmtValue;
            if ((value.CStatus != PDH_CSTATUS_VALID_DATA &&
                 value.CStatus != PDH_CSTATUS_NEW_DATA) ||
                value.largeValue < 0 ||
                swscanf_s(items[i].szName, L"luid_0x%x_0x%x_phys_%u", &high, &low, &physical) != 3 ||
                high != static_cast<unsigned>(adapter.adapter_luid.HighPart) ||
                low != adapter.adapter_luid.LowPart) {
                continue;
            }
            matched = true;
            used_bytes += static_cast<std::uint64_t>(value.largeValue);
        }
        if (!matched) {
            out.error = "No WDDM adapter memory counter matched the active GPU.";
            return out;
        }
        out.ok        = true;
        out.index     = device_index;
        out.name      = adapter.adapter_name;
        out.source    = "dxgi_pdh";
        out.used_mib  = used_bytes / (1024ull * 1024ull);
        out.total_mib = adapter.dedicated_video_memory_bytes / (1024ull * 1024ull);
        return out;
    }

private:
    std::mutex mu_;
    PDH_HQUERY query_     = nullptr;
    PDH_HCOUNTER counter_ = nullptr;
};

// Windows owns per-process memory accounting under WDDM. Keep a PDH query
// open instead of launching a command for each sample. Match the DXGI adapter
// LUID: a process can allocate on more than one graphics card.
class GpuProcessSource {
public:
    ~GpuProcessSource() { if (query_) PdhCloseQuery(query_); }
    nlohmann::json sample(const DxgiSnapshot& adapter) {
        nlohmann::json out{{"ok", false}, {"apps", nlohmann::json::array()}};
        if (!adapter.ok) { out["error"] = "Graphics card identification unavailable."; return out; }
        if (!query_) {
            if (PdhOpenQueryW(nullptr, 0, &query_) != ERROR_SUCCESS ||
                PdhAddEnglishCounterW(query_, L"\\GPU Process Memory(*)\\Dedicated Usage", 0,
                                      &counter_) != ERROR_SUCCESS) {
                if (query_) PdhCloseQuery(query_);
                query_ = nullptr;
                out["error"] = "Windows GPU memory counters are unavailable.";
                return out;
            }
        }
        if (PdhCollectQueryData(query_) != ERROR_SUCCESS) {
            out["error"] = "Windows GPU memory sample unavailable."; return out;
        }
        DWORD bytes = 0, count = 0;
        const auto size_status = PdhGetFormattedCounterArrayW(counter_, PDH_FMT_LARGE,
                                                              &bytes, &count, nullptr);
        if (size_status != PDH_MORE_DATA) {
            out["error"] = "Waiting for Windows GPU process counters."; return out;
        }
        std::vector<unsigned char> storage(bytes);
        auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(storage.data());
        if (PdhGetFormattedCounterArrayW(counter_, PDH_FMT_LARGE, &bytes, &count, items) != ERROR_SUCCESS) {
            out["error"] = "GPU process list changed; retrying."; return out;
        }
        std::map<DWORD, std::uint64_t> processes;
        for (DWORD i = 0; i < count; ++i) {
            unsigned pid = 0, high = 0, low = 0, physical = 0;
            const auto& value = items[i].FmtValue;
            if ((value.CStatus != PDH_CSTATUS_VALID_DATA && value.CStatus != PDH_CSTATUS_NEW_DATA) ||
                value.largeValue <= 0 ||
                swscanf_s(items[i].szName, L"pid_%u_luid_0x%x_0x%x_phys_%u", &pid, &high, &low, &physical) != 4 ||
                high != static_cast<unsigned>(adapter.adapter_luid.HighPart) ||
                low != adapter.adapter_luid.LowPart) continue;
            processes[pid] += static_cast<std::uint64_t>(value.largeValue);
        }
        std::map<DWORD, std::string> names;
        HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if (snapshot != INVALID_HANDLE_VALUE) {
            PROCESSENTRY32W entry{}; entry.dwSize = sizeof(entry);
            if (Process32FirstW(snapshot, &entry)) do {
                char utf8[2048]{};
                if (WideCharToMultiByte(CP_UTF8, 0, entry.szExeFile, -1, utf8, sizeof(utf8), nullptr, nullptr))
                    names[entry.th32ProcessID] = utf8;
            } while (Process32NextW(snapshot, &entry));
            CloseHandle(snapshot);
        }
        for (const auto& [pid, usage] : processes) {
            const std::string name = names.count(pid) ? names.at(pid) : "Process " + std::to_string(pid);
            out["apps"].push_back({{"pid", pid}, {"name", name}, {"dedicated_bytes", usage}});
        }
        out["ok"] = true;
        return out;
    }
private:
    PDH_HQUERY query_ = nullptr;
    PDH_HCOUNTER counter_ = nullptr;
};
} // namespace ninfer::supervisor
