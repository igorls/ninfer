#pragma once

// Cached DXGI QueryVideoMemoryInfo. Supports hardware NVIDIA (0x10DE) and Intel
// (0x8086) adapters without touching CUDA/Level Zero on the 10 Hz path. Every
// HRESULT is checked; failure degrades to ok=false rather than throwing or
// aborting. The factory is recreated only after a failed query so a TDR /
// device-removed does not take the process down.

#include "logic.hpp"

#include <dxgi1_4.h>
#include <windows.h>

#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace ninfer::supervisor {

struct DxgiSnapshot {
    std::uint64_t budget_bytes                    = 0;
    std::uint64_t current_usage_bytes             = 0;
    std::uint64_t available_for_reservation_bytes = 0;
    std::uint64_t current_reservation_bytes       = 0;
    std::uint64_t dedicated_video_memory_bytes    = 0;
    std::uint32_t vendor_id                       = 0;
    std::uint32_t device_id                       = 0;
    std::string adapter_name;
    LUID adapter_luid{};
    bool ok = false;
    std::string error;
};

class DxgiBudgetSource {
public:
    DxgiBudgetSource() = default;
    ~DxgiBudgetSource() { reset(); }

    DxgiBudgetSource(const DxgiBudgetSource&)            = delete;
    DxgiBudgetSource& operator=(const DxgiBudgetSource&) = delete;

    DxgiSnapshot query(int device_index, std::uint32_t preferred_vendor = 0) {
        DxgiSnapshot out;
        try {
            std::lock_guard lock(mu_);
            if (!query_locked(device_index, preferred_vendor, out)) {
                reset_locked();
                query_locked(device_index, preferred_vendor, out);
            }
        } catch (...) {
            out = DxgiSnapshot{};
            out.error = "DXGI query threw";
            try {
                std::lock_guard lock(mu_);
                reset_locked();
            } catch (...) {}
        }
        return out;
    }

    void reset() {
        std::lock_guard lock(mu_);
        reset_locked();
    }

private:
    void reset_locked() {
        if (adapter3_ != nullptr) {
            adapter3_->Release();
            adapter3_ = nullptr;
        }
        if (factory_ != nullptr) {
            factory_->Release();
            factory_ = nullptr;
        }
        bound_device_                 = -1;
        bound_vendor_                 = 0;
        vendor_id_                    = 0;
        device_id_                    = 0;
        dedicated_video_memory_bytes_ = 0;
        adapter_name_.clear();
        adapter_luid_ = LUID{};
    }

    bool bind_locked(int device_index, std::uint32_t preferred_vendor, DxgiSnapshot& out) {
        IDXGIFactory1* factory = nullptr;
        HRESULT hr = CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory));
        if (FAILED(hr) || factory == nullptr) {
            out.error = "CreateDXGIFactory1 failed hr=" + std::to_string(static_cast<unsigned>(hr));
            return false;
        }

        // Do not call CUDA here. cudaGetDeviceProperties during a TDR can abort
        // the process (0xC0000409), which is the failure mode we exist to record.
        struct EnumeratedAdapter {
            IDXGIAdapter1* adapter = nullptr;
            DXGI_ADAPTER_DESC1 desc{};
            std::string name;
        };
        std::vector<EnumeratedAdapter> enumerated;
        std::vector<GpuAdapterCandidate> candidates;
        for (UINT index = 0;; ++index) {
            IDXGIAdapter1* a1 = nullptr;
            hr                = factory->EnumAdapters1(index, &a1);
            if (hr == DXGI_ERROR_NOT_FOUND) { break; }
            if (FAILED(hr) || a1 == nullptr) { break; }
            DXGI_ADAPTER_DESC1 desc{};
            if (FAILED(a1->GetDesc1(&desc))) {
                a1->Release();
                continue;
            }
            char name[256]{};
            WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, name,
                                static_cast<int>(sizeof(name)), nullptr, nullptr);
            GpuAdapterCandidate cand;
            cand.vendor_id                    = desc.VendorId;
            cand.device_id                    = desc.DeviceId;
            cand.dedicated_video_memory_bytes = static_cast<std::uint64_t>(desc.DedicatedVideoMemory);
            cand.software                     = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
            cand.name                         = name;
            candidates.push_back(cand);
            enumerated.push_back({a1, desc, std::move(cand.name)});
        }

        const auto picked = select_gpu_adapter(candidates, device_index, preferred_vendor);
        IDXGIAdapter3* chosen = nullptr;
        DXGI_ADAPTER_DESC1 chosen_desc{};
        std::string chosen_name;
        if (picked.has_value()) {
            const auto& entry = enumerated[*picked];
            hr = entry.adapter->QueryInterface(__uuidof(IDXGIAdapter3),
                                               reinterpret_cast<void**>(&chosen));
            if (SUCCEEDED(hr) && chosen != nullptr) {
                chosen_desc = entry.desc;
                chosen_name = entry.name;
            } else {
                chosen = nullptr;
            }
        }
        for (auto& entry : enumerated) {
            if (entry.adapter != nullptr) { entry.adapter->Release(); }
        }
        if (chosen == nullptr) {
            factory->Release();
            out.error = picked.has_value()
                            ? "DXGI adapter does not support IDXGIAdapter3"
                            : "no DXGI adapter matched";
            return false;
        }
        factory_                      = factory;
        adapter3_                     = chosen;
        adapter_name_                 = std::move(chosen_name);
        adapter_luid_                 = chosen_desc.AdapterLuid;
        vendor_id_                    = chosen_desc.VendorId;
        device_id_                    = chosen_desc.DeviceId;
        dedicated_video_memory_bytes_ = static_cast<std::uint64_t>(chosen_desc.DedicatedVideoMemory);
        bound_device_                 = device_index;
        bound_vendor_                 = preferred_vendor;
        return true;
    }

    bool query_locked(int device_index, std::uint32_t preferred_vendor, DxgiSnapshot& out) {
        if (factory_ == nullptr || adapter3_ == nullptr || bound_device_ != device_index ||
            bound_vendor_ != preferred_vendor) {
            reset_locked();
            if (!bind_locked(device_index, preferred_vendor, out)) { return false; }
        }
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        const HRESULT hr =
            adapter3_->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info);
        if (FAILED(hr)) {
            out.error = "QueryVideoMemoryInfo hr=" + std::to_string(static_cast<unsigned>(hr));
            return false;
        }
        out.budget_bytes                    = info.Budget;
        out.current_usage_bytes             = info.CurrentUsage;
        out.available_for_reservation_bytes = info.AvailableForReservation;
        out.current_reservation_bytes       = info.CurrentReservation;
        out.dedicated_video_memory_bytes    = dedicated_video_memory_bytes_;
        out.vendor_id                       = vendor_id_;
        out.device_id                       = device_id_;
        out.adapter_name                    = adapter_name_;
        out.adapter_luid                    = adapter_luid_;
        out.ok                              = true;
        out.error.clear();
        return true;
    }

    std::mutex mu_;
    IDXGIFactory1* factory_                     = nullptr;
    IDXGIAdapter3* adapter3_                    = nullptr;
    int bound_device_                           = -1;
    std::uint32_t bound_vendor_                 = 0;
    std::uint32_t vendor_id_                    = 0;
    std::uint32_t device_id_                    = 0;
    std::uint64_t dedicated_video_memory_bytes_ = 0;
    std::string adapter_name_;
    LUID adapter_luid_{};
};

inline DxgiSnapshot query_dxgi_local(int device_index, std::uint32_t preferred_vendor = 0) {
    static DxgiBudgetSource source;
    return source.query(device_index, preferred_vendor);
}

} // namespace ninfer::supervisor
