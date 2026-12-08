#include "models/qwen4_exp/model.h"

#include "core/device.h"
#include "core/transfer.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ninfer::models::qwen4_exp {
namespace {

constexpr std::uint32_t kPleNf4RowBytes    = 72U;
constexpr std::uint32_t kPleNf4RowsPerPage = 4096U / kPleNf4RowBytes; // 56

using Row72 = std::array<std::uint8_t, kPleNf4RowBytes>;

const std::vector<ops::Nf4EmbeddingShard>&
require_nf4_ple_shards_72(const ModelDefinition& definition, const PleTable& ple, Device device) {
    if (definition.config().text.ple.embedding != 2048U) {
        throw PlePatchUnsupportedError("PLE row patching requires 2048-dim (72-byte NF4) PLE rows");
    }
    const auto* table = std::get_if<DevicePleTable>(&ple);
    if (!table) {
        throw PlePatchUnsupportedError(
            "PLE row patching requires a GPU-resident DevicePleTable (disk/host PLE is unsupported)");
    }
    const auto* shards = std::get_if<std::vector<ops::Nf4EmbeddingShard>>(&table->shards);
    if (!shards || shards->empty()) {
        throw PlePatchUnsupportedError(
            "PLE row patching requires resident NF4_G16_E4M3FN PLE shards");
    }
    for (const auto& shard : *shards) {
        if (shard.pages.device != device) {
            throw std::runtime_error("PLE shard device does not match transfer execution device");
        }
    }
    return *shards;
}

std::uint64_t resolve_nf4_row_address(const std::vector<ops::Nf4EmbeddingShard>& shards,
                                      std::uint64_t global_row) {
    if (global_row > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("PLE global_row " + std::to_string(global_row) +
                                    " exceeds U32 row domain");
    }
    const auto row = static_cast<std::uint32_t>(global_row);
    const auto it = std::upper_bound(
        shards.begin(), shards.end(), row,
        [](std::uint32_t target, const ops::Nf4EmbeddingShard& shard) {
            return target < shard.row_begin;
        });
    if (it == shards.begin()) {
        throw std::invalid_argument("PLE global_row " + std::to_string(global_row) +
                                    " is not resident in DevicePleTable");
    }
    const auto& shard = *std::prev(it);
    if (row < shard.row_begin || row - shard.row_begin >= shard.rows) {
        throw std::invalid_argument("PLE global_row " + std::to_string(global_row) +
                                    " is not resident in DevicePleTable");
    }
    const std::uint32_t local = row - shard.row_begin;
    const std::uint64_t byte_offset =
        std::uint64_t(local / kPleNf4RowsPerPage) * 4096ULL +
        std::uint64_t(local % kPleNf4RowsPerPage) * std::uint64_t(kPleNf4RowBytes);
    if (!shard.pages.data || byte_offset + kPleNf4RowBytes > shard.pages.bytes) {
        throw std::runtime_error("PLE shard page span is truncated for global_row " +
                                 std::to_string(global_row));
    }
    const auto address =
        reinterpret_cast<std::uintptr_t>(static_cast<const std::byte*>(shard.pages.data) +
                                         byte_offset);
    if ((address & 7U) != 0U) {
        throw std::runtime_error("PLE shard row address is not 8-byte aligned");
    }
    return static_cast<std::uint64_t>(address);
}

} // namespace

struct ModelShard::PlePatchState {
    struct BaseSnapshot {
        std::uint64_t device_address = 0;
        Row72 orig_bytes{};
    };

    std::unordered_map<std::uint64_t, BaseSnapshot> base_snapshots;
    std::unordered_map<std::string, std::unordered_map<std::uint64_t, Row72>> overlays;
    std::vector<std::string> overlay_order;

    std::size_t staging_capacity = 0;
    PinnedHostBuffer host_ptrs;
    PinnedHostBuffer host_rows;
    DeviceBuffer dev_ptrs;
    DeviceBuffer dev_rows;

    void ensure_staging(Device device, std::size_t count) {
        if (count <= staging_capacity) return;
        const std::size_t next = std::max<std::size_t>(count, std::max<std::size_t>(256, staging_capacity * 2));
        host_ptrs        = PinnedHostBuffer(next * sizeof(std::uint64_t));
        host_rows        = PinnedHostBuffer(next * kPleNf4RowBytes);
        dev_ptrs         = DeviceBuffer(device, next * sizeof(std::uint64_t));
        dev_rows         = DeviceBuffer(device, next * kPleNf4RowBytes);
        staging_capacity = next;
    }
};

ModelShard::ModelShard(std::shared_ptr<const ModelDefinition> definition,
                       artifact::MaterializedArtifact backing, std::vector<BoundWeight> bound,
                       std::vector<ExpertBankSource> banks, PleTable ple)
    : definition_(std::move(definition)), backing_(std::move(backing)), ple_(std::move(ple)),
      bound_(std::move(bound)), banks_(std::move(banks)) {}

ModelShard::~ModelShard() = default;

std::size_t ModelShard::metadata_bytes() const {
    const auto* table = std::get_if<DevicePleTable>(&ple_);
    auto bytes        = table ? table->decode.size() : 0;
    for (const auto& bank : local_banks_) bytes += bank.bytes();
    return bytes;
}

void ModelShard::evict_ple_to_host(CudaExecutionView transfer) {
    auto* table = std::get_if<DevicePleTable>(&ple_);
    if (!table) throw std::logic_error("PLE is not currently resident on the GPU");
    if (ple_patch_state_ && !ple_patch_state_->overlays.empty())
        throw std::logic_error(
            "cannot evict PLE while sparse in-VRAM PLE row patches are active");
    const auto& params = definition_->ple_parameters();
    std::shared_ptr<const ple::host::Table> host_table;
    std::visit(
        [&](const auto& shards) {
            host_table = std::make_shared<const ple::host::Table>(params, shards, transfer);
        },
        table->shards);
    // Replace variant: destroys DevicePleTable (calling cudaFree on its dedicated DeviceBuffer).
    ple_patch_state_.reset();
    ple_               = std::move(host_table);
    rank_.ple_placement = ple::Placement::Host;
}

void ModelShard::reclaim_ple_to_device(DeviceContext& device) {
    const auto* host_ptr = std::get_if<std::shared_ptr<const ple::host::Table>>(&ple_);
    if (!host_ptr || !*host_ptr)
        throw std::logic_error("PLE is not currently resident in Host RAM");
    const auto& params = definition_->ple_parameters();
    DevicePleTable dev_table;
    DeviceBuffer pages;
    (*host_ptr)->upload_to_device(params, device, pages, dev_table.decode, dev_table.shards);
    dev_table.backing_bytes = pages.size();
    dev_table.backing.emplace<DeviceBuffer>(std::move(pages));
    // Replace variant: frees the 10.7 GiB Host RAM table.
    ple_                = std::move(dev_table);
    rank_.ple_placement = ple::Placement::Device;
}

std::size_t ModelShard::patch_ple_rows(std::string_view overlay_id,
                                       std::span<const PleRowPatch> rows,
                                       CudaExecutionView transfer) {
    if (overlay_id.empty()) {
        throw std::invalid_argument("PLE overlay_id must not be empty");
    }
    const auto& shards = require_nf4_ple_shards_72(*definition_, ple_, transfer.device());
    if (rows.empty()) { return 0; }

    struct ResolvedRow {
        std::uint64_t global_row     = 0;
        std::uint64_t device_address = 0;
        Row72 bytes{};
    };
    std::vector<ResolvedRow> unique;
    unique.reserve(rows.size());
    std::unordered_map<std::uint64_t, std::size_t> seen;
    seen.reserve(rows.size());
    for (const auto& row : rows) {
        const auto [it, inserted] = seen.emplace(row.global_row, unique.size());
        if (inserted) {
            const std::uint64_t addr = resolve_nf4_row_address(shards, row.global_row);
            unique.push_back({row.global_row, addr, row.nf4_bytes});
        } else {
            unique[it->second].bytes = row.nf4_bytes;
        }
    }

    if (!ple_patch_state_) { ple_patch_state_ = std::make_unique<PlePatchState>(); }
    auto& state = *ple_patch_state_;
    state.ensure_staging(transfer.device(), unique.size());

    // Snapshot original 72-byte artifact payloads for any rows touched for the first time.
    std::vector<std::size_t> newly_touched;
    newly_touched.reserve(unique.size());
    for (std::size_t i = 0; i < unique.size(); ++i) {
        if (!state.base_snapshots.contains(unique[i].global_row)) { newly_touched.push_back(i); }
    }
    if (!newly_touched.empty()) {
        const auto n           = newly_touched.size();
        const auto ptr_bytes   = n * sizeof(std::uint64_t);
        const auto row_bytes   = n * kPleNf4RowBytes;
        auto* host_ptr_words   = static_cast<std::uint64_t*>(state.host_ptrs.data());
        for (std::size_t i = 0; i < n; ++i) {
            host_ptr_words[i] = unique[newly_touched[i]].device_address;
        }
        copy_bytes_async(state.dev_ptrs.span().subspan(0, ptr_bytes),
                         state.host_ptrs.span().subspan(0, ptr_bytes), transfer);
        ops::ple_gather_rows_72(state.dev_ptrs.span().subspan(0, ptr_bytes),
                                state.dev_rows.span().subspan(0, row_bytes),
                                static_cast<std::uint32_t>(n), transfer);
        copy_bytes(state.host_rows.span().subspan(0, row_bytes),
                   state.dev_rows.span().subspan(0, row_bytes), transfer);
        const auto* gathered = static_cast<const std::uint8_t*>(state.host_rows.data());
        for (std::size_t i = 0; i < n; ++i) {
            const auto& entry = unique[newly_touched[i]];
            PlePatchState::BaseSnapshot snap;
            snap.device_address = entry.device_address;
            std::memcpy(snap.orig_bytes.data(), gathered + i * kPleNf4RowBytes, kPleNf4RowBytes);
            state.base_snapshots.emplace(entry.global_row, snap);
        }
    }

    // Scatter all patched rows in one batched GPU launch.
    const auto n         = unique.size();
    const auto ptr_bytes = n * sizeof(std::uint64_t);
    const auto row_bytes = n * kPleNf4RowBytes;
    auto* host_ptr_words = static_cast<std::uint64_t*>(state.host_ptrs.data());
    auto* host_row_bytes = static_cast<std::uint8_t*>(state.host_rows.data());
    for (std::size_t i = 0; i < n; ++i) {
        host_ptr_words[i] = unique[i].device_address;
        std::memcpy(host_row_bytes + i * kPleNf4RowBytes, unique[i].bytes.data(), kPleNf4RowBytes);
    }
    copy_bytes_async(state.dev_ptrs.span().subspan(0, ptr_bytes),
                     state.host_ptrs.span().subspan(0, ptr_bytes), transfer);
    copy_bytes_async(state.dev_rows.span().subspan(0, row_bytes),
                     state.host_rows.span().subspan(0, row_bytes), transfer);
    ops::ple_scatter_rows_72(state.dev_ptrs.span().subspan(0, ptr_bytes),
                             state.dev_rows.span().subspan(0, row_bytes),
                             static_cast<std::uint32_t>(n), transfer);
    CUDA_CHECK(cudaStreamSynchronize(transfer.stream()));

    std::string key(overlay_id);
    auto& overlay_map = state.overlays[key];
    for (const auto& entry : unique) { overlay_map[entry.global_row] = entry.bytes; }
    state.overlay_order.erase(
        std::remove(state.overlay_order.begin(), state.overlay_order.end(), key),
        state.overlay_order.end());
    state.overlay_order.push_back(std::move(key));
    return n;
}

std::size_t ModelShard::revert_ple_rows(std::string_view overlay_id, CudaExecutionView transfer) {
    if (overlay_id.empty()) {
        throw std::invalid_argument("PLE overlay_id must not be empty");
    }
    (void)require_nf4_ple_shards_72(*definition_, ple_, transfer.device());
    if (!ple_patch_state_) { return 0; }
    auto& state = *ple_patch_state_;
    std::string key(overlay_id);
    const auto found = state.overlays.find(key);
    if (found == state.overlays.end() || found->second.empty()) {
        if (found != state.overlays.end()) {
            state.overlays.erase(found);
            state.overlay_order.erase(
                std::remove(state.overlay_order.begin(), state.overlay_order.end(), key),
                state.overlay_order.end());
        }
        return 0;
    }

    struct RestoreRow {
        std::uint64_t global_row     = 0;
        std::uint64_t device_address = 0;
        Row72 bytes{};
        bool erase_base = false;
    };
    std::vector<RestoreRow> restore;
    restore.reserve(found->second.size());
    for (const auto& [global_row, _] : found->second) {
        const auto& base = state.base_snapshots.at(global_row);
        RestoreRow item;
        item.global_row     = global_row;
        item.device_address = base.device_address;
        bool covered        = false;
        for (auto it = state.overlay_order.rbegin(); it != state.overlay_order.rend(); ++it) {
            if (*it == key) continue;
            const auto ov_it = state.overlays.find(*it);
            if (ov_it == state.overlays.end()) continue;
            const auto row_it = ov_it->second.find(global_row);
            if (row_it != ov_it->second.end()) {
                item.bytes = row_it->second;
                covered    = true;
                break;
            }
        }
        if (!covered) {
            item.bytes      = base.orig_bytes;
            item.erase_base = true;
        }
        restore.push_back(item);
    }

    state.ensure_staging(transfer.device(), restore.size());
    const auto n         = restore.size();
    const auto ptr_bytes = n * sizeof(std::uint64_t);
    const auto row_bytes = n * kPleNf4RowBytes;
    auto* host_ptr_words = static_cast<std::uint64_t*>(state.host_ptrs.data());
    auto* host_row_bytes = static_cast<std::uint8_t*>(state.host_rows.data());
    for (std::size_t i = 0; i < n; ++i) {
        host_ptr_words[i] = restore[i].device_address;
        std::memcpy(host_row_bytes + i * kPleNf4RowBytes, restore[i].bytes.data(), kPleNf4RowBytes);
    }
    copy_bytes_async(state.dev_ptrs.span().subspan(0, ptr_bytes),
                     state.host_ptrs.span().subspan(0, ptr_bytes), transfer);
    copy_bytes_async(state.dev_rows.span().subspan(0, row_bytes),
                     state.host_rows.span().subspan(0, row_bytes), transfer);
    ops::ple_scatter_rows_72(state.dev_ptrs.span().subspan(0, ptr_bytes),
                             state.dev_rows.span().subspan(0, row_bytes),
                             static_cast<std::uint32_t>(n), transfer);
    CUDA_CHECK(cudaStreamSynchronize(transfer.stream()));

    state.overlays.erase(found);
    state.overlay_order.erase(
        std::remove(state.overlay_order.begin(), state.overlay_order.end(), key),
        state.overlay_order.end());
    for (const auto& item : restore) {
        if (item.erase_base) { state.base_snapshots.erase(item.global_row); }
    }
    return n;
}

OverlaySlotInfo ModelShard::load_overlay(std::string_view id, const std::string& path,
                                         CudaExecutionView transfer) {
    if (!overlays_) {
        throw OverlayError(OverlayErrorKind::Unsupported,
                           "runtime overlays are not initialized on this shard");
    }
    std::span<const ops::Nf4EmbeddingShard> ple_shards;
    if (const auto* table = std::get_if<DevicePleTable>(&ple_)) {
        if (const auto* nf4 = std::get_if<std::vector<ops::Nf4EmbeddingShard>>(&table->shards)) {
            ple_shards = *nf4;
        }
    }
    return overlays_->load_overlay(id, path, ple_shards, transfer);
}

void ModelShard::unload_overlay(std::string_view id, CudaExecutionView transfer) {
    if (!overlays_) {
        throw OverlayError(OverlayErrorKind::Unsupported,
                           "runtime overlays are not initialized on this shard");
    }
    overlays_->unload_overlay(id, transfer);
}

std::vector<OverlaySlotInfo> ModelShard::list_overlays() const {
    return overlays_ ? overlays_->list_overlays() : std::vector<OverlaySlotInfo>{};
}

} // namespace ninfer::models::qwen4_exp
