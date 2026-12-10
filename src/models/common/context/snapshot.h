#pragma once

#include "models/common/context/directory/history.h"
#include "models/common/context/directory/state.h"
#include "models/common/context/directory.h"
#include "models/common/context/work.h"
#include "models/common/context/prefix.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::models::context {

template <class Store, class Handle>
std::uint32_t retired_state_references(const Store& checkpoints, StateId image,
                                       std::span<const Handle> retired) {
    std::uint32_t result = 0;
    for (auto it = retired.begin(); it != retired.end(); ++it)
        if (std::find(retired.begin(), it, *it) == it &&
            checkpoints.at(*it).snapshot.continuation().image == image)
            ++result;
    return result;
}

// One coherent native continuation, its physical history prefixes and exact input endpoint.
template <class Metadata>
class ContextSnapshot {
public:
    ContextSnapshot(StateDirectory& states, Continuation<Metadata> continuation,
                    std::vector<HistoryPrefix> prefixes, PrefixRef identity)
        : states_(&states), continuation_(std::move(continuation)), prefixes_(std::move(prefixes)),
          identity_(std::move(identity)) {
        if (!identity_) throw std::invalid_argument("snapshot has no input identity");
        for (const auto& prefix : prefixes_)
            if (!prefix.valid())
                throw std::invalid_argument("snapshot has an empty prefix reference");
        states_->retain_checkpoint_reference(continuation_.image);
        for (auto& prefix : prefixes_) prefix.set_use(ContextUse::Cache);
    }

    ~ContextSnapshot() { release(); }

    ContextSnapshot(const ContextSnapshot& other)
        : states_(other.states_), continuation_(other.continuation_), prefixes_(other.prefixes_),
          identity_(other.identity_) {
        if (states_) states_->retain_checkpoint_reference(continuation_.image);
        set_use(other.use_, other.memory_);
    }

    ContextSnapshot(ContextSnapshot&& other) noexcept
        : states_(std::exchange(other.states_, nullptr)),
          continuation_(std::move(other.continuation_)), prefixes_(std::move(other.prefixes_)),
          identity_(std::move(other.identity_)), use_(other.use_), memory_(other.memory_),
          restore_cache_(std::move(other.restore_cache_)) {}

    ContextSnapshot& operator=(const ContextSnapshot& other) {
        if (this != &other) {
            ContextSnapshot copy(other);
            *this = std::move(copy);
        }
        return *this;
    }

    ContextSnapshot& operator=(ContextSnapshot&& other) noexcept {
        if (this != &other) {
            release();
            states_        = std::exchange(other.states_, nullptr);
            continuation_  = std::move(other.continuation_);
            prefixes_      = std::move(other.prefixes_);
            identity_      = std::move(other.identity_);
            use_           = other.use_;
            memory_        = other.memory_;
            restore_cache_ = std::move(other.restore_cache_);
        }
        return *this;
    }

    [[nodiscard]] const Continuation<Metadata>& continuation() const noexcept {
        return continuation_;
    }

    [[nodiscard]] const PrefixRef& input_prefix() const noexcept { return identity_; }

    [[nodiscard]] const HistoryPrefix& prefix(std::size_t index) const {
        return prefixes_.at(index);
    }

    [[nodiscard]] std::span<const HistoryPrefix> prefixes() const noexcept { return prefixes_; }

    void set_use(ContextUse use, ContextMemory memory = ContextMemory::Device) {
        if (use == use_ && memory == memory_) return;
        if (states_ && use == ContextUse::Request)
            states_->retain_request_reference(continuation_.image, memory);
        if (states_ && use_ == ContextUse::Request)
            states_->release_request_reference(continuation_.image, memory_);
        for (auto& prefix : prefixes_) prefix.set_use(use, memory);
        use_    = use;
        memory_ = memory;
    }

    [[nodiscard]] std::vector<runtime::ContextTransferRequirement>
    restore_requirements(const ContextDirectory& directory,
                         const ContextReleaseSet& removed_device = {}) const {
        refresh_restore_cache(directory);
        const auto& cache = *restore_cache_;
        if (removed_device.records.empty()) {
            return materialize_restore_cache(cache.state_transfers, cache.kv_parts);
        }
        // Fast O(|removed_device.records|) incremental delta on top of cached baseline.
        const auto record_less = [](const RecordRelease& a, const RecordRelease& b) {
            return std::tuple(a.domain.rank, a.domain.memory, a.allocation.pool_id,
                              a.allocation.index, a.allocation.generation) <
                   std::tuple(b.domain.rank, b.domain.memory, b.allocation.pool_id,
                              b.allocation.index, b.allocation.generation);
        };
        const auto& raw_records = removed_device.records;
        std::vector<RecordRelease> sorted_copy;
        std::span<const RecordRelease> records = raw_records;
        if (raw_records.size() > 1 &&
            !std::is_sorted(raw_records.begin(), raw_records.end(), record_less)) {
            sorted_copy.assign(raw_records.begin(), raw_records.end());
            std::sort(sorted_copy.begin(), sorted_copy.end(), record_less);
            sorted_copy.erase(std::unique(sorted_copy.begin(), sorted_copy.end()),
                              sorted_copy.end());
            records = sorted_copy;
        }

        auto state_transfers = cache.state_transfers;
        auto kv_parts        = cache.kv_parts;
        bool state_added     = false;
        bool need_full_scan  = false;
        for (std::size_t idx = 0; idx < records.size(); ++idx) {
            const auto& rec = records[idx];
            if (idx > 0 && rec == records[idx - 1]) continue;
            if (rec.domain.memory != ContextMemory::Device) continue;
            bool matched = false;
            for (std::size_t p_idx = 0; p_idx < prefixes_.size(); ++p_idx) {
                const auto& prefix  = prefixes_[p_idx];
                const auto pool     = prefix.history().pool_id;
                const auto& storage = directory.pool(pool);
                const auto& pages   = storage.pages();
                const auto page     = pages.page_for_allocation(rec.allocation);
                if (!page) continue;
                matched        = true;
                const auto pos = pages.logical_position(*page);
                if (pos == PageDirectory::kUnknownPosition ||
                    pos == PageDirectory::kMultiPosition) {
                    need_full_scan = true;
                    break;
                }
                const auto num_pages = kv_pages_for_frontier(prefix.frontier());
                if (pos < num_pages &&
                    storage.histories().logical_page(prefix.history(), pos) == *page) {
                    const auto columns = std::min<std::uint32_t>(
                        kPagedKVPageSize, prefix.frontier() - pos * kPagedKVPageSize);
                    const auto probe = pages.probe_restore(*page, rec.domain.rank, columns);
                    if (probe.has_rank && probe.device_covers) {
                        for (auto& kp : kv_parts) {
                            if (kp.pool == static_cast<std::uint16_t>(pool) &&
                                kp.rank == rec.domain.rank) {
                                ++kp.missing;
                                kp.work.payload_bytes += probe.bytes;
                                ++kp.work.copy_operations;
                                break;
                            }
                        }
                    }
                }
                break;
            }
            if (need_full_scan) break;
            if (!matched) {
                if (const auto img = states_->image_for_allocation(rec.allocation);
                    img && *img == continuation_.image) {
                    const auto probe = states_->probe_restore(*img, rec.domain.rank);
                    if (probe.has_device) {
                        auto requirement = state_transfer_requirement(
                            {probe.bytes, 1}, runtime::ContextTransferDirection::HostToDevice);
                        requirement.rank = rec.domain.rank;
                        state_transfers.push_back(requirement);
                        state_added = true;
                    }
                }
            }
        }
        if (need_full_scan) return restore_requirements_full_scan(directory, removed_device);
        if (state_added && state_transfers.size() > 1) {
            const auto& parts   = states_->layout(states_->variant(continuation_.image)).parts;
            const auto rank_pos = [&](std::uint32_t rank) {
                for (std::size_t i = 0; i < parts.size(); ++i)
                    if (parts[i].rank == rank) return i;
                return parts.size();
            };
            std::sort(state_transfers.begin(), state_transfers.end(),
                      [&](const auto& a, const auto& b) {
                          return rank_pos(a.rank) < rank_pos(b.rank);
                      });
        }
        return materialize_restore_cache(state_transfers, kv_parts);
    }

    // Resuming computation can require a private tail even when every saved byte is resident.
    // Replica demotion leaves the logical writer/reference conditions unchanged.
    [[nodiscard]] std::vector<runtime::ContextTransferRequirement>
    replay_requirements(const ContextDirectory& directory,
                        std::span<const ContextSnapshot* const> retired = {}) const {
        std::vector<runtime::ContextTransferRequirement> result;
        std::vector<const HistoryPrefix*> retired_prefixes;
        for (std::size_t pool = 0; pool < prefixes_.size(); ++pool) {
            const auto& prefix = prefixes_[pool];
            if (prefix.frontier() % kPagedKVPageSize == 0) continue;
            retired_prefixes.clear();
            retired_prefixes.reserve(retired.size());
            for (const auto* snapshot : retired)
                retired_prefixes.push_back(&snapshot->prefix(pool));
            const auto& histories = directory.pool(prefix.history().pool_id).histories();
            auto copies           = history_tail_requirements(
                histories, histories.tail_copy_demand(prefix, retired_prefixes));
            result.insert(result.end(), copies.begin(), copies.end());
        }
        return result;
    }

    [[nodiscard]] StateId take_mutable_image() {
        if (!states_) throw std::logic_error("snapshot image already consumed");
        states_->consume_checkpoint(continuation_.image);
        if (use_ == ContextUse::Request)
            states_->release_request_reference(continuation_.image, memory_);
        states_ = nullptr;
        return continuation_.image;
    }

private:
    struct CachedKvPart {
        std::uint16_t pool    = 0;
        std::uint32_t rank    = 0;
        std::uint32_t missing = 0;
        TransferWork work{};
    };

    struct CachedRestore {
        bool valid                   = false;
        std::uint64_t state_revision = 0;
        std::vector<runtime::ContextTransferRequirement> state_transfers;
        std::vector<std::uint64_t> pool_revisions;
        std::vector<CachedKvPart> kv_parts;
    };

    static std::vector<runtime::ContextTransferRequirement>
    materialize_restore_cache(const std::vector<runtime::ContextTransferRequirement>& state_transfers,
                              const std::vector<CachedKvPart>& kv_parts) {
        std::vector<runtime::ContextTransferRequirement> result = state_transfers;
        for (const auto& kp : kv_parts) {
            if (!kp.missing) continue;
            auto requirement = kv_transfer_requirement(
                {runtime::KvPoolId{kp.pool}}, runtime::ContextTransferDirection::HostToDevice,
                kp.missing, kp.work);
            requirement.rank = kp.rank;
            result.push_back(requirement);
        }
        return result;
    }

    void scan_pool_into_cache(const ContextDirectory& directory, std::size_t p_idx,
                              CachedRestore& cache) const {
        const auto& prefix    = prefixes_[p_idx];
        const auto pool       = prefix.history().pool_id;
        const auto& storage   = directory.pool(pool);
        const auto& pages     = storage.pages();
        const auto& histories = storage.histories();
        const auto num_pages  = kv_pages_for_frontier(prefix.frontier());
        for (const auto& part : pages.layout().parts) {
            std::uint32_t missing = 0;
            TransferWork work{};
            for (std::uint32_t i = 0; i < num_pages; ++i) {
                const auto page    = histories.logical_page(prefix.history(), i);
                const auto columns = std::min<std::uint32_t>(
                    kPagedKVPageSize, prefix.frontier() - i * kPagedKVPageSize);
                const auto probe = pages.probe_restore(page, part.rank, columns);
                if (!probe.has_rank || probe.device_covers) continue;
                work.payload_bytes += probe.bytes;
                ++work.copy_operations;
                ++missing;
            }
            bool updated = false;
            for (auto& kp : cache.kv_parts) {
                if (kp.pool == static_cast<std::uint16_t>(pool) && kp.rank == part.rank) {
                    kp.missing = missing;
                    kp.work    = work;
                    updated    = true;
                    break;
                }
            }
            if (!updated)
                cache.kv_parts.push_back(
                    {static_cast<std::uint16_t>(pool), part.rank, missing, work});
        }
        cache.pool_revisions[p_idx] = pages.residency_revision();
    }

    void refresh_restore_cache(const ContextDirectory& directory) const {
        if (!restore_cache_) restore_cache_ = std::make_unique<CachedRestore>();
        auto& cache              = *restore_cache_;
        const auto cur_state_rev = states_->residency_revision();
        if (!cache.valid || cache.state_revision != cur_state_rev) {
            cache.state_transfers.clear();
            for (const auto& part : states_->layout(states_->variant(continuation_.image)).parts) {
                const auto probe = states_->probe_restore(continuation_.image, part.rank);
                if (probe.has_device) continue;
                auto requirement = state_transfer_requirement(
                    {probe.bytes, 1}, runtime::ContextTransferDirection::HostToDevice);
                requirement.rank = part.rank;
                cache.state_transfers.push_back(requirement);
            }
            cache.state_revision = cur_state_rev;
        }
        if (!cache.valid || cache.pool_revisions.size() != prefixes_.size()) {
            cache.kv_parts.clear();
            cache.pool_revisions.assign(prefixes_.size(), 0);
            for (std::size_t p_idx = 0; p_idx < prefixes_.size(); ++p_idx)
                scan_pool_into_cache(directory, p_idx, cache);
            cache.valid = true;
            return;
        }
        for (std::size_t p_idx = 0; p_idx < prefixes_.size(); ++p_idx) {
            const auto& prefix  = prefixes_[p_idx];
            const auto pool     = prefix.history().pool_id;
            const auto& storage = directory.pool(pool);
            const auto& pages   = storage.pages();
            const auto cur_rev  = pages.residency_revision();
            if (cache.pool_revisions[p_idx] == cur_rev) continue;
            const auto& histories           = storage.histories();
            const auto num_pages            = kv_pages_for_frontier(prefix.frontier());
            bool applied                    = true;
            std::vector<CachedKvPart> trial = cache.kv_parts;
            const bool ok                   = pages.visit_residency_events_since(
                cache.pool_revisions[p_idx], [&](const PageDirectory::ResidencyEvent& ev) {
                    if (!applied) return;
                    if (ev.position == PageDirectory::kUnknownPosition ||
                        ev.position == PageDirectory::kMultiPosition) {
                        applied = false;
                        return;
                    }
                    if (ev.position < num_pages &&
                        histories.logical_page(prefix.history(), ev.position) == ev.page) {
                        for (auto& kp : trial) {
                            if (kp.pool == static_cast<std::uint16_t>(pool) && kp.rank == ev.rank) {
                                if (ev.delta_missing > 0) {
                                    kp.missing += static_cast<std::uint32_t>(ev.delta_missing);
                                    kp.work.payload_bytes +=
                                        static_cast<std::uint64_t>(ev.delta_missing) * ev.bytes;
                                    kp.work.copy_operations +=
                                        static_cast<std::uint32_t>(ev.delta_missing);
                                } else if (ev.delta_missing < 0) {
                                    const auto dec = static_cast<std::uint32_t>(-ev.delta_missing);
                                    if (kp.missing < dec || kp.work.copy_operations < dec ||
                                        kp.work.payload_bytes <
                                            static_cast<std::uint64_t>(dec) * ev.bytes) {
                                        applied = false;
                                        return;
                                    }
                                    kp.missing -= dec;
                                    kp.work.payload_bytes -=
                                        static_cast<std::uint64_t>(dec) * ev.bytes;
                                    kp.work.copy_operations -= dec;
                                }
                                break;
                            }
                        }
                    }
                });
            if (ok && applied) {
                cache.kv_parts              = std::move(trial);
                cache.pool_revisions[p_idx] = cur_rev;
            } else {
                scan_pool_into_cache(directory, p_idx, cache);
            }
        }
    }

    [[nodiscard]] std::vector<runtime::ContextTransferRequirement>
    restore_requirements_full_scan(const ContextDirectory& directory,
                                   const ContextReleaseSet& removed_device) const {
        std::vector<runtime::ContextTransferRequirement> result;
        const auto& removed_records = removed_device.records;
        const bool has_removed      = !removed_records.empty();
        const auto record_less      = [](const RecordRelease& a, const RecordRelease& b) {
            return std::tuple(a.domain.rank, a.domain.memory, a.allocation.pool_id,
                              a.allocation.index, a.allocation.generation) <
                   std::tuple(b.domain.rank, b.domain.memory, b.allocation.pool_id,
                              b.allocation.index, b.allocation.generation);
        };
        const bool removed_sorted =
            has_removed &&
            std::is_sorted(removed_records.begin(), removed_records.end(), record_less);
        const auto is_removed = [&](const RecordRelease& record) {
            if (!has_removed) return false;
            return removed_sorted
                       ? std::binary_search(removed_records.begin(), removed_records.end(), record,
                                            record_less)
                       : std::find(removed_records.begin(), removed_records.end(), record) !=
                             removed_records.end();
        };
        for (const auto& part : states_->layout(states_->variant(continuation_.image)).parts) {
            const auto probe = states_->probe_restore(continuation_.image, part.rank);
            if (probe.has_device && !is_removed(probe.device_record)) continue;
            auto requirement = state_transfer_requirement(
                {probe.bytes, 1}, runtime::ContextTransferDirection::HostToDevice);
            requirement.rank = part.rank;
            result.push_back(requirement);
        }
        for (const auto& prefix : prefixes_) {
            const auto pool       = prefix.history().pool_id;
            const auto& storage   = directory.pool(pool);
            const auto& pages     = storage.pages();
            const auto& histories = storage.histories();
            const auto num_pages  = kv_pages_for_frontier(prefix.frontier());
            for (const auto& part : pages.layout().parts) {
                std::uint32_t missing = 0;
                TransferWork work;
                for (std::uint32_t i = 0; i < num_pages; ++i) {
                    const auto page    = histories.logical_page(prefix.history(), i);
                    const auto columns = std::min<std::uint32_t>(
                        kPagedKVPageSize, prefix.frontier() - i * kPagedKVPageSize);
                    const auto probe = pages.probe_restore(page, part.rank, columns);
                    if (!probe.has_rank) continue;
                    if (probe.device_covers && !is_removed(probe.device_record)) continue;
                    work.payload_bytes += probe.bytes;
                    ++work.copy_operations;
                    ++missing;
                }
                if (missing) {
                    auto requirement = kv_transfer_requirement(
                        {runtime::KvPoolId{static_cast<std::uint16_t>(pool)}},
                        runtime::ContextTransferDirection::HostToDevice, missing, work);
                    requirement.rank = part.rank;
                    result.push_back(requirement);
                }
            }
        }
        return result;
    }

    void release() noexcept {
        if (states_ && use_ == ContextUse::Request)
            states_->release_request_reference(continuation_.image, memory_);
        if (states_ && !states_->release_checkpoint_owner(continuation_.image)) std::terminate();
        states_ = nullptr;
    }

    StateDirectory* states_;
    Continuation<Metadata> continuation_;
    std::vector<HistoryPrefix> prefixes_;
    PrefixRef identity_;
    ContextUse use_       = ContextUse::Cache;
    ContextMemory memory_ = ContextMemory::Device;
    mutable std::unique_ptr<CachedRestore> restore_cache_;
};

} // namespace ninfer::models::context
