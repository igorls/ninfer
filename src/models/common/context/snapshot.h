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
          identity_(std::move(other.identity_)), use_(other.use_), memory_(other.memory_) {}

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
            states_       = std::exchange(other.states_, nullptr);
            continuation_ = std::move(other.continuation_);
            prefixes_     = std::move(other.prefixes_);
            identity_     = std::move(other.identity_);
            use_          = other.use_;
            memory_       = other.memory_;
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
            const auto pool      = prefix.history().pool_id;
            const auto& storage  = directory.pool(pool);
            const auto& pages    = storage.pages();
            const auto& histories = storage.histories();
            const auto num_pages = kv_pages_for_frontier(prefix.frontier());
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

    // Resuming computation can require a private tail even when every saved byte is resident.
    // Replica demotion leaves the logical writer/reference conditions unchanged.
    [[nodiscard]] std::vector<runtime::ContextTransferRequirement>
    replay_requirements(const ContextDirectory& directory,
                        std::span<const ContextSnapshot* const> retired = {}) const {
        std::vector<runtime::ContextTransferRequirement> result;
        std::vector<const HistoryPrefix*> retired_prefixes;
        retired_prefixes.reserve(retired.size());
        for (std::size_t pool = 0; pool < prefixes_.size(); ++pool) {
            const auto& prefix = prefixes_[pool];
            retired_prefixes.clear();
            for (const auto* snapshot : retired)
                retired_prefixes.push_back(&snapshot->prefix(pool));
            const auto& histories = directory.pool(prefix.history().pool_id).histories();
            auto copies           = history_tail_requirements(
                histories, histories.binding_demand(&prefix, prefix.frontier(), prefix.frontier(),
                                                              retired_prefixes));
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
};

} // namespace ninfer::models::context
