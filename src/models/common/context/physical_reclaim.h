#pragma once

#include "models/common/context/directory.h"
#include "models/common/context/release_inventory.h"
#include "models/common/context/directory/state.h"
#include "models/common/context/work.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::models::context {

struct ReclaimPool {
    const HistoryDirectory* histories = nullptr;
    const PageDirectory* pages        = nullptr;
};

// Shared store facts for both Native implementations. Model code supplies actual snapshot
// prefixes (including its backend frontier), pool layouts, and state-image size.
struct PhysicalReclaim {
    struct Page {
        PageId handle;
        std::uint32_t position = 0;
        bool releasable        = false;
    };

    struct Group {
        std::vector<CheckpointHandle> sources;
        std::vector<StateId> states;
        std::vector<std::vector<Page>> pages;
        ContextReleaseSet released;
        bool has_released = false;
    };

    std::vector<Group> groups;
    std::shared_ptr<ReleaseInventory<ContextReleaseSet>> inventory;

    template <class Store>
    PhysicalReclaim(const Store& checkpoints, const ContextDirectory& directory,
                    std::span<const ReclaimPool> pools, std::span<const CheckpointHandle> allowed,
                    std::span<const CheckpointHandle> excluded, bool keep_group_released = true)
        : inventory(std::make_shared<ReleaseInventory<ContextReleaseSet>>(checkpoints.size())) {
        const auto& states = directory.states();
        std::vector<bool> eligible(checkpoints.size());
        for (const auto h : allowed)
            if (checkpoints.erasable(h)) eligible[h.index] = true;
        for (const auto h : excluded)
            if (checkpoints.valid(h)) eligible[h.index] = false;
        for (std::uint32_t i = 0; i < checkpoints.size(); ++i)
            if (checkpoints.valid(checkpoints.handle(i))) inventory->include(checkpoints.handle(i));

        struct CohortKeyHash {
            std::size_t operator()(const std::vector<std::uint32_t>& v) const noexcept {
                std::size_t h = 14695981039346656037ULL ^ v.size();
                for (const auto x : v) {
                    std::size_t k = static_cast<std::size_t>(x) + 0x9e3779b97f4a7c15ULL;
                    k             = (k ^ (k >> 30)) * 0xbf58476d1ce4e5b9ULL;
                    k             = (k ^ (k >> 27)) * 0x94d049bb133111ebULL;
                    h ^= k + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                }
                return h;
            }
        };
        std::unordered_map<std::vector<std::uint32_t>, std::uint32_t, CohortKeyHash> cohort_index;
        std::vector<std::pair<std::vector<std::uint32_t>, Group>> cohort_entries;
        cohort_index.reserve(checkpoints.size() * 2 + 16);
        cohort_entries.reserve(checkpoints.size() * 2 + 16);
        const auto get_or_create_cohort = [&](const std::vector<std::uint32_t>& key) -> std::uint32_t {
            const auto it = cohort_index.find(key);
            if (it != cohort_index.end()) return it->second;
            const auto idx = static_cast<std::uint32_t>(cohort_entries.size());
            cohort_index.emplace(key, idx);
            cohort_entries.emplace_back(key, Group{});
            return idx;
        };
        const auto permitted = [&](const auto& holders) {
            return std::all_of(holders.begin(), holders.end(), [&](auto i) { return eligible[i]; });
        };
        std::vector<std::uint32_t> single_holder(1);
        for (std::uint32_t i = 0; i < eligible.size(); ++i)
            if (eligible[i]) {
                single_holder[0] = i;
                cohort_entries[get_or_create_cohort(single_holder)].second.released.catalog.push_back(
                    checkpoints.retirement(checkpoints.handle(i)));
            }

        {
            struct Image {
                StateId handle;
                std::vector<std::uint32_t> holders;
            };

            std::vector<Image> images;
            for (std::uint32_t i = 0; i < checkpoints.size(); ++i) {
                const auto& slot = checkpoints[i];
                if (!slot.value) continue;
                const auto image = slot.value->snapshot.continuation().image;
                const auto index = states.descriptor_index(image);
                if (images.size() <= index) images.resize(std::size_t(index) + 1);
                auto& entry  = images[index];
                entry.handle = image;
                entry.holders.push_back(i);
            }
            for (const auto& image : images) {
                if (image.holders.empty() || !permitted(image.holders)) continue;
                auto& group = cohort_entries[get_or_create_cohort(image.holders)].second;
                if (states.device_resident(image.handle)) group.states.push_back(image.handle);
                if (image.holders.size() != states.checkpoint_references(image.handle) ||
                    !states.can_release_after_checkpoint_references(image.handle,
                                                                    image.holders.size()))
                    continue;
                group.released.merge(directory.state_release(image.handle));
            }
        }

        constexpr auto none = std::numeric_limits<std::uint32_t>::max();
        for (std::uint16_t pool = 0; pool < pools.size(); ++pool) {
            const auto& storage = pools[pool];
            if (!storage.histories) continue;
            const auto& histories = *storage.histories;
            const auto& pages     = *storage.pages;

            struct History {
                HistoryId handle;
                std::vector<std::uint32_t> holders;
            };

            std::vector<History> histories_by_id;
            std::vector<const HistoryPrefix*> prefixes;
            for (std::uint32_t i = 0; i < checkpoints.size(); ++i) {
                const auto& slot = checkpoints[i];
                if (!slot.value || pool >= slot.value->snapshot.prefixes().size()) continue;
                const auto& prefix = slot.value->snapshot.prefix(pool);
                prefixes.push_back(&prefix);
                const auto index = histories.descriptor_index(prefix.history());
                if (histories_by_id.size() <= index) histories_by_id.resize(std::size_t(index) + 1);
                auto& entry  = histories_by_id[index];
                entry.handle = prefix.history();
                entry.holders.push_back(i);
            }
            const auto retired_histories = histories.released_histories(prefixes);
            for (const auto handle : retired_histories) {
                const auto& holders = histories_by_id[handle.index].holders;
                if (permitted(holders))
                    cohort_entries[get_or_create_cohort(holders)].second.released.histories.push_back(
                        handle);
            }
            // Store proof includes owners outside the checkpoint catalog, active histories,
            // unfinished bindings, and source pins. They never become fictitious free bytes.
            std::vector<bool> releasable;
            for (const auto page : histories.released_pages(prefixes)) {
                const auto index = pages.descriptor_index(page);
                if (releasable.size() <= index) releasable.resize(std::size_t(index) + 1);
                releasable[index] = true;
            }

            struct PageOwners {
                PageId handle;
                std::uint32_t holders = std::numeric_limits<std::uint32_t>::max();
                std::uint32_t position = 0, last_owner = 0;
            };

            std::vector<PageOwners> owners;
            owners.resize(releasable.size());
            std::vector<std::vector<std::uint32_t>> holder_sets;
            std::unordered_map<std::uint64_t, std::uint32_t> merged_sets;
            std::vector<PageId> interval_pages;
            for (const auto& history : histories_by_id) {
                if (history.holders.empty()) continue;
                std::vector<std::uint32_t> boundaries{0};
                for (const auto i : history.holders)
                    boundaries.push_back(kv_pages_for_frontier(
                        checkpoints[i].value->snapshot.prefix(pool).frontier()));
                std::sort(boundaries.begin(), boundaries.end());
                boundaries.erase(std::unique(boundaries.begin(), boundaries.end()),
                                 boundaries.end());
                for (std::size_t interval = 1; interval < boundaries.size(); ++interval) {
                    const auto begin = boundaries[interval - 1], end = boundaries[interval];
                    std::vector<std::uint32_t> holders;
                    for (const auto i : history.holders)
                        if (kv_pages_for_frontier(
                                checkpoints[i].value->snapshot.prefix(pool).frontier()) > begin)
                            holders.push_back(i);
                    const auto last_owner = holders.back();
                    const auto set        = static_cast<std::uint32_t>(holder_sets.size());
                    holder_sets.push_back(std::move(holders));
                    interval_pages.clear();
                    histories.append_page_range(history.handle, begin, end, interval_pages);
                    std::uint32_t prev_in = none, prev_out = none;
                    for (std::uint32_t offset = 0; offset < interval_pages.size(); ++offset) {
                        const auto page     = interval_pages[offset];
                        const auto position = begin + offset;
                        const auto index    = page.index;
                        if (owners.size() <= index) owners.resize(std::size_t(index) + 1);
                        auto& entry  = owners[index];
                        entry.handle = page;
                        if (entry.holders == none) {
                            entry.holders = set;
                        } else if (entry.holders == prev_in) {
                            entry.holders = prev_out;
                        } else {
                            prev_in = entry.holders;
                            const auto key = (std::uint64_t(entry.holders) << 32) | set;
                            auto [merged, added] = merged_sets.try_emplace(
                                key, static_cast<std::uint32_t>(holder_sets.size()));
                            if (added) {
                                std::vector<std::uint32_t> joined;
                                const auto& left  = holder_sets[entry.holders];
                                const auto& right = holder_sets[set];
                                std::set_union(left.begin(), left.end(), right.begin(), right.end(),
                                               std::back_inserter(joined));
                                holder_sets.push_back(std::move(joined));
                            }
                            prev_out      = merged->second;
                            entry.holders = prev_out;
                        }
                        if (last_owner >= entry.last_owner) {
                            entry.last_owner = last_owner;
                            entry.position   = position;
                        }
                    }
                }
            }
            // Resolve each unique holder set into cohorts at most once instead of per KV page.
            std::vector<std::uint32_t> set_cohort(holder_sets.size(), none);
            std::vector<std::uint8_t> set_state(holder_sets.size(), 0); // 0=unvisited, 1=ok, 2=denied
            std::vector<std::pair<std::uint32_t, std::size_t>> pool_release_starts;
            pool_release_starts.reserve(holder_sets.size());
            for (std::uint32_t i = 0; i < owners.size(); ++i) {
                const auto& entry = owners[i];
                if (entry.holders == none) continue;
                auto& state = set_state[entry.holders];
                if (state == 0) {
                    if (permitted(holder_sets[entry.holders])) {
                        state                     = 1;
                        const auto cidx           = get_or_create_cohort(holder_sets[entry.holders]);
                        auto& group               = cohort_entries[cidx].second;
                        if (group.pages.size() < pools.size()) group.pages.resize(pools.size());
                        set_cohort[entry.holders] = cidx;
                        if (group.pages[pool].empty())
                            pool_release_starts.emplace_back(cidx, group.released.pages.size());
                    } else {
                        state = 2;
                    }
                }
                if (state != 1) continue;
                auto& group         = cohort_entries[set_cohort[entry.holders]].second;
                const bool released = i < releasable.size() && releasable[i];
                group.pages[pool].push_back({entry.handle, entry.position, released});
                if (released) group.released.pages.push_back(entry.handle);
            }
            for (const auto& [cidx, start_idx] : pool_release_starts) {
                auto& group           = cohort_entries[cidx].second;
                const auto& rel_pages = group.released.pages;
                if (rel_pages.size() > start_idx) {
                    pages.collect_all_records(
                        std::span<const PageId>(rel_pages).subspan(start_idx),
                        group.released.records);
                }
            }
        }
        std::vector<std::uint32_t> cohort_order(cohort_entries.size());
        for (std::uint32_t i = 0; i < cohort_order.size(); ++i) cohort_order[i] = i;
        std::sort(cohort_order.begin(), cohort_order.end(), [&](std::uint32_t a, std::uint32_t b) {
            return cohort_entries[a].first < cohort_entries[b].first;
        });
        groups.reserve(cohort_order.size());
        for (const auto cidx : cohort_order) {
            auto& [indices, group] = cohort_entries[cidx];
            group.has_released = !group.released.empty();
            group.released.normalize();
            for (const auto i : indices) group.sources.push_back(checkpoints.handle(i));
            for (auto& pages : group.pages)
                std::sort(pages.begin(), pages.end(),
                          [](const auto& a, const auto& b) { return a.position > b.position; });
            if (group.pages.size() < pools.size()) group.pages.resize(pools.size());
            if (keep_group_released) {
                inventory->add(group.sources, group.released);
            } else {
                inventory->add(group.sources, std::move(group.released));
            }
            groups.push_back(std::move(group));
        }
    }
};

} // namespace ninfer::models::context
