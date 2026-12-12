#include "models/qwen4_exp/session/internal.h"
#include "models/common/vision/window.h"

#include "models/common/context/physical_reclaim.h"
#include "models/common/context/recovery_store.h"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>

namespace ninfer::models::qwen4_exp::detail {
namespace {

template <class T>
void append_unique(std::vector<T>& values, const T& value) {
    if (std::find(values.begin(), values.end(), value) == values.end()) values.push_back(value);
}

bool has_host(const SessionImpl& session) {
    const auto ranks = session.directory.records().ranks();
    return std::any_of(ranks.begin(), ranks.end(),
                       [](const auto& rank) { return rank.host_bytes; });
}

context::PhysicalReclaim physical_facts(const SessionImpl& session,
                                        std::span<const CheckpointHandle> allowed,
                                        std::span<const CheckpointHandle> excluded = {},
                                        bool keep_group_released = true) {
    std::vector<context::ReclaimPool> pools;
    for (std::uint16_t i = 0; i < session.directory.pool_count(); ++i) {
        const auto& pool = session.directory.pool(i);
        pools.push_back({&pool.histories(), &pool.pages()});
    }
    return {session.checkpoints, session.directory, pools, allowed, excluded, keep_group_released};
}

void seal(Demotion& plan) {
    const auto& session = *plan.owner;
    for (const auto image : plan.images) {
        plan.image_epochs.push_back(session.directory.states().content_epoch(image));
    }
    for (std::uint16_t pool = 0; pool < session.directory.pool_count(); ++pool) {
        const auto& pages = session.directory.pool(pool).pages();
        for (const auto page : plan.pages[pool]) {
            plan.page_versions[pool].push_back(
                {pages.content_epoch(page), pages.committed_columns(page)});
        }
    }
}

bool valid_demotion(const SessionImpl& session, const Demotion& plan) {
    if (plan.images.size() != plan.image_epochs.size()) return false;
    std::vector<CheckpointHandle> unique_records;
    unique_records.reserve(plan.records.size());
    std::vector<bool> in_records;
    for (const auto handle : plan.records) {
        if (!session.checkpoints.erasable(handle)) return false;
        if (std::find(unique_records.begin(), unique_records.end(), handle) ==
            unique_records.end()) {
            unique_records.push_back(handle);
        }
    }
    const auto ensure_record_mask = [&]() -> const std::vector<bool>& {
        if (in_records.empty()) {
            in_records.assign(session.checkpoints.size(), false);
            for (const auto handle : unique_records) in_records[handle.index] = true;
        }
        return in_records;
    };
    const auto& states = session.directory.states();
    if (!plan.images.empty()) {
        std::unordered_map<std::uint32_t, std::uint32_t> image_holders;
        image_holders.reserve(unique_records.size());
        for (const auto handle : unique_records) {
            const auto img = session.checkpoints.at(handle).snapshot.continuation().image;
            ++image_holders[img.index];
        }
        std::vector<Image> need_catalog_check;
        for (std::size_t i = 0; i < plan.images.size(); ++i) {
            const auto image = plan.images[i];
            const auto it    = image_holders.find(image.index);
            if (!states.valid(image) || it == image_holders.end() ||
                !states.device_resident(image) ||
                states.content_epoch(image) != plan.image_epochs[i] ||
                states.role(image) != context::StateRole::CheckpointImmutable ||
                !states.can_release_after_checkpoint_references(
                    image, states.checkpoint_references(image))) {
                return false;
            }
            if (it->second != states.checkpoint_references(image)) {
                need_catalog_check.push_back(image);
            }
        }
        // Fallback when non-catalog holders (e.g. paused ResumeState / external ContextSnapshot)
        // also hold checkpoint references: confirm no OTHER valid catalog checkpoint holds image.
        if (!need_catalog_check.empty()) {
            const auto& mask = ensure_record_mask();
            for (std::uint32_t i = 0; i < session.checkpoints.size(); ++i) {
                if (mask[i]) continue;
                const auto& slot = session.checkpoints[i];
                if (!slot.value) continue;
                const auto img = slot.value->snapshot.continuation().image;
                if (std::find(need_catalog_check.begin(), need_catalog_check.end(), img) !=
                    need_catalog_check.end()) {
                    return false;
                }
            }
        }
    }
    for (std::uint16_t pool = 0; pool < session.directory.pool_count(); ++pool) {
        if (plan.pages[pool].size() != plan.page_versions[pool].size()) return false;
        if (plan.pages[pool].empty()) continue;
        const auto& storage   = session.directory.pool(pool);
        const auto& histories = storage.histories();
        const auto& store     = storage.pages();
        std::vector<const context::HistoryPrefix*> prefixes;
        prefixes.reserve(unique_records.size());
        for (const auto handle : unique_records)
            prefixes.push_back(&session.checkpoints.at(handle).snapshot.prefix(pool));
        if (!histories.pages_owned_exclusively_by(plan.pages[pool], prefixes)) {
            // Fallback for non-catalog holders (e.g. deactivated owned history with
            // active_references == 0 or external HistoryPrefix): match PhysicalReclaim's exact
            // catalog-exclusivity semantics without rebuilding PhysicalReclaim.
            std::unordered_map<std::uint32_t, std::pair<context::HistoryId, std::uint32_t>>
                own_histories;
            own_histories.reserve(prefixes.size());
            for (const auto* prefix : prefixes) {
                const auto h   = prefix->history();
                const auto npg = context::kv_pages_for_frontier(prefix->frontier());
                auto& entry    = own_histories[h.index];
                entry.first    = h;
                entry.second   = std::max(entry.second, npg);
            }
            bool any_unknown_pos = false;
            for (const auto page : plan.pages[pool]) {
                if (!store.valid(page)) return false;
                const auto pos = store.logical_position(page);
                if (pos == context::PageDirectory::kUnknownPosition ||
                    pos == context::PageDirectory::kMultiPosition) {
                    any_unknown_pos = true;
                    break;
                }
                bool held_by_records = false;
                for (const auto& [hidx, info] : own_histories) {
                    if (pos < info.second && histories.logical_page(info.first, pos) == page) {
                        held_by_records = true;
                        break;
                    }
                }
                if (!held_by_records) return false;
            }
            if (any_unknown_pos) {
                std::unordered_set<std::uint32_t> remaining;
                remaining.reserve(plan.pages[pool].size());
                for (const auto page : plan.pages[pool]) remaining.insert(page.index);
                for (const auto& [hidx, info] : own_histories) {
                    for (std::uint32_t i = 0; i < info.second && !remaining.empty(); ++i)
                        remaining.erase(histories.logical_page(info.first, i).index);
                    if (remaining.empty()) break;
                }
                if (!remaining.empty()) return false;
            }
            const auto& mask = ensure_record_mask();
            std::unordered_map<std::uint32_t, std::pair<context::HistoryId, std::uint32_t>>
                foreign_histories;
            for (std::uint32_t i = 0; i < session.checkpoints.size(); ++i) {
                if (mask[i]) continue;
                const auto& slot = session.checkpoints[i];
                if (!slot.value || pool >= slot.value->snapshot.prefixes().size()) continue;
                const auto& prefix = slot.value->snapshot.prefix(pool);
                const auto h       = prefix.history();
                const auto npg     = context::kv_pages_for_frontier(prefix.frontier());
                auto& entry        = foreign_histories[h.index];
                entry.first        = h;
                entry.second       = std::max(entry.second, npg);
            }
            if (!foreign_histories.empty()) {
                if (!any_unknown_pos) {
                    for (const auto page : plan.pages[pool]) {
                        const auto pos = store.logical_position(page);
                        for (const auto& [hidx, info] : foreign_histories) {
                            if (pos < info.second &&
                                histories.logical_page(info.first, pos) == page)
                                return false;
                        }
                    }
                } else {
                    std::unordered_set<std::uint32_t> plan_set;
                    plan_set.reserve(plan.pages[pool].size());
                    for (const auto page : plan.pages[pool]) plan_set.insert(page.index);
                    for (const auto& [hidx, info] : foreign_histories) {
                        for (std::uint32_t i = 0; i < info.second; ++i) {
                            if (plan_set.count(histories.logical_page(info.first, i).index))
                                return false;
                        }
                    }
                }
            }
        }
        for (std::size_t i = 0; i < plan.pages[pool].size(); ++i) {
            const auto page    = plan.pages[pool][i];
            const auto version = plan.page_versions[pool][i];
            if (!store.valid(page) || !store.device_resident(page) || !store.can_pin_source(page) ||
                store.source_pins(page) || store.active_history_references(page) ||
                store.content_epoch(page) != version.epoch ||
                store.committed_columns(page) != version.columns) {
                return false;
            }
        }
    }
    return true;
}

struct DeviceShortageSummary {
    bool unrestricted             = false;
    bool already_ready            = false;
    bool has_insufficient_device  = false;
    std::size_t max_excess_blocks = 0;
    const context::ContextAssessment* assessment = nullptr;

    [[nodiscard]] RecordClassShortage
    shortage_for(const SessionImpl& session,
                 std::span<const context::RecordRelease> samples) const {
        RecordClassShortage merged{};
        if (!assessment || !has_insufficient_device) return merged;
        const auto& records = session.directory.records();
        for (const auto& sample : samples) {
            for (const auto& dom : assessment->placement.domains) {
                if (dom.domain.memory != context::ContextMemory::Device ||
                    dom.placement.status != PoolAvailability::InsufficientCapacity ||
                    dom.placement.class_shortages.empty())
                    continue;
                if (dom.domain.rank != sample.domain.rank) continue;
                const auto rc = records.pool(dom.domain).resolve(sample.allocation).record_class;
                if (!rc.valid() || rc.index >= dom.placement.class_shortages.size()) continue;
                const auto& sh            = dom.placement.class_shortages[rc.index];
                merged.deficit_records    = std::max(merged.deficit_records, sh.deficit_records);
                merged.free_block_records = std::max(merged.free_block_records, sh.free_block_records);
                merged.records_per_block  = std::max(merged.records_per_block, sh.records_per_block);
            }
        }
        return merged;
    }
};

struct PoolDemotionStats {
    std::array<std::vector<ContextDemotion>, 2> cross_class_donors;
    std::array<std::size_t, 2> direct_emitted_pages{0, 0};
    std::array<std::size_t, 2> direct_deficit_records{0, 0};
    std::array<std::size_t, 2> direct_records_per_block{0, 0};
    std::array<std::size_t, 2> donor_total_pages{0, 0};
    std::array<std::size_t, 2> donor_free_block_records{SIZE_MAX, SIZE_MAX};
    std::array<std::size_t, 2> donor_target_pages{SIZE_MAX, SIZE_MAX};
};

constexpr std::size_t kMaxHeadroomOverflowPages = 32;

void append_demotions_for_group(const SessionImpl& session,
                                const context::PhysicalReclaim::Group& group,
                                const DeviceShortageSummary& summary,
                                std::vector<ContextDemotion>& output,
                                PoolDemotionStats& pool_stats) {
    struct PageCandidate {
        context::PageId page;
        std::uint32_t rec_begin = 0, rec_end = 0;
        std::size_t copy_bytes = 0;
    };

    const auto output_before_group = output.size();
    for (std::uint16_t pool = 0; pool < session.directory.pool_count(); ++pool) {
        if (group.pages[pool].empty()) continue;
        const auto& pages  = session.directory.pool(pool).pages();
        const auto& layout = pages.layout();
        std::vector<PageCandidate> candidates;
        std::vector<context::RecordRelease> candidate_records;
        RecordClassShortage sh{};
        bool have_shortage = false;
        bool skip_pool     = false;
        candidates.reserve(group.pages[pool].size());
        candidate_records.reserve(group.pages[pool].size() * layout.parts.size());
        for (const auto& item : group.pages[pool]) {
            const auto page      = item.handle;
            const auto rec_begin = static_cast<std::uint32_t>(candidate_records.size());
            const auto probe     = pages.probe_demotion(page, candidate_records);
            if (!probe.eligible) continue;
            const auto rec_end = static_cast<std::uint32_t>(candidate_records.size());
            if (rec_end <= rec_begin) continue;
            if (!have_shortage && !summary.unrestricted && !summary.already_ready &&
                summary.has_insufficient_device) {
                have_shortage = true;
                sh            = summary.shortage_for(
                    session, std::span<const context::RecordRelease>(candidate_records)
                                 .subspan(rec_begin, rec_end - rec_begin));
                if (sh.deficit_records == 0 && sh.free_block_records == 0) {
                    skip_pool = true;
                    break;
                }
            }
            candidates.push_back({page, rec_begin, rec_end, probe.copy_bytes});
        }
        if (skip_pool || candidates.empty()) continue;
        // Zero-copy (already Host-resident) pages go first; preserve descending page position within each partition.
        std::stable_partition(candidates.begin(), candidates.end(),
                              [](const auto& c) { return c.copy_bytes == 0; });

        std::size_t count     = candidates.size();
        bool is_cross_donor   = false;
        std::size_t target    = candidates.size();
        if (summary.unrestricted) {
            count = candidates.size();
        } else if (summary.already_ready) {
            count = 1;
        } else if (summary.has_insufficient_device) {
            if (sh.deficit_records > 0) {
                const auto deficit_blocks =
                    sh.records_per_block > 0
                        ? (sh.deficit_records + sh.records_per_block - 1) / sh.records_per_block
                        : 1;
                target = sh.deficit_records;
                if (summary.max_excess_blocks > deficit_blocks && sh.records_per_block > 0) {
                    target += (summary.max_excess_blocks - deficit_blocks) * sh.records_per_block;
                }
                count = std::min(candidates.size(), target);
                pool_stats.direct_emitted_pages[pool] += count;
                pool_stats.direct_deficit_records[pool] =
                    std::max(pool_stats.direct_deficit_records[pool], sh.deficit_records);
                pool_stats.direct_records_per_block[pool] =
                    std::max(pool_stats.direct_records_per_block[pool], sh.records_per_block);
            } else if (sh.free_block_records > 0) {
                const auto blocks_needed = std::max<std::size_t>(1, summary.max_excess_blocks);
                target = sh.free_block_records + (blocks_needed - 1) * sh.records_per_block;
                count  = std::min(candidates.size(), target);
                is_cross_donor                           = true;
                pool_stats.donor_free_block_records[pool] = sh.free_block_records;
                pool_stats.donor_target_pages[pool]       = target;
                pool_stats.donor_total_pages[pool] += count;
            } else {
                continue;
            }
        }

        auto plan     = std::make_shared<Demotion>();
        plan->owner   = &session;
        plan->records = group.sources;
        plan->pages[pool].reserve(count);
        ContextReleaseSet released;
        released.records.reserve(count * layout.parts.size());
        std::size_t host_bytes = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const auto& c = candidates[i];
            host_bytes += c.copy_bytes;
            plan->pages[pool].push_back(c.page);
            released.records.insert(released.records.end(),
                                    candidate_records.begin() + c.rec_begin,
                                    candidate_records.begin() + c.rec_end);
        }
        if (!summary.unrestricted && !summary.already_ready && count < candidates.size()) {
            const auto extra = std::min(candidates.size() - count, kMaxHeadroomOverflowPages);
            plan->headroom_extra_pages.reserve(extra);
            for (std::size_t i = 0; i < extra; ++i)
                plan->headroom_extra_pages.push_back(candidates[count + i].page);
        }
        seal(*plan);
        released.normalize();
        ContextDemotion result;
        result.sources    = plan->records;
        result.released   = std::move(released);
        result.host_bytes = host_bytes;
        result.impl       = std::move(plan);
        if (is_cross_donor)
            pool_stats.cross_class_donors[pool].push_back(std::move(result));
        else
            output.push_back(std::move(result));
    }

    if (summary.already_ready && output.size() > output_before_group) return;

    const auto& states = session.directory.states();
    for (const auto image : group.states) {
        if (states.role(image) != context::StateRole::CheckpointImmutable ||
            !states.can_release_after_checkpoint_references(image,
                                                            states.checkpoint_references(image))) {
            continue;
        }
        ContextReleaseSet released;
        std::size_t host_bytes = 0;
        const bool on_host     = states.host_resident(image);
        for (const auto& part : states.layout(states.variant(image)).parts) {
            const auto probe = states.probe_restore(image, part.rank);
            if (!probe.has_device) continue;
            released.records.push_back(probe.device_record);
            if (!on_host) host_bytes += probe.bytes;
        }
        if (released.records.empty()) continue;
        if (summary.has_insufficient_device) {
            const auto sh = summary.shortage_for(session, released.records);
            if (!sh.deficit_records && !sh.free_block_records) continue;
        }
        auto plan     = std::make_shared<Demotion>();
        plan->owner   = &session;
        plan->records = group.sources;
        plan->images.push_back(image);
        seal(*plan);
        released.normalize();
        ContextDemotion result;
        result.sources    = plan->records;
        result.released   = std::move(released);
        result.host_bytes = host_bytes;
        result.impl       = std::move(plan);
        output.push_back(std::move(result));
    }
}

} // namespace

std::vector<Image> SessionImpl::checkpoint_images(std::span<const CheckpointHandle> records) const {
    std::vector<Image> images;
    std::unordered_set<std::uint32_t> seen;
    for (const auto handle : records) {
        if (!checkpoints.valid(handle)) continue;
        const auto image = checkpoints.at(handle).snapshot.continuation().image;
        if (seen.insert(image.index).second) images.push_back(image);
    }
    return images;
}

std::vector<context::PageId>
SessionImpl::checkpoint_pages(std::span<const CheckpointHandle> records, std::uint32_t pool) const {
    std::vector<context::PageId> pages;
    std::unordered_set<std::uint32_t> seen;
    for (const auto handle : records) {
        if (!checkpoints.valid(handle)) continue;
        const auto& prefix    = checkpoints.at(handle).snapshot.prefix(pool);
        const auto& histories = directory.pool(pool).histories();
        for (std::uint32_t i = 0; i < context::kv_pages_for_frontier(prefix.frontier()); ++i) {
            const auto page = histories.logical_page(prefix.history(), i);
            if (seen.insert(page.index).second) pages.push_back(page);
        }
    }
    return pages;
}

ContextReleaseSet SessionImpl::footprint(std::span<const CheckpointHandle> input,
                                         bool released) const {
    ContextReleaseSet result;
    if (input.empty()) return result;
    if (released) {
        std::unordered_set<std::uint32_t> seen;
        std::unordered_map<std::uint32_t, std::pair<Image, std::uint32_t>> images;
        std::vector<std::vector<const context::HistoryPrefix*>> prefixes(directory.pool_count());
        for (const auto handle : input) {
            if (!checkpoints.erasable(handle)) return {};
            if (!seen.insert(handle.index).second) continue;
            const auto& snapshot = checkpoints.at(handle).snapshot;
            const auto image     = snapshot.continuation().image;
            auto& holders        = images[image.index];
            holders.first        = image;
            ++holders.second;
            result.catalog.push_back(checkpoints.retirement(handle));
            for (std::size_t pool = 0; pool < snapshot.prefixes().size(); ++pool)
                prefixes.at(pool).push_back(&snapshot.prefix(pool));
        }
        const auto& states = directory.states();
        for (const auto& item : images) {
            const auto [image, references] = item.second;
            if (references == states.checkpoint_references(image) &&
                states.can_release_after_checkpoint_references(image, references))
                result.merge(directory.state_release(image));
        }
        for (std::uint16_t pool = 0; pool < directory.pool_count(); ++pool) {
            const auto& histories = directory.pool(pool).histories();
            const auto retired    = histories.released_histories(prefixes[pool]);
            result.histories.insert(result.histories.end(), retired.begin(), retired.end());
            for (const auto page : histories.released_pages(prefixes[pool])) {
                const auto facts = directory.page_release(page);
                result.records.insert(result.records.end(), facts.records.begin(),
                                      facts.records.end());
                result.pages.push_back(page);
            }
        }
        result.normalize();
        return result;
    }
    for (const auto image : checkpoint_images(input)) result.merge(directory.state_release(image));
    for (std::uint16_t pool = 0; pool < directory.pool_count(); ++pool) {
        for (const auto page : checkpoint_pages(input, pool)) {
            const auto facts = directory.page_release(page);
            result.records.insert(result.records.end(), facts.records.begin(), facts.records.end());
            result.pages.push_back(page);
        }
    }
    result.normalize();
    return result;
}

std::size_t SessionImpl::host_released(std::span<const CheckpointHandle> records) const {
    return directory.released_bytes(
        footprint(records, true).replicas(context::ContextMemory::Host));
}

std::shared_ptr<Demotion> SessionImpl::demotion(std::span<const CheckpointHandle> records) const {
    if (!has_host(*this)) return {};
    auto plan   = std::make_shared<Demotion>();
    plan->owner = this;
    for (const auto handle : records) {
        if (checkpoints.valid(handle)) append_unique(plan->records, handle);
    }
    for (const auto image : checkpoint_images(plan->records)) {
        if (directory.states().device_resident(image) && !directory.states().source_pins(image)) {
            plan->images.push_back(image);
        }
    }
    for (std::uint16_t pool = 0; pool < directory.pool_count(); ++pool) {
        const auto& pages = directory.pool(pool).pages();
        for (const auto page : checkpoint_pages(plan->records, pool)) {
            if (pages.device_resident(page) && !pages.source_pins(page) &&
                !pages.active_history_references(page))
                plan->pages[pool].push_back(page);
        }
    }
    seal(*plan);
    return plan->empty() ? nullptr : plan;
}

ContextDemotion SessionImpl::describe_demotion(std::shared_ptr<const Demotion> plan) const {
    ContextDemotion result;
    result.sources = plan->records;
    for (const auto image : plan->images) {
        result.released.merge(
            directory.state_release(image).replicas(context::ContextMemory::Device));
    }
    for (std::uint16_t pool = 0; pool < directory.pool_count(); ++pool) {
        for (const auto page : plan->pages[pool]) {
            const auto records =
                directory.page_release(page).replicas(context::ContextMemory::Device);
            result.released.records.insert(result.released.records.end(), records.records.begin(),
                                           records.records.end());
        }
    }
    result.released.normalize();
    result.host_bytes = directory.host_write_bytes(host_requirements(*plan));
    result.impl       = std::move(plan);
    return result;
}

ContextDemotion SessionImpl::combine_demotions(std::span<const ContextDemotion> quotes) const {
    auto plan   = std::make_shared<Demotion>();
    plan->owner = this;
    ContextDemotion result;
    std::unordered_set<std::uint32_t> images;
    std::array<std::unordered_set<std::uint32_t>, 2> pages;
    for (const auto& quote : quotes) {
        if (!quote.impl || quote.impl->owner != this)
            throw std::invalid_argument("demotion quote belongs to another session");
        const auto& part = *quote.impl;
        for (const auto source : part.records) append_unique(plan->records, source);
        for (std::size_t i = 0; i < part.images.size(); ++i) {
            if (!images.insert(part.images[i].index).second)
                throw std::invalid_argument("demotion batch contains overlapping State records");
            plan->images.push_back(part.images[i]);
            plan->image_epochs.push_back(part.image_epochs[i]);
        }
        for (std::uint32_t pool = 0; pool < directory.pool_count(); ++pool)
            for (std::size_t i = 0; i < part.pages[pool].size(); ++i) {
                const auto page = part.pages[pool][i];
                if (!pages[pool].insert(page.index).second)
                    throw std::invalid_argument("demotion batch contains overlapping KV records");
                plan->pages[pool].push_back(page);
                plan->page_versions[pool].push_back(part.page_versions[pool][i]);
            }
        result.host_bytes += quote.host_bytes;
        result.released.merge(quote.released);
    }
    result.sources = plan->records;
    result.impl    = std::move(plan);
    return result;
}

context::HostWriteRequirements SessionImpl::host_requirements(const Demotion& plan) const {
    context::HostWriteRequirements write;
    write.kv_pages.resize(directory.pool_count());
    for (const auto image : plan.images)
        write.state_images += !directory.states().host_resident(image);
    for (std::uint16_t pool = 0; pool < directory.pool_count(); ++pool) {
        for (const auto page : plan.pages[pool]) {
            write.kv_pages[pool] += !directory.pool(pool).pages().host_replica_current(page);
        }
    }
    return write;
}

bool SessionImpl::prepare_demotion(context::ContextTransaction& migration, const Demotion& plan,
                                   context::ContextReservation& targets,
                                   const context::HostDemandIds& target_ids) {
    std::vector<Image> redundant;
    auto state_targets =
        target_ids.state.valid() ? targets.take(target_ids.state) : context::RecordReservation{};
    for (const auto image : plan.images) {
        auto& states = directory.states();
        if (!states.valid(image) || !states.device_resident(image) || states.source_pins(image))
            return false;
        if (states.host_resident(image))
            redundant.push_back(image);
        else {
            auto transfer = states.reserve_device_to_host(image, state_targets.split(1));
            if (!transfer) return false;
            migration.add_state_copy(std::move(*transfer), false);
        }
    }
    std::array<std::vector<context::PageId>, 2> redundant_pages;
    for (std::uint16_t pool = 0; pool < directory.pool_count(); ++pool) {
        auto& store = directory.pool(pool).pages();
        std::vector<context::PageId> pages;
        for (const auto page : plan.pages[pool]) {
            if (!store.valid(page) || !store.device_resident(page) || store.source_pins(page) ||
                store.active_history_references(page))
                return false;
            if (store.host_replica_current(page))
                redundant_pages[pool].push_back(page);
            else
                pages.push_back(page);
        }
        if (!pages.empty())
            migration.add_backups(pool, pages, targets.take(target_ids.histories.at(pool)), true);
    }
    for (const auto image : redundant) {
        if (!directory.states().drop_device_replica(image)) {
            throw std::logic_error("State demotion lost exclusivity");
        }
    }
    for (std::uint16_t pool = 0; pool < directory.pool_count(); ++pool) {
        for (const auto page : redundant_pages[pool]) {
            if (!directory.pool(pool).pages().drop_device_replica(page)) {
                throw std::logic_error("KV demotion lost exclusivity");
            }
        }
    }
    return true;
}

context::ReleasePlan<ContextRelease, ContextReleaseSet>
SessionImpl::plan_releases(std::span<const CheckpointHandle> allowed,
                           std::span<const CheckpointHandle> excluded, const ContextDemand&,
                           bool materialize_releases) const {
    auto facts = physical_facts(*this, allowed, excluded, materialize_releases);
    context::ReleasePlan<ContextRelease, ContextReleaseSet> result{{}, facts.inventory};
    if (operation) return result;
    result.releases.reserve(facts.groups.size());
    if (!materialize_releases) {
        for (const auto& group : facts.groups) {
            if (group.has_released || group.sources.size() > 1)
                result.releases.push_back({group.sources, {}});
        }
        return result;
    }
    auto selected = facts.inventory->select();
    for (const auto& group : facts.groups) {
        if (group.sources.size() == 1) {
            if (!group.released.empty()) result.releases.push_back({group.sources, group.released});
            continue;
        }
        auto probe = selected.probe(group.sources);
        if (!selected.released().empty())
            result.releases.push_back({group.sources, selected.released()});
    }
    return result;
}

ContextReclaimPlan SessionImpl::plan_reclaim(std::span<const CheckpointHandle> allowed,
                                             std::span<const CheckpointHandle> excluded,
                                             const ContextDemand& demand,
                                             bool materialize_releases) const {
    auto facts = physical_facts(*this, allowed, excluded, materialize_releases);
    ContextReclaimPlan result;
    result.inventory = facts.inventory;
    if (operation) return result;
    const bool needs_device = demand.empty() || demand.uses_memory(context::ContextMemory::Device);
    DeviceShortageSummary summary;
    std::optional<ContextAssessment> base_assessment;
    if (needs_device && has_host(*this)) {
        summary.unrestricted = demand.empty();
        if (!demand.empty()) {
            base_assessment.emplace(directory.assess(demand));
            summary.assessment    = &*base_assessment;
            summary.already_ready = base_assessment->ready();
            for (const auto& dom : base_assessment->placement.domains) {
                if (dom.domain.memory != context::ContextMemory::Device ||
                    dom.placement.status != PoolAvailability::InsufficientCapacity ||
                    !dom.placement.block_bytes)
                    continue;
                summary.has_insufficient_device = true;
                summary.max_excess_blocks       = std::max(
                    summary.max_excess_blocks,
                    dom.placement.reclaim_bytes / dom.placement.block_bytes);
            }
        }
    }
    result.releases.reserve(facts.groups.size());
    PoolDemotionStats pool_stats;
    std::optional<context::ReleaseInventory<ContextReleaseSet>::Selection<>> selected;
    if (materialize_releases) selected.emplace(facts.inventory->select());
    for (const auto& group : facts.groups) {
        if (!materialize_releases) {
            if (group.has_released || group.sources.size() > 1)
                result.releases.push_back({group.sources, {}});
        } else if (group.sources.size() == 1) {
            if (!group.released.empty()) result.releases.push_back({group.sources, group.released});
        } else {
            auto probe = selected->probe(group.sources);
            if (!selected->released().empty())
                result.releases.push_back({group.sources, selected->released()});
        }
        if (!needs_device || !has_host(*this)) continue;
        append_demotions_for_group(*this, group, summary, result.demotions, pool_stats);
    }
    if (needs_device && has_host(*this)) {
        // Direct KV deficit covers the shortage when its own pool has enough eligible pages across
        // cohorts to cover both its direct deficit and all required excess blocks (MainKV & MTP
        // live on the same checkpoint cohorts, so suppressing cross-class MTP donors never drops
        // cold cohorts when MainKV covers the shortage).
        bool kv_direct_covers_all = false;
        for (std::uint16_t p = 0; p < directory.pool_count(); ++p) {
            const auto def = pool_stats.direct_deficit_records[p];
            const auto rpb = pool_stats.direct_records_per_block[p];
            if (def > 0 && rpb > 0) {
                const auto def_blocks = (def + rpb - 1) / rpb;
                const auto needed_pages =
                    def_blocks >= summary.max_excess_blocks
                        ? def
                        : def + (summary.max_excess_blocks - def_blocks) * rpb;
                if (pool_stats.direct_emitted_pages[p] >= needed_pages) {
                    kv_direct_covers_all = true;
                    break;
                }
            }
        }
        if (!kv_direct_covers_all) {
            // Order cross-class KV donor pools by fewest records per freed block (MainKV before
            // MTP). Emit all donors from the preferred pool (never dropped just because a State
            // exists on a potentially hot cohort), and only fall through to the secondary pool if
            // the preferred pool lacks enough total pages to cover the needed donor blocks.
            std::array<std::uint16_t, 2> pool_order{0, 1};
            if (pool_stats.donor_free_block_records[1] < pool_stats.donor_free_block_records[0])
                std::swap(pool_order[0], pool_order[1]);
            for (const auto pool : pool_order) {
                if (pool_stats.cross_class_donors[pool].empty()) continue;
                for (auto& dm : pool_stats.cross_class_donors[pool])
                    result.demotions.push_back(std::move(dm));
                if (pool_stats.donor_total_pages[pool] >= pool_stats.donor_target_pages[pool])
                    break;
            }
        }
    }
    return result;
}

ContextDemotion
SessionImpl::expand_demotion_for_headroom(const ContextDemotion& quote, std::uint32_t target_pages,
                                          const ContextReleaseSet& host_released,
                                          bool allow_extra_host) const {
    if (!quote.impl || quote.impl->owner != this || !quote.impl->images.empty() ||
        quote.impl->headroom_extra_pages.empty())
        return quote;
    std::uint16_t active_pool = UINT16_MAX;
    for (std::uint16_t p = 0; p < directory.pool_count(); ++p) {
        if (!quote.impl->pages[p].empty()) {
            if (active_pool != UINT16_MAX) return quote; // multi-pool demotion: don't expand
            active_pool = p;
        }
    }
    if (active_pool == UINT16_MAX || quote.impl->pages[active_pool].size() >= target_pages)
        return quote;
    const auto& pages  = directory.pool(active_pool).pages();
    const auto& layout = pages.layout();
    const auto& extras = quote.impl->headroom_extra_pages;
    const auto max_add = std::min<std::size_t>(
        target_pages - quote.impl->pages[active_pool].size(), extras.size());
    if (!max_add) return quote;

    // Filter still-eligible extras and precompute cumulative Host page requirements.
    std::vector<context::PageId> valid_extras;
    std::vector<std::uint32_t> cum_host_pages;
    valid_extras.reserve(max_add);
    cum_host_pages.reserve(max_add + 1);
    cum_host_pages.push_back(0);
    for (std::size_t i = 0; i < extras.size() && valid_extras.size() < max_add; ++i) {
        const auto pg = extras[i];
        if (!pages.valid(pg) || !pages.device_resident(pg) || pages.source_pins(pg) ||
            pages.active_history_references(pg) || !pages.can_pin_source(pg))
            continue;
        valid_extras.push_back(pg);
        cum_host_pages.push_back(cum_host_pages.back() + (!pages.host_replica_current(pg) ? 1U : 0U));
    }
    if (valid_extras.empty()) return quote;

    std::size_t add_count = valid_extras.size();
    if (!allow_extra_host) {
        const auto base_req = host_requirements(*quote.impl);
        const auto fits_ready = [&](std::size_t count) {
            auto req = base_req;
            req.kv_pages[active_pool] += cum_host_pages[count];
            return directory.plan_host(req, host_released).ready();
        };
        if (!fits_ready(1)) return quote;
        std::size_t low = 1, high = valid_extras.size();
        while (low < high) {
            const auto mid = low + (high - low + 1) / 2;
            if (fits_ready(mid))
                low = mid;
            else
                high = mid - 1;
        }
        add_count = low;
    }
    auto expanded        = std::make_shared<Demotion>();
    expanded->owner      = this;
    expanded->records    = quote.impl->records;
    expanded->pages[active_pool] = quote.impl->pages[active_pool];
    expanded->pages[active_pool].reserve(expanded->pages[active_pool].size() + add_count);
    auto released        = quote.released;
    released.records.reserve(released.records.size() + add_count * layout.parts.size());
    std::size_t extra_host_bytes = 0;
    for (std::size_t i = 0; i < add_count; ++i) {
        const auto pg      = valid_extras[i];
        const bool on_host = pages.host_replica_current(pg);
        expanded->pages[active_pool].push_back(pg);
        for (const auto& part : layout.parts) {
            const auto probe = pages.probe_restore(pg, part.rank, 0);
            if (!probe.has_rank || !probe.device_covers) continue;
            released.records.push_back(probe.device_record);
            if (!on_host) extra_host_bytes += probe.bytes;
        }
    }
    seal(*expanded);
    released.normalize();
    ContextDemotion result;
    result.sources    = expanded->records;
    result.released   = std::move(released);
    result.host_bytes = quote.host_bytes + extra_host_bytes;
    result.impl       = std::move(expanded);
    return result;
}

std::uint32_t SessionImpl::demotion_kv_pages(const ContextDemotion& quote) const {
    if (!quote.impl || quote.impl->owner != this || !quote.impl->images.empty()) return 0;
    std::uint32_t total = 0;
    for (std::uint16_t p = 0; p < directory.pool_count(); ++p)
        total += static_cast<std::uint32_t>(quote.impl->pages[p].size());
    return total;
}

runtime::ContextStart SessionImpl::start_demote(const ContextDemotion& quote,
                                                std::span<const CheckpointHandle> victims) {
    if (operation || !quote.impl || quote.impl->owner != this || !has_host(*this) ||
        quote.sources != quote.impl->records || !valid_demotion(*this, *quote.impl)) {
        return runtime::ContextStart::Stale;
    }
    const auto current = describe_demotion(quote.impl);
    if (current.host_bytes != quote.host_bytes || current.released != quote.released) {
        return runtime::ContextStart::Stale;
    }
    for (const auto victim : victims) {
        if (!checkpoints.erasable(victim) ||
            std::find(quote.sources.begin(), quote.sources.end(), victim) != quote.sources.end()) {
            return runtime::ContextStart::Stale;
        }
    }
    ContextDemand demand;
    const auto target_ids = demand.add_host(host_requirements(*quote.impl));
    const auto placement  = directory.assess(demand, footprint(victims, true));
    if (!placement.feasible()) return runtime::ContextStart::Stale;
    if (placement.requires_maintenance() && executor->has_pending_work()) {
        return runtime::ContextStart::Deferred;
    }
    auto execution = executor->try_reserve(runtime::FrameKind::Context);
    if (!execution) return runtime::ContextStart::Deferred;
    DemoteOperation action{quote.impl, {}, target_ids};
    action.sources.reserve(quote.sources.size());
    for (const auto source : quote.sources) action.sources.push_back(checkpoints.lease(source));
    for (const auto victim : victims) {
        if (!checkpoints.erase(victim))
            throw std::logic_error("Prepared Host victim changed before demotion");
    }
    auto reserved = directory.reserve(demand);
    if (!reserved.reservation)
        throw std::logic_error("Prepared Host placement changed before demotion");
    try {
        if (!reserved.reservation->ready()) {
            auto maintenance = directory.prepare_maintenance(std::move(*reserved.reservation),
                                                             reserved.assessment);
            operation        = std::make_unique<ContextOperation>(
                std::move(maintenance), std::move(action), std::move(*execution));
            operation->preparing_resources = true;
        } else {
            operation = std::make_unique<ContextOperation>(directory, std::move(action),
                                                           std::move(*execution));
            if (!prepare_demotion(operation->migration, *quote.impl, *reserved.reservation,
                                  target_ids)) {
                throw std::logic_error("Prepared demotion lost its destination");
            }
        }
        submit_context();
        return runtime::ContextStart::Started;
    } catch (...) {
        cancel_operation();
        throw;
    }
}

runtime::ContextStart SessionImpl::try_pending_maintenance() {
    if (!pending_maintenance) return runtime::ContextStart::Stale;
    if (operation || compute || executor->has_pending_work())
        return runtime::ContextStart::Deferred;
    auto execution = executor->try_reserve(runtime::FrameKind::Context);
    if (!execution) return runtime::ContextStart::Deferred;
    auto migration = directory.prepare_maintenance(*pending_maintenance);
    if (!migration) {
        pending_maintenance.reset();
        return runtime::ContextStart::Stale;
    }
    operation = std::make_unique<ContextOperation>(std::move(*migration), MaintenanceOperation{},
                                                   std::move(*execution));
    pending_maintenance.reset();
    try {
        submit_context();
    } catch (...) {
        cancel_operation();
        throw;
    }
    return runtime::ContextStart::Started;
}

} // namespace ninfer::models::qwen4_exp::detail

namespace ninfer::models::qwen4_exp {

ContextAssessment Session::assess(const ContextDemand& demand,
                                  const ContextReleaseSet& released) const {
    return impl_->directory.assess(demand, released);
}

bool Session::releases_metadata(const ContextReleaseSet& released,
                                const ContextAssessment& assessment) const {
    return assessment.metadata_contribution(released);
}

std::uint64_t Session::released_bytes(const ContextReleaseSet& released,
                                      const ContextAssessment& assessment) const {
    ContextReleaseSet relevant;
    for (const auto& record : released.records) {
        if (std::any_of(assessment.placement.domains.begin(), assessment.placement.domains.end(),
                        [&](const auto& domain) { return domain.domain == record.domain; })) {
            relevant.records.push_back(record);
        }
    }
    return impl_->directory.released_bytes(relevant);
}

std::uint64_t Session::useful_release_bytes(const ContextReleaseSet& released,
                                            const ContextAssessment& assessment) const {
    return impl_->directory.useful_release_bytes(released, assessment);
}

std::vector<std::uint64_t> Session::release_limits(const ContextAssessment& assessment) const {
    return impl_->directory.release_limits(assessment);
}

runtime::ContextReleaseMeasure Session::release_measure(const ContextReleaseSet& released,
                                                        const ContextAssessment& assessment) const {
    return impl_->directory.release_measure(released, assessment);
}

runtime::ContextStart Session::start_maintenance(const ContextAssessment& assessment) {
    auto& session = *impl_;
    if (session.operation || session.pending_maintenance || session.compute ||
        session.executor->has_pending_work())
        return runtime::ContextStart::Deferred;
    const auto current = session.directory.assess(assessment.demand);
    if (!current.requires_maintenance()) return runtime::ContextStart::Stale;
    session.pending_maintenance = current;
    const auto started          = session.try_pending_maintenance();
    // A Deferred public submission belongs to the caller's retry decision. It must not
    // later execute from poll() after that decision has been abandoned or repriced.
    if (started == runtime::ContextStart::Deferred) session.pending_maintenance.reset();
    return started;
}

std::size_t Session::host_bytes_released(std::span<const CheckpointHandle> records) const {
    return impl_->host_released(records);
}

context::RecoveryEvaluation<>
Session::evaluate_recovery(std::span<const CheckpointHandle> advertised) const {
    impl_->recovery_index.synchronize(
        context::RecoveryStoreView{impl_->checkpoints, impl_->prefixes});
    return impl_->recovery_index.evaluate(advertised);
}

CheckpointSummary Session::checkpoint_summary(CheckpointHandle handle) const {
    CheckpointSummary result;
    static_cast<CheckpointMetadata&>(result) = checkpoint_metadata(handle);
    result.key                               = checkpoint_key(handle);
    return result;
}

context::ReleasePlan<ContextRelease, ContextReleaseSet>
Session::plan_releases(std::span<const CheckpointHandle> allowed,
                       std::span<const CheckpointHandle> excluded,
                       const ContextDemand& demand, bool materialize_releases) const {
    return impl_->plan_releases(allowed, excluded, demand, materialize_releases);
}

ContextReclaimPlan Session::plan_reclaim(std::span<const CheckpointHandle> allowed,
                                         std::span<const CheckpointHandle> excluded,
                                         const ContextDemand& demand,
                                         bool materialize_releases) const {
    return impl_->plan_reclaim(allowed, excluded, demand, materialize_releases);
}

std::uint64_t Session::context_residency_revision() const noexcept {
    return impl_->directory.residency_revision();
}

ContextDemotion Session::expand_demotion_for_headroom(const ContextDemotion& quote,
                                                      std::uint32_t target_pages,
                                                      const ContextReleaseSet& host_released,
                                                      bool allow_extra_host) const {
    return impl_->expand_demotion_for_headroom(quote, target_pages, host_released,
                                               allow_extra_host);
}

std::uint32_t Session::demotion_kv_pages(const ContextDemotion& quote) const {
    return impl_->demotion_kv_pages(quote);
}

runtime::ContextStart Session::start_demote(const ContextDemotion& quote,
                                            std::span<const CheckpointHandle> victims) {
    return impl_->start_demote(quote, victims);
}

Session::HostRequirement Session::demotion_host_requirements(const ContextDemotion& quote) const {
    if (!quote.impl || quote.impl->owner != impl_.get()) {
        throw std::invalid_argument("Demotion quote belongs to another Session");
    }
    return impl_->host_requirements(*quote.impl);
}

std::size_t Session::host_write_bytes(const HostRequirement& write) const {
    return impl_->directory.host_write_bytes(write);
}

ContextDemotion Session::combine_demotions(std::span<const ContextDemotion> quotes) const {
    return impl_->combine_demotions(quotes);
}

ContextDemand Session::host_demand(const HostRequirement& write) const {
    return impl_->directory.host_demand(write);
}

bool Session::can_place_host(const HostRequirement& write,
                             const ContextReleaseSet& released) const {
    return impl_->directory.plan_host(write, released).feasible();
}

std::size_t Session::release_redundant_host(std::span<const CheckpointHandle> excluded,
                                            std::optional<SequenceHandle> keep) {
    auto& session = *impl_;
    if (!detail::has_host(session)) return 0;
    std::size_t released_bytes = 0;
    if (session.directory.states().host_occupied() && session.directory.states().device_occupied()) {
        const auto protected_images = session.checkpoint_images(excluded);
        std::vector<CheckpointHandle> all;
        all.reserve(session.checkpoints.size());
        for (std::uint32_t i = 0; i < session.checkpoints.size(); ++i) {
            const auto handle = session.checkpoints.handle(i);
            if (session.checkpoints.valid(handle)) all.push_back(handle);
        }
        for (const auto image : session.checkpoint_images(all)) {
            if (!session.directory.states().host_resident(image) ||
                !session.directory.states().device_resident(image))
                continue;
            if (std::find(protected_images.begin(), protected_images.end(), image) !=
                    protected_images.end() ||
                (keep && session.valid(*keep) &&
                 session.sequence(*keep).continuation.image == image))
                continue;
            const auto records =
                session.directory.state_release(image).replicas(context::ContextMemory::Host);
            const auto bytes = session.directory.released_bytes(records);
            if (session.directory.states().drop_host_replica(image)) released_bytes += bytes;
        }
    }
    for (std::uint16_t pool = 0; pool < session.directory.pool_count(); ++pool) {
        const auto protected_pages =
            excluded.empty() ? std::vector<context::PageId>{}
                             : session.checkpoint_pages(excluded, pool);
        released_bytes +=
            session.directory.pool(pool).pages().drop_redundant_host_replicas(protected_pages);
    }
    return released_bytes;
}

} // namespace ninfer::models::qwen4_exp

namespace ninfer::models::qwen4_exp {

context::MetadataBudget& Session::recovery_budget() const {
    return impl_->recovery_metadata.budget();
}

std::vector<Session::RecoveryPoint>
Session::recovery_points(const ContextReleaseSet& removed_device,
                         std::span<const CheckpointHandle> selected) const {
    const auto& p = *impl_;
    std::vector<RecoveryPoint> result;
    const auto emit = [&](CheckpointHandle handle) {
        const auto& record = p.checkpoints.at(handle);
        runtime::RecoveryDescription value;
        value.restores.reserve(1);
        value.placement = {};
        value.prefix    = record.snapshot.input_prefix().id();
        value.frontier  = record.frontier();
        value.work      = record.recovery_work_cache.lock();
        if (!value.work) {
            value.work = context::recovery_work(recovery_budget(), p.prefixes, value.prefix,
                                                p.shape.prefill_chunk, p.plan.vision_max_features);
            record.recovery_work_cache = value.work;
        }
        value.restores.push_back({value.placement,
                                  record.snapshot.restore_requirements(p.directory, removed_device),
                                  record.snapshot.replay_requirements(p.directory)});
        result.push_back(
            {handle, context::recovery_description(recovery_budget(), std::move(value))});
    };
    if (!selected.empty()) {
        std::vector<CheckpointHandle> handles;
        handles.reserve(selected.size());
        for (const auto handle : selected)
            if (p.checkpoints.valid(handle)) handles.push_back(handle);
        std::sort(handles.begin(), handles.end(),
                  [](auto a, auto b) { return a.index < b.index; });
        handles.erase(std::unique(handles.begin(), handles.end()), handles.end());
        result.reserve(handles.size());
        for (const auto handle : handles) emit(handle);
        return result;
    }
    result.reserve(p.checkpoints.size());
    for (std::uint32_t i = 0; i < p.checkpoints.size(); ++i) {
        const auto handle = p.checkpoints.handle(i);
        if (p.checkpoints.valid(handle)) emit(handle);
    }
    return result;
}

std::shared_ptr<const runtime::RecoveryDescription>
Session::recovery_target(const RequestBasePlan& base, std::uint32_t f, runtime::PlacementId target,
                         runtime::CaptureStorage storage) const {
    if (target.value || !base.plan_ || !f || f > base.summary().prompt_tokens)
        throw std::invalid_argument("invalid Qwen4Exp recovery target");
    runtime::RecoveryDescription value;
    value.placement = target;
    value.frontier  = f;
    value.prefix    = base.plan_->query.endpoint(f);
    value.work =
        context::recovery_work(recovery_budget(), f, base.plan_->media, impl_->shape.prefill_chunk,
                               impl_->plan.vision_max_features);
    value.restores.push_back({target, {}});
    if (storage == runtime::CaptureStorage::Host)
        for (const auto& part : impl_->plan.context.state.layouts.front().parts) {
            runtime::ContextTransferRequirement transfer;
            transfer.direction   = runtime::ContextTransferDirection::HostToDevice;
            transfer.rank        = part.rank;
            transfer.image_count = 1;
            transfer.work        = {part.image_bytes, 1};
            value.restores.back().transfers.push_back(transfer);
        }
    return context::recovery_description(recovery_budget(), std::move(value));
}

std::vector<runtime::ContextTransferRequirement>
Session::demotion_work(const ContextDemotion& plan, std::span<const CheckpointHandle> victims,
                       bool host_ready_no_maintenance) const {
    if (!plan.impl || plan.impl->owner != impl_.get())
        throw std::invalid_argument("demotion quote belongs to another session");
    auto work = context::demotion_work(impl_->directory, plan.released);
    if (host_ready_no_maintenance && victims.empty()) return work;
    auto moves = context::maintenance_work(impl_->directory.assess(
        host_demand(demotion_host_requirements(plan)), impl_->footprint(victims, true)));
    work.insert(work.end(), moves.begin(), moves.end());
    return work;
}

runtime::PauseCostQuote Session::pause_cost(SequenceHandle h, const PauseOption& option,
                                            std::span<const CheckpointHandle> sources,
                                            std::span<const CheckpointHandle> victims) const {
    const auto& p = *impl_;
    const auto& s = p.sequence(h);
    const auto end =
        s.phase == detail::Phase::Replay ? s.replay_target : s.continuation.metadata.main_frontier;
    const auto work = [&](std::uint32_t begin) {
        return models::vision::recovery_work(
            s.request->prompt.vision_items, [](const auto& item) -> const auto& { return item; },
            begin, end, p.shape.prefill_chunk, p.plan.vision_max_features);
    };
    runtime::PauseCostQuote quote;
    quote.work =
        context::maintenance_work(p.directory.assess(option.demand, p.footprint(victims, true)));
    if (option.action.kind == runtime::PauseKind::ReleaseAndReplay) {
        context::PrefixQuery query(p.prefixes, s.request->domain,
                                   s.request->identity_view(s.ledger.view()));
        quote.recovery.push_back({work(0), {}});
        for (auto source : sources) {
            if (!p.checkpoints.valid(source)) continue;
            const auto& c = p.checkpoints.at(source);
            if (c.frontier() > end ||
                p.prefixes.domain(c.snapshot.input_prefix().id()) != s.request->domain ||
                !query.matches(c.snapshot.input_prefix().id()))
                continue;
            auto transfers = c.snapshot.restore_requirements(p.directory);
            if (c.frontier() < end) {
                const auto tail = c.snapshot.replay_requirements(p.directory);
                transfers.insert(transfers.end(), tail.begin(), tail.end());
            }
            quote.recovery.push_back({work(c.frontier()), std::move(transfers)});
        }
    } else {
        runtime::RecoveryRouteWork route{work(s.continuation.metadata.main_frontier), {}};
        if (option.host_write) {
            auto copies = context::host_write_work(p.directory, *option.host_write);
            quote.work.insert(quote.work.end(), copies.begin(), copies.end());
            std::vector<context::HistoryId> histories;
            for (std::uint32_t pool = 0; pool < p.pool_count(); ++pool)
                histories.push_back(s.histories[pool].handle());
            route.transfers = context::pause_restore_work(p.directory, s.continuation.image,
                                                          histories, option.released);
        }
        quote.recovery.push_back(std::move(route));
    }
    return quote;
}

runtime::CaptureCostQuote Session::capture_cost(SequenceHandle h, std::uint32_t frontier,
                                                runtime::CaptureStorage storage) const {
    const auto& s = impl_->sequence(h);
    const bool host =
        storage == runtime::CaptureStorage::Host ||
        (storage == runtime::CaptureStorage::Automatic && s.capture && s.capture->host.has_value());
    runtime::CaptureCostQuote quote;
    quote.retained =
        recovery_target(RequestBasePlan(s.request), frontier, {},
                        host ? runtime::CaptureStorage::Host : runtime::CaptureStorage::Device);
    quote.work = quote.retained->restores.front().transfers;
    for (auto& transfer : quote.work)
        transfer.direction = runtime::ContextTransferDirection::DeviceToHost;
    return quote;
}

std::vector<runtime::ContextTransferRequirement>
Session::maintenance_work(const ContextAssessment& assessment) const {
    return context::maintenance_work(assessment);
}

} // namespace ninfer::models::qwen4_exp
