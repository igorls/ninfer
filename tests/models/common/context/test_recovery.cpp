#include "models/common/context/recovery_value.h"
#include "models/common/context/recovery.h"
#include "models/common/context/release_inventory.h"
#include "models/common/context/directory.h"
#include "models/common/context/prefix.h"
#include "models/common/context/snapshot.h"

#include <array>
#include <iostream>
#include <random>

namespace {
namespace context = ninfer::models::context;
using Handle      = context::CheckpointHandle;

void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

struct Record {
    std::vector<std::uint32_t> tokens;
    std::uint32_t domain = 0;
};

struct View {
    context::MetadataBudget metadata{context::CheckpointStore<Record>::metadata_bytes(128) +
                                     context::RecoveryIndex<>::metadata_bytes(128) * 4};
    context::CheckpointStore<Record> store{128, metadata};

    const std::uint64_t& revision() const { return store.revision(); }

    std::size_t capacity() const { return store.size(); }

    Handle handle(std::uint32_t i) const { return store.handle(i); }

    bool valid(Handle h) const { return store.valid(h); }

    std::uint32_t frontier(Handle h) const { return store.at(h).tokens.size(); }

    bool prefix(Handle a, Handle b) const {
        const auto& x = store.at(a);
        const auto& y = store.at(b);
        return x.domain == y.domain && x.tokens.size() <= y.tokens.size() &&
               std::equal(x.tokens.begin(), x.tokens.end(), y.tokens.begin());
    }

    std::vector<ninfer::runtime::PrefixRelation> relations() const {
        std::vector<ninfer::runtime::PrefixRelation> out(capacity());
        for (std::uint32_t i = 0; i < capacity(); ++i) {
            if (!valid(handle(i))) continue;
            out[i].representative = i;
            for (std::uint32_t j = 0; j < capacity(); ++j) {
                if (!valid(handle(j)) || !prefix(handle(j), handle(i))) continue;
                if (frontier(handle(j)) == frontier(handle(i)))
                    out[i].representative = std::min(out[i].representative, j);
                else if (out[i].parent == UINT32_MAX ||
                         frontier(handle(j)) > frontier(handle(out[i].parent)))
                    out[i].parent = j;
            }
        }
        return out;
    }

    Handle add(std::vector<std::uint32_t> tokens, std::uint32_t domain = 0) {
        const auto h = store.reserve();
        require(h.has_value(), "fixture exhausted its checkpoint slots");
        store.publish(*h, {std::move(tokens), domain});
        return *h;
    }
};

// Independent exhaustive definition: group positive recovery degradation, not removed aliases.
std::uint64_t oracle(const View& view, std::span<const Handle> input,
                     std::span<const Handle> advertised) {
    std::vector<Handle> removed;
    for (const auto h : input)
        if (view.valid(h) && std::find(removed.begin(), removed.end(), h) == removed.end())
            removed.push_back(h);
    const auto degraded = [&](Handle h) {
        return std::none_of(advertised.begin(), advertised.end(), [&](auto kept) {
            return view.valid(kept) &&
                   std::find(removed.begin(), removed.end(), kept) == removed.end() &&
                   view.frontier(kept) == view.frontier(h) && view.prefix(kept, h);
        });
    };
    std::uint64_t result = 0;
    for (const auto branch : removed) {
        if (!degraded(branch)) continue;
        if (std::any_of(removed.begin(), removed.end(), [&](auto other) {
                return other != branch && degraded(other) && view.prefix(branch, other) &&
                       (view.frontier(branch) < view.frontier(other) || other.index < branch.index);
            }))
            continue;
        std::uint32_t worst = 0;
        for (const auto point : removed) {
            if (!view.prefix(point, branch)) continue;
            std::uint32_t restored = 0;
            for (const auto kept : advertised)
                if (view.valid(kept) &&
                    std::find(removed.begin(), removed.end(), kept) == removed.end() &&
                    view.prefix(kept, point))
                    restored = std::max(restored, view.frontier(kept));
            worst = std::max(worst, view.frontier(point) - restored);
        }
        result += worst;
    }
    return result;
}

void redundant_aliases_do_not_split_loss() {
    View view;
    const auto p = view.add({1});
    const auto a = view.add({1, 2}), aa = view.add({1, 2});
    const auto b = view.add({1, 3}), bb = view.add({1, 3});
    context::RecoveryIndex index(view.metadata);
    index.synchronize(view);
    const std::array all{p, a, aa, b, bb};
    auto evaluation = index.evaluate(all);
    require(evaluation.loss(std::array{p}) == 1 && evaluation.loss(std::array{a, b}) == 0 &&
                evaluation.loss(std::array{p, a, b}) == 1,
            "redundant aliases split a shared ancestor's recovery loss");
    require(evaluation.loss(std::array{p, a, aa, b}) == 2,
            "removing the last equivalent source lost its real degradation");
}

void catalog_reclamation() {
    View view;
    const auto old    = view.add({1, 2, 3});
    const auto bytes  = view.store.released_metadata(std::array{view.store.retirement(old)});
    const auto before = view.metadata.allocated();
    require(view.store.erase(old) && before == view.metadata.allocated() + bytes && bytes != 0,
            "catalog quote differs from actual empty-segment retirement");
    const auto fresh = view.add({4, 5, 6});
    require(!view.store.valid(old) && view.store.valid(fresh) && fresh.generation != old.generation,
            "catalog segment reuse revived a stale checkpoint");
    view.store.clear();
    context::MetadataAccount other(view.metadata);
    other.acquire(view.metadata.available());
    require(!view.store.reserve(), "optional checkpoint capture ignored shared metadata pressure");
}

void known_losses() {
    for (const bool reverse : {false, true}) {
        View view;
        const auto root = view.add(std::vector<std::uint32_t>(100, 1));
        auto left = view.store.at(root).tokens, right = left;
        left.resize(200, 2);
        right.resize(200, 3);
        const auto a = view.add(reverse ? right : left);
        const auto b = view.add(reverse ? left : right);
        left.resize(150);
        right.resize(150);
        const auto x = view.add(left), y = view.add(right);
        context::RecoveryIndex index(view.metadata);
        index.synchronize(view);
        const std::array removed{root, a, b};
        const std::array one{x};
        const std::array both{x, y};
        auto first  = index.evaluate(one);
        auto second = index.evaluate(both);
        require(first.loss(removed) == 300 && second.loss(removed) == 200,
                "branch loss depended on checkpoint order or dropped the common ancestor");
        const std::array chain{root, reverse ? b : a};
        require(first.loss(chain) == 100, "intermediate fallback hid a shallow recovery point");
        const auto comparisons = index.work().relations;
        for (int i = 0; i < 50; ++i) require(first.loss(removed) == 300, "query state leaked");
        require(index.work().relations == comparisons, "query rescanned token identities");
    }
}

void lifecycle() {
    View view;
    context::RecoveryIndex index(view.metadata);
    const auto deep = view.add({1, 2, 3, 4});
    index.synchronize(view);
    const auto shallow   = view.add({1, 2});
    const auto unrelated = view.add({9, 8});
    const auto domain    = view.add({1, 2}, 1);
    const auto alias     = view.add({1, 2});
    index.synchronize(view);
    const std::array advertised{shallow, alias, unrelated, domain};
    auto evaluation = index.evaluate(advertised);
    require(evaluation.prefix(shallow, deep) && !evaluation.prefix(unrelated, deep) &&
                !evaluation.prefix(domain, deep),
            "unrelated input or identity domain invented a prefix");
    const std::array removed{shallow, shallow, deep};
    require(evaluation.loss(removed) == 2, "surviving alias did not provide fallback");
    require(view.store.erase(shallow), "could not retire a checkpoint");
    bool stale = false;
    try {
        (void)evaluation.loss(removed);
    } catch (const std::logic_error&) { stale = true; }
    require(stale, "evaluation survived checkpoint mutation");
    const auto replacement = view.add({5, 6, 7});
    require(replacement.index == shallow.index && replacement != shallow, "slot was not reused");
    index.synchronize(view);
    const std::array kept{alias};
    auto refreshed = index.evaluate(kept);
    require(!refreshed.contains(shallow) && refreshed.contains(replacement) &&
                !refreshed.prefix(replacement, deep) && refreshed.loss(removed) == 2,
            "reused slot inherited the retired prefix");
    require(view.store.erase(alias), "could not retire final alias");
    index.synchronize(view);
    auto empty = index.evaluate({});
    require(empty.loss(std::span(&deep, 1)) == 4, "retired ancestor remained a fallback");
    const auto syncs = index.work().synchronizations;
    index.synchronize(view);
    require(index.work().synchronizations == syncs, "unchanged store rebuilt its index");
    View other;
    const auto foreign = other.add({1, 2, 3, 4});
    require(empty.loss(std::span(&foreign, 1)) == 0, "foreign owner entered recovery loss");
}

void exhaustive_and_random() {
    std::mt19937 random(20261019);
    for (unsigned fixture = 0; fixture < 80; ++fixture) {
        View view;
        context::RecoveryIndex index(view.metadata);
        std::vector<Handle> handles;
        for (unsigned i = 0; i < 32; ++i) {
            std::vector<std::uint32_t> tokens;
            if (i && random() % 3) tokens = view.store.at(handles[random() % i]).tokens;
            for (auto add = random() % 5; add; --add) tokens.push_back(random() % 8);
            handles.push_back(view.add(std::move(tokens), random() % 3));
            if (i % 3 == 0) index.synchronize(view);
        }
        index.synchronize(view);
        for (unsigned query = 0; query < 50; ++query) {
            std::vector<Handle> removed, kept;
            for (const auto h : handles) {
                if (random() % 2) {
                    removed.push_back(h);
                    if (random() % 3 == 0) removed.push_back(h);
                }
                if (random() % 3) kept.push_back(h);
            }
            removed.push_back({});
            kept.push_back({});
            auto evaluation     = index.evaluate(kept);
            const auto expected = oracle(view, removed, kept);
            require(evaluation.loss(removed) == expected,
                    "indexed score differs from exhaustive oracle");
            std::shuffle(removed.begin(), removed.end(), random);
            require(evaluation.loss(removed) == expected,
                    "input permutation changed recovery loss");
            std::vector<Handle> unavailable;
            for (const auto h : handles)
                if (random() % 4 == 0) unavailable.push_back(h);
            auto reduced = kept;
            std::erase_if(reduced, [&](auto h) {
                return std::find(unavailable.begin(), unavailable.end(), h) != unavailable.end();
            });
            require(evaluation.loss(removed, unavailable) == oracle(view, removed, reduced),
                    "admission gain used a removed fallback or scored the victim as incoming "
                    "value");
        }
    }
}

bool same_release(const context::ContextReleaseSet& a, const context::ContextReleaseSet& b) {
    return a.records.size() == b.records.size() &&
           std::all_of(a.records.begin(), a.records.end(), [&](const auto& record) {
               return std::find(b.records.begin(), b.records.end(), record) != b.records.end();
           });
}

void physical_selection() {
    using Resources = context::ContextReleaseSet;
    std::mt19937 random(403);
    for (unsigned trial = 0; trial < 60; ++trial) {
        context::ReleaseInventory<Resources> inventory(12);
        std::vector<Handle> handles;
        for (unsigned i = 0; i < 12; ++i) {
            handles.push_back({&inventory, i, 1});
            inventory.include(handles.back());
        }
        for (unsigned i = 0; i < 20; ++i) {
            std::vector<Handle> holders;
            for (const auto h : handles)
                if (random() % 5 == 0) holders.push_back(h);
            if (holders.empty()) holders.push_back(handles[random() % handles.size()]);
            Resources released;
            released.records.push_back(
                {{unsigned(random() % 2), context::ContextMemory::Device}, {0, i, 1}});
            if (random() % 2)
                released.records.push_back({{0, context::ContextMemory::Host}, {1, i, 1}});
            inventory.add(std::move(holders), std::move(released));
        }
        auto selection    = inventory.select();
        const auto oracle = [&] {
            Resources expected;
            for (const auto& object : inventory.objects())
                if (std::all_of(object.holders.begin(), object.holders.end(), [&](auto h) {
                        return std::find(selection.handles().begin(), selection.handles().end(),
                                         h) != selection.handles().end();
                    })) {
                    expected.merge(object.released);
                }
            return expected;
        };
        for (unsigned round = 0; round < 24; ++round) {
            const auto before = selection.released();
            const std::array additions{handles[random() % 12], handles[random() % 12],
                                       handles[random() % 12]};
            const bool commit = random() % 4 == 0;
            {
                auto probe = selection.probe(additions);
                require(same_release(selection.released(), oracle()),
                        "incremental release counted a partial or duplicate holder set");
                if (commit) probe.commit();
            }
            require(same_release(selection.released(), oracle()) &&
                        (commit || same_release(selection.released(), before)),
                    "physical trial did not restore its release facts");
        }
    }
}

void marginal_dependencies() {
    View view;
    std::vector<Handle> all;
    for (const auto& key : std::vector<std::vector<std::uint32_t>>{
             {1}, {1, 2}, {1, 3}, {1, 2, 4}, {1, 2, 4}, {1, 3, 5}, {9}, {9, 8}})
        all.push_back(view.add(key));
    context::RecoveryIndex index(view.metadata);
    index.synchronize(view);
    auto evaluation = index.evaluate(all);
    for (unsigned mask = 0; mask < (1U << all.size()); ++mask) {
        std::vector<Handle> removed;
        for (unsigned i = 0; i < all.size(); ++i)
            if (mask & (1U << i)) removed.push_back(all[i]);
        for (unsigned a = 0; a < all.size(); ++a) {
            const std::array additions{all[a], all[(a + 3) % all.size()]};
            const auto dependencies = evaluation.dependencies(removed, additions);
            auto trial              = removed;
            trial.insert(trial.end(), additions.begin(), additions.end());
            const auto marginal = oracle(view, trial, all) - oracle(view, removed, all);
            for (const auto b : all) {
                if (dependencies.intersects(std::span<const Handle>(&b, 1))) continue;
                auto changed = removed, combined = trial;
                changed.push_back(b);
                combined.push_back(b);
                require(oracle(view, combined, all) - oracle(view, changed, all) == marginal,
                        "unrelated removal changed cached marginal recovery loss");
            }
        }
    }
}

void recovery_workspace_returns_idle_high_water() {
    context::MetadataBudget catalog(32ULL << 20);
    context::RecoveryMetadata workspace(catalog, 2);
    context::RecoveryIndex<> index(catalog, &workspace);
    context::CheckpointStore<Record> store(512, catalog, &index);
    const auto idle = workspace.budget().limit();
    std::vector<Handle> handles;
    for (unsigned i = 0; i < 257; ++i) {
        const auto h = store.reserve();
        require(h.has_value(), "workspace growth exhausted the fixture");
        store.publish(*h, {{i + 1}, 0});
        handles.push_back(*h);
    }
    const auto peak = workspace.budget().limit();
    require(peak > idle, "catalog did not grow its protected workspace");
    {
        context::MetadataAccount active(workspace.budget());
        active.acquire(1024);
        for (auto h : handles) require(store.erase(h), "retirement failed");
        require(store.metadata_extent() == 0 && workspace.budget().limit() == peak,
                "active decision lost the workspace promised before checkpoint retirement");
    }
    require(workspace.budget().limit() == idle,
            "idle decision workspace retained its high-water quota");
    const auto h = store.reserve();
    require(h && workspace.budget().limit() > idle && workspace.budget().limit() < peak,
            "recycled low slots regrew the obsolete high-water workspace");
    store.cancel(*h);
    require(workspace.budget().limit() == idle, "cancelled catalog growth retained its quota");
}

void reserved_decision_metadata() {
    context::MetadataBudget parent(1024);
    {
        context::MetadataBudget child(400, &parent);
        require(parent.reserved() == 400, "child did not protect its quota");
        child.acquire(120);
        child.reserve(80);
        child.consume(80);
        require(parent.allocated() == 200 && parent.reserved() == 200,
                "child spending was not visible to parent accounting");
        child.release(200);
        bool failed = false;
        try {
            child.grow(1025);
        } catch (const context::MetadataExhausted&) { failed = true; }
        require(failed && child.limit() == 400 && parent.reserved() == 400,
                "failed quota growth changed accounting");
    }
    require(parent.available() == 1024, "child quota leaked on destruction");
    const auto required = context::recovery_value_metadata_bytes(8, 2) +
                          context::CheckpointStore<Record>::metadata_bytes(8) +
                          context::RecoveryIndex<>::metadata_bytes(8);
    context::MetadataBudget catalog(required);
    context::RecoveryMetadata protected_work(catalog, 2);
    context::RecoveryIndex<> index(catalog, &protected_work);
    context::CheckpointStore<Record> store(8, catalog, &index);
    auto handle = store.reserve();
    require(handle.has_value(), "descriptor could not reserve its recovery workspace");
    store.publish(*handle, {{1, 2, 3}, 0});
    context::MetadataAccount other(catalog);
    other.acquire(catalog.available());
    context::MetadataAccount decision(protected_work.budget());
    decision.acquire(protected_work.budget().available());
    require(catalog.available() == 0 && decision.bytes() > 0,
            "catalog pressure consumed its reserved eviction workspace");
    require(store.erase(*handle), "decision metadata prevented checkpoint retirement");
}

void state_allocation_index_tracks_lifecycle() {
    context::ContextDirectorySpec spec{
        .ranks = {{0, 1ULL << 20, 1ULL << 20}},
        .state = {16, {{0, {{0, 4096, 256}}}}},
        .pools = {{.pool_id       = 0,
                   .logical_pages = 32,
                   .histories     = 16,
                   .page_capacity = 8,
                   .table_rows    = 2,
                   .parts         = {{0, {1024, 256}}}}},
        .metadata_budget_bytes = 8ULL << 20};
    context::ContextDirectory dir(spec);
    auto& states = dir.states();

    const auto img = states.reserve_destination();
    require(img.has_value(), "state allocation index fixture failed to reserve state");
    states.complete_initialization(*img);
    states.freeze(*img);

    const auto dev_alloc = states.device_binding(*img, 0).allocation;
    require(states.image_for_allocation(dev_alloc) == img,
            "state allocation index missed initial device allocation");

    // Back up Device -> Host (keep Device) and verify both allocations resolve to img.
    const auto rev_before = states.residency_revision();
    auto d2h              = states.reserve_device_to_host(*img);
    require(d2h.has_value(), "state D2H reservation failed");
    d2h->publish(/*keep_source_replica=*/true);
    require(states.residency_revision() > rev_before, "state D2H did not advance residency revision");
    const auto host_alloc = states.host_binding(*img, 0).allocation;
    require(states.image_for_allocation(dev_alloc) == img &&
                states.image_for_allocation(host_alloc) == img,
            "state allocation index lost device or host allocation after D2H");

    // Drop Device replica: old Device allocation disappears, Host allocation remains indexed.
    require(states.drop_device_replica(*img), "drop_device_replica failed");
    require(!states.image_for_allocation(dev_alloc).has_value() &&
                states.image_for_allocation(host_alloc) == img,
            "state allocation index retained dropped device allocation or lost host allocation");

    // Restore Host -> Device: new Device allocation is indexed alongside Host.
    auto h2d = states.reserve_host_to_device(*img);
    require(h2d.has_value(), "state H2D reservation failed");
    h2d->publish(/*keep_source_replica=*/true);
    const auto dev_alloc2 = states.device_binding(*img, 0).allocation;
    require(states.image_for_allocation(dev_alloc2) == img &&
                states.image_for_allocation(host_alloc) == img,
            "state allocation index missed restored device allocation");

    // Drop Host replica: Host allocation disappears, Device allocation remains indexed.
    require(states.drop_host_replica(*img), "drop_host_replica failed");
    require(!states.image_for_allocation(host_alloc).has_value() &&
                states.image_for_allocation(dev_alloc2) == img,
            "state allocation index retained dropped host allocation");

    // Release state completely: Device allocation disappears.
    require(states.release(*img), "state release failed");
    require(!states.image_for_allocation(dev_alloc2).has_value(),
            "state allocation index retained released device allocation");
}

void snapshot_restore_cache_and_replay_tail_match_direct_oracle() {
    context::ContextDirectorySpec spec{
        .ranks = {{0, 2ULL << 20, 2ULL << 20}},
        .state = {32, {{0, {{0, 4096, 256}}}}},
        .pools = {{.pool_id       = 0,
                   .logical_pages = 128,
                   .histories     = 32,
                   .page_capacity = 16,
                   .table_rows    = 4,
                   .parts         = {{0, {1024, 256}}}},
                  {.pool_id       = 1,
                   .logical_pages = 128,
                   .histories     = 32,
                   .page_capacity = 16,
                   .table_rows    = 4,
                   .parts         = {{0, {256, 256}}}}},
        .metadata_budget_bytes = 16ULL << 20};
    context::ContextDirectory dir(spec);
    context::PrefixStore prefixes(dir.metadata_budget());

    const auto run_tx = [](context::ContextTransaction& tx) {
        tx.prepare_actions();
        tx.mark_submitted();
        tx.mark_completed();
        tx.publish();
    };

    // Independent direct page-by-page + state oracle for restore_requirements.
    const auto direct_restore_oracle =
        [&](const context::ContextSnapshot<int>& snap,
            const context::ContextReleaseSet& removed_device) {
            const auto is_removed = [&](const context::RecordRelease& rec) {
                return std::find(removed_device.records.begin(), removed_device.records.end(),
                                 rec) != removed_device.records.end();
            };
            std::vector<ninfer::runtime::ContextTransferRequirement> out;
            const auto img    = snap.continuation().image;
            const auto& parts = dir.states().layout(dir.states().variant(img)).parts;
            for (const auto& part : parts) {
                const auto probe = dir.states().probe_restore(img, part.rank);
                if (!probe.has_device || is_removed(probe.device_record)) {
                    auto req = context::state_transfer_requirement(
                        {probe.bytes, 1}, ninfer::runtime::ContextTransferDirection::HostToDevice);
                    req.rank = part.rank;
                    out.push_back(req);
                }
            }
            for (const auto& prefix : snap.prefixes()) {
                const auto pool     = prefix.history().pool_id;
                const auto& storage = dir.pool(pool);
                const auto& pages   = storage.pages();
                const auto num_pg   = context::kv_pages_for_frontier(prefix.frontier());
                for (const auto& part : pages.layout().parts) {
                    std::uint32_t missing = 0;
                    ninfer::TransferWork work{};
                    for (std::uint32_t i = 0; i < num_pg; ++i) {
                        const auto page = storage.histories().logical_page(prefix.history(), i);
                        const auto cols = std::min<std::uint32_t>(
                            ninfer::kPagedKVPageSize,
                            prefix.frontier() - i * ninfer::kPagedKVPageSize);
                        const auto probe = pages.probe_restore(page, part.rank, cols);
                        if (!probe.has_rank) continue;
                        if (!probe.device_covers || is_removed(probe.device_record)) {
                            work.payload_bytes += probe.bytes;
                            ++work.copy_operations;
                            ++missing;
                        }
                    }
                    if (missing) {
                        auto req = context::kv_transfer_requirement(
                            {ninfer::runtime::KvPoolId{static_cast<std::uint16_t>(pool)}},
                            ninfer::runtime::ContextTransferDirection::HostToDevice, missing, work);
                        req.rank = part.rank;
                        out.push_back(req);
                    }
                }
            }
            return out;
        };

    // Create a shared trunk (frontier 220 -> 3 full pages + 1 partial tail of 28 tokens).
    constexpr std::uint32_t kFrontierA = 128;
    constexpr std::uint32_t kFrontierB = 220;
    std::array<context::HistoryOwner, 2> owners;
    {
        auto tx = dir.begin_transaction();
        context::ContextDemand demand;
        std::array<context::ContextDemandId, 2> ids;
        for (std::uint16_t p = 0; p < 2; ++p) {
            ids[p] = demand.add_history(
                p, dir.pool(p).histories().binding_demand(nullptr, 0, kFrontierB));
        }
        auto res = dir.reserve(demand);
        require(res && res.reservation->ready(), "snapshot oracle fixture history reserve failed");
        for (std::uint16_t p = 0; p < 2; ++p) {
            tx.add_binding(p, dir.pool(p).histories().prepare_binding(
                                  nullptr, 0, kFrontierB, 0, res.reservation->take(ids[p])));
        }
        run_tx(tx);
        for (std::uint16_t p = 0; p < 2; ++p) owners[p] = tx.binding(p)->commit();
    }
    {
        auto tx = dir.begin_transaction();
        for (std::uint16_t p = 0; p < 2; ++p)
            dir.pool(p).histories().prepare_write(owners[p], 0, kFrontierB, tx);
        run_tx(tx);
        for (std::uint16_t p = 0; p < 2; ++p)
            dir.pool(p).histories().commit_frontier(owners[p].handle(), kFrontierB);
    }

    const auto make_snapshot = [&](std::uint32_t frontier, std::uint32_t token_seed) {
        const auto img = dir.states().reserve_destination();
        require(img.has_value(), "snapshot oracle fixture state reserve failed");
        dir.states().complete_initialization(*img);
        dir.states().freeze(*img);
        std::vector<context::HistoryPrefix> h_prefixes;
        for (std::uint16_t p = 0; p < 2; ++p) {
            h_prefixes.push_back(
                dir.pool(p).histories().retain_prefix(owners[p].handle(), frontier));
        }
        std::vector<ninfer::TokenId> tokens(frontier, static_cast<ninfer::TokenId>(token_seed));
        auto id = prefixes.prepare(0, {.tokens = context::TokenView(tokens)}, frontier);
        return context::ContextSnapshot<int>(
            dir.states(), {*img, 0}, std::move(h_prefixes), std::move(id));
    };

    auto snap_a = make_snapshot(kFrontierA, 7);
    auto snap_m = make_snapshot(210, 7);
    auto snap_b = make_snapshot(kFrontierB, 7);
    for (auto& o : owners) o.reset();

    // 1. Check O(1) tail replay requirements on full vs partial tail with/without retiring deeper
    //    prefix covering columns strictly above snap_m's partial tail (210 % 64 = 18 < 220 % 64 = 28).
    require(snap_a.replay_requirements(dir).empty(),
            "page-aligned snapshot unexpectedly needed tail replay copy");
    const auto replay_shared = snap_m.replay_requirements(dir);
    require(replay_shared.size() == 2,
            "partial-tail snapshot covered by deeper prefix did not require tail copy on both pools");
    const std::array<const context::ContextSnapshot<int>*, 1> retire_deeper{&snap_b};
    require(snap_m.replay_requirements(dir, retire_deeper).empty(),
            "retiring deeper prefix covering partial tail still reported a replay tail copy");

    // 2. Compare cached + counterfactual delta restore_requirements against direct oracle.
    const auto p0_pg1 = dir.pool(0).histories().logical_page(snap_b.prefix(0).history(), 1);
    const auto p0_pg3 = dir.pool(0).histories().logical_page(snap_b.prefix(0).history(), 3);
    const auto p1_pg2 = dir.pool(1).histories().logical_page(snap_b.prefix(1).history(), 2);
    const auto check_matches_oracle = [&](const context::ContextSnapshot<int>& snap,
                                          const context::ContextReleaseSet& removed,
                                          const char* msg) {
        const auto got      = snap.restore_requirements(dir, removed);
        const auto expected = direct_restore_oracle(snap, removed);
        require(got == expected, msg);
    };

    check_matches_oracle(snap_a, {}, "baseline Device-resident snap_a mismatch");
    check_matches_oracle(snap_b, {}, "baseline Device-resident snap_b mismatch");

    // Counterfactual removed_device with unsorted & duplicated records spanning Pool0, Pool1, State.
    context::ContextReleaseSet removed;
    removed.merge(dir.page_release(p0_pg3).replicas(context::ContextMemory::Device));
    removed.merge(dir.page_release(p1_pg2).replicas(context::ContextMemory::Device));
    removed.merge(dir.state_release(snap_b.continuation().image)
                      .replicas(context::ContextMemory::Device));
    // Deliberately duplicate & reverse to exercise unsorted/dedup path.
    auto unsorted = removed;
    unsorted.records.push_back(removed.records.front());
    std::reverse(unsorted.records.begin(), unsorted.records.end());
    check_matches_oracle(snap_b, unsorted,
                         "counterfactual restore_requirements diverged on unsorted/duplicated set");
    check_matches_oracle(snap_a, unsorted,
                         "counterfactual restore_requirements leaked unowned page/state into snap_a");

    // 3. Back up & drop Device replicas on Pool 0 pg1, Pool 1 pg2, and snap_b state.
    {
        context::HostWriteRequirements hw;
        hw.state_images = 1;
        hw.kv_pages     = {1, 1};
        context::ContextDemand hdem;
        const auto hids = hdem.add_host(hw);
        auto hres       = dir.reserve(hdem);
        require(hres && hres.reservation->ready(), "host backup reserve failed");
        auto tx = dir.begin_transaction();
        auto st = dir.states().reserve_device_to_host(
            snap_b.continuation().image, hres.reservation->take(hids.state));
        require(st.has_value(), "state D2H reserve failed");
        tx.add_state_copy(std::move(*st), /*keep_source_replica=*/false);
        tx.add_backups(0, std::span<const context::PageId>(&p0_pg1, 1),
                       hres.reservation->take(hids.histories[0]), /*drop_device=*/true);
        tx.add_backups(1, std::span<const context::PageId>(&p1_pg2, 1),
                       hres.reservation->take(hids.histories[1]), /*drop_device=*/true);
        run_tx(tx);
    }
    check_matches_oracle(snap_a, {}, "incremental restore cache mismatch for snap_a after D2H");
    check_matches_oracle(snap_b, {}, "incremental restore cache mismatch for snap_b after D2H");
    check_matches_oracle(snap_b, removed,
                         "incremental restore cache + counterfactual mismatch after D2H");

    // 4. Exceed the 256-entry residency ring buffer to exercise full-rescan fallback.
    for (unsigned round = 0; round < 140; ++round) {
        context::ContextDemand ddem;
        const auto pid = ddem.add_history(0, 1, context::ContextMemory::Device, {0});
        auto dres      = dir.reserve(ddem);
        require(dres && dres.reservation->ready(), "ring-wrap restore reserve failed");
        auto rr        = dres.reservation->take(pid);
        auto restored  = dir.pool(0).pages().reserve_device_replica(p0_pg1, 0, rr);
        restored.publish();
        require(dir.pool(0).pages().drop_device_replica(p0_pg1), "ring-wrap drop failed");
    }
    check_matches_oracle(snap_a, {}, "ring-wrapped restore cache mismatch for snap_a");
    check_matches_oracle(snap_b, removed, "ring-wrapped restore cache + counterfactual mismatch");
}

void class_aware_useful_release_prioritizes_deficit_class() {
    // 256 KiB Device with 64 KiB blocks (4 blocks): MainKV=4096 B (16/blk), MTP=1024 B (64/blk).
    // Fill 3 blocks of MainKV (48 pages) and 1 block partially with MTP (8 pages), leaving 0 free blocks
    // and 0 free MainKV slots while MTP still has 56 free slots in its block.
    context::ContextDirectorySpec spec{
        .ranks = {{0, 256ULL << 10, 256ULL << 10}},
        .state = {8, {{0, {{0, 65536, 256}}}}},
        .pools = {{.pool_id       = 0,
                   .logical_pages = 128,
                   .histories     = 16,
                   .page_capacity = 64,
                   .table_rows    = 4,
                   .parts         = {{0, {4096, 256}}}},
                  {.pool_id       = 1,
                   .logical_pages = 128,
                   .histories     = 16,
                   .page_capacity = 64,
                   .table_rows    = 4,
                   .parts         = {{0, {1024, 256}}}}},
        .metadata_budget_bytes = 8ULL << 20};
    context::ContextDirectory dir(spec);

    const auto run_tx = [](context::ContextTransaction& tx) {
        tx.prepare_actions();
        tx.mark_submitted();
        tx.mark_completed();
        tx.publish();
    };

    // Allocate 48 MainKV pages (fills 3 full 64 KiB blocks) and 8 MTP pages (occupies the 4th block).
    context::HistoryOwner main_owner, mtp_owner;
    {
        auto tx = dir.begin_transaction();
        context::ContextDemand d;
        const auto m_id = d.add_history(
            0, dir.pool(0).histories().binding_demand(nullptr, 0, 48U * ninfer::kPagedKVPageSize));
        const auto t_id = d.add_history(
            1, dir.pool(1).histories().binding_demand(nullptr, 0, 8U * ninfer::kPagedKVPageSize));
        auto res = dir.reserve(d);
        require(res && res.reservation->ready(), "class-aware fixture initial fill failed");
        tx.add_binding(0, dir.pool(0).histories().prepare_binding(
                              nullptr, 0, 48U * ninfer::kPagedKVPageSize, 0,
                              res.reservation->take(m_id)));
        tx.add_binding(1, dir.pool(1).histories().prepare_binding(
                              nullptr, 0, 8U * ninfer::kPagedKVPageSize, 0,
                              res.reservation->take(t_id)));
        run_tx(tx);
        main_owner = tx.binding(0)->commit();
        mtp_owner  = tx.binding(1)->commit();
    }
    {
        auto tx = dir.begin_transaction();
        dir.pool(0).histories().prepare_write(main_owner, 0, 48U * ninfer::kPagedKVPageSize, tx);
        dir.pool(1).histories().prepare_write(mtp_owner, 0, 8U * ninfer::kPagedKVPageSize, tx);
        run_tx(tx);
        dir.pool(0).histories().commit_frontier(main_owner.handle(),
                                                48U * ninfer::kPagedKVPageSize);
        dir.pool(1).histories().commit_frontier(mtp_owner.handle(),
                                                8U * ninfer::kPagedKVPageSize);
    }

    // Demand 1 more MainKV page -> hits InsufficientCapacity on MainKV class.
    context::ContextDemand main_shortage;
    main_shortage.add_history(0, 1, context::ContextMemory::Device, {0});
    const auto assess = dir.assess(main_shortage);
    require(assess.status == context::ContextAvailability::NeedsReclaim,
            "class-aware fixture did not saturate MainKV blocks as expected");

    const auto main_pg  = dir.pool(0).histories().logical_page(main_owner.handle(), 0);
    const auto mtp_pg   = dir.pool(1).histories().logical_page(mtp_owner.handle(), 0);
    const auto main_rel = dir.page_release(main_pg).replicas(context::ContextMemory::Device);
    const auto mtp_rel  = dir.page_release(mtp_pg).replicas(context::ContextMemory::Device);

    const auto main_useful = dir.useful_release_bytes(main_rel, assess);
    const auto mtp_useful  = dir.useful_release_bytes(mtp_rel, assess);
    require(main_useful > 0, "MainKV release reported 0 useful bytes under MainKV deficit");
    require(main_useful > mtp_useful,
            "MainKV direct-deficit release did not beat collateral MTP page in useful_release_bytes");
    const auto main_measure = dir.release_measure(main_rel, assess);
    const auto mtp_measure  = dir.release_measure(mtp_rel, assess);
    require(!main_measure.bytes.empty() && main_measure.bytes.size() == mtp_measure.bytes.size() &&
                main_measure.bytes.front() > mtp_measure.bytes.front(),
            "MainKV direct-deficit release did not outrank collateral MTP page in release_measure");

    // 2-block shortage (1 State + 1 MainKV -> deficit_records[MainKV] = 1, block_bytes = 64 KiB,
    // records_per_block = 16): releasing 2 MainKV pages must cap deficit credit at 1 block and
    // credit the 2nd excess page at block_bytes / records_per_block (65536 + 4096 = 69632), NOT
    // 2 * 65536 = 131072!
    context::ContextDemand two_block_shortage;
    two_block_shortage.add_state({.count = 1});
    two_block_shortage.add_history(0, 1, context::ContextMemory::Device, {0});
    const auto assess2 = dir.assess(two_block_shortage);
    require(assess2.status == context::ContextAvailability::NeedsReclaim,
            "class-aware fixture did not report NeedsReclaim for 1 State + 1 MainKV");
    const auto main_pg1 = dir.pool(0).histories().logical_page(main_owner.handle(), 1);
    auto two_main_rel   = main_rel;
    two_main_rel.merge(dir.page_release(main_pg1).replicas(context::ContextMemory::Device));
    const auto two_main_measure = dir.release_measure(two_main_rel, assess2);
    const auto two_main_useful  = dir.useful_release_bytes(two_main_rel, assess2);
    constexpr std::uint64_t kExpectedTwoMainCredit = 65536ULL + 65536ULL / 16ULL;
    require(!two_main_measure.bytes.empty() &&
                two_main_measure.bytes.front() == kExpectedTwoMainCredit &&
                two_main_useful == kExpectedTwoMainCredit,
            "2 MainKV pages under 1-State+1-MainKV shortage over-credited as 2 full blocks");

    // Non-deficit sparse-block cap: under a 2-State shortage (reclaim_bytes = 2 * 64 KiB), MTP has
    // 1 block occupied by 8 pages (free_block_records = 8, records_per_block = 64). Releasing all 8
    // MTP pages earns 1 full block (64 KiB); releasing 4 MTP pages earns half a block (32 KiB).
    context::ContextDemand two_state_shortage;
    two_state_shortage.add_state({.count = 2});
    const auto assess_st2 = dir.assess(two_state_shortage);
    require(assess_st2.status == context::ContextAvailability::NeedsReclaim,
            "class-aware fixture did not report NeedsReclaim for 2 States");
    context::ContextReleaseSet four_mtp_rel;
    for (std::uint32_t i = 0; i < 4; ++i) {
        const auto pg = dir.pool(1).histories().logical_page(mtp_owner.handle(), i);
        four_mtp_rel.merge(dir.page_release(pg).replicas(context::ContextMemory::Device));
    }
    const auto four_mtp_measure = dir.release_measure(four_mtp_rel, assess_st2);
    const auto four_mtp_useful  = dir.useful_release_bytes(four_mtp_rel, assess_st2);
    require(!four_mtp_measure.bytes.empty() && four_mtp_measure.bytes.front() == 32768ULL &&
                four_mtp_useful == 32768ULL,
            "sparse-block donor credit differed between release_measure and useful_release_bytes");
}

} // namespace

int main() {
    try {
        recovery_workspace_returns_idle_high_water();
        reserved_decision_metadata();
        catalog_reclamation();
        known_losses();
        redundant_aliases_do_not_split_loss();
        lifecycle();
        exhaustive_and_random();
        physical_selection();
        marginal_dependencies();
        state_allocation_index_tracks_lifecycle();
        snapshot_restore_cache_and_replay_tail_match_direct_oracle();
        class_aware_useful_release_prioritizes_deficit_class();
        std::cout << "ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
