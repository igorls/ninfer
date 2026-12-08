#pragma once

#include "models/qwen4_exp/definition.h"
#include "models/qwen4_exp/overlays.h"
#include "models/qwen4_exp/ple/disk/table.h"
#include "models/qwen4_exp/ple/host/table.h"
#include "models/qwen4_exp/parallel/plan.h"
#include "ninfer/ops/ple.h"

namespace ninfer::models::qwen4_exp {

class ResolvedLoadPlan;

struct DevicePleTable {
    // Dedicated GPU backing for PLE shards so Device PLE can be freed independently of main weights.
    std::variant<std::monostate, artifact::MaterializedArtifact, DeviceBuffer> backing;
    std::size_t backing_bytes = 0;
    DeviceBuffer decode;
    std::variant<std::vector<ops::Nf4EmbeddingShard>, std::vector<ops::U4z8EmbeddingShard>> shards;

    [[nodiscard]] std::size_t vram_bytes() const noexcept { return backing_bytes + decode.size(); }
};

using PleTable =
    std::variant<std::shared_ptr<const ple::disk::Table>, std::shared_ptr<const ple::host::Table>,
                 DevicePleTable>;

// Local immutable weight storage. Borrowers finish before its backing is released.
class ModelShard {
public:
    ~ModelShard();
    ModelShard(const ModelShard&)            = delete;
    ModelShard& operator=(const ModelShard&) = delete;

    [[nodiscard]] const ModelDefinition& definition() const { return *definition_; }

    [[nodiscard]] const BoundWeight& weight(WeightId id) const { return bound_.at(id.index); }

    [[nodiscard]] ops::WeightInput input(WeightId id) const { return weight_input(bound_, id); }

    [[nodiscard]] std::span<const BoundWeight> weight_data() const { return bound_; }

    [[nodiscard]] std::span<const ExpertBankSource> expert_banks() const { return banks_; }

    [[nodiscard]] std::span<const moe::ExpertDescription> expert_data() const {
        return expert_descriptions_;
    }

    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const {
        return backing_.stats();
    }

    [[nodiscard]] const PleTable& ple_table() const { return ple_; }

    [[nodiscard]] std::size_t device_ple_bytes() const noexcept {
        const auto* table = std::get_if<DevicePleTable>(&ple_);
        return table ? table->vram_bytes() : 0;
    }

    [[nodiscard]] std::size_t host_ple_bytes() const noexcept {
        const auto* table = std::get_if<std::shared_ptr<const ple::host::Table>>(&ple_);
        return (table && *table) ? (*table)->memory_bytes() : 0;
    }

    [[nodiscard]] const artifact::MaterializationStats& ple_load_stats() const noexcept {
        return ple_load_stats_;
    }

    // Live PLE residency transitions (called at engine quiescence on the worker thread).
    void evict_ple_to_host(CudaExecutionView transfer);
    void reclaim_ple_to_device(DeviceContext& device);

    [[nodiscard]] const RankPlan& rank_plan() const { return rank_; }

    [[nodiscard]] const moe::ResidentExpertBank* resident_experts(ExpertBankId id) const {
        return local_banks_.empty() ? nullptr : &local_banks_.at(id.index);
    }

    [[nodiscard]] std::size_t metadata_bytes() const;

    [[nodiscard]] const dflash2::CompanionStorage* dflash2_companion() const noexcept {
        return dflash2_companion_.get();
    }

    void set_dflash2_companion(std::shared_ptr<const dflash2::CompanionStorage> storage) {
        dflash2_companion_ = std::move(storage);
    }

    // In-VRAM sparse 72-byte NF4 PLE row scratch patching (called at engine quiescence).
    std::size_t patch_ple_rows(std::string_view overlay_id, std::span<const PleRowPatch> rows,
                               CudaExecutionView transfer);
    std::size_t revert_ple_rows(std::string_view overlay_id, CudaExecutionView transfer);

    [[nodiscard]] OverlayRegistry* overlays() noexcept { return overlays_.get(); }
    [[nodiscard]] const OverlayRegistry* overlays() const noexcept { return overlays_.get(); }
    [[nodiscard]] OverlaySlotInfo load_overlay(std::string_view id, const std::string& path,
                                               CudaExecutionView transfer);
    void unload_overlay(std::string_view id, CudaExecutionView transfer);
    [[nodiscard]] std::vector<OverlaySlotInfo> list_overlays() const;

private:
    struct PlePatchState;

    friend std::unique_ptr<ModelShard> materialize_model(ResolvedLoadPlan&&, DeviceContext&,
                                                         const StartupObserver*);
    ModelShard(std::shared_ptr<const ModelDefinition>, artifact::MaterializedArtifact,
               std::vector<BoundWeight>, std::vector<ExpertBankSource>, PleTable);

    std::shared_ptr<const ModelDefinition> definition_;
    artifact::MaterializedArtifact backing_;
    artifact::MaterializationStats ple_load_stats_;
    PleTable ple_;
    std::vector<BoundWeight> bound_;
    std::vector<ExpertBankSource> banks_;
    RankPlan rank_;
    std::vector<moe::ExpertDescription> expert_descriptions_;
    std::vector<WeightParent> local_parents_;
    std::vector<moe::ResidentExpertBank> local_banks_;
    std::shared_ptr<const dflash2::CompanionStorage> dflash2_companion_;
    std::unique_ptr<PlePatchState> ple_patch_state_;
    std::unique_ptr<OverlayRegistry> overlays_;
};

} // namespace ninfer::models::qwen4_exp
