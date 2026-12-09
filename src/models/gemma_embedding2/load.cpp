#include "models/gemma_embedding2/load.h"

#include "models/common/bindings.h"
#include "models/gemma_embedding2/spec.h"

#include <utility>

namespace ninfer::models::gemma_embedding2 {

ResolvedLoadPlan::ResolvedLoadPlan(const artifact::Reader& reader,
                                   std::shared_ptr<const ModelDefinition> definition,
                                   artifact::MaterializationPlan materialization,
                                   std::vector<Device> devices)
    : reader_(&reader), definition_(std::move(definition)),
      materialization_(std::move(materialization)), devices_(std::move(devices)) {}

ResolvedLoadPlan resolve_load(const artifact::Reader& reader,
                              std::shared_ptr<const ModelDefinition> definition, Device cuda) {
    if (!definition || definition->artifact_id() != reader.artifact_id()) {
        throw artifact::ArtifactError("GemmaEmbedding2 model definition belongs to another artifact");
    }
    if (cuda.type() != DeviceType::CUDA) {
        throw artifact::ArtifactError("GemmaEmbedding2 weight placement requires a CUDA device");
    }

    const std::size_t weight_count = definition->weight_data().size();
    std::vector<Device> devices(weight_count, cuda);
    std::vector<artifact::PlacementRequest> requests;
    requests.reserve(weight_count);
    for (std::size_t i = 0; i < weight_count; ++i) {
        for (const auto& part : definition->parameter({i}).binding.parts) {
            requests.push_back({part.object, cuda, artifact::HostAccess::CpuOnly});
        }
    }

    auto storage = artifact::plan_materialization(reader, requests);
    if (storage.device_objects.size() != spec::kTotalPhysicalTensorObjects) {
        throw artifact::ArtifactError("GemmaEmbedding2 planned " +
                                      std::to_string(storage.device_objects.size()) +
                                      " device objects, expected " +
                                      std::to_string(spec::kTotalPhysicalTensorObjects));
    }
    return {reader, std::move(definition), std::move(storage), std::move(devices)};
}

std::unique_ptr<ModelShard> materialize_model(ResolvedLoadPlan&& plan, DeviceContext& device,
                                              const StartupObserver* observer) {
    if (!plan.definition_) {
        throw artifact::ArtifactError("GemmaEmbedding2 load plan was already consumed");
    }
    auto definition = std::move(plan.definition_);
    auto backing    = artifact::materialize(*plan.reader_, std::move(plan.materialization_),
                                            device.transfer_view(), observer);

    std::vector<PendingWeight> pending;
    pending.reserve(definition->weight_data().size());
    for (std::size_t i = 0; i < definition->weight_data().size(); ++i) {
        const auto& desc = definition->weight_data()[i];
        pending.push_back({definition->parameter({i}), desc.uses, desc.source_objects});
    }
    auto bound = resolve_weights(std::move(pending), backing, plan.devices_);
    return std::unique_ptr<ModelShard>(
        new ModelShard(std::move(definition), std::move(backing), std::move(bound)));
}

} // namespace ninfer::models::gemma_embedding2
