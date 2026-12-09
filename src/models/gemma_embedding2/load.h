#pragma once

#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "models/gemma_embedding2/definition.h"
#include "models/gemma_embedding2/model.h"

#include <cstddef>
#include <memory>
#include <vector>

namespace ninfer::models::gemma_embedding2 {

class ResolvedLoadPlan {
public:
    ResolvedLoadPlan(ResolvedLoadPlan&&) noexcept            = default;
    ResolvedLoadPlan& operator=(ResolvedLoadPlan&&) noexcept = default;
    ResolvedLoadPlan(const ResolvedLoadPlan&)                = delete;
    ResolvedLoadPlan& operator=(const ResolvedLoadPlan&)     = delete;

    [[nodiscard]] const ModelDefinition& definition() const { return *definition_; }
    [[nodiscard]] std::size_t device_bytes() const noexcept {
        return materialization_.device_capacity_bytes;
    }
    [[nodiscard]] std::size_t host_bytes() const noexcept {
        return materialization_.host_capacity_bytes;
    }
    [[nodiscard]] std::size_t device_object_count() const noexcept {
        return materialization_.device_objects.size();
    }

private:
    ResolvedLoadPlan(const artifact::Reader& reader,
                     std::shared_ptr<const ModelDefinition> definition,
                     artifact::MaterializationPlan materialization, std::vector<Device> devices);

    friend ResolvedLoadPlan resolve_load(const artifact::Reader& reader,
                                         std::shared_ptr<const ModelDefinition> definition,
                                         Device cuda);
    friend std::unique_ptr<ModelShard> materialize_model(ResolvedLoadPlan&& plan,
                                                         DeviceContext& device,
                                                         const StartupObserver* observer);

    const artifact::Reader* reader_ = nullptr;
    std::shared_ptr<const ModelDefinition> definition_;
    artifact::MaterializationPlan materialization_;
    std::vector<Device> devices_;
};

[[nodiscard]] ResolvedLoadPlan resolve_load(const artifact::Reader& reader,
                                            std::shared_ptr<const ModelDefinition> definition,
                                            Device cuda);

[[nodiscard]] std::unique_ptr<ModelShard> materialize_model(ResolvedLoadPlan&& plan,
                                                            DeviceContext& device,
                                                            const StartupObserver* observer = nullptr);

} // namespace ninfer::models::gemma_embedding2
