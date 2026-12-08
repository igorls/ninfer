#include "models/qwen4_exp/load.h"

#include "models/common/bindings.h"
#include "core/nf4.h"

namespace ninfer::models::qwen4_exp {

namespace {

template <class ParentLookup>
DevicePleTable build_device_ple_table(const ModelDefinition& definition, const RankPlan& rank,
                                      DeviceContext& device, ParentLookup&& parent_at) {
    DevicePleTable table;
    const auto count = rank.ple_shards.size;
    if (!count) return table;
    const auto first_format =
        definition.ple_parameters().shards.at(rank.ple_shards.begin).geometry.format;
    if (first_format == QType::NF4_G16_E4M3FN) {
        auto& shards = table.shards.emplace<std::vector<ops::Nf4EmbeddingShard>>();
        table.decode = DeviceBuffer(device.device(), count * sizeof(Nf4Bf16Lut));
        shards.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto shard_id = rank.ple_shards.begin + i;
            const auto& shard   = definition.ple_parameters().shards.at(shard_id);
            const auto& p       = parent_at(i);
            const auto lut      = make_nf4_bf16_lut(shard.divisor);
            const auto offset   = i * sizeof(lut);
            table.decode.copy_from_host(&lut, sizeof(lut), offset);
            shards.push_back(
                {{p.data, p.geometry.matrix_scale_offset, device.device()},
                 Tensor(table.decode.span().subspan(offset, sizeof(lut)), DType::BF16, {16, 128}),
                 static_cast<std::uint32_t>(shard.row_end - shard.geometry.shape[0]),
                 static_cast<std::uint32_t>(shard.geometry.shape[0])});
        }
        return table;
    }
    if (first_format == QType::U4Z8_G16_FP16) {
        auto& shards = table.shards.emplace<std::vector<ops::U4z8EmbeddingShard>>();
        shards.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto shard_id = rank.ple_shards.begin + i;
            const auto& shard   = definition.ple_parameters().shards.at(shard_id);
            const auto& p       = parent_at(i);
            const auto rows     = shard.geometry.shape[0];
            shards.push_back(
                {{p.data, rows * p.geometry.code_bytes_per_row, device.device()},
                 {static_cast<const std::byte*>(p.data) + p.geometry.scale_offset,
                  rows * p.geometry.scale_row_bytes, device.device()},
                 static_cast<std::uint32_t>(shard.row_end - rows),
                 static_cast<std::uint32_t>(rows)});
        }
        return table;
    }
    throw artifact::ArtifactError("unsupported PLE shard representation for Device placement");
}

} // namespace

ResolvedLoadPlan::ResolvedLoadPlan(const artifact::Reader& reader,
                                   std::shared_ptr<const ModelDefinition> definition,
                                   artifact::MaterializationPlan materialization,
                                   std::vector<Device> devices, std::vector<Device> bank_devices,
                                   std::shared_ptr<const ple::disk::Table> ple, RankPlan rank)
    : reader_(&reader), definition_(std::move(definition)),
      materialization_(std::move(materialization)), devices_(std::move(devices)),
      bank_devices_(std::move(bank_devices)), ple_(std::move(ple)), rank_(std::move(rank)) {}

ResolvedLoadPlan resolve_load(const artifact::Reader& reader,
                              std::shared_ptr<const ModelDefinition> definition, Device cuda,
                              std::optional<Device> main_experts,
                              std::shared_ptr<const ple::disk::Table> table,
                              ple::Placement ple_placement) {
    if (!definition || definition->artifact_id() != reader.artifact_id())
        throw artifact::ArtifactError("model definition belongs to another artifact");
    const auto expert_device = main_experts.value_or(cuda);
    if (cuda.type() != DeviceType::CUDA ||
        (expert_device != cuda && expert_device != Device::cpu()))
        throw artifact::ArtifactError("weight placement requires the selected GPU or CPU");
    std::vector<Device> devices(definition->weight_data().size(), cuda);
    std::vector<Device> banks(definition->expert_banks().size(), cuda);
    for (const auto& layer : definition->weights().text.layers) {
        const auto& w = layer.moe;
        for (const auto id : {w.gate, w.up, w.down}) devices[id.index] = expert_device;
        banks[w.bank.index] = expert_device;
    }
    std::vector<artifact::PlacementRequest> requests;
    for (std::size_t i = 0; i < devices.size(); ++i)
        for (const auto& part : definition->parameter({i}).binding.parts)
            requests.push_back({part.object, devices[i],
                                devices[i] == Device::cpu() ? artifact::HostAccess::CudaTransfer
                                                            : artifact::HostAccess::CpuOnly});
    std::vector<artifact::PlacementRequest> ple_requests;
    if (ple_placement == ple::Placement::Device) {
        const auto& shards = definition->ple_parameters().shards;
        if (shards.empty())
            throw artifact::ArtifactError("Device PLE placement requires at least one PLE shard");
        const auto expected_format = shards.front().geometry.format;
        for (const auto& shard : shards) {
            const bool nf4 = shard.geometry.format == QType::NF4_G16_E4M3FN &&
                             shard.geometry.layout == QuantLayout::RowPagedG16_4K;
            const bool u4z8 = shard.geometry.format == QType::U4Z8_G16_FP16 &&
                              shard.geometry.layout == QuantLayout::PackedU4G16;
            if ((!nf4 && !u4z8) || shard.geometry.format != expected_format)
                throw artifact::ArtifactError(
                    "Device PLE placement requires homogeneous paged NF4 or split-plane U4Z8 PLE shards");
            ple_requests.push_back({shard.object, cuda, artifact::HostAccess::CpuOnly});
        }
        table.reset();
    }
    auto storage = artifact::plan_materialization(reader, requests);
    artifact::MaterializationPlan ple_storage;
    if (!ple_requests.empty()) ple_storage = artifact::plan_materialization(reader, ple_requests);
    if (ple_placement == ple::Placement::Disk && !table)
        table = std::make_shared<const ple::disk::Table>(reader, definition->ple_parameters());
    else if (ple_placement != ple::Placement::Disk)
        table.reset();
    auto rank = plan_single_rank(*definition, ple_placement);
    ResolvedLoadPlan out(reader, std::move(definition), std::move(storage), std::move(devices),
                         std::move(banks), std::move(table), std::move(rank));
    out.ple_materialization_ = std::move(ple_storage);
    return out;
}

ResolvedLoadPlan resolve_rank_load(const artifact::Reader& reader,
                                   std::shared_ptr<const ModelDefinition> definition, RankPlan rank,
                                   Device device) {
    if (rank.size == 1)
        return resolve_load(reader, std::move(definition), device, {}, {}, rank.ple_placement);
    if (!definition || definition->artifact_id() != reader.artifact_id())
        throw artifact::ArtifactError("rank definition belongs to another artifact");
    auto selection = select_weights(reader, *definition, rank, device);
    auto storage   = artifact::plan_materialization(reader, selection.weights.requests);
    ResolvedLoadPlan out(reader, std::move(definition), std::move(storage), {}, {}, {},
                         std::move(rank));
    out.selection_ = std::move(selection);
    out.parents_.reserve(out.materialization_.tensors.size());
    for (const auto& tensor : out.materialization_.tensors)
        out.parents_.push_back({tensor.geometry, device, nullptr, {}});
    out.descriptions_ =
        bind_selected_weights(out.definition_->weight_data(), out.selection_->weights,
                              out.materialization_.requests, out.parents_);
    return out;
}

std::unique_ptr<ModelShard> materialize_model(ResolvedLoadPlan&& plan, DeviceContext& device,
                                              const StartupObserver* observer) {
    if (!plan.definition_) throw artifact::ArtifactError("load plan was already consumed");
    auto definition         = std::move(plan.definition_);
    auto requests           = std::move(plan.materialization_.requests);
    const auto parent_count = plan.materialization_.tensors.size();
    auto backing            = artifact::materialize(*plan.reader_, std::move(plan.materialization_),
                                                    device.transfer_view(), observer);
    if (plan.selection_) {
        auto out =
            std::unique_ptr<ModelShard>(new ModelShard(definition, std::move(backing), {}, {}, {}));
        out->rank_ = std::move(plan.rank_);
        out->local_parents_.reserve(parent_count);
        for (std::size_t i = 0; i < parent_count; ++i)
            out->local_parents_.push_back(out->backing_.parent({i}, device.device()));
        out->bound_ = bind_selected_weights(definition->weight_data(), plan.selection_->weights,
                                            requests, out->local_parents_);
        const auto parent = [&](std::size_t request) -> const WeightParent& {
            return out->local_parents_.at(requests.at(request).index);
        };
        out->local_banks_         = bind_selected_experts(plan.selection_->weights, requests,
                                                          out->local_parents_, device.device());
        out->expert_descriptions_ = std::move(plan.selection_->weights.expert_descriptions);
        out->ple_ = build_device_ple_table(*definition, out->rank_, device,
                                           [&](std::size_t i) -> const WeightParent& {
                                               return parent(plan.selection_->ple[i]);
                                           });
        out->overlays_ = std::make_unique<OverlayRegistry>(out->definition_->config(),
                                                           out->definition_->artifact_id(), device);
        return out;
    }
    std::vector<PendingWeight> pending;
    pending.reserve(definition->weight_data().size());
    for (std::size_t i = 0; i < definition->weight_data().size(); ++i) {
        const auto& description = definition->weight_data()[i];
        pending.push_back(
            {definition->parameter({i}), description.uses, description.source_objects});
    }
    auto bound = resolve_weights(std::move(pending), backing, plan.devices_);
    auto banks = moe::bind_banks(definition->expert_banks(), backing, plan.bank_devices_);
    auto out = std::unique_ptr<ModelShard>(new ModelShard(std::move(definition), std::move(backing),
                                                          std::move(bound), std::move(banks),
                                                          PleTable{std::move(plan.ple_)}));
    out->rank_ = std::move(plan.rank_);
    if (out->rank_.ple_placement == ple::Placement::Device) {
        auto ple_backing = artifact::materialize(
            *plan.reader_, std::move(plan.ple_materialization_), device.transfer_view(), observer);
        out->ple_load_stats_ = ple_backing.stats();
        auto device_ple      = build_device_ple_table(
            *out->definition_, out->rank_, device, [&](std::size_t i) -> const WeightParent& {
                const auto shard_id = out->rank_.ple_shards.begin + i;
                return ple_backing.device_parent(
                    out->definition_->ple_parameters().shards.at(shard_id).object);
            });
        device_ple.backing_bytes = ple_backing.stats().device_capacity_bytes;
        device_ple.backing.emplace<artifact::MaterializedArtifact>(std::move(ple_backing));
        out->ple_ = std::move(device_ple);
    } else if (out->rank_.ple_placement == ple::Placement::Host) {
        out->ple_ = std::make_shared<const ple::host::Table>(*plan.reader_,
                                                             out->definition_->ple_parameters());
    }
    out->overlays_ = std::make_unique<OverlayRegistry>(out->definition_->config(),
                                                       out->definition_->artifact_id(), device);
    return out;
}

} // namespace ninfer::models::qwen4_exp
