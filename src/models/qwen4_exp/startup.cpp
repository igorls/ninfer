#include "models/qwen4_exp/startup.h"
#include "models/common/frontend/digest.h"
#include "core/nf4.h"
#include "core/platform.h"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <system_error>

namespace ninfer::models::qwen4_exp {
namespace {

bool supports_device_ple(const ple::LookupParameters& ple) noexcept {
    if (ple.shards.empty()) return false;
    const auto format = ple.shards.front().geometry.format;
    return std::all_of(ple.shards.begin(), ple.shards.end(), [&](const ple::TableShard& shard) {
        const bool nf4 = shard.geometry.format == QType::NF4_G16_E4M3FN &&
                         shard.geometry.layout == QuantLayout::RowPagedG16_4K;
        const bool u4z8 = shard.geometry.format == QType::U4Z8_G16_FP16 &&
                          shard.geometry.layout == QuantLayout::PackedU4G16;
        return (nf4 || u4z8) && shard.geometry.format == format;
    });
}

bool supports_host_ple(const ple::LookupParameters& ple) noexcept {
    if (ple.shards.empty() || (ple.row_elements != 128 && ple.row_elements != 160)) return false;
    return std::all_of(ple.shards.begin(), ple.shards.end(), [&](const ple::TableShard& shard) {
        const bool nf4 = shard.geometry.format == QType::NF4_G16_E4M3FN &&
                         shard.geometry.layout == QuantLayout::RowPagedG16_4K;
        const bool u4z8 = shard.geometry.format == QType::U4Z8_G16_FP16 &&
                          shard.geometry.layout == QuantLayout::PackedU4G16;
        return nf4 || u4z8;
    });
}

std::size_t device_ple_lut_bytes(const ple::LookupParameters& ple) noexcept {
    if (ple.shards.empty() || ple.shards.front().geometry.format != QType::NF4_G16_E4M3FN)
        return 0;
    return ple.shards.size() * sizeof(Nf4Bf16Lut);
}

} // namespace

Startup::Startup(const artifact::Reader& definition_source, const artifact::Reader& rank_source,
                 const EngineOptions& options, Device device)
    : reader_(rank_source), definition_(read_definition(definition_source, load_options(options))) {
    if (options.deployment) {
        const auto parallel = plan_parallel(*definition_, *options.deployment);
        if (parallel.ranks.size() != 1)
            throw std::invalid_argument("Qwen4Exp distributed generation is not implemented");
    }
    const bool can_device_ple             = supports_device_ple(definition_->ple_parameters());
    const bool can_host_ple               = supports_host_ple(definition_->ple_parameters());
    const bool lookup_requires_device_ple = options.speculative.lookup_min_match != 0;
    const bool dflash2_requires_device_ple =
        options.speculative.backend == SpeculativeBackend::DFlash2 ||
        definition_->config().dflash2.has_value();
    if (options.ple_placement == PlePlacement::Device && !can_device_ple)
        throw std::invalid_argument(
            "Device PLE placement requires homogeneous paged NF4 or split-plane U4Z8 PLE shards");
    if (options.ple_placement == PlePlacement::Host) {
        if constexpr (NINFER_SHARED_PHYSICAL_MEMORY != 0)
            throw std::invalid_argument(
                "Host PLE placement is unsupported on unified-memory devices; use 'auto', "
                "'device', or 'disk'");
        if (!can_host_ple)
            throw std::invalid_argument("Host PLE placement requires NF4 or U4Z8 PLE shards");
    }
    if (dflash2_requires_device_ple &&
        (options.ple_placement == PlePlacement::Disk ||
         options.ple_placement == PlePlacement::Host || !can_device_ple))
        throw std::invalid_argument(
            "Qwen4Exp DFlash2 requires Resident Device PLE (homogeneous paged NF4 or split-plane "
            "U4Z8 PLE shards that fit on the GPU); Disk/Host PLE is not supported with DFlash2");
    if (lookup_requires_device_ple &&
        (options.ple_placement == PlePlacement::Disk ||
         options.ple_placement == PlePlacement::Host || !can_device_ple))
        throw std::invalid_argument(
            "Qwen4Exp lookup drafts require Resident Device PLE (homogeneous paged NF4 or "
            "split-plane U4Z8 PLE shards that fit on the GPU); Disk/Host PLE is not supported with "
            "lookup drafts");
    batches_      = std::make_shared<const BatchExecutionPlan>(make_batch_execution_spec(
        options.max_concurrency, 1,
        options.use_cuda_graph && options.purpose == EnginePurpose::Generation));
    profile_disk_ = execution::describe_model(*definition_, ple::Placement::Disk);
    profile       = profile_disk_;
    offload_      = describe_moe_plan(*profile_disk_, options.moe);
    const std::size_t dflash2_bytes =
        definition_->dflash2_manifest() ? definition_->dflash2_manifest()->device_bytes : 0;
    const bool requires_device_ple = lookup_requires_device_ple || dflash2_requires_device_ple;
    const bool allow_device_ple =
        (options.ple_placement == PlePlacement::Auto ||
         options.ple_placement == PlePlacement::Device) &&
        can_device_ple;
    if (allow_device_ple) {
        profile_device_ = execution::describe_model(*definition_, ple::Placement::Device);
        const auto resident_device_ple =
            resolve_load(reader_, definition_, device, {}, {}, ple::Placement::Device);
        const std::size_t lut_bytes = device_ple_lut_bytes(definition_->ple_parameters());
        placements_.push_back(
            {WeightPlacement::ResidentDevicePle,
             resident_device_ple.materialization().device_capacity_bytes +
                 resident_device_ple.ple_materialization().device_capacity_bytes + lut_bytes +
                 dflash2_bytes,
             resident_device_ple.materialization().host_capacity_bytes +
                 resident_device_ple.ple_materialization().host_capacity_bytes});
    }
    const bool allow_host_ple =
        (options.ple_placement == PlePlacement::Auto ||
         options.ple_placement == PlePlacement::Host) &&
        !requires_device_ple && can_host_ple && (NINFER_SHARED_PHYSICAL_MEMORY == 0);
    if (allow_host_ple) {
        profile_host_     = execution::describe_model(*definition_, ple::Placement::Host);
        host_table_bytes_ = ple::host::Table::memory_bytes(definition_->ple_parameters());
        const auto resident_host_ple =
            resolve_load(reader_, definition_, device, {}, {}, ple::Placement::Host);
        placements_.push_back(
            {WeightPlacement::ResidentHostPle,
             resident_host_ple.materialization().device_capacity_bytes + dflash2_bytes,
             resident_host_ple.materialization().host_capacity_bytes + host_table_bytes_});
    }
    const bool allow_disk_ple =
        (options.ple_placement == PlePlacement::Auto ||
         options.ple_placement == PlePlacement::Disk) &&
        !requires_device_ple;
    if (allow_disk_ple) {
        try {
            auto resident = resolve_load(reader_, definition_, device, {}, {}, ple::Placement::Disk);
            table_        = resident.ple_table_owner();
            placements_.push_back({WeightPlacement::Resident,
                                   resident.materialization().device_capacity_bytes + dflash2_bytes,
                                   resident.materialization().host_capacity_bytes});
        } catch (const std::system_error&) {
            // Filesystems that reject O_DIRECT cannot serve Disk PLE; keep Auto viable when
            // ResidentDevicePle or ResidentHostPle is already offered.
            if (placements_.empty()) throw;
            table_.reset();
        }
    }
    if (offload_ && profile_host_) {
        const auto host =
            resolve_load(reader_, definition_, device, Device::cpu(), {}, ple::Placement::Host);
        placements_.push_back({WeightPlacement::HostExpertsHostPle,
                               host.materialization().device_capacity_bytes + dflash2_bytes,
                               host.materialization().host_capacity_bytes + host_table_bytes_});
    }
    if (offload_ && table_) {
        const auto host =
            resolve_load(reader_, definition_, device, Device::cpu(), table_, ple::Placement::Disk);
        placements_.push_back({WeightPlacement::HostExperts,
                               host.materialization().device_capacity_bytes + dflash2_bytes,
                               host.materialization().host_capacity_bytes});
    }
    if (!placements_.empty()) {
        const auto first = placements_.front().placement;
        if (first == WeightPlacement::ResidentDevicePle)
            profile = profile_device_;
        else if (first == WeightPlacement::ResidentHostPle ||
                 first == WeightPlacement::HostExpertsHostPle)
            profile = profile_host_;
        else
            profile = profile_disk_;
    }
}

// Fork: under clamp_concurrency_to_pool the Engine plans again at lower lane counts, and every
// later call carries the count it settled on. Row geometry therefore follows the options of the
// call; the constructor's plan serves the common case where they agree.
std::shared_ptr<const BatchExecutionPlan> Startup::batches(const EngineOptions& options) const {
    if (batches_->resident_capacity() == options.max_concurrency) return batches_;
    return std::make_shared<const BatchExecutionPlan>(make_batch_execution_spec(
        options.max_concurrency, 1,
        options.use_cuda_graph && options.purpose == EnginePurpose::Generation));
}

std::optional<Startup::ExecutionPlan>
Startup::plan(DeviceContext& device, const EngineOptions& options, WeightPlacement placement,
              std::size_t available, std::size_t available_host_bytes) const {
    const bool device_ple   = placement == WeightPlacement::ResidentDevicePle;
    const bool host_ple     = placement == WeightPlacement::ResidentHostPle ||
                              placement == WeightPlacement::HostExpertsHostPle;
    const bool host_experts = placement == WeightPlacement::HostExperts ||
                              placement == WeightPlacement::HostExpertsHostPle;
    const bool requires_device_ple = options.speculative.lookup_min_match != 0 ||
                                     options.speculative.backend == SpeculativeBackend::DFlash2 ||
                                     definition_->config().dflash2.has_value();
    if (!device_ple && requires_device_ple) return {};
    if (device_ple && !profile_device_) return {};
    if (host_ple && !profile_host_) return {};
    if (!device_ple && !host_ple && !table_) return {};
    if (host_experts && !offload_) return {};
    if (host_ple) {
        if (available_host_bytes < ple::host::kHostReserveBytes) return {};
        available_host_bytes -= ple::host::kHostReserveBytes;
    }
    const auto& selected_profile =
        device_ple ? profile_device_ : (host_ple ? profile_host_ : profile_disk_);
    const auto geometry =
        (device_ple || host_ple) ? ple::disk::TableGeometry{} : table_->geometry();
    auto planned = plan_execution(selected_profile, geometry, options, batches(options), device,
                                  available, host_experts ? offload_ : nullptr, true,
                                  available_host_bytes);
    if (!planned) return {};
    const auto capacity = planned->capacity;
    const auto chunk    = planned->shape.prefill_chunk;
    const auto moe      = planned->moe;
    return ExecutionPlan{std::move(*planned), capacity, placement, chunk, {moe}};
}

std::unique_ptr<ModelShard> Startup::materialize(DeviceContext& device, WeightPlacement placement,
                                                 const StartupObserver& observer) {
    const bool device_ple   = placement == WeightPlacement::ResidentDevicePle;
    const bool host_ple     = placement == WeightPlacement::ResidentHostPle ||
                              placement == WeightPlacement::HostExpertsHostPle;
    const bool host_experts = placement == WeightPlacement::HostExperts ||
                              placement == WeightPlacement::HostExpertsHostPle;
    if (device_ple || host_ple) table_.reset();
    profile = device_ple ? profile_device_ : (host_ple ? profile_host_ : profile_disk_);
    const auto ple_placement = device_ple ? ple::Placement::Device
                             : host_ple   ? ple::Placement::Host
                                          : ple::Placement::Disk;
    auto resolved            = resolve_load(
        reader_, definition_, device.device(), host_experts ? Device::cpu() : device.device(),
        ple_placement == ple::Placement::Disk ? table_ : std::shared_ptr<const ple::disk::Table>{},
        ple_placement);
    auto shard = materialize_model(std::move(resolved), device, &observer);
    if (const auto* manifest = definition_->dflash2_manifest()) {
        shard->set_dflash2_companion(
            dflash2::materialize_companion(reader_, *manifest, device, &observer));
    }
    return shard;
}

void Startup::describe_load(LoadSummary& summary, const ModelShard& model) const {
    const auto& table = model.ple_table();
    if (const auto* host = std::get_if<std::shared_ptr<const ple::host::Table>>(&table);
        host && *host) {
        summary.ple = PleLoadSummary{ResolvedPlePlacement::Host, (*host)->memory_bytes()};
        summary.artifact_bytes_read += (*host)->read_bytes();
        summary.host_object_count += model.definition().ple_parameters().shards.size();
    } else if (const auto* disk = std::get_if<std::shared_ptr<const ple::disk::Table>>(&table);
               disk && *disk) {
        std::uint64_t bytes = 0;
        for (const auto& shard : (*disk)->parameters().shards) bytes += shard.geometry.bytes;
        summary.ple = PleLoadSummary{ResolvedPlePlacement::Disk, bytes};
    } else if (const auto* device = std::get_if<DevicePleTable>(&table)) {
        const auto& ple_stats = model.ple_load_stats();
        summary.artifact_bytes_read += ple_stats.read_bytes;
        summary.host_to_device_bytes += ple_stats.h2d_bytes;
        summary.upload_seconds += ple_stats.upload_seconds;
        summary.device_object_count += ple_stats.device_object_count;
        summary.max_rank_staging_bytes =
            std::max(summary.max_rank_staging_bytes, ple_stats.peak_staging_bytes);
        summary.ple = PleLoadSummary{ResolvedPlePlacement::Device, device->vram_bytes()};
    }
}

qwen::Frontend Startup::frontend(const EngineOptions& o) const {
    return create_frontend(*definition_, o);
}

qwen::Frontend create_frontend(const ModelDefinition& definition, const EngineOptions& o) {
    const auto generation =
        nlohmann::json::parse(definition.resources().text.generation_config_json);
    SamplingPreset preset;
    preset.temperature = generation.value("temperature", 1.0F);
    preset.top_k       = generation.value("top_k", 20);
    preset.top_p       = generation.value("top_p", 0.95F);
    preset.min_p       = generation.value("min_p", 0.0F);
    return qwen::make_frontend(
        definition.resources(),
        {.chat_template_path       = o.chat_template_path,
         .grammar_cache_bytes      = o.grammar_cache_bytes,
         .vision_enabled           = o.enable_vision,
         .max_context              = o.max_context,
         .media_cache_bytes        = o.media_cache_bytes,
         .media_live_bytes         = o.media_live_bytes,
         .media_preprocess_threads = o.media_preprocess_threads,
         .tight_reasoning_close    = definition.config().text.tight_reasoning_close()},
        {preset, preset});
}

std::unique_ptr<RankProgram> create_rank_program(const execution::Parameters& p,
                                                 qwen4_exp::ExecutionPlan&& plan,
                                                 DeviceContext& device,
                                                 const StartupObserver& observer,
                                                 GraphPreparationMode mode) {
    auto program = std::make_unique<RankProgram>(p, std::move(plan), device, observer);
    program->prepare_execution(mode);
    return program;
}

GraphPreparationPlan Startup::graph_plan(const EngineOptions& options,
                                         const ExecutionPreparation& preparation) const {
    return describe_graph_preparation(options, *batches(options), preparation.experts.get());
}

Startup::Calibration Startup::calibrate(const execution::Parameters& parameters,
                                        DeviceContext& device, const EngineOptions& options,
                                        const ExecutionPreparation& preparation) const {
    return calibrate_graphs(parameters, device, options, batches(options), preparation.experts);
}

std::string prefill_signature(const ModelDefinition& model, const moe::Plan* moe,
                              std::uint32_t chunk) {
    using Json    = nlohmann::json;
    const auto& c = model.config().text;
    Json facts{{"implementation", "qwen4-exp-eager-1"},
               {"chunk", chunk},
               {"hidden", c.hidden},
               {"vocabulary", c.vocabulary},
               {"hc", {c.hc.streams, c.hc.lowrank}},
               {"gdn", {c.gdn.key_heads, c.gdn.value_heads, c.gdn.key_dim, c.gdn.value_dim}},
               {"qsa",
                {c.qsa.query_heads, c.qsa.kv_heads, c.qsa.head_dim, c.qsa.compression,
                 c.qsa.block_budget}},
               {"ple", {c.ple.layer, c.ple.shards, c.ple.rows_per_shard}}};
    auto& layers = facts["layers"] = Json::array();
    if (const auto& vision = model.config().vision)
        facts["vision"] = {vision->depth,
                           vision->hidden_size,
                           vision->intermediate_size,
                           vision->num_heads,
                           vision->patch_size,
                           vision->temporal_patch_size,
                           vision->spatial_merge_size,
                           vision->num_position_embeddings};
    for (const auto& layer : c.layers) layers.push_back(static_cast<int>(layer.mixer));
    auto& weights = facts["weights"] = Json::array();
    for (const auto& w : model.weight_data()) {
        Json item{{"role", w.name},
                  {"shape", w.view.shape},
                  {"parts", Json::array()},
                  {"uses", Json::array()}};
        for (const auto& part : w.view.parts)
            item["parts"].push_back(
                {part.parent->geometry.format, part.parent->geometry.layout, part.begin, part.end});
        for (const auto& use : w.uses) item["uses"].push_back({use.input, use.policy});
        weights.push_back(std::move(item));
    }
    if (moe)
        facts["moe"] = {moe->description().cache_bytes, moe->description().fixed_bytes,
                        moe->description().window_count, moe->description().cpu_workers};
    return models::frontend::sha256_hex(models::frontend::sha256(facts.dump()));
}

std::string Startup::prefill_signature(const ExecutionPreparation& preparation,
                                       std::uint32_t chunk) const {
    return qwen4_exp::prefill_signature(*definition_, preparation.experts.get(), chunk);
}

} // namespace ninfer::models::qwen4_exp
