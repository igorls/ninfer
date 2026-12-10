#include "models/qwen4_exp/program/graph_preparation.h"
#include "models/qwen4_exp/program/internal.h"
#include "core/startup.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace ninfer::models::qwen4_exp {
namespace {

ple::disk::TableGeometry ple_table_geometry(const PleTable& table) {
    if (const auto* disk = std::get_if<std::shared_ptr<const ple::disk::Table>>(&table);
        disk && *disk)
        return (*disk)->geometry();
    return {};
}

} // namespace

bool prefill_graph_env_disabled() noexcept {
    if (const char* env = std::getenv("CUDA_GRAPH_DISABLE");
        env != nullptr && std::string_view(env) == "1")
        return true;
    return false;
}

bool prefill_graphs_supported(const PrefillGraphSupport& support) noexcept {
    return support.cuda_graph && support.generation_purpose && support.device_ple &&
           support.resident_experts && support.single_rank && support.prefill_chunk > 0 &&
           support.max_context > 0 && support.prefill_chunk <= support.max_context;
}

std::vector<std::uint32_t> prefill_graph_widths(std::uint32_t prefill_chunk) {
    if (prefill_chunk == 0) return {};
    if (prefill_chunk > kAdaptiveConcurrentPrefillChunk)
        return {kAdaptiveConcurrentPrefillChunk, prefill_chunk};
    return {prefill_chunk};
}

ops::ContextBucketRange prefill_graph_buckets(std::uint32_t width, std::uint32_t max_context) {
    if (width == 0 || max_context == 0 || width > max_context) {
        throw std::invalid_argument("prefill graph bucket range requires 1 <= width <= max_context");
    }
    return {ops::select_context_bucket(width), ops::select_context_bucket(max_context)};
}

std::vector<ops::ContextBucket> prefill_graph_warmup_buckets(std::uint32_t width,
                                                             std::uint32_t max_context) {
    const auto range = prefill_graph_buckets(width, max_context);
    std::vector<ops::ContextBucket> buckets;
    buckets.reserve(3);
    buckets.push_back(range.first);
    if (range.first < ops::ContextBucket::K8 && ops::ContextBucket::K8 < range.last)
        buckets.push_back(ops::ContextBucket::K8);
    if (range.last != range.first) buckets.push_back(range.last);
    return buckets;
}

std::optional<PrefillGraphKey>
select_prefill_graph_key(const PrefillGraphRequest& request,
                         std::span<const std::uint32_t> captured_widths,
                         std::uint32_t max_context) {
    if (!request.graphs_ready || !request.is_prefill || !request.packed_mode || request.host_ple ||
        request.offloaded_experts || request.parallel || request.any_subspace || request.any_lora) {
        return std::nullopt;
    }
    if (request.segments != 1 || request.tokens == 0 || request.visible < request.tokens ||
        max_context == 0 || request.visible > max_context) {
        return std::nullopt;
    }
    if (std::ranges::find(captured_widths, request.tokens) == captured_widths.end()) {
        return std::nullopt;
    }
    const auto bucket = ops::select_context_bucket(request.visible);
    const auto range  = prefill_graph_buckets(request.tokens, max_context);
    if (bucket < range.first || bucket > range.last) return std::nullopt;
    return PrefillGraphKey{request.tokens, bucket};
}

GraphPreparationPlan describe_graph_preparation(const EngineOptions& options,
                                                const BatchExecutionPlan& batches,
                                                const moe::Plan* plan) {
    GraphPreparationPlan out;
    out.batches = batches.spec();
    if (!options.use_cuda_graph) return out;
    out.enabled         = true;
    out.offload         = plan != nullptr;
    out.max_context     = options.max_context;
    out.max_concurrency = options.max_concurrency;
    out.draft_tokens    = options.speculative.draft_tokens;
    out.prefill_chunk      = options.prefill_chunk;
    out.kv_cache           = options.kv_cache;
    out.linear_state_dtype = options.linear_state_dtype;
    out.vision             = options.enable_vision;
    if (!plan) return out;
    for (const auto batch : batches.graph_rows())
        for (const auto& layer : plan->description().layers) {
            out.ordinary.push_back(
                plan->graph_plan(layer.bank, moe::decode_geometry(batches, batch, 1)));
            if (options.speculative.backend == SpeculativeBackend::Mtp ||
                options.speculative.backend == SpeculativeBackend::DFlash2)
                out.verify.push_back(plan->graph_plan(
                    layer.bank,
                    moe::decode_geometry(batches, batch, options.speculative.draft_tokens + 1)));
        }
    return out;
}

GraphCalibration calibrate_graphs(const execution::Parameters& parameters, DeviceContext& device,
                                  const EngineOptions& options,
                                  std::shared_ptr<const BatchExecutionPlan> batches,
                                  std::shared_ptr<const moe::Plan> moe) {
    GraphCalibration result;
    result.plan = describe_graph_preparation(options, *batches, moe.get());
    if (!options.use_cuda_graph) return result;
    StartupPhaseScope phase(options.startup_observer, StartupPhase::CudaGraphCalibration);
    const auto geometry = ple_table_geometry(parameters.model.ple_table());
    auto plan = plan_graph_probe(parameters.profile, geometry, options, batches, device, moe);
    auto probe    = std::make_unique<detail::RankProgramImpl>(parameters, std::move(plan), device);
    result.memory = begin_graph_calibration(
        device, [&](GraphPreparationMode mode) { return probe->initialize_graphs(mode); },
        [&] { probe->release_graphs(); });
    probe.reset();
    device.synchronize();
    plan = plan_graph_probe(parameters.profile, geometry, options, batches, device, moe,
                            GraphProbeBacking::StartupWorkingSet);
    probe = std::make_unique<detail::RankProgramImpl>(parameters, std::move(plan), device);
    complete_graph_calibration(
        result.memory, device,
        [&](GraphPreparationMode mode) { return probe->initialize_graphs(mode); },
        [&] { probe->release_graphs(); });
    probe.reset();
    device.synchronize();
    phase.complete();
    return result;
}

} // namespace ninfer::models::qwen4_exp
