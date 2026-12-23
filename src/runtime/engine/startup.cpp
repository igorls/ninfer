#include "runtime/engine/startup.h"
#include "runtime/engine/startup.inl"
#if NINFER_ENABLE_GEMMA_EMBEDDING2
#    include "models/gemma_embedding2/definition.h"
#    include "models/gemma_embedding2/frontend.h"
#    include "models/gemma_embedding2/load.h"
#    include "models/gemma_embedding2/program.h"
#endif
#if NINFER_ENABLE_QWEN3_5
#    include "models/qwen3_5/startup.h"
#    include "models/qwen3_5/measurement.h"
#endif
#if NINFER_ENABLE_QWEN4_EXP
#    include "models/qwen4_exp/startup.h"
#endif
#include "models/muse_glimmer/startup.h"
#if NINFER_ENABLE_INKLING2
#    include "models/inkling2/startup.h"
#endif
#include "runtime/engine/prepared_startup.inl"
#if NINFER_ENABLE_DISTRIBUTED && NINFER_ENABLE_QWEN4_EXP
#    include "runtime/engine/distributed_startup.inl"
#    include "models/qwen4_exp/parallel/startup.h"
#endif

#include <atomic>
#include <stdexcept>

namespace ninfer::runtime {
namespace {
using Clock = std::chrono::steady_clock;

void validate_options(const EngineOptions& options) {
    if (options.artifact_path.empty()) {
        throw std::invalid_argument("Engine artifact_path must not be empty");
    }
    if (options.artifact_path.extension() != ".ninfer") {
        throw std::invalid_argument("NInfer accepts only .ninfer artifacts");
    }
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    if (options.max_concurrency == 0) {
        throw std::invalid_argument("Engine max_concurrency must be positive");
    }
    if (options.max_pending_requests == 0 || options.pending_timeout_ms == 0) {
        throw std::invalid_argument("Engine pending request capacity and timeout must be nonzero");
    }
    if (options.enable_vision && options.media_live_bytes == 0) {
        throw std::invalid_argument(
            "Engine media_live_bytes must be nonzero when Vision is enabled");
    }
    if (options.media_preprocess_threads > 64) {
        throw std::invalid_argument("Engine media_preprocess_threads must be in [0,64]");
    }
}

#if NINFER_ENABLE_GEMMA_EMBEDDING2
std::string format_artifact_id_hex(const artifact::ArtifactId& id) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(id.size() * 2U);
    for (const std::byte b : id) {
        const auto v = std::to_integer<unsigned>(b);
        out.push_back(kHex[(v >> 4U) & 0xFU]);
        out.push_back(kHex[v & 0xFU]);
    }
    return out;
}

ConstructedModel build_embedding_model(const artifact::Reader& reader, EngineOptions& options,
                                       Clock::time_point start) {
    if (options.purpose != EnginePurpose::Embedding) {
        throw std::invalid_argument(
            "GemmaEmbedding2 artifacts require EnginePurpose::Embedding");
    }
    if (options.yarn_factor) {
        throw std::invalid_argument("GemmaEmbedding2 does not support YaRN RoPE scaling");
    }
    if (options.deployment && options.deployment->ranks.size() > 1) {
        throw std::invalid_argument("GemmaEmbedding2 supports single-GPU execution only");
    }
    if (options.expert_route_observer != nullptr) {
        throw std::invalid_argument("GemmaEmbedding2 has no routed experts");
    }

    StartupPhaseScope plan_phase(options.startup_observer, StartupPhase::TargetPlan);
    const bool artifact_has_vision =
        reader.directory().components.contains(models::gemma_embedding2::spec::kVisionComponent);
    const bool load_vision = options.embedding.enable_vision.value_or(artifact_has_vision);
    if (load_vision && !artifact_has_vision) {
        throw std::invalid_argument(
            "GemmaEmbedding2 artifact does not contain a vision component (--vision requested)");
    }
    const bool artifact_has_audio =
        reader.directory().components.contains(models::gemma_embedding2::spec::kAudioComponent);
    const bool load_audio = options.embedding.enable_audio.value_or(artifact_has_audio);
    if (load_audio && !artifact_has_audio) {
        throw std::invalid_argument(
            "GemmaEmbedding2 artifact does not contain an audio component (--audio requested)");
    }
    options.enable_vision           = load_vision;
    options.embedding.enable_vision = load_vision;
    options.embedding.enable_audio  = load_audio;

    auto definition = models::gemma_embedding2::read_definition(
        reader, models::gemma_embedding2::DefinitionOptions{.load_vision = load_vision,
                                                            .load_audio  = load_audio});
    const auto& cfg = definition->config();
    const std::uint32_t min_ctx = std::max<std::uint32_t>(1U, cfg.min_wrapped_tokens());
    if (options.max_context < min_ctx || options.max_context > cfg.max_position_embeddings) {
        throw std::invalid_argument(
            "GemmaEmbedding2 max_context (" + std::to_string(options.max_context) +
            ") must be in [" + std::to_string(min_ctx) + ", " +
            std::to_string(cfg.max_position_embeddings) + "]");
    }

    auto load_plan =
        models::gemma_embedding2::resolve_load(reader, definition, Device::gpu(options.device));
    plan_phase.complete();

    std::unique_ptr<DeviceContext> device_owner;
    {
        StartupPhaseScope cuda_phase(options.startup_observer, StartupPhase::CudaInitialize);
        device_owner = std::make_unique<DeviceContext>(options.device);
        cuda_phase.complete();
    }

    const auto initial = device_memory_snapshot(device_owner->device());
    set_runtime_desktop_reserve_floor(0);
    if (initial.available_bytes() <= options.desktop_reserve_bytes) {
        throw std::invalid_argument("Device memory cannot leave the requested desktop reserve");
    }
    const auto limit = device_budget(initial.available_bytes() - options.desktop_reserve_bytes);
    StartupMemoryBudget budget(initial, limit, options.memory_headroom_bytes,
                               /*host_reservation=*/0);
    if (load_plan.device_bytes() > budget.planning_available(initial)) {
        throw std::invalid_argument(
            "Device budget cannot hold GemmaEmbedding2 model weights and execution resources");
    }

    auto frontend = [&] {
        StartupPhaseScope fe_phase(options.startup_observer, StartupPhase::FrontendInitialize);
        models::gemma_embedding2::Frontend result(definition, options.max_context);
        fe_phase.complete();
        return result;
    }();

    auto model_shard = models::gemma_embedding2::materialize_model(
        std::move(load_plan), *device_owner, &options.startup_observer);
    device_owner->synchronize();
    const auto available_after_weights =
        device_memory_snapshot(device_owner->device()).available_bytes();
    const auto weight_stats = model_shard->storage_stats();

    std::unique_ptr<models::gemma_embedding2::Program> program;
    {
        StartupPhaseScope prog_phase(options.startup_observer, StartupPhase::ProgramInitialize);
        const models::gemma_embedding2::ProgramOptions prog_opts{
            .max_batch_tokens = options.embedding.max_batch_tokens,
            .max_batch_seqs   = options.embedding.max_batch_seqs,
            .use_cuda_graph   = options.use_cuda_graph,
        };
        program = std::make_unique<models::gemma_embedding2::Program>(
            std::move(device_owner), std::move(model_shard), prog_opts, &options.startup_observer);
        prog_phase.complete();
    }

    const auto ready = device_memory_snapshot(program->device().device());
    if (!budget.fits(ready)) {
        throw std::invalid_argument(
            "Device budget cannot hold GemmaEmbedding2 weights, workspace, and CUDA Graphs");
    }
    set_runtime_desktop_reserve_floor(options.desktop_reserve_bytes);

    LoadSummary summary;
    const auto& def_stats          = definition->resource_stats();
    summary.architecture           = std::string(models::architecture_name(models::Architecture::GemmaEmbedding2));
    summary.model_name             = definition->info().name;
    summary.cuda_sync_mode         = program->device().sync_mode();
    summary.native_context         = definition->info().native_context;
    summary.position_capacity      = definition->info().position_capacity;
    summary.artifact_bytes_read    = def_stats.read_bytes + weight_stats.read_bytes;
    summary.upload_seconds         = weight_stats.upload_seconds;
    summary.host_to_device_bytes   = weight_stats.h2d_bytes;
    summary.max_rank_staging_bytes = weight_stats.peak_staging_bytes;
    summary.device_object_count    = weight_stats.device_object_count;
    summary.host_object_count      = weight_stats.host_object_count + def_stats.host_object_count;
    {
        std::set<std::string> formats;
        for (const auto& weight : definition->weight_data()) {
            for (const auto& part : weight.view.parts) {
                formats.emplace(artifact::format_name(part.parent->geometry.format));
            }
        }
        summary.weight_formats.assign(formats.begin(), formats.end());
    }
    summary.load_seconds =
        std::chrono::duration<double>(Clock::now() - start).count();

    RankDescriptor rank_desc{};
    rank_desc.rank                   = 0;
    rank_desc.node                   = 0;
    rank_desc.device                 = options.device;
    rank_desc.hardware               = program->device().properties().name;
    rank_desc.shared_physical_memory = ready.shared_physical_memory;

    const std::size_t owned_device_bytes =
        program->device_weight_bytes() + program->workspace_device_bytes();
    std::vector<RankMemoryBudget> rank_budgets;
    rank_budgets.push_back(RankMemoryBudget{
        .limit_bytes                       = budget.limit(),
        .runtime_reservation_bytes         = program->workspace_device_bytes(),
        .minimum_runtime_reservation_bytes = program->workspace_device_bytes(),
        .context_capacity_bytes            = 0,
        .minimum_context_capacity_bytes    = 0,
        .context_control_budget_bytes      = 0,
        .available_after_weights_bytes     = available_after_weights,
        .available_after_startup_bytes     = ready.available_bytes(),
        .headroom_bytes                    = budget.headroom(),
        .host_reservation_bytes            = 0,
        .planned_slack_bytes               = 0,
        .retained_bytes                    = budget.retained(ready, owned_device_bytes),
        .graphs                            = program->graph_memory_observation(),
        .desktop_reserve_bytes             = options.desktop_reserve_bytes,
        .requested_concurrency             = 1,
        .effective_concurrency             = 1,
    });

    auto artifact_hex = format_artifact_id_hex(definition->artifact_id());
    auto instance =
        std::make_unique<EmbeddingInstance<models::gemma_embedding2::RuntimeTypes>>(
            std::move(definition), std::move(frontend), std::move(program), std::move(rank_desc),
            std::move(rank_budgets), std::move(artifact_hex));
    return {std::move(instance), std::move(summary), {}};
}
#endif

} // namespace

EngineOptions normalize_engine_options(EngineOptions options) {
    switch (options.purpose) {
    case EnginePurpose::Generation:
        break;
    case EnginePurpose::CausalScoring:
        options.max_concurrency      = 1;
        options.max_pending_requests = 1;
        options.speculative          = {};
        options.enable_vision        = false;
        options.use_cuda_graph       = false;
        options.context_cache = ContextCacheOptions{.enabled = false, .host_capacity_bytes = 0};
        break;
    case EnginePurpose::Embedding:
        options.max_concurrency = 1;
        options.speculative     = {};
        if (options.enable_vision && !options.embedding.enable_vision) {
            options.embedding.enable_vision = true;
        }
        options.context_cache   = ContextCacheOptions{.enabled = false, .host_capacity_bytes = 0};
        if (options.embedding.max_batch_tokens == 0) {
            throw std::invalid_argument("Engine embedding.max_batch_tokens must be positive");
        }
        if (options.embedding.max_batch_seqs == 0) {
            throw std::invalid_argument("Engine embedding.max_batch_seqs must be positive");
        }
        break;
    default:
        throw std::invalid_argument("Engine purpose is invalid");
    }
    if (options.max_concurrency == 0) {
        throw std::invalid_argument("Engine max_concurrency must be positive");
    }

    if (!options.context_cache.checkpoint_interval)
        throw std::invalid_argument("checkpoint interval must be positive");
    if (!decode_graphs_supported()) { options.use_cuda_graph = false; }
    return options;
}

SessionEpoch next_session_epoch() noexcept {
    static std::atomic<std::uint64_t> next{0};
    return {next.fetch_add(1, std::memory_order_relaxed) + 1};
}

ConstructedModel construct_model(EngineOptions& options) {
    validate_options(options);
    if (options.deployment) {
        validate_deployment(*options.deployment);
        if (options.deployment->ranks.size() == 1)
            options.device = options.deployment->ranks.front().device;
    }
    const auto start = Clock::now();
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    artifact::Reader reader(options.artifact_path);
    inspect.complete();
    const auto arch = models::resolve_architecture(reader.directory());
    if (options.max_concurrency > kMaximumConcurrency ||
        (options.max_concurrency > kStandardMaximumConcurrency &&
         arch != models::Architecture::Qwen3_5 && arch != models::Architecture::Qwen4Exp)) {
        throw std::invalid_argument("max_concurrency exceeds the architecture's resident limit");
    }
    if (arch == models::Architecture::GemmaEmbedding2) {
#if NINFER_ENABLE_GEMMA_EMBEDDING2
        return build_embedding_model(reader, options, start);
#else
        throw std::invalid_argument(
            "GemmaEmbedding2 is disabled in this build (NINFER_ENABLE_GEMMA_EMBEDDING2=OFF)");
#endif
    }
    if (options.purpose == EnginePurpose::Embedding) {
        throw std::invalid_argument(
            "EnginePurpose::Embedding requires an embedding model architecture");
    }
    switch (arch) {
    case models::Architecture::GemmaEmbedding2:
#if NINFER_ENABLE_GEMMA_EMBEDDING2
        return build_embedding_model(reader, options, start);
#else
        throw std::invalid_argument(
            "GemmaEmbedding2 is disabled in this build (NINFER_ENABLE_GEMMA_EMBEDDING2=OFF)");
#endif
    case models::Architecture::MuseGlimmer: {
        auto built =
            detail::build_prepared_local_model<models::muse_glimmer::Startup>(reader, options, start);
        return {std::move(built.instance), std::move(built.load), std::move(built.context_cost)};
    }
    case models::Architecture::Inkling2: {
#if NINFER_ENABLE_INKLING2
        auto built =
            detail::build_prepared_local_model<models::inkling2::Startup>(reader, options, start);
        return {std::move(built.instance), std::move(built.load), std::move(built.context_cost)};
#else
        throw std::invalid_argument(
            "Inkling2ForCausalLM is disabled in this build (NINFER_ENABLE_INKLING2=OFF)");
#endif
    }
    case models::Architecture::Qwen4Exp: {
#if NINFER_ENABLE_QWEN4_EXP
#    if NINFER_ENABLE_DISTRIBUTED
        if (options.deployment && options.deployment->ranks.size() > 1) {
            auto built = detail::build_distributed_model<models::qwen4_exp::ParallelStartup>(
                reader, options, start);
            return {std::move(built.instance), std::move(built.load),
                    std::move(built.context_cost)};
        }
#    endif
        auto built = detail::build_local_model<models::qwen4_exp::Startup>(reader, options, start);
        return {std::move(built.instance), std::move(built.load), std::move(built.context_cost)};
#else
        throw std::invalid_argument(
            "Qwen4Exp architecture is disabled in this build (NINFER_ENABLE_QWEN4_EXP=OFF)");
#endif
    }
    case models::Architecture::Qwen3_5:
    case models::Architecture::Qwen3_5Moe: {
#if NINFER_ENABLE_QWEN3_5
        auto built = detail::build_local_model<models::qwen3_5::Startup>(reader, options, start);
        return {std::move(built.instance), std::move(built.load), std::move(built.context_cost)};
#else
        throw std::invalid_argument(
            "Qwen3_5 architecture is disabled in this build (NINFER_ENABLE_QWEN3_5=OFF)");
#endif
    }
    }
    throw std::logic_error("architecture has no Engine construction route");
}

} // namespace ninfer::runtime
