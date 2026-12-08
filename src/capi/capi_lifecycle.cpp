#include "capi_internal.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

namespace {

class CapiExpertRouteObserver final : public ninfer::ExpertRouteObserver {
public:
    explicit CapiExpertRouteObserver(NinferExpertRouteCallbacks cb) : cb_(cb) {}

    void expert_route_started(const ninfer::ExpertRouteGeometry& geometry) override {
        if (!cb_.on_started) { return; }
        NinferExpertRouteGeometry out{};
        out.text_layers   = geometry.text_layers;
        out.has_mtp_layer = geometry.mtp_layer.has_value() ? 1u : 0u;
        out.mtp_layer     = geometry.mtp_layer.value_or(0u);
        out.experts       = geometry.experts;
        out.top_k         = geometry.top_k;
        cb_.on_started(&out, cb_.user_data);
    }

    void expert_route(const ninfer::ExpertRouteRecord& record) noexcept override {
        if (!cb_.on_record) { return; }
        try {
            cols_.resize(record.columns.size());
            for (size_t i = 0; i < record.columns.size(); ++i) {
                cols_[i].request_tag = record.columns[i].request_tag;
                cols_[i].position    = record.columns[i].position;
                cols_[i]._pad        = 0;
            }
            NinferExpertRouteRecord out{};
            out.kind         = static_cast<uint8_t>(record.kind);
            out.first_layer  = record.first_layer;
            out.layer_count  = record.layer_count;
            out.top_k        = record.top_k;
            out.columns      = cols_.empty() ? nullptr : cols_.data();
            out.column_count = cols_.size();
            out.experts      = record.experts.empty() ? nullptr : record.experts.data();
            out.expert_count = record.experts.size();
            cb_.on_record(&out, cb_.user_data);
        } catch (...) {
            // Observation callbacks must never throw on the Engine worker thread.
        }
    }

private:
    NinferExpertRouteCallbacks cb_;
    std::vector<NinferExpertRouteColumn> cols_;
};

ninfer::KvCacheStorage convert_kv_storage(uint8_t value) {
    switch (value) {
    case NINFER_KV_BF16:
        return ninfer::KvCacheStorage::BFloat16;
    case NINFER_KV_INT8:
        return ninfer::KvCacheStorage::Int8Group64;
    case NINFER_KV_FP8:
        return ninfer::KvCacheStorage::Fp8E4m3fnGroup128Ue8m0;
    case NINFER_KV_NVFP4:
        return ninfer::KvCacheStorage::Nvfp4Group16;
    case NINFER_KV_K8V4:
        return ninfer::KvCacheStorage::Fp8KeyNvfp4Value;
    default:
        throw std::invalid_argument("unknown NinferKvCacheStorage value");
    }
}

ninfer::SpeculativeBackend convert_spec_backend(uint8_t value) {
    switch (value) {
    case NINFER_SPEC_NONE:
        return ninfer::SpeculativeBackend::None;
    case NINFER_SPEC_MTP:
        return ninfer::SpeculativeBackend::Mtp;
    case NINFER_SPEC_DFLASH:
        return ninfer::SpeculativeBackend::DFlash;
    case NINFER_SPEC_DFLASH2:
        return ninfer::SpeculativeBackend::DFlash2;
    case NINFER_SPEC_DSPARK:
        return ninfer::SpeculativeBackend::DSpark;
    default:
        throw std::invalid_argument("unknown NinferSpeculativeBackend value");
    }
}

ninfer::PlePlacement convert_ple_placement(uint8_t value) {
    switch (value) {
    case NINFER_PLE_AUTO:
        return ninfer::PlePlacement::Auto;
    case NINFER_PLE_DEVICE:
        return ninfer::PlePlacement::Device;
    case NINFER_PLE_DISK:
        return ninfer::PlePlacement::Disk;
    case NINFER_PLE_HOST:
        return ninfer::PlePlacement::Host;
    default:
        throw std::invalid_argument("unknown NinferPlePlacement value");
    }
}

} // namespace

extern "C" {

NINFER_API void NINFER_CALL ninfer_engine_options_default(NinferEngineOptions* opts) {
    if (!opts) { return; }
    std::memset(opts, 0, sizeof(*opts));
    const ninfer::EngineOptions d{};
    opts->struct_size                  = static_cast<uint32_t>(sizeof(NinferEngineOptions));
    opts->purpose                      = NINFER_PURPOSE_GENERATION;
    opts->kv_cache                     = static_cast<uint8_t>(d.kv_cache);
    opts->swa_kv_cache                 = static_cast<uint8_t>(d.swa_kv_cache);
    opts->linear_state_dtype           = static_cast<uint8_t>(d.linear_state_dtype);
    opts->device                       = d.device;
    opts->max_context                  = d.max_context;
    opts->max_concurrency              = d.max_concurrency;
    opts->max_pending_requests         = d.max_pending_requests;
    opts->pending_timeout_ms           = d.pending_timeout_ms;
    opts->prefill_chunk                = d.prefill_chunk;
    opts->checkpoint_interval          = d.context_cache.checkpoint_interval;
    opts->moe_cpu_workers              = d.moe.cpu_workers;
    opts->media_preprocess_threads     = d.media_preprocess_threads;
    opts->yarn_factor                  = 0.0f;
    opts->context_capacity_mode        = NINFER_CTX_CAP_AUTOMATIC;
    opts->clamp_concurrency_to_pool    = d.clamp_concurrency_to_pool ? 1u : 0u;
    opts->enable_vision                = d.enable_vision ? 1u : 0u;
    opts->use_cuda_graph               = d.use_cuda_graph ? 1u : 0u;
    opts->context_cache_enabled        = d.context_cache.enabled ? 1u : 0u;
    opts->has_host_context_capacity    = 0u;
    opts->gpu_timing                   = d.observability.gpu_timing ? 1u : 0u;
    opts->enable_expert_route_observer = 0u;
    opts->ple_placement                = NINFER_PLE_AUTO;
    opts->memory_headroom_bytes        = d.memory_headroom_bytes;
    opts->desktop_reserve_bytes        = d.desktop_reserve_bytes;
    opts->grammar_cache_bytes          = d.grammar_cache_bytes;
    opts->media_cache_bytes            = d.media_cache_bytes;
    opts->media_live_bytes             = d.media_live_bytes;
    opts->vision_memory_budget_bytes   = d.vision_memory_budget_bytes;
    opts->speculative.backend          = NINFER_SPEC_NONE;
    opts->speculative.proposal_head    = NINFER_PROPOSAL_HEAD_FULL;
    opts->speculative.length_policy    = NINFER_SPEC_LEN_FIXED;
    opts->speculative.draft_tokens     = d.speculative.draft_tokens;
    opts->speculative.lookup_min_match = d.speculative.lookup_min_match;
}

NINFER_API int32_t NINFER_CALL ninfer_engine_create(const NinferEngineOptions* opts,
                                                    NinferEngine** out_engine, NinferError* err) {
    if (!opts || !out_engine) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT,
                                "opts and out_engine must not be null", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    *out_engine = nullptr;
    if (opts->struct_size != sizeof(NinferEngineOptions)) {
        ninfer::capi::set_error(err, NINFER_ERR_ABI_MISMATCH,
                                "NinferEngineOptions.struct_size mismatch", 400);
        return NINFER_ERR_ABI_MISMATCH;
    }
    NINFER_CAPI_TRY
    ninfer::EngineOptions eng{};
    eng.observability.gpu_timing = opts->gpu_timing != 0;
    eng.artifact_path            = ninfer::capi::to_utf8_path(opts->artifact_path);
    eng.chat_template_path       = ninfer::capi::to_utf8_path(opts->chat_template_path);
    eng.context_cost.preset_path = ninfer::capi::to_utf8_path(opts->context_cost_preset_path);
    eng.grammar_cache_bytes      = static_cast<size_t>(opts->grammar_cache_bytes);
    eng.purpose                  = opts->purpose == NINFER_PURPOSE_CAUSAL_SCORING
                                       ? ninfer::EnginePurpose::CausalScoring
                                       : ninfer::EnginePurpose::Generation;
    eng.device                   = opts->device;
    eng.max_context              = opts->max_context;
    if (opts->yarn_factor > 0.0f) { eng.yarn_factor = opts->yarn_factor; }
    eng.context_capacity = opts->context_capacity_mode == NINFER_CTX_CAP_EXPLICIT
                               ? ninfer::ContextCapacityPolicy::explicit_capacity(
                                     static_cast<size_t>(opts->context_capacity_bytes))
                               : ninfer::ContextCapacityPolicy::automatic();
    eng.memory_headroom_bytes      = static_cast<size_t>(opts->memory_headroom_bytes);
    eng.max_concurrency            = opts->max_concurrency;
    eng.clamp_concurrency_to_pool  = opts->clamp_concurrency_to_pool != 0;
    eng.desktop_reserve_bytes      = static_cast<size_t>(opts->desktop_reserve_bytes);
    eng.max_pending_requests       = opts->max_pending_requests;
    eng.pending_timeout_ms         = opts->pending_timeout_ms;
    eng.prefill_chunk              = opts->prefill_chunk;
    eng.moe.cpu_workers            = opts->moe_cpu_workers;
    eng.kv_cache                   = convert_kv_storage(opts->kv_cache);
    eng.swa_kv_cache               = convert_kv_storage(opts->swa_kv_cache);
    eng.linear_state_dtype         = opts->linear_state_dtype == NINFER_LINEAR_STATE_BF16
                                         ? ninfer::LinearStateDType::BFloat16
                                         : ninfer::LinearStateDType::Float32;
    eng.speculative.backend        = convert_spec_backend(opts->speculative.backend);
    eng.speculative.draft_tokens   = opts->speculative.draft_tokens;
    eng.speculative.proposal_head  = opts->speculative.proposal_head == NINFER_PROPOSAL_HEAD_OPTIMIZED
                                         ? ninfer::ProposalHead::Optimized
                                         : ninfer::ProposalHead::Full;
    eng.speculative.length_policy  = opts->speculative.length_policy == NINFER_SPEC_LEN_ADAPTIVE
                                         ? ninfer::SpeculativeLengthPolicy::Adaptive
                                         : ninfer::SpeculativeLengthPolicy::Fixed;
    eng.speculative.lookup_min_match = opts->speculative.lookup_min_match;
    eng.media_cache_bytes          = static_cast<size_t>(opts->media_cache_bytes);
    eng.media_live_bytes           = static_cast<size_t>(opts->media_live_bytes);
    eng.media_preprocess_threads   = opts->media_preprocess_threads;
    eng.enable_vision              = opts->enable_vision != 0;
    eng.vision_memory_budget_bytes = static_cast<size_t>(opts->vision_memory_budget_bytes);
    eng.use_cuda_graph             = opts->use_cuda_graph != 0;
    eng.context_cache.enabled      = opts->context_cache_enabled != 0;
    if (opts->has_host_context_capacity != 0) {
        eng.context_cache.host_capacity_bytes =
            static_cast<size_t>(opts->host_context_capacity_bytes);
    }
    eng.context_cache.checkpoint_interval = opts->checkpoint_interval;

    eng.ple_placement = convert_ple_placement(opts->ple_placement);

    if (const auto priority_sv = ninfer::capi::to_sv(opts->moe_expert_priority_json);
        !priority_sv.empty()) {
        const auto parsed = nlohmann::json::parse(priority_sv);
        eng.moe.expert_priority = parsed.get<std::vector<std::vector<std::uint32_t>>>();
    }
    if (const auto dep_sv = ninfer::capi::to_sv(opts->deployment_json); !dep_sv.empty()) {
        ninfer::capi::set_error(err, NINFER_ERR_UNSUPPORTED,
                                "multi-rank deployment_json is not enabled in single-GPU Phase 0",
                                501);
        return NINFER_ERR_UNSUPPORTED;
    }

    if (opts->on_startup) {
        const NinferStartupFn fn = opts->on_startup;
        void* ud                 = opts->startup_user_data;
        eng.startup_observer.callback = [fn, ud](const ninfer::StartupEvent& ev) {
            NinferStartupEvent c_ev{};
            c_ev.phase         = static_cast<uint8_t>(ev.phase);
            c_ev.status        = static_cast<uint8_t>(ev.status);
            c_ev.progress_unit = static_cast<uint8_t>(ev.progress_unit);
            c_ev.has_origin    = ev.origin.has_value() ? 1u : 0u;
            c_ev.origin_rank   = ev.origin ? ev.origin->rank : 0u;
            c_ev.origin_node   = ev.origin ? ev.origin->node : 0u;
            c_ev.attempt       = ev.attempt;
            c_ev.current       = ev.current;
            c_ev.total         = ev.total;
            c_ev.elapsed_ns    = ev.elapsed_ns;
            c_ev.invocation    = ev.invocation;
            fn(&c_ev, ud);
        };
    }
    if (opts->on_fatal_error) {
        const NinferFatalErrorFn fn = opts->on_fatal_error;
        void* ud                    = opts->fatal_user_data;
        eng.on_fatal_error          = [fn, ud](std::exception_ptr, const std::string& message) {
            fn(message.data(), message.size(), ud);
        };
    }

    auto wrapper = std::make_unique<NinferEngine>();
    if (opts->enable_expert_route_observer != 0 &&
        (opts->expert_route.on_started || opts->expert_route.on_record)) {
        wrapper->expert_observer  = std::make_shared<CapiExpertRouteObserver>(opts->expert_route);
        eng.expert_route_observer = wrapper->expert_observer;
    }
    wrapper->engine = std::make_unique<ninfer::Engine>(std::move(eng));
    *out_engine     = wrapper.release();
    return NINFER_OK;
    NINFER_CAPI_CATCH(err)
}

NINFER_API int32_t NINFER_CALL ninfer_engine_warmup(NinferEngine* engine, NinferError* err) {
    if (!engine || !engine->engine) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT, "engine must not be null", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    NINFER_CAPI_TRY
    auto tokens = engine->engine->tokenize_text(" ");
    if (tokens.empty()) { tokens.push_back(0); }
    auto prompt = engine->engine->prepare_tokens(std::move(tokens), /*allow_prefix_identity=*/false);
    ninfer::RequestOptions req{};
    req.execution.requested_output_tokens  = 1;
    req.execution.allow_prefix_reuse       = false;
    req.execution.allow_prefix_publication = false;
    req.execution.sampling.temperature     = 0.0f;
    (void)engine->engine->generate(std::move(prompt), std::move(req));
    return NINFER_OK;
    NINFER_CAPI_CATCH(err)
}

NINFER_API uint8_t NINFER_CALL ninfer_engine_is_available(const NinferEngine* engine) {
    if (!engine || !engine->engine) { return 0u; }
    try {
        return engine->engine->is_available() ? 1u : 0u;
    } catch (...) {
        return 0u;
    }
}

NINFER_API void NINFER_CALL ninfer_engine_request_stop(NinferEngine* engine) {
    if (engine && engine->engine) { engine->engine->request_stop(); }
}

NINFER_API void NINFER_CALL ninfer_engine_destroy(NinferEngine* engine) { delete engine; }

NINFER_API int32_t NINFER_CALL ninfer_runtime_reclaim_device_cache(int32_t device,
                                                                   NinferError* err) {
    cudaError_t rc = cudaSetDevice(device);
    if (rc != cudaSuccess) {
        ninfer::capi::set_error(err, NINFER_ERR_CUDA, cudaGetErrorString(rc), 500);
        return NINFER_ERR_CUDA;
    }
    rc = cudaDeviceSynchronize();
    if (rc != cudaSuccess) {
        ninfer::capi::set_error(err, NINFER_ERR_CUDA, cudaGetErrorString(rc), 500);
        return NINFER_ERR_CUDA;
    }
    cudaMemPool_t pool = nullptr;
    if (cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess && pool != nullptr) {
        (void)cudaMemPoolTrimTo(pool, 0);
    }
    return NINFER_OK;
}

NINFER_API int32_t NINFER_CALL ninfer_engine_quiesce(NinferEngine* engine,
                                                     NinferQuiesceWorkFn work_fn, void* user_data,
                                                     NinferQuiesceReport* out_report,
                                                     NinferError* err) {
    if (!engine || !engine->engine) {
        ninfer::capi::set_error(err, NINFER_ERR_INVALID_ARGUMENT, "engine must not be null", 400);
        return NINFER_ERR_INVALID_ARGUMENT;
    }
    NINFER_CAPI_TRY
    int32_t cb_status = NINFER_OK;
    const auto report = engine->engine->run_at_quiescence([&] {
        if (work_fn) { cb_status = work_fn(user_data, err); }
    });
    if (out_report) {
        out_report->drain_ns      = static_cast<uint64_t>(report.drain.count());
        out_report->work_ns       = static_cast<uint64_t>(report.work.count());
        out_report->requests_held = static_cast<uint64_t>(report.requests_held);
    }
    return cb_status;
    NINFER_CAPI_CATCH(err)
}

NINFER_API void NINFER_CALL ninfer_set_desktop_reserve_floor(uint64_t floor_bytes) {
    ninfer::set_runtime_desktop_reserve_floor(static_cast<size_t>(floor_bytes));
}

NINFER_API uint64_t NINFER_CALL ninfer_get_desktop_reserve_floor(void) {
    return static_cast<uint64_t>(ninfer::runtime_desktop_reserve_floor());
}

NINFER_API int32_t NINFER_CALL ninfer_device_memory_json(int32_t device,
                                                         NinferOwnedBuffer* out_json,
                                                         NinferError* err) {
    NINFER_CAPI_TRY
    const ninfer::DeviceMemorySnapshot mem = ninfer::query_device_memory(device);
    nlohmann::json procs                   = nlohmann::json::array();
    for (const auto& p : mem.compute_processes) {
        procs.push_back({{"pid", p.pid}, {"used_bytes", p.used_bytes}});
    }
    const nlohmann::json j = {
        {"index", device},
        {"name", mem.device_name},
        {"pci_bus_id", mem.pci_bus_id},
        {"total_bytes", mem.total_bytes},
        {"free_bytes", mem.free_bytes},
        {"used_bytes", mem.used_bytes},
        {"source", mem.is_nvml ? "nvml" : "cudaMemGetInfo"},
        {"warning", mem.warning},
        {"system_available_bytes", mem.system_available_bytes},
        {"shared_physical_memory", mem.shared_physical_memory},
        {"runtime_desktop_reserve_floor", ninfer::runtime_desktop_reserve_floor()},
        {"compute_processes", std::move(procs)},
    };
    return ninfer::capi::alloc_owned_text(j.dump(), out_json, err);
    NINFER_CAPI_CATCH(err)
}

} // extern "C"
