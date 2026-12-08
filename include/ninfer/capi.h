#ifndef NINFER_CAPI_H
#define NINFER_CAPI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Export / Visibility & ABI Versioning
 * ========================================================================== */
#if defined(_WIN32)
#  if defined(NINFER_CAPI_EXPORTS)
#    define NINFER_API __declspec(dllexport)
#  elif defined(NINFER_CAPI_STATIC)
#    define NINFER_API
#  else
#    define NINFER_API __declspec(dllimport)
#  endif
#  define NINFER_CALL __cdecl
#else
#  if defined(NINFER_CAPI_EXPORTS)
#    define NINFER_API __attribute__((visibility("default")))
#  else
#    define NINFER_API
#  endif
#  define NINFER_CALL
#endif

#define NINFER_CAPI_ABI_MAJOR 1u
#define NINFER_CAPI_ABI_MINOR 0u
#define NINFER_CAPI_ABI_PATCH 0u
#define NINFER_CAPI_ABI_VERSION \
    ((NINFER_CAPI_ABI_MAJOR << 16u) | (NINFER_CAPI_ABI_MINOR << 8u) | NINFER_CAPI_ABI_PATCH)

/* Tri-state helper for optional booleans in ABI structs */
#define NINFER_OPT_UNSET ((uint8_t)0xFFu)
#define NINFER_OPT_FALSE ((uint8_t)0u)
#define NINFER_OPT_TRUE  ((uint8_t)1u)

/* Special layer tap IDs matching include/ninfer/types.h */
#define NINFER_HIDDEN_TAP_FINAL_NORM ((int32_t)-1)
#define NINFER_HIDDEN_TAP_EMBEDDING  ((int32_t)-2)
#define NINFER_MAX_HIDDEN_TAP_LAYERS 8u
#define NINFER_MAX_TOP_LOGPROBS      20u
#define NINFER_MAX_LOGPROB_CANDS     1024u
#define NINFER_MAX_PROMPT_READOUTS   256u
#define NINFER_MAX_CAUSAL_REF_TOKENS 32u

typedef int32_t NinferTokenId;

/* ============================================================================
 * Opaque Handles
 * ========================================================================== */
typedef struct NinferEngine           NinferEngine;
typedef struct NinferPrompt           NinferPrompt;
typedef struct NinferRequest          NinferRequest;
typedef struct NinferCancelToken      NinferCancelToken;
typedef struct NinferGenerationResult NinferGenerationResult;
typedef struct NinferCausalScores     NinferCausalScores;
typedef struct NinferCandidateScores  NinferCandidateScores;

/* ============================================================================
 * Byte / UTF-8 String Slices (Non-Owning Input & DLL-Owned Output)
 * ========================================================================== */
typedef struct NinferBytesView {
    const uint8_t* ptr;
    size_t         len;
} NinferBytesView;

typedef struct NinferStrView {
    const char* ptr;  /* UTF-8; need not be NUL-terminated unless len == SIZE_MAX */
    size_t      len;
} NinferStrView;

/* DLL-allocated buffer; caller MUST release via ninfer_buffer_free(&buf). */
typedef struct NinferOwnedBuffer {
    uint8_t* ptr;
    size_t   len;     /* NUL-terminated when representing JSON/UTF-8 text (excl. len) */
} NinferOwnedBuffer;

/* ============================================================================
 * Status Codes & Structured Error Payload
 * ========================================================================== */
typedef enum NinferStatus {
    NINFER_OK                    = 0,
    NINFER_ERR_INVALID_ARGUMENT  = 1,
    NINFER_ERR_ABI_MISMATCH      = 2,
    NINFER_ERR_REQUEST           = 3,  /* Check NinferError.request_kind */
    NINFER_ERR_OUT_OF_MEMORY     = 4,
    NINFER_ERR_DESKTOP_RESERVE   = 5,  /* DeviceReserveBreach */
    NINFER_ERR_CUDA              = 6,
    NINFER_ERR_IO                = 7,
    NINFER_ERR_BUFFER_TOO_SMALL  = 8,  /* Retry with reported required_count */
    NINFER_ERR_UNAVAILABLE       = 9,
    NINFER_ERR_CANCELLED         = 10,
    NINFER_ERR_INTERNAL          = 11,
    NINFER_ERR_UNSUPPORTED       = 12, /* Feature/hook not yet enabled in this Engine build */
} NinferStatus;

/* 1:1 with ninfer::RequestErrorKind (include/ninfer/types.h:751-772) */
typedef enum NinferRequestErrorKind {
    NINFER_REQ_ERR_NONE                                = 0,
    NINFER_REQ_ERR_CONFLICTING_PROMPT_OPTIONS          = 1,
    NINFER_REQ_ERR_UNSUPPORTED_PROMPT_CONTINUATION     = 2,
    NINFER_REQ_ERR_UNSUPPORTED_OUTPUT_COMBINATION      = 3,
    NINFER_REQ_ERR_INVALID_TOOL_CONSTRAINT             = 4,
    NINFER_REQ_ERR_INVALID_TOOL_OUTPUT                 = 5,
    NINFER_REQ_ERR_INVALID_GRAMMAR                     = 6,
    NINFER_REQ_ERR_INVALID_CHOICE                      = 7,
    NINFER_REQ_ERR_INVALID_REGEX                       = 8,
    NINFER_REQ_ERR_INVALID_JSON_SCHEMA                 = 9,
    NINFER_REQ_ERR_UNSUPPORTED_JSON_SCHEMA             = 10,
    NINFER_REQ_ERR_UNSATISFIABLE_JSON_SCHEMA           = 11,
    NINFER_REQ_ERR_CONSTRAINT_DEAD_END                 = 12,
    NINFER_REQ_ERR_CONTEXT_LENGTH_EXCEEDED             = 13,
    NINFER_REQ_ERR_THINKING_BUDGET_CAPACITY_INSUFF     = 14,
    NINFER_REQ_ERR_MEDIA_BUDGET_EXCEEDED               = 15,
    NINFER_REQ_ERR_INVALID_MEDIA                       = 16,
    NINFER_REQ_ERR_OVERLOADED                          = 17,
    NINFER_REQ_ERR_QUEUE_TIMEOUT                       = 18,
    NINFER_REQ_ERR_CANCELLED                           = 19,
    NINFER_REQ_ERR_UNAVAILABLE                         = 20,
} NinferRequestErrorKind;

typedef enum NinferErrorSource {
    NINFER_ERR_SRC_OUTPUT_CONSTRAINT = 0,
    NINFER_ERR_SRC_TOOLS             = 1,
} NinferErrorSource;

/* Zero-initialize before passing to any C API call; release via ninfer_error_clear(). */
typedef struct NinferError {
    int32_t  status;         /* NinferStatus */
    uint32_t request_kind;   /* NinferRequestErrorKind (valid if status == NINFER_ERR_REQUEST) */
    uint32_t source;         /* NinferErrorSource */
    uint32_t http_status;    /* Suggested HTTP status (e.g. 400, 429, 503, 504, 500) */
    char*    message;        /* DLL-owned UTF-8 NUL-terminated string, or NULL */
    char*    pointer;        /* DLL-owned JSON pointer for schema/tool errors, or NULL */
} NinferError;

/* ============================================================================
 * Enumerations (Fixed-Width Constants Matching include/ninfer/*.h)
 * ========================================================================== */
typedef enum NinferEnginePurpose {
    NINFER_PURPOSE_GENERATION     = 0,
    NINFER_PURPOSE_CAUSAL_SCORING = 1,
} NinferEnginePurpose;

typedef enum NinferContextCapacityMode {
    NINFER_CTX_CAP_AUTOMATIC = 0,
    NINFER_CTX_CAP_EXPLICIT  = 1,
} NinferContextCapacityMode;

typedef enum NinferKvCacheStorage {
    NINFER_KV_BF16  = 0,
    NINFER_KV_INT8  = 1,
    NINFER_KV_FP8   = 2,
    NINFER_KV_NVFP4 = 3,
    NINFER_KV_K8V4  = 4,
} NinferKvCacheStorage;

typedef enum NinferLinearStateDType {
    NINFER_LINEAR_STATE_FP32 = 0,
    NINFER_LINEAR_STATE_BF16 = 1,
} NinferLinearStateDType;

typedef enum NinferSpeculativeBackend {
    NINFER_SPEC_NONE    = 0,
    NINFER_SPEC_MTP     = 1,
    NINFER_SPEC_DFLASH  = 2,
    NINFER_SPEC_DFLASH2 = 3,
    NINFER_SPEC_DSPARK  = 4,
} NinferSpeculativeBackend;

typedef enum NinferProposalHead {
    NINFER_PROPOSAL_HEAD_FULL      = 0,
    NINFER_PROPOSAL_HEAD_OPTIMIZED = 1,
} NinferProposalHead;

typedef enum NinferSpeculativeLengthPolicy {
    NINFER_SPEC_LEN_ADAPTIVE = 0,
    NINFER_SPEC_LEN_FIXED    = 1, /* Fork default */
} NinferSpeculativeLengthPolicy;

typedef enum NinferPlePlacement {
    NINFER_PLE_AUTO   = 0, /* Device when VRAM fits; else Host RAM when RAM fits; else Disk */
    NINFER_PLE_DEVICE = 1, /* Force resident GPU PLE (fails startup if VRAM insufficient) */
    NINFER_PLE_DISK   = 2, /* Force host disk/LRU PLE */
    NINFER_PLE_HOST   = 3, /* Force resident Host RAM PLE (fails startup if RAM insufficient) */
} NinferPlePlacement;

typedef enum NinferChatRole {
    NINFER_ROLE_SYSTEM    = 0,
    NINFER_ROLE_DEVELOPER = 1,
    NINFER_ROLE_USER      = 2,
    NINFER_ROLE_ASSISTANT = 3,
    NINFER_ROLE_TOOL      = 4,
} NinferChatRole;

typedef enum NinferMediaKind {
    NINFER_MEDIA_IMAGE = 0,
    NINFER_MEDIA_VIDEO = 1,
} NinferMediaKind;

typedef enum NinferImageResizePolicy {
    NINFER_IMG_DOWNSIZE         = 0,
    NINFER_IMG_REJECT_OVERSIZED = 1,
} NinferImageResizePolicy;

typedef enum NinferReasoningEffort {
    NINFER_EFFORT_NONE    = 0,
    NINFER_EFFORT_MINIMAL = 1,
    NINFER_EFFORT_LOW     = 2,
    NINFER_EFFORT_MEDIUM  = 3,
    NINFER_EFFORT_HIGH    = 4,
    NINFER_EFFORT_XHIGH   = 5,
    NINFER_EFFORT_MAX     = 6,
    NINFER_EFFORT_UNSET   = 0xFF,
} NinferReasoningEffort;

typedef enum NinferPromptContinuationMode {
    NINFER_CONT_NEW_ASSISTANT_TURN       = 0,
    NINFER_CONT_CONTINUE_FINAL_ASSISTANT = 1,
} NinferPromptContinuationMode;

typedef enum NinferOutputConstraintKind {
    NINFER_CONSTRAINT_NONE        = 0,
    NINFER_CONSTRAINT_GRAMMAR     = 1,
    NINFER_CONSTRAINT_JSON_OBJECT = 2,
    NINFER_CONSTRAINT_JSON_SCHEMA = 3,
    NINFER_CONSTRAINT_CHOICE      = 4,
    NINFER_CONSTRAINT_REGEX       = 5,
} NinferOutputConstraintKind;

typedef enum NinferToolChoiceMode {
    NINFER_TOOL_CHOICE_AUTO     = 0,
    NINFER_TOOL_CHOICE_NONE     = 1,
    NINFER_TOOL_CHOICE_REQUIRED = 2,
} NinferToolChoiceMode;

typedef enum NinferToolConstraintMode {
    NINFER_TOOL_CONSTRAINT_AUTOMATIC = 0,
    NINFER_TOOL_CONSTRAINT_BASIC     = 1,
} NinferToolConstraintMode;

typedef enum NinferOutputChannel {
    NINFER_CHANNEL_CONTENT   = 0,
    NINFER_CHANNEL_REASONING = 1,
} NinferOutputChannel;

typedef enum NinferFinishReason {
    NINFER_FINISH_NONE             = 0,
    NINFER_FINISH_OUTPUT_LIMIT     = 1,
    NINFER_FINISH_CONTEXT_CAPACITY = 2,
    NINFER_FINISH_STOP_TOKEN       = 3,
    NINFER_FINISH_STOP_STRING      = 4,
    NINFER_FINISH_CANCELLED        = 5,
} NinferFinishReason;

typedef enum NinferToolCallStatus {
    NINFER_TOOL_STATUS_IN_PROGRESS = 0,
    NINFER_TOOL_STATUS_COMPLETE    = 1,
    NINFER_TOOL_STATUS_INCOMPLETE  = 2,
} NinferToolCallStatus;

typedef enum NinferOutputConsumerMode {
    NINFER_CONSUMER_AGGREGATE = 0,
    NINFER_CONSUMER_STREAMING = 1,
} NinferOutputConsumerMode;

typedef enum NinferStreamEventKind {
    NINFER_EVENT_CONTENT_DELTA    = 0,
    NINFER_EVENT_REASONING_DELTA  = 1,
    NINFER_EVENT_TOOL_CALL_START  = 2,
    NINFER_EVENT_TOOL_ARGS_DELTA  = 3,
    NINFER_EVENT_TOOL_CALL_END    = 4,
    NINFER_EVENT_TOKEN_IDS        = 5, /* Unconstrained output_raw == 1 only */
} NinferStreamEventKind;

/* ============================================================================
 * Core Lifecycle, ABI Introspection & Memory Utilities
 * ========================================================================== */
NINFER_API uint32_t NINFER_CALL ninfer_capi_abi_version(void);
NINFER_API void     NINFER_CALL ninfer_error_clear(NinferError* err);
NINFER_API void     NINFER_CALL ninfer_buffer_free(NinferOwnedBuffer* buf);

NINFER_API int32_t  NINFER_CALL ninfer_pinned_alloc(size_t bytes, void** out_ptr, NinferError* err);
NINFER_API void     NINFER_CALL ninfer_pinned_free(void* ptr);

NINFER_API NinferCancelToken* NINFER_CALL ninfer_cancel_token_create(void);
NINFER_API void               NINFER_CALL ninfer_cancel_token_cancel(NinferCancelToken* tok);
NINFER_API uint8_t            NINFER_CALL ninfer_cancel_token_is_cancelled(const NinferCancelToken* tok);
NINFER_API void               NINFER_CALL ninfer_cancel_token_destroy(NinferCancelToken* tok);

/* ============================================================================
 * Engine Startup Options & Observability Callbacks
 * ========================================================================== */
typedef struct NinferStartupEvent {
    uint8_t  phase;
    uint8_t  status;
    uint8_t  progress_unit;
    uint8_t  has_origin;
    uint32_t origin_rank;
    uint32_t origin_node;
    uint32_t attempt;
    uint64_t current;
    uint64_t total;
    uint64_t elapsed_ns;
    uint64_t invocation;
} NinferStartupEvent;

typedef void (NINFER_CALL *NinferStartupFn)(const NinferStartupEvent* event, void* user_data);
typedef void (NINFER_CALL *NinferFatalErrorFn)(const char* message, size_t len, void* user_data);

typedef struct NinferExpertRouteGeometry {
    uint16_t text_layers;
    uint16_t mtp_layer;
    uint16_t experts;
    uint16_t top_k;
    uint8_t  has_mtp_layer;
    uint8_t  _pad[7];
} NinferExpertRouteGeometry;

typedef struct NinferExpertRouteColumn {
    uint64_t request_tag;
    uint32_t position;
    uint32_t _pad;
} NinferExpertRouteColumn;

typedef struct NinferExpertRouteRecord {
    uint8_t                        kind;
    uint8_t                        _pad;
    uint16_t                       first_layer;
    uint16_t                       layer_count;
    uint16_t                       top_k;
    const NinferExpertRouteColumn* columns;
    size_t                         column_count;
    const uint16_t*                experts;
    size_t                         expert_count;
} NinferExpertRouteRecord;

typedef struct NinferExpertRouteCallbacks {
    void (NINFER_CALL *on_started)(const NinferExpertRouteGeometry* geom, void* user_data);
    void (NINFER_CALL *on_record)(const NinferExpertRouteRecord* rec, void* user_data);
    void* user_data;
} NinferExpertRouteCallbacks;

typedef struct NinferSpeculativeOptions {
    uint8_t  backend;
    uint8_t  proposal_head;
    uint8_t  length_policy;
    uint8_t  _pad;
    uint32_t draft_tokens;
    uint32_t lookup_min_match;
    uint32_t _pad2;
} NinferSpeculativeOptions;

typedef struct NinferEngineOptions {
    uint32_t                   struct_size;
    uint8_t                    purpose;
    uint8_t                    kv_cache;
    uint8_t                    swa_kv_cache;
    uint8_t                    linear_state_dtype;
    int32_t                    device;
    uint32_t                   max_context;
    uint32_t                   max_concurrency;
    uint32_t                   max_pending_requests;
    uint32_t                   pending_timeout_ms;
    uint32_t                   prefill_chunk;
    uint32_t                   checkpoint_interval;
    uint32_t                   moe_cpu_workers;
    uint32_t                   media_preprocess_threads;
    float                      yarn_factor;
    uint8_t                    context_capacity_mode;
    uint8_t                    clamp_concurrency_to_pool;
    uint8_t                    enable_vision;
    uint8_t                    use_cuda_graph;
    uint8_t                    context_cache_enabled;
    uint8_t                    has_host_context_capacity;
    uint8_t                    gpu_timing;
    uint8_t                    enable_expert_route_observer;
    uint8_t                    ple_placement;
    uint8_t                    _pad_opts[7];
    uint64_t                   context_capacity_bytes;
    uint64_t                   host_context_capacity_bytes;
    uint64_t                   memory_headroom_bytes;
    uint64_t                   desktop_reserve_bytes;
    uint64_t                   grammar_cache_bytes;
    uint64_t                   media_cache_bytes;
    uint64_t                   media_live_bytes;
    uint64_t                   vision_memory_budget_bytes;
    NinferStrView              artifact_path;
    NinferStrView              chat_template_path;
    NinferStrView              context_cost_preset_path;
    NinferStrView              deployment_json;
    NinferStrView              moe_expert_priority_json;
    NinferSpeculativeOptions   speculative;
    NinferStartupFn            on_startup;
    void*                      startup_user_data;
    NinferFatalErrorFn         on_fatal_error;
    void*                      fatal_user_data;
    NinferExpertRouteCallbacks expert_route;
} NinferEngineOptions;

NINFER_API void NINFER_CALL ninfer_engine_options_default(NinferEngineOptions* opts);

/* ============================================================================
 * Engine Lifecycle & Idle Unload / Reload Hooks
 * ========================================================================== */
NINFER_API int32_t NINFER_CALL ninfer_engine_create(
    const NinferEngineOptions* opts,
    NinferEngine**             out_engine,
    NinferError*               err);

NINFER_API int32_t NINFER_CALL ninfer_engine_warmup(NinferEngine* engine, NinferError* err);
NINFER_API uint8_t NINFER_CALL ninfer_engine_is_available(const NinferEngine* engine);
NINFER_API void    NINFER_CALL ninfer_engine_request_stop(NinferEngine* engine);
NINFER_API void    NINFER_CALL ninfer_engine_destroy(NinferEngine* engine);

NINFER_API int32_t NINFER_CALL ninfer_runtime_reclaim_device_cache(
    int32_t      device,
    NinferError* err);

typedef struct NinferQuiesceReport {
    uint64_t drain_ns;
    uint64_t work_ns;
    uint64_t requests_held;
} NinferQuiesceReport;

typedef int32_t (NINFER_CALL *NinferQuiesceWorkFn)(void* user_data, NinferError* err);

NINFER_API int32_t NINFER_CALL ninfer_engine_quiesce(
    NinferEngine*        engine,
    NinferQuiesceWorkFn  work_fn,
    void*                user_data,
    NinferQuiesceReport* out_report,
    NinferError*         err);

NINFER_API void     NINFER_CALL ninfer_set_desktop_reserve_floor(uint64_t floor_bytes);
NINFER_API uint64_t NINFER_CALL ninfer_get_desktop_reserve_floor(void);
NINFER_API int32_t  NINFER_CALL ninfer_device_memory_json(
    int32_t            device,
    NinferOwnedBuffer* out_json,
    NinferError*       err);

/* ============================================================================
 * Model Metadata, Tokenizer & Capabilities
 * ========================================================================== */
typedef struct NinferSamplingPreset {
    float    temperature;
    int32_t  top_k;
    float    top_p;
    float    min_p;
    float    presence_penalty;
    float    frequency_penalty;
    float    repetition_penalty;
    uint32_t _pad;
} NinferSamplingPreset;

typedef struct NinferModelSamplingDefaults {
    NinferSamplingPreset thinking;
    NinferSamplingPreset non_thinking;
} NinferModelSamplingDefaults;

typedef struct NinferPromptCapabilities {
    uint32_t supported_efforts_mask;
    uint8_t  default_effort;
    uint8_t  _pad[3];
} NinferPromptCapabilities;

NINFER_API uint32_t NINFER_CALL ninfer_engine_vocab_size(const NinferEngine* engine);
NINFER_API uint32_t NINFER_CALL ninfer_engine_hidden_size(const NinferEngine* engine);
NINFER_API uint32_t NINFER_CALL ninfer_engine_num_layers(const NinferEngine* engine);

NINFER_API int32_t  NINFER_CALL ninfer_engine_sampling_defaults(
    const NinferEngine*          engine,
    NinferModelSamplingDefaults* out_defaults,
    NinferError*                 err);

NINFER_API int32_t  NINFER_CALL ninfer_engine_prompt_capabilities(
    const NinferEngine*       engine,
    NinferPromptCapabilities* out_caps,
    NinferError*              err);

NINFER_API int32_t  NINFER_CALL ninfer_engine_chat_template_source(
    const NinferEngine* engine,
    NinferOwnedBuffer*  out_utf8,
    NinferError*        err);

NINFER_API int32_t  NINFER_CALL ninfer_engine_description_json(
    const NinferEngine* engine,
    NinferOwnedBuffer*  out_json,
    NinferError*        err);

NINFER_API int32_t  NINFER_CALL ninfer_engine_startup_report_json(
    const NinferEngine* engine,
    NinferOwnedBuffer*  out_json,
    NinferError*        err);

NINFER_API int32_t  NINFER_CALL ninfer_engine_options_json(
    const NinferEngine* engine,
    NinferOwnedBuffer*  out_json,
    NinferError*        err);

NINFER_API int32_t  NINFER_CALL ninfer_engine_tokenize_text(
    const NinferEngine* engine,
    NinferStrView       text,
    uint8_t             allow_special,
    NinferTokenId*      out_tokens,
    size_t              out_capacity,
    size_t*             out_count,
    NinferError*        err);

NINFER_API int32_t  NINFER_CALL ninfer_engine_token_bytes(
    const NinferEngine* engine,
    NinferTokenId       token_id,
    uint8_t*            out_buf,
    size_t              out_capacity,
    size_t*             out_len,
    NinferError*        err);

/* ============================================================================
 * Prompt Preparation (Chat, Raw Tokens, and Multimodal Token Segments)
 * ========================================================================== */
typedef struct NinferMediaPart {
    uint8_t         kind;
    uint8_t         image_resize_policy;
    uint8_t         _pad[6];
    NinferBytesView bytes;
    NinferStrView   media_type;
    NinferStrView   source_name;
} NinferMediaPart;

typedef struct NinferMessagePart {
    uint8_t         kind;
    uint8_t         _pad[7];
    NinferStrView   text;
    NinferMediaPart media;
} NinferMessagePart;

typedef struct NinferToolCallInput {
    NinferStrView id;
    NinferStrView name;
    NinferStrView arguments_json;
} NinferToolCallInput;

typedef struct NinferChatMessage {
    uint8_t                    role;
    uint8_t                    tool_result_is_error;
    uint8_t                    _pad[6];
    const NinferMessagePart*   parts;
    size_t                     part_count;
    NinferStrView              reasoning_content;
    const NinferToolCallInput* tool_calls;
    size_t                     tool_call_count;
    NinferStrView              tool_call_id;
} NinferChatMessage;

typedef struct NinferPromptCacheMarker {
    uint32_t after_message_count;
    uint8_t  kind;
    uint8_t  evidence;
    uint8_t  location;
    uint8_t  _pad;
    uint32_t leading_instruction_bytes;
    uint32_t after_tool_count;
    uint32_t after_message_part_count;
    uint32_t after_tool_call_count;
    uint32_t reasoning_bytes;
} NinferPromptCacheMarker;

typedef struct NinferContextCacheHints {
    NinferStrView                  session_key;
    const NinferPromptCacheMarker* markers;
    size_t                         marker_count;
    uint8_t                        allow_engine_automatic_shared_prefixes;
    uint8_t                        update_session_index;
    uint8_t                        _pad[6];
} NinferContextCacheHints;

typedef struct NinferPromptOptions {
    uint32_t             struct_size;
    uint8_t              continuation;
    uint8_t              enable_thinking;
    uint8_t              reasoning_effort;
    uint8_t              preserve_thinking;
    uint8_t              default_enable_thinking;
    uint8_t              default_preserve_thinking;
    uint8_t              add_vision_id;
    uint8_t              _pad;
    NinferStrView        chat_template_kwargs_json;
    const NinferStrView* tool_jsons;
    size_t               tool_json_count;
} NinferPromptOptions;

typedef struct NinferPromptInput {
    uint32_t                 struct_size;
    uint32_t                 _pad;
    const NinferChatMessage* messages;
    size_t                   message_count;
    NinferPromptOptions      options;
    NinferContextCacheHints  context_cache;
} NinferPromptInput;

typedef struct NinferTokenCacheBoundary {
    uint32_t token_offset;
    uint8_t  kind;
    uint8_t  evidence;
    uint8_t  _pad[2];
} NinferTokenCacheBoundary;

typedef struct NinferTokenPromptMeta {
    uint32_t                        struct_size;
    uint8_t                         allow_prefix_identity;
    uint8_t                         starts_in_reasoning;
    uint8_t                         thinking_enabled;
    uint8_t                         enable_thinking;
    uint8_t                         has_tool_history;
    uint8_t                         has_reasoning_frontier;
    uint8_t                         has_continuation_frontier;
    uint8_t                         allow_engine_automatic_shared_prefixes;
    uint8_t                         update_session_index;
    uint8_t                         _pad[3];
    uint32_t                        reasoning_frontier;
    uint32_t                        continuation_frontier;
    NinferStrView                   session_key;
    NinferStrView                   continuation_content;
    const NinferStrView*            tool_jsons;
    size_t                          tool_json_count;
    const NinferTokenCacheBoundary* boundaries;
    size_t                          boundary_count;
} NinferTokenPromptMeta;

typedef struct NinferPromptSegment {
    uint8_t              kind;
    uint8_t              cache_kind;
    uint8_t              cache_evidence;
    uint8_t              _pad[5];
    const NinferTokenId* tokens;
    size_t               token_count;
    NinferMediaPart      media;
} NinferPromptSegment;

typedef struct NinferPromptSummary {
    uint32_t prompt_tokens;
    uint8_t  starts_in_reasoning;
    uint8_t  thinking_enabled;
    uint8_t  has_media;
    uint8_t  has_reasoning_frontier;
    uint8_t  has_continuation_frontier;
    uint8_t  _pad[3];
    uint32_t reasoning_frontier;
    uint32_t continuation_frontier;
} NinferPromptSummary;

typedef struct NinferPromptPrepStats {
    double   seconds;
    double   media_preprocess_seconds;
    double   media_preprocess_work_seconds;
    double   tokenize_seconds;
    uint64_t media_items;
    uint64_t media_bytes;
    uint64_t raw_patches;
    uint64_t vision_tokens;
    uint64_t patch_bytes;
    uint64_t media_cache_hits;
    uint64_t media_cache_misses;
    uint64_t media_singleflight_waits;
    uint64_t built_patch_bytes;
    uint64_t reused_patch_bytes;
} NinferPromptPrepStats;

NINFER_API int32_t NINFER_CALL ninfer_prompt_prepare_chat(
    const NinferEngine*      engine,
    const NinferPromptInput* input,
    uint64_t                 deadline_timeout_ms,
    const NinferCancelToken* cancel,
    NinferPrompt**           out_prompt,
    NinferError*             err);

NINFER_API int32_t NINFER_CALL ninfer_prompt_prepare_tokens(
    const NinferEngine*          engine,
    const NinferTokenId*         tokens,
    size_t                       token_count,
    const NinferTokenPromptMeta* meta,
    NinferPrompt**               out_prompt,
    NinferError*                 err);

NINFER_API int32_t NINFER_CALL ninfer_prompt_prepare_segments(
    const NinferEngine*          engine,
    const NinferPromptSegment*   segments,
    size_t                       segment_count,
    const NinferTokenPromptMeta* meta,
    uint64_t                     deadline_timeout_ms,
    const NinferCancelToken*     cancel,
    NinferPrompt**               out_prompt,
    NinferError*                 err);

NINFER_API int32_t NINFER_CALL ninfer_engine_count_tokens(
    const NinferEngine*      engine,
    const NinferPromptInput* input,
    uint64_t                 deadline_timeout_ms,
    const NinferCancelToken* cancel,
    uint32_t*                out_token_count,
    NinferError*             err);

NINFER_API void NINFER_CALL ninfer_prompt_summary(
    const NinferPrompt*  prompt,
    NinferPromptSummary* out_summary);

NINFER_API void NINFER_CALL ninfer_prompt_prep_stats(
    const NinferPrompt*    prompt,
    NinferPromptPrepStats* out_stats);

NINFER_API void NINFER_CALL ninfer_prompt_destroy(NinferPrompt* prompt);

/* ============================================================================
 * Generation Requests, Streaming Callbacks & Results
 * ========================================================================== */
#define NINFER_SAMP_HAS_TEMPERATURE        (1u << 0u)
#define NINFER_SAMP_HAS_TOP_K              (1u << 1u)
#define NINFER_SAMP_HAS_TOP_P              (1u << 2u)
#define NINFER_SAMP_HAS_MIN_P              (1u << 3u)
#define NINFER_SAMP_HAS_PRESENCE_PENALTY   (1u << 4u)
#define NINFER_SAMP_HAS_FREQUENCY_PENALTY  (1u << 5u)
#define NINFER_SAMP_HAS_REPETITION_PENALTY (1u << 6u)
#define NINFER_SAMP_HAS_SEED               (1u << 7u)

typedef struct NinferSamplingOverrides {
    uint32_t present_mask;
    int32_t  top_k;
    float    temperature;
    float    top_p;
    float    min_p;
    float    presence_penalty;
    float    frequency_penalty;
    float    repetition_penalty;
    uint64_t seed;
} NinferSamplingOverrides;

typedef struct NinferResolvedSampling {
    float    temperature;
    int32_t  top_k;
    float    top_p;
    float    min_p;
    float    presence_penalty;
    float    frequency_penalty;
    float    repetition_penalty;
    uint32_t _pad;
    uint64_t seed;
} NinferResolvedSampling;

typedef struct NinferStopString {
    NinferStrView text;
    uint8_t       channel;
    uint8_t       include_in_output;
    uint8_t       _pad[6];
} NinferStopString;

typedef struct NinferOutputConstraint {
    uint8_t              kind;
    uint8_t              _pad[7];
    NinferStrView        source;
    const NinferStrView* choices;
    size_t               choice_count;
} NinferOutputConstraint;

typedef struct NinferToolChoice {
    uint8_t              mode;
    uint8_t              parallel;
    uint8_t              constraints;
    uint8_t              has_allowed_names;
    uint8_t              _pad[4];
    const NinferStrView* allowed_names;
    size_t               allowed_name_count;
} NinferToolChoice;

typedef struct NinferRequestOptions {
    uint32_t                struct_size;
    uint32_t                requested_output_tokens;
    uint32_t                thinking_budget;
    uint32_t                tool_name_max_length;
    uint32_t                top_logprobs;
    uint8_t                 has_thinking_budget;
    uint8_t                 allow_prefix_reuse;
    uint8_t                 allow_prefix_publication;
    uint8_t                 logprobs_enabled;
    uint8_t                 capture_reasoning_features;
    uint8_t                 capture_prompt_hidden_states;
    uint8_t                 output_raw;
    uint8_t                 preserve_special_tokens;
    uint8_t                 include_model_default_stops;
    uint8_t                 publish_stop_token;
    uint8_t                 consumer_mode;
    uint8_t                 obs_constraint_timings;
    uint8_t                 obs_live_timings;
    uint8_t                 obs_prompt_progress;
    uint8_t                 _pad[2];
    uint64_t                obs_route_tag;
    uint64_t                pending_timeout_ms;
    NinferSamplingOverrides sampling;
    NinferOutputConstraint  constraint;
    NinferToolChoice        tool_choice;
    const NinferTokenId*    logprob_candidates;
    size_t                  logprob_candidate_count;
    const uint32_t*         logprob_prompt_positions;
    size_t                  logprob_prompt_position_count;
    const int32_t*          hidden_states_layers;
    size_t                  hidden_states_layer_count;
    const NinferTokenId*    stop_token_ids;
    size_t                  stop_token_id_count;
    const NinferStopString* stop_strings;
    size_t                  stop_string_count;
} NinferRequestOptions;

NINFER_API void NINFER_CALL ninfer_request_options_default(NinferRequestOptions* opts);

typedef struct NinferGenerationStart {
    NinferPromptSummary prompt;
    uint32_t            reused_prompt_tokens;
    uint32_t            _pad;
} NinferGenerationStart;

typedef struct NinferPromptProgress {
    uint32_t total_prompt_tokens;
    uint32_t reused_prompt_tokens;
    uint32_t processed_prompt_tokens;
    uint32_t _pad;
    uint64_t elapsed_ns;
} NinferPromptProgress;

typedef struct NinferTimingObs {
    uint32_t generated_tokens;
    uint32_t _pad;
    uint64_t prompt_elapsed_ns;
    uint64_t generation_elapsed_ns;
} NinferTimingObs;

typedef struct NinferStreamEvent {
    uint8_t              kind;
    uint8_t              tool_status;
    uint8_t              parameter_complete;
    uint8_t              _pad;
    uint32_t             tool_index;
    NinferStrView        text;
    const NinferTokenId* token_ids;
    size_t               token_count;
} NinferStreamEvent;

typedef struct NinferFirstTokenObs {
    double prepare_seconds;
    double elapsed_since_submit_seconds;
    double queue_wait_seconds;
} NinferFirstTokenObs;

typedef struct NinferSchedulingObs {
    uint8_t  transition;
    uint8_t  route;
    uint8_t  phase;
    uint8_t  _pad[5];
    uint64_t engine_request_id;
    uint64_t steady_ns;
    uint64_t elapsed_ns;
    uint64_t preemption_index;
    uint64_t global_prefill_tokens;
    uint64_t global_decode_tokens;
    uint64_t global_replayed_tokens;
    uint64_t request_prefill_tokens;
    uint64_t request_decode_tokens;
    uint64_t request_replayed_tokens;
} NinferSchedulingObs;

typedef struct NinferObservationCallbacks {
    void (NINFER_CALL *on_first_token)(const NinferFirstTokenObs* obs, void* user_data);
    void (NINFER_CALL *on_scheduling)(const NinferSchedulingObs* obs, void* user_data);
    void* user_data;
} NinferObservationCallbacks;

typedef struct NinferStreamCallbacks {
    int32_t (NINFER_CALL *on_start)(const NinferGenerationStart* start, void* user_data);
    int32_t (NINFER_CALL *on_progress)(const NinferPromptProgress* prog, void* user_data);
    int32_t (NINFER_CALL *on_timing)(const NinferTimingObs* timing, void* user_data);
    int32_t (NINFER_CALL *on_event)(const NinferStreamEvent* ev, void* user_data);
    void* user_data;
} NinferStreamCallbacks;

/* Prompt ownership rule for ninfer_engine_submit:
 * - On NINFER_OK: `prompt` is consumed and destroyed by the callee; caller MUST NOT call
 *   ninfer_prompt_destroy(prompt).
 * - On any error (status != NINFER_OK): `prompt` is NOT destroyed by the callee; caller MUST
 *   destroy it with ninfer_prompt_destroy(prompt) and MUST NOT reuse it. */
NINFER_API int32_t NINFER_CALL ninfer_engine_submit(
    NinferEngine*                     engine,
    NinferPrompt*                     prompt,
    const NinferRequestOptions*       opts,
    const NinferObservationCallbacks* obs_callbacks,
    NinferRequest**                   out_request,
    NinferError*                      err);

NINFER_API uint64_t NINFER_CALL ninfer_request_id(const NinferRequest* req);
NINFER_API void     NINFER_CALL ninfer_request_resolved_sampling(
    const NinferRequest*    req,
    NinferResolvedSampling* out_sampling);

NINFER_API int32_t  NINFER_CALL ninfer_request_wait_for_admission(
    NinferRequest*           req,
    const NinferCancelToken* cancel,
    NinferError*             err);

NINFER_API int32_t  NINFER_CALL ninfer_request_wait(
    NinferRequest*               req,
    const NinferStreamCallbacks* stream_callbacks,
    const NinferCancelToken*     cancel,
    NinferGenerationResult**     out_result,
    NinferError*                 err);

NINFER_API void     NINFER_CALL ninfer_request_destroy(NinferRequest* req);

typedef struct NinferTokenLogprob {
    NinferTokenId token;
    float         logprob;
    float         raw_logprob;
} NinferTokenLogprob;

typedef struct NinferTokenLogprobsView {
    uint8_t                   forced;
    uint8_t                   _pad[3];
    NinferTokenLogprob        sampled;
    const NinferTokenLogprob* top;
    size_t                    top_count;
    const NinferTokenLogprob* candidates;
    size_t                    candidate_count;
} NinferTokenLogprobsView;

typedef struct NinferGeneratedToolCallView {
    NinferStrView name;
    NinferStrView arguments_json;
    uint8_t       status;
    uint8_t       _pad[7];
} NinferGeneratedToolCallView;

typedef struct NinferGenerationResultView {
    NinferPromptSummary                prompt;
    uint8_t                            finish_reason;
    uint8_t                            has_matched_stop_string;
    uint8_t                            tool_marker_seen;
    uint8_t                            tool_fallback_reason;
    uint32_t                           reasoning_tokens;
    uint32_t                           tool_structured_call_count;
    uint32_t                           tool_schema_mismatch_args;
    NinferStrView                      content;
    NinferStrView                      reasoning;
    NinferStrView                      matched_stop_string;
    const NinferTokenId*               generated_token_ids;
    size_t                             generated_token_count;
    const NinferGeneratedToolCallView* tool_calls;
    size_t                             tool_call_count;
    const NinferTokenLogprobsView*     token_logprobs;
    size_t                             token_logprobs_count;
    const NinferTokenLogprobsView*     prompt_logprobs;
    size_t                             prompt_logprobs_count;
    const float*                       reasoning_features;
    size_t                             reasoning_feature_count;
    uint32_t                           prompt_hidden_size;
    uint32_t                           _pad;
    const uint16_t*                    prompt_hidden_rows;
    size_t                             prompt_hidden_row_words;
    const uint8_t*                     prompt_token_types;
    size_t                             prompt_token_type_count;
    const NinferTokenId*               prompt_token_ids;
    size_t                             prompt_token_id_count;
    NinferStrView                      stats_json;
} NinferGenerationResultView;

NINFER_API void NINFER_CALL ninfer_generation_result_view(
    const NinferGenerationResult* result,
    NinferGenerationResultView*   out_view);

NINFER_API void NINFER_CALL ninfer_generation_result_destroy(NinferGenerationResult* result);

/* ============================================================================
 * First-Class Offline Causal Scoring (Perplexity / Hidden Export)
 * ========================================================================== */
typedef struct NinferCausalScoreOptions {
    uint32_t             struct_size;
    uint32_t             first_target;
    uint32_t             reference_count;
    uint8_t              capture_hidden_rows;
    uint8_t              _pad[3];
    const NinferTokenId* reference_tokens;
    size_t               reference_token_len;
    uint16_t*            caller_hidden_out;
    size_t               caller_hidden_capacity_words;
} NinferCausalScoreOptions;

typedef struct NinferCausalScoresView {
    const float*         target_logprobs;
    size_t               target_count;
    const float*         reference_logprobs;
    size_t               reference_logprob_count;
    const NinferTokenId* argmax_tokens;
    const float*         argmax_logprobs;
    size_t               argmax_count;
    uint32_t             hidden_size;
    uint32_t             _pad;
    const uint16_t*      hidden_rows;
    size_t               hidden_row_words;
} NinferCausalScoresView;

NINFER_API int32_t NINFER_CALL ninfer_engine_score_tokens(
    NinferEngine*                   engine,
    const NinferTokenId*            tokens,
    size_t                          token_count,
    const NinferCausalScoreOptions* opts,
    NinferCausalScores**            out_scores,
    NinferError*                    err);

NINFER_API void NINFER_CALL ninfer_causal_scores_view(
    const NinferCausalScores* scores,
    NinferCausalScoresView*   out_view);

NINFER_API void NINFER_CALL ninfer_causal_scores_destroy(NinferCausalScores* scores);

/* ============================================================================
 * First-Class Shared-Prefix Batched Candidate Scoring
 * ========================================================================== */
#define NINFER_SCORE_CAND_READ_ONLY_CACHE (1u << 0u)
#define NINFER_SCORE_CAND_PUBLISH_PREFIX  (1u << 1u)
#define NINFER_SCORE_CAND_RELATIVE_ONLY   (1u << 2u)

typedef struct NinferCandidateBranch {
    const NinferTokenId*       suffix_tokens;
    size_t                     suffix_token_count;
    const NinferPromptSegment* suffix_segments;
    size_t                     suffix_segment_count;
    const NinferTokenId*       candidate_token_ids;
    size_t                     candidate_count;
    const uint32_t*            prompt_positions;
    size_t                     prompt_position_count;
    uint32_t                   top_k;
    uint32_t                   route_tag;
    NinferOutputConstraint     constraint;
} NinferCandidateBranch;

typedef struct NinferCandidateScoreRequest {
    uint32_t                     struct_size;
    uint32_t                     flags;
    const NinferPromptSegment*   shared_prefix_segments;
    size_t                       shared_prefix_segment_count;
    const NinferTokenId*         shared_prefix_tokens;
    size_t                       shared_prefix_token_count;
    const NinferCandidateBranch* branches;
    size_t                       branch_count;
    uint32_t                     max_parallel_branches;
    uint32_t                     _pad;
} NinferCandidateScoreRequest;

typedef struct NinferCandidateBranchResultView {
    int32_t                   status;
    uint32_t                  prompt_tokens;
    uint32_t                  reused_prompt_tokens;
    uint32_t                  _pad;
    uint64_t                  vision_tokens;
    const NinferTokenLogprob* candidates;
    size_t                    candidate_count;
    const NinferTokenLogprob* top;
    size_t                    top_count;
    const NinferTokenLogprob* prompt_pos_sampled;
    size_t                    prompt_pos_count;
    NinferStrView             error_message;
} NinferCandidateBranchResultView;

NINFER_API int32_t NINFER_CALL ninfer_engine_score_candidates(
    NinferEngine*                      engine,
    const NinferCandidateScoreRequest* req,
    const NinferCancelToken*           cancel,
    NinferCandidateScores**            out_scores,
    NinferError*                       err);

NINFER_API size_t NINFER_CALL ninfer_candidate_scores_count(const NinferCandidateScores* scores);
NINFER_API void   NINFER_CALL ninfer_candidate_scores_branch(
    const NinferCandidateScores*     scores,
    size_t                           branch_index,
    NinferCandidateBranchResultView* out_view);
NINFER_API void   NINFER_CALL ninfer_candidate_scores_destroy(NinferCandidateScores* scores);

/* ============================================================================
 * First-Class Prompt Hidden States Export (POST /v1/hidden_states)
 * ========================================================================== */
typedef struct NinferHiddenStatesRequest {
    uint32_t       struct_size;
    uint32_t       layer_count;
    int32_t        layers[NINFER_MAX_HIDDEN_TAP_LAYERS];
    uint64_t       route_tag;
    uint16_t*      out_bf16_buf;
    size_t         out_bf16_capacity_words;
    NinferTokenId* out_token_ids;
    uint8_t*       out_token_types;
    size_t         out_token_capacity;
} NinferHiddenStatesRequest;

typedef struct NinferHiddenStatesMeta {
    uint32_t seq_len;
    uint32_t num_layers;
    uint32_t hidden_size;
    uint32_t _pad;
    size_t   required_bf16_words;
    double   prefill_seconds;
    double   vision_seconds;
} NinferHiddenStatesMeta;

/* Prompt ownership & buffer-sizing rule for ninfer_engine_export_hidden_states:
 * - On NINFER_OK: `prompt` is consumed and destroyed by the callee; caller MUST NOT call
 *   ninfer_prompt_destroy(prompt).
 * - On ANY error (status != NINFER_OK, whether pre-submit or post-submit): `prompt` is NOT
 *   destroyed by the callee; caller MUST always call ninfer_prompt_destroy(prompt) (zero
 *   double-free and zero leak across all error codes).
 * - When ninfer_engine_hidden_size(engine) > 0, or when out_bf16_buf == NULL /
 *   out_bf16_capacity_words == 0 for a non-empty prompt, buffer validation fails BEFORE
 *   submitting to the engine (prompt payload untouched).
 * - When ninfer_engine_hidden_size(engine) == 0 (Phase 0 before EngineDescription exposes
 *   hidden_size), an undersized non-empty buffer can only be detected after prefill:
 *   out_meta->hidden_size and out_meta->required_bf16_words are populated and
 *   NINFER_ERR_BUFFER_TOO_SMALL is returned with `prompt` still alive (caller destroys it
 *   via ninfer_prompt_destroy and re-prepares a prompt before retrying with required capacity). */
NINFER_API int32_t NINFER_CALL ninfer_engine_export_hidden_states(
    NinferEngine*                    engine,
    NinferPrompt*                    prompt,
    const NinferHiddenStatesRequest* req,
    const NinferCancelToken*         cancel,
    NinferHiddenStatesMeta*          out_meta,
    NinferError*                     err);

/* ============================================================================
 * Observability, Supervisor Telemetry & Measurement Windows
 * ========================================================================== */
#define NINFER_SNAPSHOT_INCLUDE_REQUESTS (1u << 0u)
#define NINFER_SNAPSHOT_NON_BLOCKING     (1u << 1u)

NINFER_API int32_t NINFER_CALL ninfer_engine_snapshot_json(
    const NinferEngine* engine,
    uint32_t            flags,
    NinferOwnedBuffer*  out_json,
    NinferError*        err);

NINFER_API int32_t NINFER_CALL ninfer_engine_begin_measurement(
    NinferEngine*      engine,
    uint8_t            enable_profiler,
    NinferOwnedBuffer* out_snapshot_json,
    NinferError*       err);

NINFER_API int32_t NINFER_CALL ninfer_engine_end_measurement(
    NinferEngine*      engine,
    NinferOwnedBuffer* out_snapshot_json,
    NinferError*       err);

NINFER_API int32_t NINFER_CALL ninfer_engine_reset_measurement_peaks(
    NinferEngine* engine,
    NinferError*  err);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* NINFER_CAPI_H */
