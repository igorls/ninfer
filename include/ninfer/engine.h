#pragma once

#include "ninfer/types.h"

#include <chrono>
#include <functional>
#include <optional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer {

class PreparedPrompt {
public:
    PreparedPrompt() noexcept;
    ~PreparedPrompt();

    PreparedPrompt(PreparedPrompt&&) noexcept;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept;

    PreparedPrompt(const PreparedPrompt&)            = delete;
    PreparedPrompt& operator=(const PreparedPrompt&) = delete;

    [[nodiscard]] const PromptSummary& summary() const noexcept;
    [[nodiscard]] const PromptPreparationStats& preparation_stats() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept;

private:
    class Impl;
    explicit PreparedPrompt(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Engine;
};

class GenerationHandle {
public:
    GenerationHandle() noexcept;
    ~GenerationHandle();

    GenerationHandle(GenerationHandle&&) noexcept;
    GenerationHandle& operator=(GenerationHandle&&) noexcept;

    GenerationHandle(const GenerationHandle&)            = delete;
    GenerationHandle& operator=(const GenerationHandle&) = delete;

    [[nodiscard]] explicit operator bool() const noexcept;
    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept;
    // Zero for an empty handle or an immediate zero-output result with no scheduled request.
    [[nodiscard]] std::uint64_t request_id() const noexcept;

    // Waits for initial admission or successful completion without execution. Errors and
    // cancellation are reported before returning. Does not consume output or the handle;
    // wait() still delivers the stream start and result. Calls on one handle must be serial.
    void wait_for_admission(const CancellationView& cancellation = {});

    // A terminal result or request error is visible after logical scheduling membership is
    // released and the corresponding Engine snapshot is published.
    GenerationResult wait(OutputSink* sink = nullptr, const CancellationView& cancellation = {});

private:
    class Impl;
    explicit GenerationHandle(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Engine;
};

struct MeasurementOptions {
    bool profile = false;
};

class Engine {
public:
    explicit Engine(EngineOptions options);
    ~Engine();

    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;

    Engine(const Engine&)            = delete;
    Engine& operator=(const Engine&) = delete;

    [[nodiscard]] PreparedPrompt prepare(PromptInput input,
                                         const PreparationControl& control = {}) const;

    // Raw token input is retained for repeatable correctness and performance measurement.
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                bool allow_prefix_identity = true) const;

    // Clones a prepared continuation prompt and appends raw text tokens without re-running chat
    // template rendering, media preprocessing, or tokenization.
    [[nodiscard]] bool supports_continuation_token_append() const noexcept;
    [[nodiscard]] PreparedPrompt
    append_continuation_tokens(const PreparedPrompt& base, std::span<const TokenId> suffix,
                               bool clear_cache_opportunities = true) const;

    // Artifact-tokenizer raw-text encoding. No chat template or implicit special token is added.
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;
    // Exact bytes one token id decodes to, for reporting TokenLogprobs entries.
    [[nodiscard]] std::string token_bytes(TokenId token) const;

    // Returns log p(tokens[i] | tokens[0..i)) for i in [first_target,tokens.size()).
    [[nodiscard]] std::vector<float> score_tokens(std::vector<TokenId> tokens,
                                                  std::uint32_t first_target);
    // The same scores plus, for every scored target, the log probabilities of the readout's
    // reference tokens and the model's most likely token.
    [[nodiscard]] CausalScores score_tokens(std::vector<TokenId> tokens, std::uint32_t first_target,
                                            const CausalScoreReadout& readout);

    // Compute dense embeddings for one or more text or token-ID inputs. Requires an Engine
    // constructed with EnginePurpose::Embedding. Thread-safe: concurrent callers are coalesced
    // into packed ragged micro-batches on the Engine worker thread.
    [[nodiscard]] EmbeddingResult embed(EmbeddingRequest request,
                                        const CancellationView& cancellation = {});

    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
                                             const PreparationControl& control = {}) const;
    [[nodiscard]] ModelSamplingDefaults sampling_defaults() const;
    // Resolved once from the loaded chat template, so callers can validate prompt options
    // before preparation.
    [[nodiscard]] const PromptCapabilities& prompt_capabilities() const;
    // Jinja source of the chat template prompts are rendered with: the artifact's embedded
    // template, or the --chat-template override.
    [[nodiscard]] const std::string& chat_template_source() const;

    // Establishes queue membership synchronously with a fixed output consumer mode. Destroying an
    // unconsumed handle cancels its request; wait() owns result consumption and may run
    // independently from GPU execution. Streaming mode requires a non-null sink in wait() and
    // publishes one exact GenerationStart before output deltas; Aggregate mode requires a null
    // sink. Observation options request protocol-neutral publication facts without changing the
    // execution request.
    [[nodiscard]] GenerationHandle
    submit(PreparedPrompt prompt, RequestOptions options,
           OutputConsumerMode consumer_mode                       = OutputConsumerMode::Aggregate,
           GenerationObservationOptions observation               = {},
           std::chrono::steady_clock::time_point pending_deadline = {});

    GenerationResult generate(PreparedPrompt prompt, RequestOptions options,
                              OutputSink* sink                     = nullptr,
                              const CancellationView& cancellation = {});

    [[nodiscard]] const EngineOptions& options() const;
    [[nodiscard]] EnginePurpose purpose() const;
    [[nodiscard]] const EngineDescription& description() const;
    [[nodiscard]] const StartupReport& startup_report() const;
    [[nodiscard]] EngineSnapshot snapshot(SnapshotOptions options = {}) const;
    // Timer-driven telemetry never waits behind execution.
    [[nodiscard]] std::optional<EngineSnapshot> try_snapshot(SnapshotOptions options = {}) const;
    [[nodiscard]] bool is_available() const;

    // Idempotent, thread-safe stop request. Rejects new work immediately. The worker
    // terminates generation requests after draining their device consumers; accepted
    // scoring work finishes before stopping. Handles remain valid for collecting results.
    void request_stop() noexcept;

    // Synchronous boundaries on the execution thread. Previously submitted requests and their
    // cleanup complete before the boundary; concurrent submissions wait until it finishes.
    // Begin resets window peaks and optionally starts the profiler on every execution rank.
    // End includes final retirement and returns the completed window's resource observations.
    [[nodiscard]] EngineSnapshot begin_measurement(MeasurementOptions options = {});
    [[nodiscard]] EngineSnapshot end_measurement();
    void reset_measurement_peaks();

    // Result of holding the engine still for a moment. Reported rather than
    // returned as a bare duration because the interesting question when the
    // engine gives memory back is not "did it work" but "what did it cost the
    // requests that were waiting".
    struct QuiescenceReport {
        std::chrono::nanoseconds drain; // request accepted -> engine held still
        std::chrono::nanoseconds work;  // how long the held-still work took
        std::size_t requests_held = 0;  // waiting requests carried across, none dropped
    };

    // Runs `work` at a boundary where no execution unit is in flight, no lane is
    // active and no context transaction is open. Admission is refused from the
    // call until the work has run, so active lanes drain; requests arriving in
    // that window WAIT and are admitted afterwards with their deadlines extended
    // by the time the hold took, so the engine pausing is never itself the reason
    // a request times out.
    //
    // This is the safety fence for changing physical KV residency. It blocks the
    // caller until the work has run. An exception from `work` propagates here and
    // does not disturb the engine: a capacity change that cannot proceed is a
    // refusal, not a failed engine.
    QuiescenceReport run_at_quiescence(std::function<void()> work);

    // In-VRAM sparse 72-byte NF4 PLE scratch patching at an engine quiescence boundary.
    // On patch, newly touched rows are snapshotted once into a host revert table before scattering
    // into resident DevicePleTable pages; on revert, all rows owned by overlay_id are restored.
    [[nodiscard]] PlePatchResult patch_ple_rows(std::string_view overlay_id,
                                                std::span<const PleRowPatch> rows,
                                                bool invalidate_prefix_cache = true);
    [[nodiscard]] PlePatchResult revert_ple_rows(std::string_view overlay_id,
                                                 bool invalidate_prefix_cache = true);

    // Dynamic per-request runtime overlay registry (subspace_v1, ple_engram_v1).
    // Load/unload synchronize at an engine quiescence boundary without restarting or touching
    // base weights or captured CUDA Graphs.
    [[nodiscard]] OverlaySlotInfo load_overlay(std::string_view id, const std::string& path);
    void unload_overlay(std::string_view id);
    [[nodiscard]] std::vector<OverlaySlotInfo> list_overlays() const;
    [[nodiscard]] std::string artifact_id_hex() const;

    // Live zero-restart PLE residency transitions (Device <-> Host) at an engine quiescence boundary.
    [[nodiscard]] PleResidencyStatus ple_residency_status() const;
    [[nodiscard]] PleResidencyTransition set_ple_residency(PlePlacement target);

private:
    class Impl;
    std::shared_ptr<Impl> impl_;
};

} // namespace ninfer
