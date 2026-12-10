#pragma once

#include "runtime/observability/gpu_timing.h"

#include "models/qwen4_exp/program/program.h"
#include "models/qwen4_exp/program/graph_preparation.h"
#include "models/qwen4_exp/program/resources.h"
#include "models/qwen4_exp/program/ple_pipeline.h"
#include "models/qwen4_exp/program/graph_inputs.h"
#include "models/qwen4_exp/program/graph_kernels.h"
#include "models/qwen4_exp/execution/text.h"
#include "models/qwen4_exp/execution/mtp.h"
#include "core/decode_graph.h"
#include "models/common/grammar_mask_upload.h"
#include "models/common/graph/suite.h"
#include "models/common/qwen/vision/vision.h"
#include "models/common/vocabulary.h"
#include "ninfer/ops/sampling.h"

#include <deque>
#include <map>
#include <vector>

namespace ninfer::models::qwen4_exp::detail {

struct ResidentBinding {
    runtime::ExecutionMember member;
};

struct MtpInputRow {
    std::uint32_t base = 0;
    std::span<const TokenId> ids;
};

struct VerifyRound {
    std::uint32_t width = 0;
    std::span<const std::uint32_t> extents;
};

enum class ComputePhase : std::uint8_t {
    Prepare,
    AwaitPle,
    Prefix,
    Suffix,
    AfterMain,
    Decision,
    AwaitResult,
    Score,
    AwaitScore,
    ControlCounts,
    AwaitControl,
    PendingCommit,
    Retiring,
};

struct PackedPrefill {
    std::vector<std::uint32_t> segments, sampled_members;
    std::vector<std::int32_t> last_columns;
    ops::RaggedSequenceView ragged;
};

class RankProgramImpl;

class PrefillGraphSuite {
public:
    struct Entry {
        DecodeGraphExecutable executable;
        std::size_t workspace_bytes = 0;
    };

    void prepare(RankProgramImpl&, GraphPreparation&);
    [[nodiscard]] Entry* find(PrefillGraphKey) noexcept;
    [[nodiscard]] const Entry* find(PrefillGraphKey) const noexcept;
    void launch(Entry&, CudaExecutionView);

    [[nodiscard]] std::span<const std::uint32_t> widths() const noexcept { return widths_; }
    [[nodiscard]] std::size_t graph_count() const noexcept { return entries_.size(); }
    [[nodiscard]] std::size_t workspace_peak() const noexcept { return workspace_peak_; }
    void reset_workspace_peak() noexcept { workspace_peak_ = 0; }

private:
    std::vector<std::uint32_t> widths_;
    std::map<PrefillGraphKey, Entry> entries_;
    std::size_t workspace_peak_ = 0;
};

struct ComputeFrame {
    runtime::ExecutionRequest<ExecutionTypes> request;
    ComputePhase phase = ComputePhase::Prepare;
    std::span<const WorkRow> rows;
    PhysicalBatchShape physical;
    std::optional<ple::Ticket> ple;
    std::optional<VerifyRound> verify;
    std::optional<PackedPrefill> packed;
    std::unique_ptr<execution::TextRun> run;
    models::DecodeGraphSuite* active_graphs = nullptr;
    models::TargetGraphBody* graph          = nullptr;
    PrefillGraphSuite::Entry* prefill_graph = nullptr;
    std::optional<speculative::RoundRoute> graph_route;
    TargetReplay target_replay;
    execution::BatchView batch;
    Tensor sample, conditioning, previous_conditioning;
    std::optional<models::vision::EmbeddingView> visual;
    std::optional<runtime::DecisionInput> decision;
    bool decision_requested = false, sequence = false;
    bool release_vision = false;
    bool first_sample = false, timer_started = false;
    bool graph_main = false, optimistic_commit = false;
    std::vector<ops::ContextBucket> draft_buckets;
    std::uint32_t tokens = 0, visible = 0, layer = 0;
    std::uint32_t score_at = 0, score_count = 0;
    CausalScores scores;
    std::vector<std::size_t> prompt_indices;
    bool feature_pending = false;
    // Layer-major BF16 staging of one capturing prefill window, and its residual taps.
    std::vector<std::uint16_t> hidden_capture;
    std::vector<execution::HiddenTap> hidden_taps;
    std::uint32_t control_row    = 0;
    std::uint32_t control_offset = 0;
    std::optional<WorkRow> control_window;
    std::vector<std::uint32_t> dead_positions;
    std::vector<models::GrammarMaskMode> row_mask_modes;
    runtime::CommandSequence retirement;
    GpuExecutionObservation gpu;
    AttentionWorkCounters attention;
    ComputeResult result;
};

struct ContextFrame {
    runtime::ExecutionRequest<ExecutionTypes> request;
    bool submitted = false;
};

class RankProgramImpl {
public:
    RankProgramImpl(const execution::Parameters&, ExecutionPlan, DeviceContext&,
                    const StartupObserver& observer = {}, ParallelBinding = {});
    ~RankProgramImpl();

    GraphPreparationSample initialize_graphs(GraphPreparationMode = GraphPreparationMode::Complete);
    void release_graphs();
    [[nodiscard]] bool needs_overlay_graph_refresh() const;
    void prepare_overlay_graphs();
    void release_overlay_graphs_if_unused();
    [[nodiscard]] PleResidencyStatus ple_residency_status() const;
    [[nodiscard]] PleResidencyTransition set_ple_residency(ModelShard&, PlePlacement target,
                                                           std::size_t desktop_reserve_bytes,
                                                           std::size_t headroom_bytes);
    void validate_work(const Work&, runtime::FrameKind) const;
    void start(runtime::ExecutionRequest<ExecutionTypes>&&);
    void validate_decision(runtime::ExecutionTicket, const runtime::DecisionInput&) const;
    void supply(runtime::ExecutionTicket, runtime::CommandSequence, runtime::DecisionInput&&);
    void prepare_commit(runtime::ExecutionTicket, const Commit&) const;
    [[nodiscard]] bool can_discard(runtime::ExecutionTicket) const;
    void commit(runtime::ExecutionTicket, runtime::CommandSequence, Commit&&);
    void discard(runtime::ExecutionTicket, runtime::CommandSequence);
    [[nodiscard]] std::optional<runtime::ExecutionEvent<ExecutionTypes>> poll();
    void drain();
    void wait_for_device() const;
    void advance_compute();
    void advance_context();
    void prepare_forward();
    void prepare_mtp();
    void prepare_main();
    void prepare_device_ple(const execution::BatchView&, bool read_drafts = false,
                            const StreamSectionRecorder& readback = {});
    [[nodiscard]] Tensor device_embedding(std::int32_t tokens, std::int32_t batch);
    void after_main();
    void prepare_decision();
    void finish_result();
    void enqueue_round_readout();
    void enqueue_prompt_readout();
    void bind_hidden_taps();
    void collect_readout(std::size_t row, RowResult&);
    void collect_trace();
    void score_next();
    void prepare_control_window();
    void finish_control_window();
    void enqueue_control_counts();
    void retire_compute();
    [[nodiscard]] bool advance_layers(std::uint32_t end);
    void request_decision();
    void install_sampling(bool speculative);
    void prepare_main_inputs(std::span<const WorkRow>, std::uint32_t tokens);
    void prepare_packed_prefill();
    [[nodiscard]] execution::BatchView prepare_packed_inputs(const PackedInputLayout&,
                                                             std::span<const std::uint32_t> members,
                                                             std::int32_t tokens, bool history,
                                                             ops::RaggedSequenceView&);
    void prepare_packed_device_ple(const PackedInputLayout&);
    void prepare_packed_device_ple(const PackedInputLayout&, const execution::BatchView&,
                                   const ops::RaggedSequenceView&);
    [[nodiscard]] PrefillGraphSupport prefill_graph_support() const noexcept;
    [[nodiscard]] PrefillGraphSuite::Entry* select_prefill_graph() noexcept;
    void align_packed_mtp();
    void align_mtp(std::span<const WorkRow>, std::uint32_t tokens, const Tensor& previous,
                   const Tensor& conditioning, std::optional<models::vision::EmbeddingView>);
    [[nodiscard]] bool commit_mtp(const Commit&);
    void execute_mtp_commit(std::int32_t batch, std::int32_t width, bool rebuild_history,
                            bool count_tokens, const SectionRecorder& repair = {},
                            const SectionRecorder& counts = {});
    void execute_optimistic_mtp_commit(std::int32_t batch, std::int32_t width);
    void stage_dflash2_lookup(const MtpWork&);
    void dflash2_propose(std::int32_t batch, std::int32_t width, ops::ContextBucket bucket);
    void dflash2_lookup_bypass(std::int32_t batch, std::int32_t width);
    void append_dflash2_prefill_context();
    [[nodiscard]] bool commit_dflash2(const Commit&);
    void execute_dflash2_commit(std::int32_t batch, std::int32_t width, bool count_tokens,
                                const SectionRecorder& counts = {});
    void execute_optimistic_dflash2_commit(std::int32_t batch, std::int32_t width);
    void append_shortlist_device(std::int32_t batch, std::int32_t width);
    [[nodiscard]] std::optional<cudaAccessPolicyWindow>
    compute_gdn_l2_window(std::span<const WorkRow>) const;
    void apply_gdn_l2_persistence(const std::optional<cudaAccessPolicyWindow>& window);
    [[nodiscard]] execution::MtpRun draft_run(std::uint32_t step, std::int32_t batch,
                                              std::uint32_t visible);
    void draft_forward(std::uint32_t step, std::int32_t batch, std::uint32_t visible,
                       const execution::QsaSubmit& = {});
    void initialize_shortlist();
    void stage_shortlist(const MtpWork& work);
    void stage_lookup(const MtpWork&);
    void replay_lookup(std::int32_t batch, std::int32_t depth);
    void install_decode(std::int32_t batch);
    [[nodiscard]] Tensor draft_proposals(std::int32_t batch, std::int32_t steps = 0);
    [[nodiscard]] Tensor draft_output_ids(std::uint32_t step, std::int32_t batch);
    void sample_forward(std::int32_t batch, bool first_token);
    void accept_forward(std::int32_t batch, std::int32_t width);
    [[nodiscard]] Vocabulary vocabulary();
    void copy_sample_result(std::int32_t batch, bool verify, bool first_token = false);
    [[nodiscard]] execution::BatchView mtp_inputs(const MtpBatchLayout&, std::span<const WorkRow>,
                                                  std::uint32_t tokens,
                                                  std::span<const MtpInputRow>, bool history);
    [[nodiscard]] ops::QsaTailStateView mtp_working_tail(std::uint32_t slot, std::uint32_t batch);
    [[nodiscard]] Tensor device_tensor(const TensorRegion&);
    [[nodiscard]] Tensor host_tensor(const TensorRegion&);
    [[nodiscard]] Tensor packed_tensor(const TensorRegion&, std::initializer_list<std::int32_t>);
    [[nodiscard]] ResidentBinding& binding(runtime::ResidencyId);
    [[nodiscard]] std::optional<models::vision::EmbeddingView>
    prepare_vision(const std::optional<qwen::VisionWork>&, std::uint32_t begin,
                   std::uint32_t tokens);
    [[nodiscard]] std::optional<models::vision::EmbeddingView>
    visual_view(const vision::WindowPlan&, std::uint32_t begin, std::uint32_t tokens,
                const TensorRegion& indices, MemorySpan host);
    std::optional<std::uint64_t> collect_vision_timing(const ResidentBinding&);
    void retire_vision(ResidentBinding&) noexcept;
    [[nodiscard]] RankMemoryUsage observe_resources() const;
    [[nodiscard]] RankExecutionObservation retirement_observation() const noexcept;
    void reset_measurement_peaks() noexcept;

    const execution::Parameters& parameters;
    DeviceContext& device;
    CudaExecutionView cuda;
    std::optional<ParallelExecution> parallel;
    Resources resources;
    std::optional<PinnedHostBuffer> route_host;
    std::optional<execution::RouteTrace> route_trace;
    std::unique_ptr<PlePipeline> host_ple;
    CudaCompletionEvent ple_inputs, ple_ready, draft_copied;
    PinnedHostBuffer draft_output;
    const ExecutionShape& shape;
    std::unique_ptr<models::DecodeGraphSuite> graphs;
    std::unique_ptr<PrefillGraphSuite> prefill_graphs;
    std::unique_ptr<models::DecodeGraphSuite> overlay_graphs;
    std::optional<OverlayGraphPlan> overlay_graph_plan;
    std::unique_ptr<GraphInputs> graph_inputs;
    std::optional<GraphMemorySummary> graph_memory;
    std::size_t workspace_lifetime_peak = 0;
    CudaEventTimer prefill_timer;
    runtime::ExecutionGpuTimer gpu_timer;
    CudaCompletionEvent compute_done, context_done;
    std::vector<std::optional<ResidentBinding>> bindings;
    std::vector<ple::InputRow> input_rows;
    std::vector<MtpInputRow> mtp_rows;
    std::vector<std::uint32_t> valid_rows;
    std::optional<ComputeFrame> compute;
    std::optional<ContextFrame> context;
    std::deque<runtime::ExecutionEvent<ExecutionTypes>> events;
    std::vector<LaneShortlistState> lane_shortlist;
    models::GrammarMaskUploadCache mask_cache;
    bool l2_persistence_enabled = false;
    bool drained = false;
};

[[nodiscard]] ops::SamplingConfig sampling_config(const ResolvedSamplingParameters&);

} // namespace ninfer::models::qwen4_exp::detail
