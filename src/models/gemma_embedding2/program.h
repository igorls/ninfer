#pragma once

#include "core/buffer.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/tensor.h"
#include "models/gemma_embedding2/model.h"
#include "models/gemma_embedding2/spec.h"
#include "ninfer/observability/resources.h"
#include "ninfer/ops/bidirectional_attention.h"
#include "ninfer/ops/ragged.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::models::gemma_embedding2 {

struct EmbeddingBatchSequence {
    std::span<const TokenId> tokens;
    std::uint32_t output_dim = 0; // in [1, config.output_dim]
    bool normalize           = true;
    float* output_dest       = nullptr; // caller-owned buffer of output_dim floats
};

struct BatchExecutionStats {
    bool used_cuda_graph    = false;
    std::int32_t bucket_cap = 0;
    std::uint32_t seqs      = 0;
    std::uint32_t tokens    = 0;
};

struct ProgramOptions {
    std::uint32_t max_batch_tokens = 8192;
    std::uint32_t max_batch_seqs   = 256;
    bool use_cuda_graph            = true;
};

// Build the sorted CUDA Graph token-capacity bucket ladder capped at max_batch_tokens.
[[nodiscard]] inline std::vector<std::int32_t>
build_graph_buckets(std::uint32_t max_batch_tokens) {
    if (max_batch_tokens == 0 ||
        max_batch_tokens > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("GemmaEmbedding2 max_batch_tokens must be in [1, INT32_MAX]");
    }
    const auto cap = static_cast<std::int32_t>(max_batch_tokens);
    std::vector<std::int32_t> buckets;
    buckets.reserve(spec::kDefaultGraphBuckets.size() + 1U);
    for (const std::int32_t step : spec::kDefaultGraphBuckets) {
        if (step <= cap) { buckets.push_back(step); }
    }
    if (buckets.empty() || buckets.back() < cap) { buckets.push_back(cap); }
    return buckets;
}

// Return the smallest bucket index with buckets[i] >= total_tokens, or nullopt if oversized.
[[nodiscard]] inline std::optional<std::size_t>
select_graph_bucket(std::span<const std::int32_t> buckets, std::int32_t total_tokens) noexcept {
    if (total_tokens <= 0) { return std::nullopt; }
    for (std::size_t i = 0; i < buckets.size(); ++i) {
        if (buckets[i] >= total_tokens) { return i; }
    }
    return std::nullopt;
}

// Estimate static workspace device bytes needed for (max_batch_tokens, max_batch_seqs).
[[nodiscard]] std::size_t estimate_workspace_bytes(const Parameters& params,
                                                   const ProgramOptions& options);

class Program {
public:
    Program(std::unique_ptr<DeviceContext> device, std::unique_ptr<ModelShard> model,
            ProgramOptions options, const StartupObserver* observer = nullptr);
    ~Program();

    Program(const Program&)            = delete;
    Program& operator=(const Program&) = delete;

    void bind_to_current_thread() const;
    void synchronize() const;

    // Execute one packed ragged micro-batch synchronously on the owning GPU thread.
    [[nodiscard]] BatchExecutionStats
    execute_batch(std::span<const EmbeddingBatchSequence> sequences);

    [[nodiscard]] const DeviceContext& device() const noexcept { return *device_; }
    [[nodiscard]] const ModelShard& model() const noexcept { return *model_; }
    [[nodiscard]] const Parameters& parameters() const noexcept { return *params_; }
    [[nodiscard]] const ProgramOptions& options() const noexcept { return options_; }
    [[nodiscard]] std::span<const std::int32_t> graph_buckets() const noexcept {
        return bucket_caps_;
    }

    [[nodiscard]] std::size_t device_weight_bytes() const noexcept {
        return params_->device_weight_bytes;
    }
    [[nodiscard]] std::size_t workspace_device_bytes() const noexcept {
        return workspace_buffer_.size();
    }
    [[nodiscard]] std::size_t peak_workspace_bytes() const noexcept {
        return peak_workspace_bytes_;
    }
    void reset_peak_workspace_bytes() noexcept {
        peak_workspace_bytes_ = workspace_buffer_.size();
    }
    [[nodiscard]] std::size_t io_pinned_bytes() const noexcept;
    [[nodiscard]] const std::optional<GraphMemorySummary>&
    graph_memory_observation() const noexcept {
        return graph_memory_;
    }
    [[nodiscard]] std::uint64_t graph_launches() const noexcept { return graph_launches_; }
    [[nodiscard]] std::uint64_t eager_launches() const noexcept { return eager_launches_; }

private:
    struct BufferViews {
        Tensor d_ids;
        Tensor d_positions;
        Tensor d_cu_seqlens;
        Tensor d_num_seqs;
        Tensor d_total_tokens;
        ops::DeviceRaggedBatch batch;
        ops::BidirectionalAttentionPlan swa_plan;
        ops::BidirectionalAttentionPlan full_plan;
        Tensor x;
        Tensor ple_flat;
        Tensor norm_buf;
        Tensor branch_buf;
        MemorySpan scratch_main;
        MemorySpan q_span;
        MemorySpan k_span;
        MemorySpan v_span;
        Tensor pooled_buf;
        Tensor proj_buf;
        Tensor out_fp32;
        MemorySpan op_workspace;
    };

    struct BucketGraph {
        std::int32_t t_cap = 0;
        std::int32_t s_cap = 0;
        BufferViews views;
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
    };

    BufferViews layout_activation_views(MemorySpan activation_region, std::int32_t t_cap,
                                        std::int32_t s_cap, std::size_t op_workspace_bytes,
                                        Tensor d_ids, Tensor d_positions, Tensor d_cu_seqlens,
                                        Tensor d_num_seqs, Tensor d_total_tokens) const;
    void run_forward(BufferViews& views, std::int32_t t_cap, std::int32_t s_cap,
                     CudaExecutionView exec) const;
    void capture_buckets(const StartupObserver* observer);
    void unpack_outputs(std::span<const EmbeddingBatchSequence> sequences,
                        bool fast_gpu_normalized, const float* fp32_src,
                        const std::uint16_t* bf16_src) const;

    // Destruction order: buckets_ cleared first in ~Program(), then staging, workspace, params,
    // model weights, and finally device_.
    std::unique_ptr<DeviceContext> device_;
    std::unique_ptr<ModelShard> model_;
    std::unique_ptr<Parameters> params_;
    ProgramOptions options_;
    std::size_t op_workspace_bytes_   = 0;
    std::size_t metadata_region_bytes_ = 0;

    DeviceBuffer workspace_buffer_;
    // Fixed non-overlapping metadata views at the front of workspace_buffer_ (never aliased by
    // any bucket's activations so inert tail token IDs/positions remain valid across buckets).
    Tensor d_ids_base_;
    Tensor d_positions_base_;
    Tensor d_cu_seqlens_base_;
    Tensor d_num_seqs_base_;
    Tensor d_total_tokens_base_;

    PinnedHostBuffer pinned_ids_;
    PinnedHostBuffer pinned_positions_;
    PinnedHostBuffer pinned_cu_seqlens_;
    PinnedHostBuffer pinned_scalars_;
    PinnedHostBuffer pinned_out_fp32_;
    PinnedHostBuffer pinned_out_bf16_;

    std::vector<std::int32_t> bucket_caps_;
    std::vector<BucketGraph> buckets_;
    std::optional<GraphMemorySummary> graph_memory_;

    std::size_t peak_workspace_bytes_ = 0;
    std::uint64_t graph_launches_     = 0;
    std::uint64_t eager_launches_     = 0;
};

} // namespace ninfer::models::gemma_embedding2
