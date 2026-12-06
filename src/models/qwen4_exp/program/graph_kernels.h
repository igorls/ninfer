#pragma once

#include "core/device.h"
#include "core/tensor.h"
#include "models/qwen4_exp/shortlist.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace ninfer::models::qwen4_exp::detail {

// Sentinel single-element shortlist tail sent by Session to request reuse of the lane's
// already-synced GPU shortlist ring. Valid shortlist tail tokens are always >= shortlist::base_rows,
// distinguishing explicit device reuse from a legitimately empty tail ({}).
inline constexpr TokenId kShortlistReuseDevice = -1;

struct LaneShortlistState {
    std::uint64_t sequence_id          = 0;
    std::uint64_t sequence_generation  = 0;
    std::uint64_t residency_generation = 0;
    std::uint32_t synced_frontier      = 0;
    bool valid                         = false;
};

enum class ShortlistStageAction : std::uint8_t { ReuseDevice, UploadAndSync };

[[nodiscard]] inline ShortlistStageAction
resolve_shortlist_stage(const LaneShortlistState& state, std::uint64_t sequence_id,
                        std::uint64_t sequence_generation, std::uint64_t residency_generation,
                        std::uint32_t expected_frontier, std::span<const TokenId> tail) {
    if (tail.size() == 1 && tail.front() == kShortlistReuseDevice) {
        if (!state.valid || state.sequence_id != sequence_id ||
            state.sequence_generation != sequence_generation ||
            state.residency_generation != residency_generation ||
            state.synced_frontier != expected_frontier) {
            throw std::logic_error(
                "Qwen4Exp MTP shortlist requested device reuse for an unsynced lane");
        }
        return ShortlistStageAction::ReuseDevice;
    }
    if (tail.size() > shortlist::capacity)
        throw std::invalid_argument("Qwen4Exp MTP shortlist exceeds capacity");
    return ShortlistStageAction::UploadAndSync;
}

#ifdef __CUDACC__
#define NINFER_HD __host__ __device__
#else
#define NINFER_HD
#endif

// Control/EOS tokens may trigger a mid-verify stop truncation on host. Skipping optimistic
// in-place commit for rows that produce a control/EOS token before their final verified slot
// leaves the pre-round StateImage untouched so host CommitGraph can commit the exact prefix.
NINFER_HD inline bool is_optimistic_stop_token(TokenId id, TokenId eos) noexcept {
    return id == eos || (id >= shortlist::control_first && id <= shortlist::control_last);
}

NINFER_HD inline bool can_optimistically_commit_row(std::int64_t source, std::int64_t destination,
                                                    TokenId eos, const TokenId* tokens,
                                                    std::int32_t count) noexcept {
    if (count <= 0) return false;
    if (count > 1 && source == destination) {
        for (std::int32_t j = 0; j < count - 1; ++j)
            if (is_optimistic_stop_token(tokens[j], eos)) return false;
    }
    return true;
}

#undef NINFER_HD

struct OptimisticCommitHandles {
    cudaGraphConditionalHandle commit_state  = {};
    cudaGraphConditionalHandle repair        = {};
    cudaGraphConditionalHandle commit_tail   = {};
    cudaGraphConditionalHandle commit_counts = {};
};

struct OptimisticCommitArgs {
    const std::int32_t* optimistic_enabled     = nullptr;
    const std::int32_t* live_rows              = nullptr;
    const std::int32_t* base_positions         = nullptr;
    const std::int32_t* mtp_frontiers          = nullptr;
    const std::int32_t* mtp_extents            = nullptr;
    const std::int64_t* source_offsets         = nullptr;
    const std::int64_t* destination_offsets    = nullptr;
    const std::int32_t* penalty_flags          = nullptr;
    const std::int32_t* output_counts          = nullptr;
    const TokenId* sampled_ids                 = nullptr;
    std::int64_t* commit_destination_offsets   = nullptr;
    std::int32_t* accepted_columns             = nullptr;
    std::int32_t* count_columns                = nullptr;
    std::int32_t* commit_live_rows             = nullptr;
    std::int32_t* last_columns                 = nullptr;
    std::int32_t* active_columns               = nullptr;
    std::int32_t* skip_first                   = nullptr;
    std::int32_t* history_base_positions       = nullptr;
    std::int32_t batch                         = 0;
    std::int32_t width                         = 0;
    TokenId eos_token                          = 0;
    OptimisticCommitHandles handles            = {};
};

void launch_shortlist_sync_lane(std::int32_t* lane_tail, std::uint32_t* lane_seen,
                                std::int32_t* lane_meta, std::int32_t count,
                                std::int32_t public_tokens, std::int32_t seen_words,
                                CudaExecutionView cuda);

void launch_shortlist_gather(const std::int32_t* lane_tails, const std::int32_t* live_rows,
                             const std::int32_t* count_slots, std::int32_t* shortlist_ids,
                             std::int32_t batch, std::int32_t max_concurrency,
                             CudaExecutionView cuda);

void launch_shortlist_append(const TokenId* sampled_ids, const std::int32_t* accepted_columns,
                             const std::int32_t* count_slots, std::int32_t* lane_tails,
                             std::uint32_t* lane_seen, std::int32_t* lane_meta,
                             std::int32_t batch, std::int32_t width,
                             std::int32_t max_concurrency, std::int32_t public_tokens,
                             std::int32_t seen_words, CudaExecutionView cuda);

void launch_prepare_optimistic_commit(const OptimisticCommitArgs& args, CudaExecutionView cuda);

void launch_prepare_dflash2_proposal_branch(const std::int32_t* skip_proposal,
                                            cudaGraphConditionalHandle run_drafter,
                                            cudaGraphConditionalHandle run_lookup_only,
                                            CudaExecutionView cuda);

void launch_dflash2_lookup_bypass(const TokenId* lookup_ids, const std::int32_t* lookup_lengths,
                                  const std::int32_t* live_rows, TokenId* candidate_ids,
                                  TokenId* drafts, float* proposal_q, float* confidence,
                                  std::int32_t steps, std::int32_t top_k, std::int32_t batch,
                                  CudaExecutionView cuda);

} // namespace ninfer::models::qwen4_exp::detail
