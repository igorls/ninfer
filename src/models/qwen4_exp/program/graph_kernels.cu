#include "models/qwen4_exp/program/graph_kernels.h"

#include <climits>

namespace ninfer::models::qwen4_exp::detail {
namespace {

__global__ void shortlist_sync_lane_kernel(std::int32_t* lane_tail, std::uint32_t* lane_seen,
                                           std::int32_t* lane_meta, std::int32_t count,
                                           std::int32_t public_tokens, std::int32_t seen_words) {
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < seen_words; i += static_cast<int>(blockDim.x)) lane_seen[i] = 0u;
    for (int i = count + tid; i < shortlist::capacity; i += static_cast<int>(blockDim.x))
        lane_tail[i] = -1;
    __syncthreads();
    for (int i = tid; i < count; i += static_cast<int>(blockDim.x)) {
        const std::int32_t id = lane_tail[i];
        if (id >= 0 && id < public_tokens)
            atomicOr(&lane_seen[id >> 5], 1u << (static_cast<unsigned>(id) & 31u));
    }
    if (tid == 0) {
        lane_meta[0] = count;
        lane_meta[1] = 0;
    }
}

__global__ void shortlist_gather_kernel(const std::int32_t* lane_tails,
                                        const std::int32_t* live_rows,
                                        const std::int32_t* count_slots,
                                        std::int32_t* shortlist_ids, std::int32_t max_concurrency) {
    const int b      = static_cast<int>(blockIdx.x);
    const int tid    = static_cast<int>(threadIdx.x);
    const int lane   = live_rows[b] != 0 ? count_slots[b] : -1;
    auto* dst        = shortlist_ids + static_cast<std::size_t>(b) * shortlist::rows + shortlist::fixed;
    if (lane < 0 || lane >= max_concurrency) {
        for (int i = tid; i < shortlist::capacity; i += static_cast<int>(blockDim.x)) dst[i] = -1;
        return;
    }
    const auto* src = lane_tails + static_cast<std::size_t>(lane) * shortlist::capacity;
    for (int i = tid; i < shortlist::capacity; i += static_cast<int>(blockDim.x)) dst[i] = src[i];
}

__global__ void shortlist_append_kernel(const TokenId* sampled_ids,
                                        const std::int32_t* accepted_columns,
                                        const std::int32_t* count_slots, std::int32_t* lane_tails,
                                        std::uint32_t* lane_seen, std::int32_t* lane_meta,
                                        std::int32_t width, std::int32_t max_concurrency,
                                        std::int32_t public_tokens, std::int32_t seen_words) {
    const int b               = static_cast<int>(blockIdx.x);
    const std::int32_t count0 = accepted_columns[b];
    const std::int32_t lane   = count_slots[b];
    if (count0 <= 0 || lane < 0 || lane >= max_concurrency) return;
    auto* tail         = lane_tails + static_cast<std::size_t>(lane) * shortlist::capacity;
    auto* seen         = lane_seen + static_cast<std::size_t>(lane) * seen_words;
    std::int32_t count = lane_meta[2 * lane + 0];
    std::int32_t next  = lane_meta[2 * lane + 1];
    const int limit    = count0 < width ? count0 : width;
    for (int j = 0; j < limit; ++j) {
        const TokenId id = sampled_ids[j + width * b];
        if (id < shortlist::base_rows || id >= public_tokens ||
            (id >= shortlist::control_first && id <= shortlist::control_last))
            continue;
        const std::uint32_t bit = 1u << (static_cast<unsigned>(id) & 31u);
        if (seen[id >> 5] & bit) continue;
        if (count == shortlist::capacity) {
            const TokenId evicted = tail[next];
            if (evicted >= 0 && evicted < public_tokens)
                seen[evicted >> 5] &= ~(1u << (static_cast<unsigned>(evicted) & 31u));
            tail[next] = id;
            next       = (next + 1 == shortlist::capacity) ? 0 : (next + 1);
        } else {
            tail[count++] = id;
        }
        seen[id >> 5] |= bit;
    }
    lane_meta[2 * lane + 0] = count;
    lane_meta[2 * lane + 1] = next;
}

__global__ void prepare_optimistic_commit_kernel(OptimisticCommitArgs args) {
    if (*args.optimistic_enabled == 0) {
        if (args.handles.commit_state) cudaGraphSetConditional(args.handles.commit_state, 0u);
        if (args.handles.repair) cudaGraphSetConditional(args.handles.repair, 0u);
        if (args.handles.commit_tail) cudaGraphSetConditional(args.handles.commit_tail, 0u);
        if (args.handles.commit_counts) cudaGraphSetConditional(args.handles.commit_counts, 0u);
        return;
    }
    bool any_commit  = false;
    bool need_repair = false;
    bool need_counts = false;
    for (std::int32_t b = 0; b < args.batch; ++b) {
        args.accepted_columns[b]           = 0;
        args.count_columns[b]              = 0;
        args.commit_live_rows[b]           = 0;
        args.last_columns[b]               = -1;
        if (args.active_columns != nullptr) args.active_columns[b] = -1;
        args.commit_destination_offsets[b] = -1;
        if (args.skip_first != nullptr) args.skip_first[b] = 0;
        if (args.history_base_positions != nullptr) args.history_base_positions[b] = 0;
        if (args.live_rows[b] == 0) continue;
        std::int32_t cnt =
            (args.width > 1 && args.output_counts != nullptr) ? args.output_counts[b] : 1;
        if (cnt < 1 || cnt > args.width) continue;
        if (!can_optimistically_commit_row(args.source_offsets[b], args.destination_offsets[b],
                                           args.eos_token, args.sampled_ids + args.width * b, cnt))
            continue;
        args.accepted_columns[b]           = cnt;
        args.commit_live_rows[b]           = 1;
        args.count_columns[b]              = args.penalty_flags[b] ? cnt : 0;
        args.last_columns[b]               = cnt - 1;
        if (args.active_columns != nullptr) args.active_columns[b] = 0;
        args.commit_destination_offsets[b] = args.destination_offsets[b];
        if (args.handles.repair && args.mtp_extents != nullptr) {
            const std::uint32_t f        = static_cast<std::uint32_t>(args.base_positions[b]);
            const std::uint32_t mtp_f    = args.mtp_frontiers != nullptr
                                               ? static_cast<std::uint32_t>(args.mtp_frontiers[b])
                                               : (f ? (f - 1u) : 0u);
            const std::uint32_t end_main = f + static_cast<std::uint32_t>(cnt);
            const std::uint32_t end_mtp  = end_main ? (end_main - 1u) : 0u;
            const std::uint32_t pairs    = end_mtp > mtp_f ? (end_mtp - mtp_f) : 0u;
            const std::uint32_t reused =
                (f != 0u && mtp_f == f - 1u && cnt > 0 && args.width > 1 && args.mtp_extents[b] > 0)
                    ? 1u
                    : 0u;
            if (args.skip_first != nullptr)
                args.skip_first[b] = (f == 0u) ? 1 : static_cast<std::int32_t>(reused);
            if (args.history_base_positions != nullptr)
                args.history_base_positions[b] = static_cast<std::int32_t>(mtp_f + reused);
            need_repair |= (pairs > reused);
        }
        any_commit = true;
        need_counts |= (args.count_columns[b] != 0);
    }
    if (args.handles.commit_state)
        cudaGraphSetConditional(args.handles.commit_state,
                                (any_commit && args.width > 1) ? 1u : 0u);
    if (args.handles.repair)
        cudaGraphSetConditional(args.handles.repair, (any_commit && need_repair) ? 1u : 0u);
    if (args.handles.commit_tail)
        cudaGraphSetConditional(args.handles.commit_tail, any_commit ? 1u : 0u);
    if (args.handles.commit_counts)
        cudaGraphSetConditional(args.handles.commit_counts, (any_commit && need_counts) ? 1u : 0u);
}

__global__ void prepare_dflash2_proposal_branch_kernel(
    const std::int32_t* skip_proposal, cudaGraphConditionalHandle run_drafter,
    cudaGraphConditionalHandle run_lookup_only) {
    const bool skip = (*skip_proposal != 0);
    if (run_drafter) cudaGraphSetConditional(run_drafter, skip ? 0u : 1u);
    if (run_lookup_only) cudaGraphSetConditional(run_lookup_only, skip ? 1u : 0u);
}

__global__ __launch_bounds__(32) void dflash2_lookup_bypass_kernel(
    const TokenId* __restrict__ lookup_ids, const std::int32_t* __restrict__ lookup_lengths,
    const std::int32_t* __restrict__ live_rows, TokenId* __restrict__ candidate_ids,
    TokenId* __restrict__ drafts, float* __restrict__ proposal_q, float* __restrict__ confidence,
    std::int32_t steps, std::int32_t top_k) {
    const int b    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const bool live = (live_rows == nullptr) || (live_rows[b] != 0);
    const int len   = live ? min(max(lookup_lengths[b], 0), steps) : 0;
    for (int i = 0; i < steps; ++i) {
        const std::int64_t col = static_cast<std::int64_t>(b) * steps + i;
        const bool active      = (i < len);
        const TokenId tok      = active ? lookup_ids[col] : TokenId{0};
        if (lane == 0) {
            drafts[col] = tok;
            if (confidence != nullptr) confidence[col] = active ? 1.0f : 0.0f;
        }
        for (int k = lane; k < top_k; k += 32) {
            candidate_ids[col * top_k + k] = (active && k == 0) ? tok : INT_MAX;
            proposal_q[col * top_k + k]    = (active && k == 0) ? 1.0f : 0.0f;
        }
    }
}

} // namespace

void launch_shortlist_sync_lane(std::int32_t* lane_tail, std::uint32_t* lane_seen,
                                std::int32_t* lane_meta, std::int32_t count,
                                std::int32_t public_tokens, std::int32_t seen_words,
                                CudaExecutionView cuda) {
    shortlist_sync_lane_kernel<<<1, 256, 0, cuda.stream()>>>(lane_tail, lane_seen, lane_meta, count,
                                                             public_tokens, seen_words);
    CUDA_CHECK(cudaGetLastError());
}

void launch_shortlist_gather(const std::int32_t* lane_tails, const std::int32_t* live_rows,
                             const std::int32_t* count_slots, std::int32_t* shortlist_ids,
                             std::int32_t batch, std::int32_t max_concurrency,
                             CudaExecutionView cuda) {
    if (batch <= 0) return;
    shortlist_gather_kernel<<<static_cast<unsigned>(batch), 256, 0, cuda.stream()>>>(
        lane_tails, live_rows, count_slots, shortlist_ids, max_concurrency);
    CUDA_CHECK(cudaGetLastError());
}

void launch_shortlist_append(const TokenId* sampled_ids, const std::int32_t* accepted_columns,
                             const std::int32_t* count_slots, std::int32_t* lane_tails,
                             std::uint32_t* lane_seen, std::int32_t* lane_meta,
                             std::int32_t batch, std::int32_t width,
                             std::int32_t max_concurrency, std::int32_t public_tokens,
                             std::int32_t seen_words, CudaExecutionView cuda) {
    if (batch <= 0 || width <= 0) return;
    shortlist_append_kernel<<<static_cast<unsigned>(batch), 1, 0, cuda.stream()>>>(
        sampled_ids, accepted_columns, count_slots, lane_tails, lane_seen, lane_meta, width,
        max_concurrency, public_tokens, seen_words);
    CUDA_CHECK(cudaGetLastError());
}

void launch_prepare_optimistic_commit(const OptimisticCommitArgs& args, CudaExecutionView cuda) {
    prepare_optimistic_commit_kernel<<<1, 1, 0, cuda.stream()>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

void launch_prepare_dflash2_proposal_branch(const std::int32_t* skip_proposal,
                                            cudaGraphConditionalHandle run_drafter,
                                            cudaGraphConditionalHandle run_lookup_only,
                                            CudaExecutionView cuda) {
    prepare_dflash2_proposal_branch_kernel<<<1, 1, 0, cuda.stream()>>>(skip_proposal, run_drafter,
                                                                       run_lookup_only);
    CUDA_CHECK(cudaGetLastError());
}

void launch_dflash2_lookup_bypass(const TokenId* lookup_ids, const std::int32_t* lookup_lengths,
                                  const std::int32_t* live_rows, TokenId* candidate_ids,
                                  TokenId* drafts, float* proposal_q, float* confidence,
                                  std::int32_t steps, std::int32_t top_k, std::int32_t batch,
                                  CudaExecutionView cuda) {
    if (batch <= 0 || steps <= 0 || top_k <= 0) return;
    dflash2_lookup_bypass_kernel<<<static_cast<unsigned>(batch), 32, 0, cuda.stream()>>>(
        lookup_ids, lookup_lengths, live_rows, candidate_ids, drafts, proposal_q, confidence, steps,
        top_k);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::qwen4_exp::detail
