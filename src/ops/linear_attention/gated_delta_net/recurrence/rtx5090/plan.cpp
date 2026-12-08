#include "ops/linear_attention/gated_delta_net/recurrence/plan.h"

#include <climits>

namespace ninfer::ops::detail::gated_delta_net {
int first_chunked_tokens(int /*qk_heads*/, int /*value_heads*/) { return 16; }

int max_packed_window_chunks(int /*qk_heads*/, int /*value_heads*/) { return INT_MAX; }

int select_ragged_value_tile(int /*qk_heads*/, int value_heads, int tokens, int segments,
                             int total_chunks, int multiprocessor_count) {
    // With kChunkSize=64, DV=16 fits in 46.5 KiB SMEM (2 CTAs/SM on sm_120a).
    // For single-segment prefill where DV=32 under-fills the SM grid (e.g. value_heads=32 ->
    // 128 CTAs on 170/188 SMs), DV=16 launches 256 CTAs for full SM occupancy and 2-CTA
    // latency hiding in a single resident pass.
    if (segments == 1 && value_heads > multiprocessor_count / 16 &&
        value_heads * (kStateDim / 32) < multiprocessor_count &&
        value_heads * (kStateDim / 16) <= 2 * multiprocessor_count) {
        return 16;
    }
    return select_value_tile_by_waves(value_heads, tokens, segments, total_chunks,
                                      multiprocessor_count);
}

} // namespace ninfer::ops::detail::gated_delta_net
