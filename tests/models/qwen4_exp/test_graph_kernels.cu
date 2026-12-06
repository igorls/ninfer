#include "core/buffer.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "models/qwen4_exp/program/graph_kernels.h"
#include "models/qwen4_exp/shortlist.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace ninfer;
namespace q4        = models::qwen4_exp;
namespace shortlist = q4::shortlist;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

__global__ void bump(std::uint32_t* counter) { *counter += 1u; }

void check_device_shortlist_ring(DeviceContext& device) {
    constexpr std::int32_t kPublicTokens  = shortlist::control_last + 1;
    constexpr std::int32_t kSeenWords     = (kPublicTokens + 31) / 32;
    constexpr std::int32_t kMaxConcurrency = 4;
    constexpr std::int32_t kBatch         = 2;
    constexpr std::int32_t kWidth         = 3;

    const auto cuda = device.execution_view();

    DeviceBuffer lane_tails_buf(device.device(),
                                std::size_t(shortlist::capacity) * kMaxConcurrency * sizeof(std::int32_t));
    DeviceBuffer lane_seen_buf(device.device(),
                               std::size_t(kSeenWords) * kMaxConcurrency * sizeof(std::uint32_t));
    DeviceBuffer lane_meta_buf(device.device(), 2 * kMaxConcurrency * sizeof(std::int32_t));
    DeviceBuffer shortlist_ids_buf(device.device(),
                                   std::size_t(shortlist::rows) * kBatch * sizeof(std::int32_t));
    DeviceBuffer live_buf(device.device(), kBatch * sizeof(std::int32_t));
    DeviceBuffer slots_buf(device.device(), kBatch * sizeof(std::int32_t));
    DeviceBuffer sampled_buf(device.device(), kWidth * kBatch * sizeof(TokenId));
    DeviceBuffer accepted_buf(device.device(), kBatch * sizeof(std::int32_t));

    auto* lane_tails    = static_cast<std::int32_t*>(lane_tails_buf.data());
    auto* lane_seen     = static_cast<std::uint32_t*>(lane_seen_buf.data());
    auto* lane_meta     = static_cast<std::int32_t*>(lane_meta_buf.data());
    auto* shortlist_ids = static_cast<std::int32_t*>(shortlist_ids_buf.data());
    auto* live_rows     = static_cast<std::int32_t*>(live_buf.data());
    auto* count_slots   = static_cast<std::int32_t*>(slots_buf.data());
    auto* sampled_ids   = static_cast<TokenId*>(sampled_buf.data());
    auto* accepted      = static_cast<std::int32_t*>(accepted_buf.data());

    // Build reference rare token sequence exceeding ring capacity.
    std::vector<TokenId> rare;
    rare.reserve(shortlist::capacity + 5);
    for (TokenId id = shortlist::base_rows; rare.size() < shortlist::capacity + 5; ++id) {
        if (id >= shortlist::control_first && id <= shortlist::control_last) continue;
        rare.push_back(id);
    }

    // Seed lane 2 with initial prompt history matching CPU shortlist::History.
    const std::vector<TokenId> initial_prompt{0, rare[0], rare[1], shortlist::control_first, rare[0]};
    models::context::RequestLedger ledger(initial_prompt);
    ledger.reserve_output(shortlist::capacity + 32);
    shortlist::History cpu_history;
    cpu_history.update(ledger, kPublicTokens);
    require(cpu_history.ids.size() == 2 && cpu_history.ids[0] == rare[0] &&
                cpu_history.ids[1] == rare[1],
            "unexpected initial CPU shortlist");

    for (std::int32_t lane = 0; lane < kMaxConcurrency; ++lane) {
        q4::detail::launch_shortlist_sync_lane(lane_tails + lane * shortlist::capacity,
                                               lane_seen + lane * kSeenWords, lane_meta + 2 * lane,
                                               0, kPublicTokens, kSeenWords, cuda);
    }
    CUDA_CHECK(cudaMemcpyAsync(lane_tails + 2 * shortlist::capacity, cpu_history.ids.data(),
                               cpu_history.ids.size() * sizeof(TokenId), cudaMemcpyHostToDevice,
                               cuda.stream()));
    q4::detail::launch_shortlist_sync_lane(lane_tails + 2 * shortlist::capacity,
                                           lane_seen + 2 * kSeenWords, lane_meta + 4,
                                           static_cast<std::int32_t>(cpu_history.ids.size()),
                                           kPublicTokens, kSeenWords, cuda);

    // Append tokens across multiple rounds, including wrap-around eviction and re-insertion.
    const std::array<std::int32_t, kBatch> host_live{1, 0};
    const std::array<std::int32_t, kBatch> host_slots{2, 0};
    CUDA_CHECK(cudaMemcpyAsync(live_rows, host_live.data(), sizeof(host_live),
                               cudaMemcpyHostToDevice, cuda.stream()));
    CUDA_CHECK(cudaMemcpyAsync(count_slots, host_slots.data(), sizeof(host_slots),
                               cudaMemcpyHostToDevice, cuda.stream()));

    std::size_t cursor = 2;
    while (cursor < rare.size()) {
        std::array<TokenId, kWidth * kBatch> batch_tokens{};
        std::array<std::int32_t, kBatch> batch_accepted{0, 0};
        const std::size_t step = std::min<std::size_t>(kWidth, rare.size() - cursor);
        std::vector<TokenId> round_tokens;
        for (std::size_t j = 0; j < step; ++j) {
            batch_tokens[j] = rare[cursor + j];
            round_tokens.push_back(rare[cursor + j]);
        }
        batch_accepted[0] = static_cast<std::int32_t>(step);
        cursor += step;

        ledger.append(round_tokens);
        cpu_history.update(ledger, kPublicTokens);

        CUDA_CHECK(cudaMemcpyAsync(sampled_ids, batch_tokens.data(), sizeof(batch_tokens),
                                   cudaMemcpyHostToDevice, cuda.stream()));
        CUDA_CHECK(cudaMemcpyAsync(accepted, batch_accepted.data(), sizeof(batch_accepted),
                                   cudaMemcpyHostToDevice, cuda.stream()));
        q4::detail::launch_shortlist_append(sampled_ids, accepted, count_slots, lane_tails,
                                            lane_seen, lane_meta, kBatch, kWidth, kMaxConcurrency,
                                            kPublicTokens, kSeenWords, cuda);
    }

    // Re-insert evicted rare[0] plus duplicate and fixed tokens.
    {
        const std::array<TokenId, kWidth * kBatch> batch_tokens{rare[0], 42, shortlist::control_last,
                                                                0,       0,  0};
        const std::array<std::int32_t, kBatch> batch_accepted{3, 0};
        const std::array<TokenId, 3> host_step{rare[0], 42, shortlist::control_last};
        ledger.append(host_step);
        cpu_history.update(ledger, kPublicTokens);
        CUDA_CHECK(cudaMemcpyAsync(sampled_ids, batch_tokens.data(), sizeof(batch_tokens),
                                   cudaMemcpyHostToDevice, cuda.stream()));
        CUDA_CHECK(cudaMemcpyAsync(accepted, batch_accepted.data(), sizeof(batch_accepted),
                                   cudaMemcpyHostToDevice, cuda.stream()));
        q4::detail::launch_shortlist_append(sampled_ids, accepted, count_slots, lane_tails,
                                            lane_seen, lane_meta, kBatch, kWidth, kMaxConcurrency,
                                            kPublicTokens, kSeenWords, cuda);
    }

    // Gather lane 2 into batch row 0 and verify inactive row 1 is padded with -1.
    q4::detail::launch_shortlist_gather(lane_tails, live_rows, count_slots, shortlist_ids, kBatch,
                                        kMaxConcurrency, cuda);
    device.synchronize();

    std::vector<TokenId> gpu_row0(shortlist::capacity), gpu_row1(shortlist::capacity);
    CUDA_CHECK(cudaMemcpy(gpu_row0.data(), shortlist_ids + shortlist::fixed,
                          shortlist::capacity * sizeof(TokenId), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_row1.data(), shortlist_ids + shortlist::rows + shortlist::fixed,
                          shortlist::capacity * sizeof(TokenId), cudaMemcpyDeviceToHost));

    require(cpu_history.ids.size() == shortlist::capacity, "CPU shortlist did not saturate");
    require(std::equal(cpu_history.ids.begin(), cpu_history.ids.end(), gpu_row0.begin()),
            "GPU device ring shortlist diverged from CPU oracle");
    require(std::ranges::all_of(gpu_row1, [](TokenId id) { return id == -1; }),
            "inactive shortlist gather row was not padded with -1");

    // Simulate lane reassignment (lane 2 -> lane 1) and verify full resync restores exact GPU ring.
    CUDA_CHECK(cudaMemcpyAsync(lane_tails + 1 * shortlist::capacity, cpu_history.ids.data(),
                               cpu_history.ids.size() * sizeof(TokenId), cudaMemcpyHostToDevice,
                               cuda.stream()));
    q4::detail::launch_shortlist_sync_lane(lane_tails + 1 * shortlist::capacity,
                                           lane_seen + 1 * kSeenWords, lane_meta + 2,
                                           static_cast<std::int32_t>(cpu_history.ids.size()),
                                           kPublicTokens, kSeenWords, cuda);
    const std::array<std::int32_t, kBatch> reassigned_slots{1, 0};
    CUDA_CHECK(cudaMemcpyAsync(count_slots, reassigned_slots.data(), sizeof(reassigned_slots),
                               cudaMemcpyHostToDevice, cuda.stream()));
    q4::detail::launch_shortlist_gather(lane_tails, live_rows, count_slots, shortlist_ids, kBatch,
                                        kMaxConcurrency, cuda);
    device.synchronize();
    CUDA_CHECK(cudaMemcpy(gpu_row0.data(), shortlist_ids + shortlist::fixed,
                          shortlist::capacity * sizeof(TokenId), cudaMemcpyDeviceToHost));
    require(std::equal(cpu_history.ids.begin(), cpu_history.ids.end(), gpu_row0.begin()),
            "GPU shortlist resync after lane reassignment diverged from CPU oracle");
}

void check_optimistic_commit_conditional_graph(DeviceContext& device) {
    constexpr std::int32_t kBatch = 2;
    constexpr std::int32_t kWidth = 3;
    constexpr TokenId kEos        = shortlist::control_first;
    const auto cuda               = device.execution_view();

    DeviceBuffer enabled_buf(device.device(), sizeof(std::int32_t));
    DeviceBuffer live_buf(device.device(), kBatch * sizeof(std::int32_t));
    DeviceBuffer base_pos_buf(device.device(), kBatch * sizeof(std::int32_t));
    DeviceBuffer mtp_frontier_buf(device.device(), kBatch * sizeof(std::int32_t));
    DeviceBuffer extents_buf(device.device(), kBatch * sizeof(std::int32_t));
    DeviceBuffer src_buf(device.device(), kBatch * sizeof(std::int64_t));
    DeviceBuffer dst_buf(device.device(), kBatch * sizeof(std::int64_t));
    DeviceBuffer pen_buf(device.device(), kBatch * sizeof(std::int32_t));
    DeviceBuffer out_cnt_buf(device.device(), kBatch * sizeof(std::int32_t));
    DeviceBuffer sampled_buf(device.device(), kWidth * kBatch * sizeof(TokenId));

    DeviceBuffer c_dst_buf(device.device(), kBatch * sizeof(std::int64_t));
    DeviceBuffer c_acc_buf(device.device(), kBatch * sizeof(std::int32_t));
    DeviceBuffer c_cnt_buf(device.device(), kBatch * sizeof(std::int32_t));
    DeviceBuffer c_live_buf(device.device(), kBatch * sizeof(std::int32_t));
    DeviceBuffer c_last_buf(device.device(), kBatch * sizeof(std::int32_t));
    DeviceBuffer c_act_buf(device.device(), kBatch * sizeof(std::int32_t));
    DeviceBuffer c_skip_buf(device.device(), kBatch * sizeof(std::int32_t));
    DeviceBuffer c_base_buf(device.device(), kBatch * sizeof(std::int32_t));
    DeviceBuffer counters_buf(device.device(), 4 * sizeof(std::uint32_t));

    auto* counters = static_cast<std::uint32_t*>(counters_buf.data());

    DecodeGraphDefinition def;
    def.capture(cuda.stream(), [&] {
        q4::detail::OptimisticCommitHandles handles;
        handles.commit_state  = create_graph_conditional_handle(cuda.stream(), 0);
        handles.repair        = create_graph_conditional_handle(cuda.stream(), 0);
        handles.commit_tail   = create_graph_conditional_handle(cuda.stream(), 0);
        handles.commit_counts = create_graph_conditional_handle(cuda.stream(), 0);

        q4::detail::OptimisticCommitArgs args;
        args.optimistic_enabled  = static_cast<const std::int32_t*>(enabled_buf.data());
        args.live_rows           = static_cast<const std::int32_t*>(live_buf.data());
        args.base_positions      = static_cast<const std::int32_t*>(base_pos_buf.data());
        args.mtp_frontiers       = static_cast<const std::int32_t*>(mtp_frontier_buf.data());
        args.mtp_extents         = static_cast<const std::int32_t*>(extents_buf.data());
        args.source_offsets      = static_cast<const std::int64_t*>(src_buf.data());
        args.destination_offsets = static_cast<const std::int64_t*>(dst_buf.data());
        args.penalty_flags       = static_cast<const std::int32_t*>(pen_buf.data());
        args.output_counts       = static_cast<const std::int32_t*>(out_cnt_buf.data());
        args.sampled_ids         = static_cast<const TokenId*>(sampled_buf.data());
        args.commit_destination_offsets = static_cast<std::int64_t*>(c_dst_buf.data());
        args.accepted_columns           = static_cast<std::int32_t*>(c_acc_buf.data());
        args.count_columns              = static_cast<std::int32_t*>(c_cnt_buf.data());
        args.commit_live_rows           = static_cast<std::int32_t*>(c_live_buf.data());
        args.last_columns               = static_cast<std::int32_t*>(c_last_buf.data());
        args.active_columns             = static_cast<std::int32_t*>(c_act_buf.data());
        args.skip_first                 = static_cast<std::int32_t*>(c_skip_buf.data());
        args.history_base_positions     = static_cast<std::int32_t*>(c_base_buf.data());
        args.batch                      = kBatch;
        args.width                      = kWidth;
        args.eos_token                  = kEos;
        args.handles                    = handles;
        q4::detail::launch_prepare_optimistic_commit(args, cuda);

        append_graph_conditional_if(cuda.stream(), handles.commit_state,
                                    [&] { bump<<<1, 1, 0, cuda.stream()>>>(counters + 0); });
        append_graph_conditional_if(cuda.stream(), handles.repair,
                                    [&] { bump<<<1, 1, 0, cuda.stream()>>>(counters + 1); });
        append_graph_conditional_if(cuda.stream(), handles.commit_tail,
                                    [&] { bump<<<1, 1, 0, cuda.stream()>>>(counters + 2); });
        append_graph_conditional_if(cuda.stream(), handles.commit_counts,
                                    [&] { bump<<<1, 1, 0, cuda.stream()>>>(counters + 3); });
    });

    DecodeGraphExecutable exec;
    exec.instantiate(def);
    exec.upload(cuda.stream());

    const auto run_case = [&](std::int32_t enabled, std::array<std::int32_t, kBatch> live,
                              std::array<std::int32_t, kBatch> base_pos,
                              std::array<std::int32_t, kBatch> mtp_frontiers,
                              std::array<std::int32_t, kBatch> extents,
                              std::array<std::int64_t, kBatch> src,
                              std::array<std::int64_t, kBatch> dst,
                              std::array<std::int32_t, kBatch> pen,
                              std::array<std::int32_t, kBatch> counts,
                              std::array<TokenId, kWidth * kBatch> ids) {
        CUDA_CHECK(cudaMemsetAsync(counters, 0, 4 * sizeof(std::uint32_t), cuda.stream()));
        CUDA_CHECK(cudaMemcpyAsync(enabled_buf.data(), &enabled, sizeof(enabled),
                                   cudaMemcpyHostToDevice, cuda.stream()));
        CUDA_CHECK(cudaMemcpyAsync(live_buf.data(), live.data(), sizeof(live),
                                   cudaMemcpyHostToDevice, cuda.stream()));
        CUDA_CHECK(cudaMemcpyAsync(base_pos_buf.data(), base_pos.data(), sizeof(base_pos),
                                   cudaMemcpyHostToDevice, cuda.stream()));
        CUDA_CHECK(cudaMemcpyAsync(mtp_frontier_buf.data(), mtp_frontiers.data(),
                                   sizeof(mtp_frontiers), cudaMemcpyHostToDevice, cuda.stream()));
        CUDA_CHECK(cudaMemcpyAsync(extents_buf.data(), extents.data(), sizeof(extents),
                                   cudaMemcpyHostToDevice, cuda.stream()));
        CUDA_CHECK(cudaMemcpyAsync(src_buf.data(), src.data(), sizeof(src), cudaMemcpyHostToDevice,
                                   cuda.stream()));
        CUDA_CHECK(cudaMemcpyAsync(dst_buf.data(), dst.data(), sizeof(dst), cudaMemcpyHostToDevice,
                                   cuda.stream()));
        CUDA_CHECK(cudaMemcpyAsync(pen_buf.data(), pen.data(), sizeof(pen), cudaMemcpyHostToDevice,
                                   cuda.stream()));
        CUDA_CHECK(cudaMemcpyAsync(out_cnt_buf.data(), counts.data(), sizeof(counts),
                                   cudaMemcpyHostToDevice, cuda.stream()));
        CUDA_CHECK(cudaMemcpyAsync(sampled_buf.data(), ids.data(), sizeof(ids),
                                   cudaMemcpyHostToDevice, cuda.stream()));
        exec.launch(cuda.stream());
        device.synchronize();
        std::array<std::uint32_t, 4> got{};
        CUDA_CHECK(cudaMemcpy(got.data(), counters, sizeof(got), cudaMemcpyDeviceToHost));
        return got;
    };

    // Case 1: optimistic disabled -> all 4 conditional branches skipped.
    {
        const auto got = run_case(0, {1, 1}, {10, 10}, {9, 9}, {2, 2}, {0, 256}, {0, 256}, {0, 0},
                                  {3, 3}, {1, 2, 3, 4, 5, 6});
        require(got == std::array{0u, 0u, 0u, 0u}, "disabled optimistic commit ran a branch");
    }

    // Case 2: B=1, count=1 (no drafts accepted) -> commit_state & tail run, repair SKIPPED!
    {
        const auto got = run_case(1, {1, 0}, {10, 0}, {9, 0}, {2, 0}, {0, -1}, {0, -1}, {0, 0},
                                  {1, 0}, {11, 12, 13, 0, 0, 0});
        require(got == std::array{1u, 0u, 1u, 0u},
                "single-token acceptance did not skip mtp_history repair via cudaGraphCondTypeIf");
    }

    // Case 3: B=1, count=2 (1 draft accepted) + penalty -> all 4 branches run.
    {
        const auto got = run_case(1, {1, 0}, {10, 0}, {9, 0}, {2, 0}, {0, -1}, {0, -1}, {1, 0},
                                  {2, 0}, {11, 12, 13, 0, 0, 0});
        require(got == std::array{1u, 1u, 1u, 1u},
                "multi-token acceptance with penalty missed a conditional commit branch");
    }

    // Case 4: B=2 where row 0 hits EOS at slot 0 in-place (skipped!), row 1 accepts 3 normal tokens.
    {
        const auto got = run_case(1, {1, 1}, {10, 20}, {9, 19}, {2, 2}, {0, 256}, {0, 256}, {0, 0},
                                  {3, 3}, {kEos, 12, 13, 21, 22, 23});
        require(got == std::array{1u, 1u, 1u, 0u}, "partial EOS batch failed to commit normal row");
        std::array<std::int32_t, kBatch> got_acc{}, got_live{};
        CUDA_CHECK(cudaMemcpy(got_acc.data(), c_acc_buf.data(), sizeof(got_acc),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_live.data(), c_live_buf.data(), sizeof(got_live),
                              cudaMemcpyDeviceToHost));
        require(got_acc[0] == 0 && got_live[0] == 0 && got_acc[1] == 3 && got_live[1] == 1,
                "mid-verify EOS row was not skipped for host fallback");
    }

    // Case 5: Lagging mtp_frontier (f=10, mtp_f=7, cnt=1) -> reused=0, skip_first=0,
    // history_base_positions=7, and repair MUST run!
    {
        const auto got = run_case(1, {1, 0}, {10, 0}, {7, 0}, {2, 0}, {0, -1}, {0, -1}, {0, 0},
                                  {1, 0}, {11, 12, 13, 0, 0, 0});
        require(got == std::array{1u, 1u, 1u, 0u},
                "lagging mtp_frontier did not trigger mtp_history repair");
        std::array<std::int32_t, kBatch> got_skip{}, got_base{};
        CUDA_CHECK(cudaMemcpy(got_skip.data(), c_skip_buf.data(), sizeof(got_skip),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_base.data(), c_base_buf.data(), sizeof(got_base),
                              cudaMemcpyDeviceToHost));
        require(got_skip[0] == 0 && got_base[0] == 7,
                "lagging mtp_frontier computed wrong skip_first or history_base_positions");
    }
}

void check_dflash2_lookup_bypass_conditional_graph(DeviceContext& device) {
    constexpr std::int32_t kBatch = 2;
    constexpr std::int32_t kSteps = 3;
    constexpr std::int32_t kTopK  = 16;

    const auto cuda   = device.execution_view();
    const auto stream = cuda.stream();

    DeviceBuffer skip_buf(device.device(), sizeof(std::int32_t));
    DeviceBuffer lookup_ids_buf(device.device(), kBatch * kSteps * sizeof(TokenId));
    DeviceBuffer lookup_len_buf(device.device(), kBatch * sizeof(std::int32_t));
    DeviceBuffer live_buf(device.device(), kBatch * sizeof(std::int32_t));
    DeviceBuffer cand_ids_buf(device.device(), kBatch * kSteps * kTopK * sizeof(TokenId));
    DeviceBuffer drafts_buf(device.device(), kBatch * kSteps * sizeof(TokenId));
    DeviceBuffer prop_q_buf(device.device(), kBatch * kSteps * kTopK * sizeof(float));
    DeviceBuffer conf_buf(device.device(), kBatch * kSteps * sizeof(float));
    DeviceBuffer counts_buf(device.device(), 2 * sizeof(std::uint32_t));

    auto* counts = static_cast<std::uint32_t*>(counts_buf.data());

    DecodeGraphDefinition def;
    def.capture(stream, [&] {
        const auto run_drafter     = create_graph_conditional_handle(stream, 1);
        const auto run_lookup_only = create_graph_conditional_handle(stream, 0);
        q4::detail::launch_prepare_dflash2_proposal_branch(
            static_cast<const std::int32_t*>(skip_buf.data()), run_drafter, run_lookup_only, cuda);
        append_graph_conditional_if(stream, run_drafter, [&] { bump<<<1, 1, 0, stream>>>(counts); });
        append_graph_conditional_if(stream, run_lookup_only, [&] {
            bump<<<1, 1, 0, stream>>>(counts + 1);
            q4::detail::launch_dflash2_lookup_bypass(
                static_cast<const TokenId*>(lookup_ids_buf.data()),
                static_cast<const std::int32_t*>(lookup_len_buf.data()),
                static_cast<const std::int32_t*>(live_buf.data()),
                static_cast<TokenId*>(cand_ids_buf.data()),
                static_cast<TokenId*>(drafts_buf.data()),
                static_cast<float*>(prop_q_buf.data()),
                static_cast<float*>(conf_buf.data()), kSteps, kTopK, kBatch, cuda);
        });
    });
    DecodeGraphExecutable exec;
    exec.instantiate(def);

    // Case 1: skip_proposal = 0 -> drafter branch runs, lookup bypass skipped.
    {
        const std::int32_t skip = 0;
        CUDA_CHECK(cudaMemsetAsync(counts_buf.data(), 0, counts_buf.size(), stream));
        CUDA_CHECK(cudaMemcpyAsync(skip_buf.data(), &skip, sizeof(skip), cudaMemcpyHostToDevice,
                                   stream));
        exec.launch(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::array<std::uint32_t, 2> got{};
        CUDA_CHECK(cudaMemcpy(got.data(), counts_buf.data(), sizeof(got), cudaMemcpyDeviceToHost));
        require(got == std::array{1u, 0u}, "skip=0 did not run drafter branch exclusively");
    }

    // Case 2: skip_proposal = 1 -> drafter skipped, lookup bypass populates live row 0 (len=2)
    // and zeroes inactive row 1 cleanly.
    {
        const std::int32_t skip = 1;
        const std::array<TokenId, kBatch * kSteps> h_lookup{101, 202, 303, 404, 505, 606};
        const std::array<std::int32_t, kBatch> h_len{2, 3};
        const std::array<std::int32_t, kBatch> h_live{1, 0};
        CUDA_CHECK(cudaMemsetAsync(counts_buf.data(), 0, counts_buf.size(), stream));
        CUDA_CHECK(cudaMemcpyAsync(skip_buf.data(), &skip, sizeof(skip), cudaMemcpyHostToDevice,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(lookup_ids_buf.data(), h_lookup.data(), sizeof(h_lookup),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(lookup_len_buf.data(), h_len.data(), sizeof(h_len),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(live_buf.data(), h_live.data(), sizeof(h_live),
                                   cudaMemcpyHostToDevice, stream));
        exec.launch(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::array<std::uint32_t, 2> got{};
        std::array<TokenId, kBatch * kSteps> got_drafts{};
        std::array<TokenId, kBatch * kSteps * kTopK> got_cand{};
        std::array<float, kBatch * kSteps * kTopK> got_q{};
        std::array<float, kBatch * kSteps> got_conf{};
        CUDA_CHECK(cudaMemcpy(got.data(), counts_buf.data(), sizeof(got), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_drafts.data(), drafts_buf.data(), sizeof(got_drafts),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_cand.data(), cand_ids_buf.data(), sizeof(got_cand),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_q.data(), prop_q_buf.data(), sizeof(got_q),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_conf.data(), conf_buf.data(), sizeof(got_conf),
                              cudaMemcpyDeviceToHost));
        require(got == std::array{0u, 1u}, "skip=1 did not bypass drafter via cudaGraphCondTypeIf");
        require(got_drafts == std::array<TokenId, 6>{101, 202, 0, 0, 0, 0},
                "lookup bypass wrote wrong drafts");
        require(got_conf == std::array<float, 6>{1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f},
                "lookup bypass wrote wrong confidences");
        for (int col = 0; col < 6; ++col) {
            const bool active = col < 2;
            const TokenId expected_id = active ? h_lookup[col] : INT_MAX;
            require(got_cand[col * kTopK + 0] == expected_id &&
                        got_q[col * kTopK + 0] == (active ? 1.0f : 0.0f),
                    "lookup bypass wrote wrong rank-0 sparse candidate/probability");
            for (int k = 1; k < kTopK; ++k) {
                require(got_cand[col * kTopK + k] == INT_MAX && got_q[col * kTopK + k] == 0.0f,
                        "lookup bypass left nonzero tail sparse candidate/probability");
            }
        }
    }
}

} // namespace

int main() {
    int count         = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && !count))
        return 77;
    try {
        CUDA_CHECK(status);
        DeviceContext device(0);
        check_device_shortlist_ring(device);
        check_optimistic_commit_conditional_graph(device);
        check_dflash2_lookup_bypass_conditional_graph(device);
        std::cout << "PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "qwen4_exp graph kernels test failed: " << error.what() << '\n';
        return 1;
    }
}
