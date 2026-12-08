#include "models/qwen4_exp/program/internal.h"
#include "models/qwen4_exp/program/graph_kernels.h"
#include "models/qwen4_exp/state/continuation.h"
#include "models/qwen4_exp/execution/mtp.h"
#include "core/decode_graph.h"
#include "core/transfer.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/sequence.h"

namespace ninfer::models::qwen4_exp::detail {

void RankProgramImpl::append_shortlist_device(std::int32_t batch, std::int32_t width) {
    const auto& io = resources.buffers();
    if (!io.shortlist_lane_tails || !io.sampled_ids) return;
    const auto public_tokens = static_cast<std::int32_t>(parameters.profile->public_tokens);
    const auto seen_words    = (public_tokens + 31) / 32;
    launch_shortlist_append(
        static_cast<const TokenId*>(device_tensor(*io.sampled_ids).data),
        static_cast<const std::int32_t*>(device_tensor(io.batch.accepted_columns).data),
        static_cast<const std::int32_t*>(device_tensor(io.batch.count_slots).data),
        static_cast<std::int32_t*>(device_tensor(*io.shortlist_lane_tails).data),
        static_cast<std::uint32_t*>(device_tensor(*io.shortlist_lane_seen).data),
        static_cast<std::int32_t*>(device_tensor(*io.shortlist_lane_meta).data), batch, width,
        static_cast<std::int32_t>(shape.max_concurrency), public_tokens, seen_words, cuda);
}

bool RankProgramImpl::commit_mtp(const Commit& commit) {
    const auto rows     = compute->rows;
    const auto& buffers = resources.buffers();
    const auto batch    = static_cast<std::int32_t>(compute->physical.rows);
    auto* accepted      = static_cast<std::int32_t*>(host_tensor(buffers.batch.accepted_columns).data);
    auto* count_columns = static_cast<std::int32_t*>(host_tensor(buffers.batch.count_columns).data);
    auto* commit_live   = static_cast<std::int32_t*>(host_tensor(buffers.commit_live_rows).data);
    auto* destinations =
        static_cast<std::int64_t*>(host_tensor(buffers.commit_destination_offsets).data);
    auto* last       = static_cast<std::int32_t*>(host_tensor(buffers.mtp->last_columns).data);
    auto* active     = static_cast<std::int32_t*>(host_tensor(buffers.mtp->active_columns).data);
    const auto width = compute->tokens;
    auto* skip       = static_cast<std::int32_t*>(host_tensor(buffers.mtp->skip_first).data);
    auto* bases = static_cast<std::int32_t*>(host_tensor(buffers.mtp->history_base_positions).data);
    bool any = false, rebuild_history = false, count_tokens = false;
    for (int b = 0; b < batch; ++b) {
        accepted[b] = count_columns[b] = commit_live[b] = 0;
        last[b] = active[b] = -1;
        destinations[b]     = -1;
        skip[b] = bases[b] = 0;
    }
    const auto rank = parameters.profile->local.rank;
    const auto eos  = parameters.profile->config.text.ple.eos;
    for (std::size_t b = 0; b < rows.size(); ++b) {
        const auto& decision        = commit.rows[b];
        const auto lane             = rows[b].member.residency.lane.value;
        const auto& work_state      = rows[b].states.at(rank);
        const auto& commit_state    = decision.states.at(rank);
        const auto& produced_tokens = compute->result.rows[b].tokens;
        const bool gpu_committed    = compute->optimistic_commit &&
                                   can_optimistically_commit_row(
                                       work_state.source, work_state.destination, eos,
                                       produced_tokens.data(),
                                       static_cast<std::int32_t>(produced_tokens.size()));
        const bool optimistic_matched =
            gpu_committed && !decision.cancelled && !decision.failed &&
            decision.accepted == produced_tokens.size() &&
            commit_state.destination == work_state.destination;
        if (decision.cancelled || decision.failed) {
            lane_shortlist[lane].valid = false;
            continue;
        }
        if (optimistic_matched) {
            if (lane_shortlist[lane].valid) lane_shortlist[lane].synced_frontier += decision.accepted;
            continue;
        }
        if (gpu_committed) {
            // Rare truncation or destination redirect after optimistic GPU commit.
            lane_shortlist[lane].valid = false;
            if (work_state.source == commit_state.destination) {
                // In-place StateImage already advanced; row is terminal and will be released.
                continue;
            }
        }
        accepted[b] = static_cast<std::int32_t>(decision.accepted);
        if (!accepted[b]) continue;
        commit_live[b]   = 1;
        count_columns[b] = rows[b].sampling.presence_penalty || rows[b].sampling.frequency_penalty ||
                                   rows[b].sampling.repetition_penalty != 1.0F
                               ? decision.accepted
                               : 0;
        count_tokens |= count_columns[b] != 0;
        last[b]         = accepted[b] - 1;
        active[b]       = 0;
        destinations[b] = commit_state.destination;
        any             = true;
        const auto f     = rows[b].main_frontier;
        const auto pairs = mtp_history_frontier(f + decision.accepted) - rows[b].mtp_frontier;
        const std::uint32_t reused =
            f && decision.accepted && compute->verify && compute->verify->extents[b] > 0;
        skip[b]  = !f ? 1 : reused;
        bases[b] = rows[b].mtp_frontier + reused;
        rebuild_history |= pairs > reused;
        if (lane_shortlist[lane].valid) lane_shortlist[lane].synced_frontier += decision.accepted;
    }
    if (!any) return false;
    copy_bytes_async(
        buffers.commit_ingress.bind(resources.persistent()),
        resources.ingress().subspan(buffers.commit_ingress.offset - buffers.host_region.offset,
                                    buffers.commit_ingress.bytes),
        cuda);
    if (compute->graph)
        compute->active_graphs->commit(*compute->graph_route, rebuild_history, count_tokens);
    else
        execute_mtp_commit(batch, width, rebuild_history, count_tokens);
    return true;
}

void RankProgramImpl::execute_mtp_commit(std::int32_t batch, std::int32_t width,
                                         bool rebuild_history, bool count_tokens,
                                         const SectionRecorder& record_repair,
                                         const SectionRecorder& record_counts) {
    const auto& io      = resources.buffers();
    const auto& mtp     = *io.mtp;
    const auto k        = std::max(1, width - 1);
    const auto channels = dimension(parameters.profile->config.text.residual_width());
    const auto hidden   = dimension(parameters.profile->config.text.hidden);
    const auto row = [&](const TensorRegion& r) { return device_tensor(r).slice(0, 0, batch); };
    auto accepted  = row(io.batch.accepted_columns);
    auto live      = row(io.commit_live_rows);
    auto main      = resources.main_batch(width, batch, shape.max_context);
    main.destination_offsets = row(io.commit_destination_offsets);
    auto history       = resources.mtp_batch(history_control_view(mtp.history, k, batch), k, batch,
                                             shape.max_context);
    history.table_rows = row(mtp.draft_steps[0].table_rows);
    history.base_positions = row(mtp.history_base_positions);
    history.record_offsets = main.record_offsets;
    history.live_rows      = live;
    auto last = row(mtp.last_columns), active = row(mtp.active_columns);
    const auto sample       = packed_tensor(io.pending_sample, {hidden, width, batch});
    const auto conditioning = packed_tensor(*io.pending_conditioning, {channels, width, batch});
    auto aligned            = packed_tensor(mtp.alignment_conditioning, {channels, k, batch});
    if (width > 1) {
        const auto records = resources.main_records(width, batch);
        resources.replay(width).fold.execute(main.source_offsets, main.destination_offsets,
                                             accepted, cuda);
        ops::qsa_tail_extract(
            resources.states->main_tail(main.source_offsets),
            {records.keys, records.coordinates, main.base_positions, main.valid_columns}, accepted,
            resources.states->main_tail(main.destination_offsets), live, cuda);
        ops::ple_state_extract(
            resources.states->ple(main.source_offsets), {records.ple, main.valid_columns}, accepted,
            resources.states->ple(main.destination_offsets), live, cuda);
    }
    const auto tail       = mtp_working_tail(0, batch);
    const auto key_width  = dimension(parameters.profile->config.text.qsa.index_key_width());
    const auto tail_width = dimension(parameters.profile->config.text.qsa.compression - 1);
    const auto repair     = [&] {
        ops::prepare_causal_pairs({conditioning,
                                   packed_tensor(mtp.base_conditioning, {channels, batch}),
                                   main.ids,
                                   main.positions,
                                   main.rope_positions.view({width, 3, batch}),
                                   packed_tensor(mtp.previous_rope, {3, batch}),
                                   accepted,
                                   row(mtp.skip_first),
                                   {}},
                                  {aligned, history.ids, history.positions, history.valid_columns,
                                   history.rope_positions.view({k, 3, batch})},
                                  cuda);

        execution::mtp_history(parameters.profile->config.text, parameters.profile->local.qsa,
                               *parameters.mtp, {aligned, TokenPartition(k * batch)}, history, tail,
                               tail, resources.mtp->layer(0), {}, resources.workspace, cuda);
    };
    if (record_repair)
        record_repair(repair);
    else if (rebuild_history)
        repair();
    auto destination     = resources.states->mtp_tail(main.destination_offsets);
    const auto tail_slot = 0U;
    auto source_keys     = packed_tensor(mtp.tail_keys, {key_width, tail_width, batch, 3})
                           .slice(3, tail_slot, 1)
                           .view({key_width * tail_width, 1, batch});
    auto key_store               = destination.raw_keys;
    key_store.field.tensor.shape = {key_width * tail_width, 1, 1, 1};
    const auto coordinates       = packed_tensor(mtp.tail_coordinates, {3, batch, 3})
                                 .slice(2, tail_slot, 1)
                                 .view({3, 1, batch});
    const std::array fields{
        ops::StateColumnScatter{sample, last,
                                resources.states->sample_hidden(main.destination_offsets)},
        ops::StateColumnScatter{conditioning, last,
                                resources.states->conditioning(main.destination_offsets)},
        ops::StateColumnScatter{source_keys, active, key_store},
        ops::StateColumnScatter{coordinates, active, destination.first_rope}};
    ops::scatter_state_fields(fields, cuda);
    append_shortlist_device(batch, width);
    const auto update_counts = [&] {
        auto counts = device_tensor(*io.token_counts);
        ops::increment_token_counts_batch(packed_tensor(*io.sampled_ids, {width, batch}),
                                          row(io.batch.count_columns), row(io.batch.count_slots),
                                          counts, cuda);
    };
    if (record_counts)
        record_counts(update_counts);
    else if (count_tokens)
        update_counts();
}

void RankProgramImpl::execute_optimistic_mtp_commit(std::int32_t batch, std::int32_t width) {
    const auto& io      = resources.buffers();
    const auto& mtp     = *io.mtp;
    const auto stream   = cuda.stream();
    OptimisticCommitHandles handles;
    if (width > 1) handles.commit_state = create_graph_conditional_handle(stream, 0);
    handles.repair        = create_graph_conditional_handle(stream, 0);
    handles.commit_tail   = create_graph_conditional_handle(stream, 0);
    handles.commit_counts = create_graph_conditional_handle(stream, 0);

    OptimisticCommitArgs args;
    args.optimistic_enabled =
        static_cast<const std::int32_t*>(device_tensor(io.optimistic_commit_enabled).data);
    args.live_rows      = static_cast<const std::int32_t*>(device_tensor(io.batch.live_rows).data);
    args.base_positions = static_cast<const std::int32_t*>(device_tensor(io.batch.base_positions).data);
    args.mtp_frontiers  = static_cast<const std::int32_t*>(device_tensor(mtp.frontiers).data);
    args.mtp_extents    = static_cast<const std::int32_t*>(device_tensor(mtp.extents).data);
    args.source_offsets = static_cast<const std::int64_t*>(device_tensor(io.batch.source_offsets).data);
    args.destination_offsets =
        static_cast<const std::int64_t*>(device_tensor(io.batch.destination_offsets).data);
    args.penalty_flags = static_cast<const std::int32_t*>(device_tensor(io.penalty_flags).data);
    args.output_counts =
        width > 1 && io.output_counts
            ? static_cast<const std::int32_t*>(device_tensor(*io.output_counts).data)
            : nullptr;
    args.sampled_ids = static_cast<const TokenId*>(device_tensor(*io.sampled_ids).data);
    args.commit_destination_offsets =
        static_cast<std::int64_t*>(device_tensor(io.commit_destination_offsets).data);
    args.accepted_columns =
        static_cast<std::int32_t*>(device_tensor(io.batch.accepted_columns).data);
    args.count_columns = static_cast<std::int32_t*>(device_tensor(io.batch.count_columns).data);
    args.commit_live_rows = static_cast<std::int32_t*>(device_tensor(io.commit_live_rows).data);
    args.last_columns     = static_cast<std::int32_t*>(device_tensor(mtp.last_columns).data);
    args.active_columns   = static_cast<std::int32_t*>(device_tensor(mtp.active_columns).data);
    args.skip_first       = static_cast<std::int32_t*>(device_tensor(mtp.skip_first).data);
    args.history_base_positions =
        static_cast<std::int32_t*>(device_tensor(mtp.history_base_positions).data);
    args.batch     = batch;
    args.width     = width;
    args.eos_token = parameters.profile->config.text.ple.eos;
    args.handles   = handles;
    launch_prepare_optimistic_commit(args, cuda);

    if (width > 1) {
        append_graph_conditional_if(stream, handles.commit_state, [this, batch, width] {
            const auto& b_io = resources.buffers();
            const auto row = [&](const TensorRegion& r) { return device_tensor(r).slice(0, 0, batch); };
            auto accepted = row(b_io.batch.accepted_columns);
            auto live     = row(b_io.commit_live_rows);
            auto main     = resources.main_batch(width, batch, shape.max_context);
            main.destination_offsets = row(b_io.commit_destination_offsets);
            const auto records       = resources.main_records(width, batch);
            resources.replay(width).fold.execute(main.source_offsets, main.destination_offsets,
                                                 accepted, cuda);
            ops::qsa_tail_extract(
                resources.states->main_tail(main.source_offsets),
                {records.keys, records.coordinates, main.base_positions, main.valid_columns},
                accepted, resources.states->main_tail(main.destination_offsets), live, cuda);
            ops::ple_state_extract(
                resources.states->ple(main.source_offsets), {records.ple, main.valid_columns},
                accepted, resources.states->ple(main.destination_offsets), live, cuda);
        });
    }

    append_graph_conditional_if(stream, handles.repair, [this, batch, width] {
        const auto& b_io    = resources.buffers();
        const auto& b_mtp   = *b_io.mtp;
        const auto k        = std::max(1, width - 1);
        const auto channels = dimension(parameters.profile->config.text.residual_width());
        const auto row = [&](const TensorRegion& r) { return device_tensor(r).slice(0, 0, batch); };
        auto accepted  = row(b_io.batch.accepted_columns);
        auto live      = row(b_io.commit_live_rows);
        auto main      = resources.main_batch(width, batch, shape.max_context);
        auto history   = resources.mtp_batch(history_control_view(b_mtp.history, k, batch), k,
                                             batch, shape.max_context);
        history.table_rows     = row(b_mtp.draft_steps[0].table_rows);
        history.base_positions = row(b_mtp.history_base_positions);
        history.record_offsets = main.record_offsets;
        history.live_rows      = live;
        const auto conditioning =
            packed_tensor(*b_io.pending_conditioning, {channels, width, batch});
        auto aligned    = packed_tensor(b_mtp.alignment_conditioning, {channels, k, batch});
        const auto tail = mtp_working_tail(0, batch);
        ops::prepare_causal_pairs({conditioning,
                                   packed_tensor(b_mtp.base_conditioning, {channels, batch}),
                                   main.ids,
                                   main.positions,
                                   main.rope_positions.view({width, 3, batch}),
                                   packed_tensor(b_mtp.previous_rope, {3, batch}),
                                   accepted,
                                   row(b_mtp.skip_first),
                                   {}},
                                  {aligned, history.ids, history.positions, history.valid_columns,
                                   history.rope_positions.view({k, 3, batch})},
                                  cuda);
        execution::mtp_history(parameters.profile->config.text, parameters.profile->local.qsa,
                               *parameters.mtp, {aligned, TokenPartition(k * batch)}, history, tail,
                               tail, resources.mtp->layer(0), {}, resources.workspace, cuda);
    });

    append_graph_conditional_if(stream, handles.commit_tail, [this, batch, width] {
        const auto& b_io      = resources.buffers();
        const auto& b_mtp     = *b_io.mtp;
        const auto channels   = dimension(parameters.profile->config.text.residual_width());
        const auto hidden     = dimension(parameters.profile->config.text.hidden);
        const auto key_width  = dimension(parameters.profile->config.text.qsa.index_key_width());
        const auto tail_width = dimension(parameters.profile->config.text.qsa.compression - 1);
        const auto row = [&](const TensorRegion& r) { return device_tensor(r).slice(0, 0, batch); };
        auto dest_offsets = row(b_io.commit_destination_offsets);
        auto last         = row(b_mtp.last_columns);
        auto active       = row(b_mtp.active_columns);
        const auto sample = packed_tensor(b_io.pending_sample, {hidden, width, batch});
        const auto conditioning =
            packed_tensor(*b_io.pending_conditioning, {channels, width, batch});
        auto destination     = resources.states->mtp_tail(dest_offsets);
        const auto tail_slot = 0U;
        auto source_keys     = packed_tensor(b_mtp.tail_keys, {key_width, tail_width, batch, 3})
                               .slice(3, tail_slot, 1)
                               .view({key_width * tail_width, 1, batch});
        auto key_store               = destination.raw_keys;
        key_store.field.tensor.shape = {key_width * tail_width, 1, 1, 1};
        const auto coordinates       = packed_tensor(b_mtp.tail_coordinates, {3, batch, 3})
                                     .slice(2, tail_slot, 1)
                                     .view({3, 1, batch});
        const std::array fields{
            ops::StateColumnScatter{sample, last, resources.states->sample_hidden(dest_offsets)},
            ops::StateColumnScatter{conditioning, last,
                                    resources.states->conditioning(dest_offsets)},
            ops::StateColumnScatter{source_keys, active, key_store},
            ops::StateColumnScatter{coordinates, active, destination.first_rope}};
        ops::scatter_state_fields(fields, cuda);
        append_shortlist_device(batch, width);
    });

    append_graph_conditional_if(stream, handles.commit_counts, [this, batch, width] {
        const auto& b_io = resources.buffers();
        const auto row = [&](const TensorRegion& r) { return device_tensor(r).slice(0, 0, batch); };
        auto counts    = device_tensor(*b_io.token_counts);
        ops::increment_token_counts_batch(packed_tensor(*b_io.sampled_ids, {width, batch}),
                                          row(b_io.batch.count_columns),
                                          row(b_io.batch.count_slots), counts, cuda);
    });
}

void RankProgramImpl::append_dflash2_prefill_context() {
    const auto& f          = *compute;
    const auto& io         = resources.buffers();
    const auto& df         = *io.dflash2;
    const auto& drafter    = *parameters.dflash2_drafter;
    const auto feat_width  = dimension(drafter.config().feature_width());
    const auto window      = drafter.config().sliding_window;
    const auto rank        = parameters.profile->local.rank;

    if (f.packed) {
        const auto& packed = *f.packed;
        const bool any_exceeds_window =
            std::ranges::any_of(packed.segments, [&](std::uint32_t b) {
                return f.rows[b].ids.size() > window;
            });
        if (!any_exceeds_window) {
            auto features = device_tensor(df.prefill_features).slice(1, 0, f.tokens);
            drafter.append_context(features, packed.ragged, f.batch.positions,
                                   resources.states->dflash2_layers(f.batch.destination_offsets),
                                   resources.workspace, cuda);
            return;
        }
        // Slice the trailing <= sliding_window tokens per segment so no two writes collide
        // on the same cyclic ring slot (pos % sliding_window). Index distinct pinned host/device
        // slots per segment so async H2D transfers cannot race across iterations.
        auto all_features = device_tensor(df.prefill_features).slice(1, 0, f.tokens);
        auto* count_host  = static_cast<std::int32_t*>(host_tensor(df.extents).data);
        auto* dest_host   = static_cast<std::int64_t*>(host_tensor(io.commit_destination_offsets).data);
        auto counts_dev   = device_tensor(df.extents);
        auto dests_dev    = device_tensor(io.commit_destination_offsets);
        const auto capacity = std::min<std::size_t>(static_cast<std::size_t>(counts_dev.ne[0]),
                                                    static_cast<std::size_t>(dests_dev.ne[0]));
        if (packed.segments.size() > capacity || packed.segments.size() > f.physical.rows) {
            throw std::logic_error("packed DFlash2 segments exceed commit buffer capacity");
        }
        for (std::size_t s = 0; s < packed.segments.size(); ++s) {
            const std::uint32_t b = packed.segments[s];
            const auto seg_len    = static_cast<std::uint32_t>(f.rows[b].ids.size());
            if (!seg_len) continue;
            const auto tail    = std::min(seg_len, window);
            const auto seg_end = static_cast<std::uint32_t>(packed.last_columns[b] + 1);
            const auto begin   = seg_end - tail;
            count_host[s]      = static_cast<std::int32_t>(tail);
            dest_host[s]       = f.rows[b].states.at(rank).destination;
            auto count_dev     = counts_dev.slice(0, static_cast<int>(s), 1);
            auto dest_dev      = dests_dev.slice(0, static_cast<int>(s), 1);
            copy_bytes_async({count_dev.data, sizeof(std::int32_t), cuda.device()},
                             {count_host + s, sizeof(std::int32_t), Device::cpu(), true}, cuda);
            copy_bytes_async({dest_dev.data, sizeof(std::int64_t), cuda.device()},
                             {dest_host + s, sizeof(std::int64_t), Device::cpu(), true}, cuda);
            auto feat_slice =
                all_features.slice(1, begin, tail).view({feat_width, static_cast<int>(tail), 1});
            auto pos_slice =
                f.batch.positions.slice(0, begin, tail).view({static_cast<int>(tail), 1});
            drafter.append_context(feat_slice, pos_slice, count_dev,
                                   resources.states->dflash2_layers(dest_dev), {tail, tail},
                                   resources.workspace, cuda);
        }
        return;
    }

    if (f.sequence) {
        const auto tail  = std::min<std::uint32_t>(f.tokens, window);
        const auto begin = f.tokens - tail;
        auto* count_host = static_cast<std::int32_t*>(host_tensor(df.extents).data);
        auto count_dev   = device_tensor(df.extents).slice(0, 0, 1);
        *count_host      = static_cast<std::int32_t>(tail);
        copy_bytes_async({count_dev.data, sizeof(std::int32_t), cuda.device()},
                         {count_host, sizeof(std::int32_t), Device::cpu(), true}, cuda);
        auto feat_slice = device_tensor(df.prefill_features)
                              .slice(1, begin, tail)
                              .view({feat_width, static_cast<int>(tail), 1});
        auto pos_slice = f.batch.positions.slice(0, begin, tail).view({static_cast<int>(tail), 1});
        drafter.append_context(feat_slice, pos_slice, count_dev,
                               resources.states->dflash2_layers(f.batch.destination_offsets),
                               {tail, tail}, resources.workspace, cuda);
        return;
    }

    // Single-token non-sequence forward (e.g., 1-token Control batch).
    const auto batch = static_cast<std::int32_t>(f.physical.rows);
    const auto width = static_cast<std::int32_t>(f.tokens);
    auto features    = packed_tensor(df.pending_features, {feat_width, width, batch});
    drafter.append_context(features, f.batch.positions.view({width, batch}), f.batch.valid_columns,
                           resources.states->dflash2_layers(f.batch.destination_offsets),
                           {0U, static_cast<std::uint32_t>(width)}, resources.workspace, cuda);
}

bool RankProgramImpl::commit_dflash2(const Commit& commit) {
    const auto rows     = compute->rows;
    const auto& buffers = resources.buffers();
    const auto& df      = *buffers.dflash2;
    const auto batch    = static_cast<std::int32_t>(compute->physical.rows);
    auto* accepted      = static_cast<std::int32_t*>(host_tensor(buffers.batch.accepted_columns).data);
    auto* count_columns = static_cast<std::int32_t*>(host_tensor(buffers.batch.count_columns).data);
    auto* commit_live   = static_cast<std::int32_t*>(host_tensor(buffers.commit_live_rows).data);
    auto* destinations =
        static_cast<std::int64_t*>(host_tensor(buffers.commit_destination_offsets).data);
    auto* last       = static_cast<std::int32_t*>(host_tensor(df.last_columns).data);
    const auto width = static_cast<std::int32_t>(compute->tokens);
    bool any = false, count_tokens = false;
    for (int b = 0; b < batch; ++b) {
        accepted[b] = count_columns[b] = commit_live[b] = 0;
        last[b]                                         = -1;
        destinations[b]                                 = -1;
    }
    const auto rank = parameters.profile->local.rank;
    const auto eos  = parameters.profile->config.text.ple.eos;
    for (std::size_t b = 0; b < rows.size(); ++b) {
        const auto& decision        = commit.rows[b];
        const auto lane             = rows[b].member.residency.lane.value;
        const auto& work_state      = rows[b].states.at(rank);
        const auto& commit_state    = decision.states.at(rank);
        const auto& produced_tokens = compute->result.rows[b].tokens;
        const bool gpu_committed    = compute->optimistic_commit &&
                                   can_optimistically_commit_row(
                                       work_state.source, work_state.destination, eos,
                                       produced_tokens.data(),
                                       static_cast<std::int32_t>(produced_tokens.size()));
        const bool optimistic_matched =
            gpu_committed && !decision.cancelled && !decision.failed &&
            decision.accepted == produced_tokens.size() &&
            commit_state.destination == work_state.destination;
        if (decision.cancelled || decision.failed) {
            lane_shortlist[lane].valid = false;
            continue;
        }
        if (optimistic_matched) {
            if (lane_shortlist[lane].valid) lane_shortlist[lane].synced_frontier += decision.accepted;
            continue;
        }
        if (gpu_committed) {
            lane_shortlist[lane].valid = false;
            if (work_state.source == commit_state.destination) {
                // In-place StateImage already advanced; row is terminal and will be released.
                continue;
            }
        }
        accepted[b] = static_cast<std::int32_t>(decision.accepted);
        if (!accepted[b]) continue;
        commit_live[b]   = 1;
        count_columns[b] = rows[b].sampling.presence_penalty || rows[b].sampling.frequency_penalty ||
                                   rows[b].sampling.repetition_penalty != 1.0F
                               ? decision.accepted
                               : 0;
        count_tokens |= count_columns[b] != 0;
        last[b]         = accepted[b] - 1;
        destinations[b] = commit_state.destination;
        any             = true;
        if (lane_shortlist[lane].valid) lane_shortlist[lane].synced_frontier += decision.accepted;
    }
    if (!any) return false;
    copy_bytes_async(
        buffers.commit_ingress.bind(resources.persistent()),
        resources.ingress().subspan(buffers.commit_ingress.offset - buffers.host_region.offset,
                                    buffers.commit_ingress.bytes),
        cuda);
    if (compute->graph)
        compute->active_graphs->commit(*compute->graph_route, false, count_tokens);
    else
        execute_dflash2_commit(batch, width, count_tokens);
    return true;
}

void RankProgramImpl::execute_dflash2_commit(std::int32_t batch, std::int32_t width,
                                             bool count_tokens,
                                             const SectionRecorder& record_counts) {
    const auto& io        = resources.buffers();
    const auto& df        = *io.dflash2;
    const auto& drafter   = *parameters.dflash2_drafter;
    const auto hidden     = dimension(parameters.profile->config.text.hidden);
    const auto feat_width = dimension(drafter.config().feature_width());
    const auto row        = [&](const TensorRegion& r) { return device_tensor(r).slice(0, 0, batch); };
    auto accepted         = row(io.batch.accepted_columns);
    auto live             = row(io.commit_live_rows);
    auto main             = resources.main_batch(width, batch, shape.max_context);
    main.destination_offsets = row(io.commit_destination_offsets);
    auto last                = row(df.last_columns);
    const auto sample        = packed_tensor(io.pending_sample, {hidden, width, batch});
    if (width > 1) {
        const auto records = resources.main_records(width, batch);
        resources.replay(width).fold.execute(main.source_offsets, main.destination_offsets,
                                             accepted, cuda);
        ops::qsa_tail_extract(
            resources.states->main_tail(main.source_offsets),
            {records.keys, records.coordinates, main.base_positions, main.valid_columns}, accepted,
            resources.states->main_tail(main.destination_offsets), live, cuda);
        ops::ple_state_extract(
            resources.states->ple(main.source_offsets), {records.ple, main.valid_columns}, accepted,
            resources.states->ple(main.destination_offsets), live, cuda);
    }
    const auto features = packed_tensor(df.pending_features, {feat_width, width, batch});
    drafter.append_context(features, main.positions.view({width, batch}), accepted,
                           resources.states->dflash2_layers(main.destination_offsets),
                           {0U, static_cast<std::uint32_t>(width)}, resources.workspace, cuda);
    const std::array fields{ops::StateColumnScatter{
        sample, last, resources.states->sample_hidden(main.destination_offsets)}};
    ops::scatter_state_fields(fields, cuda);
    append_shortlist_device(batch, width);
    const auto update_counts = [&] {
        auto counts = device_tensor(*io.token_counts);
        ops::increment_token_counts_batch(packed_tensor(*io.sampled_ids, {width, batch}),
                                          row(io.batch.count_columns), row(io.batch.count_slots),
                                          counts, cuda);
    };
    if (record_counts)
        record_counts(update_counts);
    else if (count_tokens)
        update_counts();
}

void RankProgramImpl::execute_optimistic_dflash2_commit(std::int32_t batch, std::int32_t width) {
    const auto& io    = resources.buffers();
    const auto& df    = *io.dflash2;
    const auto stream = cuda.stream();
    OptimisticCommitHandles handles;
    if (width > 1) handles.commit_state = create_graph_conditional_handle(stream, 0);
    handles.commit_tail   = create_graph_conditional_handle(stream, 0);
    handles.commit_counts = create_graph_conditional_handle(stream, 0);

    OptimisticCommitArgs args;
    args.optimistic_enabled =
        static_cast<const std::int32_t*>(device_tensor(io.optimistic_commit_enabled).data);
    args.live_rows      = static_cast<const std::int32_t*>(device_tensor(io.batch.live_rows).data);
    args.base_positions = static_cast<const std::int32_t*>(device_tensor(io.batch.base_positions).data);
    args.source_offsets = static_cast<const std::int64_t*>(device_tensor(io.batch.source_offsets).data);
    args.destination_offsets =
        static_cast<const std::int64_t*>(device_tensor(io.batch.destination_offsets).data);
    args.penalty_flags = static_cast<const std::int32_t*>(device_tensor(io.penalty_flags).data);
    args.output_counts =
        width > 1 && io.output_counts
            ? static_cast<const std::int32_t*>(device_tensor(*io.output_counts).data)
            : nullptr;
    args.sampled_ids = static_cast<const TokenId*>(device_tensor(*io.sampled_ids).data);
    args.commit_destination_offsets =
        static_cast<std::int64_t*>(device_tensor(io.commit_destination_offsets).data);
    args.accepted_columns =
        static_cast<std::int32_t*>(device_tensor(io.batch.accepted_columns).data);
    args.count_columns    = static_cast<std::int32_t*>(device_tensor(io.batch.count_columns).data);
    args.commit_live_rows = static_cast<std::int32_t*>(device_tensor(io.commit_live_rows).data);
    args.last_columns     = static_cast<std::int32_t*>(device_tensor(df.last_columns).data);
    args.batch            = batch;
    args.width            = width;
    args.eos_token        = parameters.profile->config.text.ple.eos;
    args.handles          = handles;
    launch_prepare_optimistic_commit(args, cuda);

    if (width > 1) {
        append_graph_conditional_if(stream, handles.commit_state, [this, batch, width] {
            const auto& b_io = resources.buffers();
            const auto row = [&](const TensorRegion& r) { return device_tensor(r).slice(0, 0, batch); };
            auto accepted = row(b_io.batch.accepted_columns);
            auto live     = row(b_io.commit_live_rows);
            auto main     = resources.main_batch(width, batch, shape.max_context);
            main.destination_offsets = row(b_io.commit_destination_offsets);
            const auto records       = resources.main_records(width, batch);
            resources.replay(width).fold.execute(main.source_offsets, main.destination_offsets,
                                                 accepted, cuda);
            ops::qsa_tail_extract(
                resources.states->main_tail(main.source_offsets),
                {records.keys, records.coordinates, main.base_positions, main.valid_columns},
                accepted, resources.states->main_tail(main.destination_offsets), live, cuda);
            ops::ple_state_extract(
                resources.states->ple(main.source_offsets), {records.ple, main.valid_columns},
                accepted, resources.states->ple(main.destination_offsets), live, cuda);
        });
    }

    append_graph_conditional_if(stream, handles.commit_tail, [this, batch, width] {
        const auto& b_io      = resources.buffers();
        const auto& b_df      = *b_io.dflash2;
        const auto& drafter   = *parameters.dflash2_drafter;
        const auto hidden     = dimension(parameters.profile->config.text.hidden);
        const auto feat_width = dimension(drafter.config().feature_width());
        const auto row = [&](const TensorRegion& r) { return device_tensor(r).slice(0, 0, batch); };
        auto accepted     = row(b_io.batch.accepted_columns);
        auto dest_offsets = row(b_io.commit_destination_offsets);
        auto last         = row(b_df.last_columns);
        auto main         = resources.main_batch(width, batch, shape.max_context);
        const auto sample = packed_tensor(b_io.pending_sample, {hidden, width, batch});
        const auto features = packed_tensor(b_df.pending_features, {feat_width, width, batch});
        drafter.append_context(features, main.positions.view({width, batch}), accepted,
                               resources.states->dflash2_layers(dest_offsets),
                               {0U, static_cast<std::uint32_t>(width)}, resources.workspace, cuda);
        const std::array fields{
            ops::StateColumnScatter{sample, last, resources.states->sample_hidden(dest_offsets)}};
        ops::scatter_state_fields(fields, cuda);
        append_shortlist_device(batch, width);
    });

    append_graph_conditional_if(stream, handles.commit_counts, [this, batch, width] {
        const auto& b_io = resources.buffers();
        const auto row = [&](const TensorRegion& r) { return device_tensor(r).slice(0, 0, batch); };
        auto counts    = device_tensor(*b_io.token_counts);
        ops::increment_token_counts_batch(packed_tensor(*b_io.sampled_ids, {width, batch}),
                                          row(b_io.batch.count_columns),
                                          row(b_io.batch.count_slots), counts, cuda);
    });
}

} // namespace ninfer::models::qwen4_exp::detail
