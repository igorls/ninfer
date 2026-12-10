#include "models/qwen4_exp/program/internal.h"
#include "core/transfer.h"
#include "core/nvtx.h"
#include "ninfer/ops/indexing.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>

namespace ninfer::models::qwen4_exp::detail {

Tensor RankProgramImpl::device_tensor(const TensorRegion& r) { return resources.tensor(r); }

Tensor RankProgramImpl::packed_tensor(const TensorRegion& r,
                                      std::initializer_list<std::int32_t> shape) {
    return resources.packed(r, shape);
}

Tensor RankProgramImpl::host_tensor(const TensorRegion& region) {
    auto r = region;
    r.region.offset -= resources.buffers().host_region.offset;
    return r.bind(resources.ingress());
}

ops::SamplingConfig sampling_config(const ResolvedSamplingParameters& p) {
    return {.temperature       = p.temperature,
            .top_k             = p.top_k,
            .top_p             = p.top_p,
            .min_p             = p.min_p,
            .presence_penalty  = p.presence_penalty,
            .frequency_penalty = p.frequency_penalty,
            .repetition_penalty = p.repetition_penalty,
            .seed              = p.seed,
            .mask              = {}};
}

void RankProgramImpl::prepare_main_inputs(std::span<const WorkRow> rows, std::uint32_t tokens) {
    auto& frame         = *compute;
    const auto& buffers = resources.buffers();
    const auto& io      = frame.sequence ? buffers.batch : buffers.decode;
    const auto host     = [&](const TensorRegion& r) {
        return static_cast<std::int32_t*>(host_tensor(r).data);
    };
    const auto offsets = [&](const TensorRegion& r) {
        return static_cast<std::int64_t*>(host_tensor(r).data);
    };
    const auto batch = frame.sequence ? 1U : frame.physical.rows;
    std::memset(resources.ingress().data, 0, buffers.ingress.bytes);
    auto* overlay_dst = static_cast<ops::RowOverlayBinding*>(host_tensor(io.row_overlays).data);
    for (std::size_t b = 0; b < batch; ++b) {
        offsets(io.source_offsets)[b]      = -1;
        offsets(io.destination_offsets)[b] = -1;
        offsets(io.raw_tail_offsets)[b]    = -1;
        host(io.main_tables)[b]            = -1;
        host(io.count_slots)[b]            = -1;
        overlay_dst[b]                     = ops::RowOverlayBinding{};
    }
    frame.visible               = 1;
    std::uint32_t active_tokens = 0;
    for (std::size_t b = 0; b < rows.size(); ++b) {
        host(io.live_rows)[b]     = 1;
        const auto& row           = rows[b];
        host(buffers.penalty_flags)[b] =
            row.sampling.presence_penalty || row.sampling.frequency_penalty ||
                    row.sampling.repetition_penalty != 1.0F
                ? 1
                : 0;
        const auto valid          = frame.verify ? frame.verify->extents[b] + 1 : row.ids.size();
        host(io.valid_columns)[b] = valid;
        active_tokens += valid;
        offsets(io.source_offsets)[b] = row.states.at(parameters.profile->local.rank).source;
        offsets(io.destination_offsets)[b] =
            row.states.at(parameters.profile->local.rank).destination;
        host(io.main_tables)[b]        = row.main_table.index;
        host(io.base_positions)[b]     = row.main_frontier;
        host(io.record_offsets)[b]     = 0;
        host(io.sampling_positions)[b] = row.sampling_position;
        overlay_dst[b]                 = row.overlay;
        if (!frame.sequence) host(buffers.anchors)[b] = row.ids.front();
        if (buffers.mtp && !frame.sequence) {
            host(buffers.mtp->extents)[b]   = frame.verify ? frame.verify->extents[b] : 0;
            host(buffers.mtp->frontiers)[b] = row.mtp_frontier;
            host(buffers.mtp->draft_steps.front().table_rows)[b] = row.mtp_table.index;
            std::copy(row.previous_rope.begin(), row.previous_rope.end(),
                      host(buffers.mtp->previous_rope) + 3 * b);
        } else if (buffers.dflash2 && !frame.sequence) {
            host(buffers.dflash2->extents)[b] = frame.verify ? frame.verify->extents[b] : 0;
        }
        host(io.raw_tail)[2 * b]        = row.ple_raw_tail[0];
        host(io.raw_tail)[2 * b + 1]    = row.ple_raw_tail[1];
        offsets(io.raw_tail_offsets)[b] = b * 2 * sizeof(TokenId);
        host(io.count_slots)[b]         = row.member.residency.lane.value;
        for (std::uint32_t j = 0; j < tokens; ++j) {
            const auto offset = std::min<std::size_t>(j, valid - 1);
            if (frame.sequence) host(io.ids)[j + tokens * b] = row.ids[j];
            host(io.positions)[j + tokens * b] = row.main_frontier + offset;
            for (int axis = 0; axis < 3; ++axis)
                host(io.rope_positions)[j + tokens * (axis + 3 * b)] =
                    offset < row.ids.size() && !row.rope_positions.empty()
                        ? row.rope_positions[axis * row.ids.size() + offset]
                        : static_cast<std::int32_t>(row.main_frontier + offset) + row.rope_delta;
        }
        frame.visible =
            std::max(frame.visible, row.main_frontier + static_cast<std::uint32_t>(valid));
    }
    const auto upload = [&](const TensorRegion& r, std::size_t bytes) {
        copy_bytes_async({device_tensor(r).data, bytes, cuda.device()},
                         {host(r), bytes, Device::cpu(), true}, cuda);
    };
    if (frame.sequence) {
        upload(io.ids, tokens * batch * sizeof(TokenId));
        upload(io.positions, tokens * batch * sizeof(std::int32_t));
        upload(io.rope_positions, tokens * batch * 3 * sizeof(std::int32_t));
        upload(io.live_rows, io.row_overlays.region.offset + io.row_overlays.region.bytes -
                                 io.live_rows.region.offset);
    }
    if (buffers.sampling) {
        auto* configs = static_cast<ops::SamplingConfig*>(host_tensor(*buffers.sampling).data);
        for (std::size_t b = 0; b < batch; ++b) configs[b] = {};
        for (std::size_t b = 0; b < rows.size(); ++b) {
            configs[b] = sampling_config(rows[b].sampling);
            if (configs[b].presence_penalty || configs[b].frequency_penalty || configs[b].repetition_penalty != 1.0F)
                configs[b].token_counts =
                    static_cast<const int*>(device_tensor(*buffers.token_counts)
                                                .slice(1, rows[b].member.residency.lane.value, 1)
                                                .data);
            if (configs[b].repetition_penalty != 1.0F)
                configs[b].prompt_presence = static_cast<const std::int32_t*>(
                    device_tensor(*buffers.prompt_presence)
                        .slice(1, rows[b].member.residency.lane.value, 1).data);
            if (rows[b].constrained)
                configs[b].mask = {static_cast<const std::uint32_t*>(
                                       device_tensor(*buffers.grammar_masks).slice(2, b, 1).data),
                                   static_cast<int>((parameters.profile->public_tokens + 31) / 32)};
        }
    }
    // Fork: keep sequence attention arithmetic independent of the prefill/scoring chunk
    // boundary (chunk invariance); sequence windows use the maximum context bucket.
    frame.batch = resources.main_batch(tokens, batch,
                                       frame.sequence ? shape.max_context : frame.visible,
                                       frame.sequence);
    frame.batch.active_tokens = active_tokens;
}

execution::BatchView RankProgramImpl::prepare_packed_inputs(const PackedInputLayout& io,
                                                            std::span<const std::uint32_t> members,
                                                            std::int32_t tokens, bool history,
                                                            ops::RaggedSequenceView& ragged) {
    auto& f         = *compute;
    const auto host = [&]<typename T>(const TensorRegion& region) {
        const auto tensor = host_tensor(region);
        return std::span(static_cast<T*>(tensor.data), tensor.numel());
    };
    const auto i32 = [&](const TensorRegion& region) {
        return host.operator()<std::int32_t>(region);
    };
    auto ids = i32(io.ids), positions = i32(io.positions), rope = i32(io.rope_positions);
    auto offsets = i32(io.cu_seqlens), lengths = i32(io.seq_lengths);
    auto table_rows       = i32(io.table_rows);
    auto sources          = host.operator()<std::int64_t>(io.source_offsets);
    auto destinations     = host.operator()<std::int64_t>(io.destination_offsets);
    auto* overlay_dst     = static_cast<ops::RowOverlayBinding*>(host_tensor(io.row_overlays).data);
    const auto rank       = parameters.profile->local.rank;
    std::uint32_t visible = 1;
    std::int32_t column   = 0;
    for (std::size_t s = 0; s < members.size(); ++s) {
        const auto& row   = f.rows[members[s]];
        overlay_dst[s]    = row.overlay;
        const auto skip   = history && row.main_frontier == 0 ? 1U : 0U;
        const auto first  = history ? row.mtp_frontier : row.main_frontier;
        const auto length = static_cast<std::uint32_t>(row.ids.size()) - skip;
        lengths[s]        = length;
        sources[s]        = row.states.at(rank).source;
        destinations[s]   = row.states.at(rank).destination;
        table_rows[s]     = history ? row.mtp_table.index : row.main_table.index;
        if (io.raw_tail) {
            std::copy(row.ple_raw_tail.begin(), row.ple_raw_tail.end(),
                      i32(*io.raw_tail).begin() + 2 * s);
            host.operator()<std::int64_t>(*io.raw_tail_offsets)[s] = 2 * s * sizeof(TokenId);
        }
        for (std::uint32_t j = 0; j < length; ++j, ++column) {
            const auto position = first + j;
            ids[column]         = row.ids[j + skip];
            positions[column]   = position;
            for (std::size_t axis = 0; axis < 3; ++axis) {
                const auto offset = position - row.main_frontier;
                rope[column + tokens * axis] =
                    offset < row.ids.size() && !row.rope_positions.empty()
                        ? row.rope_positions[axis * row.ids.size() + offset]
                    : history && position < row.main_frontier
                        ? row.previous_rope[axis]
                        : static_cast<std::int32_t>(position) + row.rope_delta;
            }
        }
        visible = std::max(visible, first + length);
    }
    ops::populate_ragged_host_metadata(lengths, offsets, lengths, i32(io.token_to_seq));
    copy_bytes_async(
        io.ingress.bind(resources.persistent()),
        resources.ingress().subspan(io.ingress.offset - resources.buffers().host_region.offset,
                                    io.ingress.bytes),
        cuda);
    ragged = {device_tensor(io.cu_seqlens), device_tensor(io.seq_lengths),
              device_tensor(io.token_to_seq), offsets};
    return {.tokens              = tokens,
            .batch               = 1,
            .ids                 = device_tensor(io.ids),
            .positions           = device_tensor(io.positions),
            .rope_positions      = device_tensor(io.rope_positions),
            .valid_columns       = ragged.cu_seqlens.slice(0, ragged.num_seqs(), 1),
            .source_offsets      = device_tensor(io.source_offsets),
            .destination_offsets = device_tensor(io.destination_offsets),
            .table_rows          = device_tensor(io.table_rows),
            .base_positions      = {},
            .record_offsets      = ragged.cu_seqlens.slice(0, 0, 1),
            .max_visible_tokens  = visible,
            .live_rows           = {},
            .active_tokens       = static_cast<std::uint32_t>(tokens),
            .row_overlays        = device_tensor(io.row_overlays)};
}

PrefillGraphSupport RankProgramImpl::prefill_graph_support() const noexcept {
    return {.cuda_graph         = shape.cuda_graph && !prefill_graph_env_disabled(),
            .generation_purpose = shape.purpose == EnginePurpose::Generation &&
                                  resources.buffers().packed_main.has_value(),
            .device_ple         = !host_ple && resources.buffers().ple_embedding.has_value(),
            .resident_experts   = !resources.experts,
            .single_rank        = !parallel,
            .prefill_chunk      = shape.prefill_chunk,
            .max_context        = shape.max_context};
}

PrefillGraphSuite::Entry* RankProgramImpl::select_prefill_graph() noexcept {
    if (!compute || !prefill_graphs) return nullptr;
    const auto& f       = *compute;
    const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
    const bool any_subspace = std::ranges::any_of(f.rows, [](const WorkRow& r) {
        return r.overlay.subspace_slot >= 0 && r.overlay.subspace_scale != 0.0F;
    });
    const bool any_lora = std::ranges::any_of(f.rows, [](const WorkRow& r) {
        return r.overlay.lora_slot >= 0 && r.overlay.lora_scale != 0.0F;
    });
    const PrefillGraphRequest request{
        .graphs_ready      = prefill_graphs != nullptr && prefill_graphs->graph_count() > 0,
        .is_prefill        = forward != nullptr && forward->kind == ForwardKind::Prefill,
        .packed_mode       = f.packed.has_value(),
        .host_ple          = host_ple != nullptr,
        .offloaded_experts = resources.experts != nullptr,
        .parallel          = parallel.has_value(),
        .any_subspace      = any_subspace,
        .any_lora          = any_lora,
        .segments = f.packed ? static_cast<std::uint32_t>(f.packed->segments.size()) : 0U,
        .tokens   = f.tokens,
        .visible  = f.batch.max_visible_tokens};
    const auto key = select_prefill_graph_key(request, prefill_graphs->widths(), shape.max_context);
    return key ? prefill_graphs->find(*key) : nullptr;
}

void RankProgramImpl::prepare_packed_prefill() {
    auto& f      = *compute;
    auto& packed = *f.packed;
    if (!f.tokens) {
        f.phase = ComputePhase::Decision;
        request_decision();
        return;
    }
    if (host_ple) {
        for (std::size_t s = 0; s < packed.segments.size(); ++s) {
            const auto& row = f.rows[packed.segments[s]];
            input_rows[s]   = {{row.member.sequence.value, row.member.sequence.generation,
                                row.main_frontier, row.ple_raw_tail},
                               row.ids};
        }
        f.ple = host_ple->try_require_ragged(f.request.ticket, f.tokens,
                                             {input_rows.data(), packed.segments.size()});
        if (!f.ple) return;
    }
    const auto layout = packed_input_view(*resources.buffers().packed_main, dimension(f.tokens),
                                          dimension(packed.segments.size()));
    f.batch = prepare_packed_inputs(layout, packed.segments, f.tokens, false, packed.ragged);
    f.prefill_graph = select_prefill_graph();
    if (!host_ple && !f.prefill_graph) prepare_packed_device_ple(layout);
    prepare_main();
    request_decision();
}

void RankProgramImpl::prepare_forward() {
    auto& f             = *compute;
    const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
    const bool scoring  = std::holds_alternative<ScoreWork>(f.request.work.operation);
    if (f.packed) {
        f.sequence     = true;
        f.first_sample = forward->sample == SampleKind::FirstToken;
        prepare_packed_prefill();
        return;
    }
    f.sequence = scoring || forward->kind == ForwardKind::Prefill ||
                 forward->kind == ForwardKind::Replay || f.rows.front().ids.size() > 1;
    if (forward && forward->kind == ForwardKind::Control && forward->rows.front().ids.size() > 1)
        prepare_control_window();
    f.tokens       = f.rows.front().ids.size();
    f.first_sample = forward && forward->sample == SampleKind::FirstToken;
    resources.select_batch(f.sequence ? 1 : f.physical.rows);
    if (!f.tokens) {
        f.sample = resources.states->sample_hidden(
            f.rows.front().states.at(parameters.profile->local.rank).source);
        f.phase = ComputePhase::Decision;
        request_decision();
        return;
    }
    auto& inputs = input_rows;
    for (std::size_t b = 0; b < f.rows.size(); ++b) {
        const auto& row = f.rows[b];
        inputs[b] = {{row.member.sequence.value, row.member.sequence.generation, row.main_frontier,
                      row.ple_raw_tail},
                     row.ids};
    }
    if (host_ple) {
        f.ple = host_ple->try_require(f.request.ticket, f.tokens, f.sequence ? 1 : f.physical.rows,
                                      {inputs.data(), f.rows.size()});
        if (!f.ple) return;
    }
    prepare_main_inputs(f.rows, f.tokens);
    if (!f.sequence && !f.graph_route) install_decode(f.physical.rows);
    if (!host_ple && (!f.graph_route || f.sequence)) prepare_device_ple(f.batch);
    prepare_main();
    request_decision();
}

std::optional<cudaAccessPolicyWindow>
RankProgramImpl::compute_gdn_l2_window(std::span<const WorkRow> rows) const {
    if (!l2_persistence_enabled || rows.empty() || rows.size() > 2) return {};
    const auto max_persisting = device.max_persisting_l2_cache_size();
    const auto max_window     = device.max_access_policy_window_size();
    const auto budget         = std::min(max_persisting, max_window);
    if (budget == 0) return {};
    const auto recurrent  = resources.states->gdn().all_layers_view().recurrent;
    const auto rec_offset = recurrent.field.tensor.region.offset;
    const auto rec_bytes =
        static_cast<std::size_t>(recurrent.field.layer_stride) * recurrent.field.layers;
    if (rec_bytes == 0 || rec_bytes > budget) return {};
    const auto base_addr =
        reinterpret_cast<std::uintptr_t>(resources.states->storage().backing().data);
    const auto rank   = parameters.profile->local.rank;
    std::uintptr_t lo = std::numeric_limits<std::uintptr_t>::max();
    std::uintptr_t hi = 0;
    for (const auto& row : rows) {
        const auto src_offset = row.states.at(rank).source;
        const auto begin      = base_addr + static_cast<std::uintptr_t>(src_offset) + rec_offset;
        const auto end        = begin + rec_bytes;
        lo                    = std::min(lo, begin);
        hi                    = std::max(hi, end);
    }
    if (hi <= lo || (hi - lo) > budget) return {};
    return cudaAccessPolicyWindow{reinterpret_cast<void*>(lo), hi - lo, 1.0F,
                                  cudaAccessPropertyPersisting, cudaAccessPropertyStreaming};
}

void RankProgramImpl::apply_gdn_l2_persistence(
    const std::optional<cudaAccessPolicyWindow>& window) {
    if (window && window->num_bytes > 0) {
        device.set_persisting_l2_cache_size(window->num_bytes);
        device.set_stream_access_policy_window(*window);
    } else {
        device.reset_stream_access_policy_window();
    }
}

void RankProgramImpl::prepare_main() {
    auto& f            = *compute;
    const auto& layout = resources.buffers();
    const auto batch   = static_cast<std::int32_t>(f.sequence ? 1 : f.physical.rows);
    const auto t       = static_cast<std::int32_t>(f.tokens);
    const auto hidden  = dimension(parameters.profile->config.text.hidden);
    const auto columns = f.sequence
                             ? execution::sequence_parallel_policy(parameters.profile->local.size)
                                   .partition(t, parameters.profile->local.rank)
                             : TokenPartition(t * batch);
    if (f.verify) {
        f.sample = packed_tensor(layout.pending_sample, {hidden, t, batch});
        if (layout.pending_conditioning) {
            const auto channels = dimension(parameters.profile->config.text.residual_width());
            f.conditioning      = packed_tensor(*layout.pending_conditioning, {channels, t, batch});
        }
    } else {
        f.sample = f.sequence ? device_tensor(layout.prefill_sample).slice(1, 0, columns.padded)
                              : packed_tensor(layout.pending_sample, {hidden, t, batch});
        if (parameters.mtp) {
            const auto channels = dimension(parameters.profile->config.text.residual_width());
            auto base           = packed_tensor(layout.mtp->base_conditioning, {channels, batch});
            if (f.sequence) {
                auto window = device_tensor(*layout.prefill_conditioning);
                if (!f.packed) {
                    const auto previous = resources.states->conditioning(
                        f.rows.front().states.at(parameters.profile->local.rank).source);
                    copy_bytes_async({base.data, base.bytes(), cuda.device()},
                                     {previous.data, previous.bytes(), cuda.device()}, cuda);
                    auto first = window.slice(1, 0, 1);
                    copy_bytes_async({first.data, first.bytes(), cuda.device()},
                                     {base.data, base.bytes(), cuda.device()}, cuda);
                    f.previous_conditioning = window.slice(1, 0, columns.count);
                }
                f.conditioning = window.slice(1, 1, columns.count);
            } else {
                f.conditioning = packed_tensor(*layout.pending_conditioning, {channels, t, batch});
                f.previous_conditioning = base.view({channels, t, batch});
            }
        }
    }
    if (f.sequence) {
        apply_gdn_l2_persistence(std::nullopt);
        if (const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation))
            f.visual = prepare_vision(forward->visual, f.rows.front().main_frontier, f.tokens);
        prefill_timer.start();
        f.timer_started = true;
    }
    ++f.attention.forwards;
    f.attention.rows += f.packed ? f.packed->segments.size() : f.rows.size();
    f.attention.scheduled_positions += std::uint64_t(f.tokens) * batch;
    if (f.verify)
        for (auto extent : f.verify->extents) f.attention.valid_positions += extent + 1;
    else
        for (const auto& row : f.rows) f.attention.valid_positions += row.ids.size();
    const auto l2_window = f.sequence ? std::optional<cudaAccessPolicyWindow>{}
                                      : compute_gdn_l2_window(f.rows);
    if (!f.sequence) apply_gdn_l2_persistence(l2_window);
    if (f.prefill_graph) {
        prefill_graphs->launch(*f.prefill_graph, cuda);
        f.graph_main = true;
        f.phase      = ComputePhase::AfterMain;
        return;
    }
    if (f.graph_route && !f.sequence) {
        const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
        const auto& route   = *f.graph_route;
        f.graph             = &f.active_graphs->target(route);
        f.target_replay     = {.bucket        = ops::select_context_bucket(f.visible),
                               .head          = f.verify || forward->sample != SampleKind::None,
                               .active_tokens = dimension(f.batch.active_tokens)};
        if (!host_ple) {
            const bool needs_mask = std::ranges::any_of(f.rows, &WorkRow::constrained);
            // Ordinary decode ingress already carries every sampling control except a host
            // grammar mask. The resident target can select and copy its result in one replay.
            f.target_replay.decision = f.target_replay.head && !f.first_sample && !needs_mask &&
                                       !resources.experts && !parallel;
            const bool mtp_aligned = std::ranges::all_of(f.rows, [](const WorkRow& row) {
                return row.mtp_frontier == (row.main_frontier ? row.main_frontier - 1 : 0);
            });
            f.optimistic_commit =
                f.target_replay.decision && shape.draft_tokens > 0 &&
                ((parameters.mtp.has_value() && mtp_aligned) ||
                 parameters.dflash2_drafter.has_value());
            *static_cast<std::int32_t*>(host_tensor(layout.optimistic_commit_enabled).data) =
                f.optimistic_commit ? 1 : 0;
            if (f.verify) {
                f.target_replay.readback = needs_mask;
                const bool mtp_lookup =
                    parameters.mtp.has_value() &&
                    !std::get<MtpWork>(f.request.work.operation).lookup_drafts.empty();
                const ProposalReplay proposal{.buckets = f.draft_buckets, .lookup = mtp_lookup};
                if (f.active_graphs->topology() == ProposalTopology::SplitProposal)
                    f.active_graphs->launch_proposal(route, proposal);
                else
                    f.target_replay.proposal = proposal;
            }
            (void)f.active_graphs->start_target(route, f.target_replay);
            request_decision();
            f.graph_main = true;
            f.phase      = ComputePhase::AfterMain;
        } else {
            gpu_timer.begin_target();
            if (f.graph->hook_layer()) {
                f.graph->begin_prefix(cuda, f.target_replay);
                f.phase = ComputePhase::Prefix;
            } else {
                f.phase = ComputePhase::AwaitPle;
            }
        }
        return;
    }
    if (!f.sequence) gpu_timer.begin_target();
    const auto records = f.sequence ? Resources::MainRecords{} : resources.main_records(t, batch);
    bind_hidden_taps();
    Tensor dflash2_features;
    const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
    const bool need_dflash2_context = !forward || forward->need_speculative_context;
    if (parameters.dflash2_drafter && layout.dflash2 && need_dflash2_context &&
        !std::holds_alternative<ScoreWork>(f.request.work.operation)) {
        const auto feat_width = dimension(parameters.dflash2_drafter->config().feature_width());
        dflash2_features      = (f.sequence || f.packed)
                                    ? device_tensor(layout.dflash2->prefill_features)
                                          .slice(1, 0, f.tokens)
                                    : packed_tensor(layout.dflash2->pending_features,
                                                    {feat_width, t * batch});
    }
    const bool any_subspace = std::ranges::any_of(f.rows, [](const WorkRow& r) {
        return r.overlay.subspace_slot >= 0 && r.overlay.subspace_scale != 0.0F;
    });
    const bool any_lora = std::ranges::any_of(f.rows, [](const WorkRow& r) {
        return r.overlay.lora_slot >= 0 && r.overlay.lora_scale != 0.0F;
    });
    const auto* subspace_slots =
        parameters.model.overlays() ? parameters.model.overlays()->subspace_device_slots() : nullptr;
    const auto* lora_slots =
        parameters.model.overlays() ? parameters.model.overlays()->lora_device_slots() : nullptr;
    const SubspaceLayerPlan subspace_plan =
        any_subspace && parameters.model.overlays()
            ? parameters.model.overlays()->subspace_layer_plan()
            : SubspaceLayerPlan{};
    const LoraLayerPlan lora_plan =
        any_lora && parameters.model.overlays()
            ? parameters.model.overlays()->lora_layer_plan()
            : LoraLayerPlan{};
    const HiddenStateTapPoint tap_point =
        (forward && forward->readout) ? forward->readout->hidden_tap_point
                                      : HiddenStateTapPoint::PostLayer;
    const Tensor overlay_masks = device_tensor(layout.overlay_expert_masks);
    const execution::TextExecution execution{resources.workspace,
                                             *resources.states,
                                             *resources.main,
                                             resources.experts.get(),
                                             records.keys,
                                             records.coordinates,
                                             records.ple,
                                             route_trace ? &*route_trace : nullptr,
                                             parallel ? &*parallel : nullptr,
                                             parallel && !host_ple ? &ple_ready : nullptr,
                                             f.hidden_taps,
                                             tap_point,
                                             dflash2_features,
                                             subspace_slots,
                                             overlay_masks,
                                             any_subspace,
                                             subspace_plan,
                                             lora_slots,
                                             any_lora,
                                             lora_plan};
    execution::StateUpdate update = execution::StepUpdate{};
    if (f.verify)
        update.emplace<execution::VerifyRecords>(resources.replay(t).records);
    else if (f.packed)
        update.emplace<execution::PackedPrefillState>(f.packed->ragged);
    else if (f.sequence)
        update = execution::SequenceState{
            f.rows[0].states.at(parameters.profile->local.rank).source,
            f.rows[0].states.at(parameters.profile->local.rank).destination};
    f.run   = std::make_unique<execution::TextRun>(parameters, execution, f.batch, update, cuda);
    f.layer = 0;
    f.run->stem(f.visual);
    f.phase = ComputePhase::Prefix;
}

bool RankProgramImpl::advance_layers(std::uint32_t end) {
    auto& f = *compute;
    std::optional<nvtx::ScopedRange> range;
    if (f.verify) range.emplace(nvtx::Name::DecodeMtpTarget, nvtx::Category::Mtp);
    while (f.layer < end) {
        if (!f.run->advance_layer(f.layer)) return false;
        ++f.layer;
    }
    return true;
}

void RankProgramImpl::after_main() {
    auto& f = *compute;
    if (!f.sequence && !f.graph_main) gpu_timer.end_target();
    f.run.reset();
    if (route_trace && f.tokens && !std::holds_alternative<ScoreWork>(f.request.work.operation))
        route_trace->download_text(
            static_cast<int>(f.packed ? f.tokens : f.tokens * f.rows.size()), cuda.stream());
    enqueue_prompt_readout();
    const auto* source     = std::get_if<ForwardWork>(&f.request.work.operation);
    const bool spec_decode = (parameters.mtp || parameters.dflash2_drafter) && source &&
                             source->kind == ForwardKind::Ordinary;
    if (f.packed) {
        if (!f.prefill_graph) {
            ops::scatter_ragged_last_columns(
                f.sample.slice(1, 0, f.tokens), f.packed->ragged,
                resources.states->sample_hidden(f.batch.destination_offsets), cuda);
        }
        if (parameters.mtp) align_packed_mtp();
        if (parameters.dflash2_drafter && f.tokens && source && source->need_speculative_context)
            append_dflash2_prefill_context();
    } else if (!f.verify && !spec_decode) {
        if (parameters.mtp)
            align_mtp(f.rows, f.tokens, f.previous_conditioning, f.conditioning, f.visual);
        if (parameters.dflash2_drafter && f.tokens &&
            (!source || source->need_speculative_context) &&
            !std::holds_alternative<ScoreWork>(f.request.work.operation))
            append_dflash2_prefill_context();
        if (f.sequence) {
            const auto last  = f.sample.slice(1, f.tokens - 1, 1);
            auto destination = resources.states->sample_hidden(
                f.rows[0].states.at(parameters.profile->local.rank).destination);
            copy_bytes_async({destination.data, destination.bytes(), cuda.device()},
                             {last.data, last.bytes(), cuda.device()}, cuda);
        } else if (!(f.graph && !resources.experts)) {
            auto sample =
                f.sample.view({dimension(parameters.profile->config.text.hidden),
                               static_cast<std::int32_t>(f.sequence ? 1 : f.physical.rows)});
            ops::scatter(sample, resources.states->sample_hidden(f.batch.destination_offsets),
                         f.batch.live_rows, cuda);
        }
    }
    if (f.timer_started) prefill_timer.record_stop();
    if (const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation)) {
        if (forward->sample == SampleKind::None) {
            gpu_timer.record_result();
            compute_done.record(cuda.stream());
            f.phase = ComputePhase::AwaitResult;
            return;
        }
    }
    if (std::holds_alternative<ScoreWork>(f.request.work.operation)) {
        gpu_timer.record_result();
        compute_done.record(cuda.stream());
        f.phase = ComputePhase::Score;
    } else
        f.phase = ComputePhase::Decision;
}

void RankProgramImpl::sample_forward(std::int32_t batch, bool first_token) {
    const auto& io = resources.buffers();
    auto logits =
        packed_tensor(*io.logits, {dimension(parameters.profile->local.vocabulary), 1, batch});
    auto configs         = device_tensor(*io.sampling);
    const auto* sampling = static_cast<const ops::SamplingConfig*>(configs.data);
    auto live            = device_tensor(io.batch.live_rows).slice(0, 0, batch);
    auto positions       = device_tensor(io.batch.sampling_positions).slice(0, 0, batch);
    auto ids             = packed_tensor(*io.sampled_ids, {batch});
    Tensor probabilities =
        !first_token && io.top1_probabilities ? packed_tensor(*io.top1_probabilities, {batch})
                                              : Tensor{};
    vocabulary().sample(logits, sampling, live, live, positions,
                        first_token ? ops::kSamplePurposePrefill : ops::kSamplePurposeDecode, ids,
                        probabilities);
}

void RankProgramImpl::request_decision() {
    auto& f = *compute;
    if (f.decision_requested) return;
    const auto* forward = std::get_if<ForwardWork>(&f.request.work.operation);
    if (forward && forward->sample == SampleKind::None) return;
    if (std::holds_alternative<ScoreWork>(f.request.work.operation)) return;
    const auto constrained = [&](const WorkRow& row) {
        return row.constrained && (!forward || forward->kind != ForwardKind::Prefill || row.sample);
    };
    if (std::none_of(f.rows.begin(), f.rows.end(), constrained)) {
        f.decision_requested = true;
        f.decision.emplace();
        return;
    }
    if (f.verify && host_ple && (!f.ple || !host_ple->input_ready(*f.ple))) return;
    if (f.verify && !host_ple && !draft_copied.ready()) return;
    runtime::DecisionRequest request;
    request.vocabulary = parameters.profile->public_tokens;
    for (std::uint32_t b = 0; b < f.rows.size(); ++b) {
        if (!constrained(f.rows[b])) continue;
        runtime::DecisionRequest::Row row;
        row.member = b;
        if (f.verify) {
            const auto input =
                host_ple
                    ? host_ple->input(*f.ple, b)
                    : std::span<const TokenId>(static_cast<const TokenId*>(draft_output.data()) +
                                                   b * f.verify->width,
                                               f.verify->extents[b] + 1);
            row.drafts.assign(input.begin() + 1, input.end());
        }
        request.rows.push_back(std::move(row));
    }
    f.decision_requested = true;
    if (request.rows.empty())
        f.decision.emplace();
    else
        events.emplace_back(runtime::DecisionNeeded{f.request.ticket, std::move(request)});
}

void RankProgramImpl::install_sampling(bool speculative) {
    (void)speculative;
    auto& f             = *compute;
    const auto& buffers = resources.buffers();
    const auto batch    = f.packed ? f.packed->sampled_members.size() : f.rows.size();
    const auto member   = [&](std::size_t slot) {
        return f.packed ? std::size_t(f.packed->sampled_members[slot]) : slot;
    };
    const auto words     = (parameters.profile->public_tokens + 31) / 32;
    const auto max_width = static_cast<std::size_t>(buffers.grammar_masks->shape[1]);
    auto* masks          = static_cast<std::uint32_t*>(resources.sampling_ingress().data);
    f.dead_positions.assign(f.rows.size(), 0);
    f.row_mask_modes.assign(batch, models::GrammarMaskMode::Unconstrained);
    std::array<ops::SamplingMask, kMaximumConcurrency> row_masks{};
    bool any_constrained = false;
    runtime::DecisionConsumed consumed{f.request.ticket, f.decision->stage, {}};
    for (std::size_t b = 0; b < batch; ++b) {
        const auto m = member(b);
        if (f.rows[m].constrained) {
            any_constrained  = true;
            const auto found = std::find_if(f.decision->rows.begin(), f.decision->rows.end(),
                                            [&](const auto& row) { return row.member == m; });
            if (found == f.decision->rows.end())
                throw std::logic_error("missing sampling mask row");
            auto device_row = device_tensor(*buffers.grammar_masks).slice(2, b, 1);
            auto* host_row  = masks + b * max_width * words;
            const auto applied = mask_cache.apply(
                b, *found, static_cast<const std::uint32_t*>(device_row.data), words,
                [&](std::size_t start_pos, std::size_t count, std::span<const std::uint32_t> src) {
                    auto* dst_host = host_row + start_pos * words;
                    std::copy(src.begin(), src.end(), dst_host);
                    auto dst_dev = device_row.slice(1, static_cast<int>(start_pos),
                                                    static_cast<int>(count));
                    copy_bytes_async({dst_dev.data, src.size_bytes(), cuda.device()},
                                     {dst_host, src.size_bytes(), Device::cpu(), true}, cuda);
                },
                [&](std::size_t start_pos, std::size_t count) {
                    auto dst_dev = device_row.slice(1, static_cast<int>(start_pos),
                                                    static_cast<int>(count));
                    CUDA_CHECK(cudaMemsetAsync(dst_dev.data, 0xFF,
                                               count * words * sizeof(std::uint32_t),
                                               cuda.stream()));
                });
            f.row_mask_modes[b] = applied.mode;
            row_masks[b]        = applied.mask;
            f.dead_positions[m] = found->dead_positions;
            consumed.rows.push_back({static_cast<std::uint32_t>(m), applied.uploaded_bytes});
        }
    }
    if (!consumed.rows.empty()) events.emplace_back(std::move(consumed));
    if (f.sequence || f.first_sample) {
        const auto physical = f.packed ? batch : f.sequence ? 1U : f.physical.rows;
        auto* live          = static_cast<std::int32_t*>(host_tensor(buffers.batch.live_rows).data);
        std::fill_n(live, physical, 0);
        std::fill_n(live, batch, 1);
        auto* configs = static_cast<ops::SamplingConfig*>(host_tensor(*buffers.sampling).data);
        auto* positions =
            static_cast<std::int32_t*>(host_tensor(buffers.batch.sampling_positions).data);
        auto* sampled_offsets =
            f.packed ? static_cast<std::int64_t*>(host_tensor(*buffers.prefill_sampled_offsets).data)
                     : nullptr;
        const auto rank = parameters.profile->local.rank;
        for (std::size_t b = 0; b < batch; ++b) {
            const auto& row = f.rows[member(b)];
            configs[b]      = sampling_config(row.sampling);
            if (configs[b].presence_penalty || configs[b].frequency_penalty ||
                configs[b].repetition_penalty != 1.0F)
                configs[b].token_counts =
                    static_cast<const int*>(device_tensor(*buffers.token_counts)
                                                .slice(1, row.member.residency.lane.value, 1)
                                                .data);
            if (configs[b].repetition_penalty != 1.0F)
                configs[b].prompt_presence = static_cast<const std::int32_t*>(
                    device_tensor(*buffers.prompt_presence)
                        .slice(1, row.member.residency.lane.value, 1)
                        .data);
            if (row.constrained) configs[b].mask = row_masks[b];
            positions[b] = row.sampling_position;
            static_cast<int*>(host_tensor(buffers.batch.count_slots).data)[b] =
                row.member.residency.lane.value;
            if (sampled_offsets) {
                const auto& offsets = row.states.at(rank);
                sampled_offsets[b]  = row.ids.empty() ? offsets.source : offsets.destination;
            }
        }
        const auto upload = [&](const TensorRegion& region, std::size_t bytes) {
            copy_bytes_async({device_tensor(region).data, bytes, cuda.device()},
                             {host_tensor(region).data, bytes, Device::cpu(), true}, cuda);
        };
        upload(*buffers.sampling, batch * sizeof(*configs));
        upload(buffers.batch.live_rows, physical * sizeof(*live));
        if (f.packed) {
            upload(buffers.batch.count_slots, batch * sizeof(*positions));
            upload(buffers.batch.sampling_positions, batch * sizeof(*positions));
            upload(*buffers.prefill_sampled_offsets, batch * sizeof(*sampled_offsets));
        } else {
            upload(buffers.batch.count_slots, buffers.batch.sampling_positions.region.offset +
                                                  buffers.batch.sampling_positions.region.bytes -
                                                  buffers.batch.count_slots.region.offset);
        }
    } else if (any_constrained && buffers.sampling) {
        // Stage updated SamplingConfig masks in the dedicated sampling_ingress tail (disjoint from
        // resources.ingress(), which the target graph's install_decode DMA may still read) and
        // enqueue before decide() on the same stream.
        const auto mask_bytes =
            (resources.plan.persistent.buffers.grammar_masks->region.bytes + 255U) &
            ~std::size_t{255};
        auto* staged = reinterpret_cast<ops::SamplingConfig*>(
            static_cast<std::byte*>(resources.sampling_ingress().data) + mask_bytes);
        const auto* base =
            static_cast<const ops::SamplingConfig*>(host_tensor(*buffers.sampling).data);
        std::copy_n(base, batch, staged);
        for (std::size_t b = 0; b < batch; ++b) {
            if (f.rows[member(b)].constrained) staged[b].mask = row_masks[b];
        }
        const auto bytes = batch * sizeof(ops::SamplingConfig);
        copy_bytes_async({device_tensor(*buffers.sampling).data, bytes, cuda.device()},
                         {staged, bytes, Device::cpu(), true}, cuda);
    }
}

void RankProgramImpl::prepare_decision() {
    auto& f = *compute;
    request_decision();
    if (!f.decision) return;
    install_sampling(f.verify.has_value());
    const auto& buffers = resources.buffers();
    const auto batch    = f.packed     ? dimension(f.packed->sampled_members.size())
                          : f.sequence ? 1
                                       : dimension(f.physical.rows);
    if (f.graph && !f.first_sample) {
        if (!f.target_replay.decision) f.active_graphs->decide(*f.graph_route);
    } else {
        if (f.verify) {
            accept_forward(batch, f.verify->width);
        } else {
            if (f.first_sample) {
                Tensor sample;
                if (f.packed) {
                    sample = device_tensor(*buffers.prefill_sampled_hidden).slice(1, 0, batch);
                    ops::gather(resources.states->sample_hidden(
                                    device_tensor(*buffers.prefill_sampled_offsets)
                                        .slice(0, 0, batch)),
                                device_tensor(buffers.batch.live_rows).slice(0, 0, batch), sample,
                                cuda);
                } else {
                    sample = f.tokens ? f.sample.slice(1, f.tokens - 1, 1) : f.sample;
                }
                auto logits = device_tensor(*buffers.logits).slice(1, 0, batch);
                execution::project_head(sample, parameters.text.head, logits, resources.workspace,
                                        cuda);
            }
            sample_forward(batch, f.first_sample);
        }
        copy_sample_result(batch, f.verify.has_value(), f.first_sample);
    }
    enqueue_round_readout();
    gpu_timer.record_result();
    compute_done.record(cuda.stream());
    f.phase = ComputePhase::AwaitResult;
}

void RankProgramImpl::copy_sample_result(std::int32_t batch, bool verify, bool first_token) {
    const auto& io   = resources.buffers();
    const auto begin = io.sampled_ids->region.offset;
    auto bytes       = std::size_t(batch) * sizeof(TokenId);
    if (verify || (!first_token && io.top1_probabilities)) {
        const auto& last = (verify ? *io.draft_confidences : *io.top1_probabilities).region;
        bytes            = last.offset + last.bytes - begin;
    }
    copy_bytes_async(resources.egress().subspan(0, bytes),
                     resources.persistent().subspan(begin, bytes), cuda);
}

} // namespace ninfer::models::qwen4_exp::detail
