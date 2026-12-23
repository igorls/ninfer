#include "core/buffer.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/sycl_interop.h"
#include "core/transfer.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

int expect_u32(ninfer::DeviceContext& device, const ninfer::DeviceBuffer& buf, std::size_t index,
               std::uint32_t expected, const char* label) {
    ninfer::PinnedHostBuffer host(sizeof(std::uint32_t));
    ninfer::copy_bytes_async(
        host.span(), buf.span().subspan(index * sizeof(std::uint32_t), sizeof(std::uint32_t)),
        device.execution_view());
    device.synchronize();
    const std::uint32_t actual = *static_cast<const std::uint32_t*>(host.data());
    if (actual == expected) { return 0; }
    std::cerr << label << " expected 0x" << std::hex << expected << ", got 0x" << actual
              << std::dec << '\n';
    return 1;
}

void launch_add_one(ninfer::GpuStreamHandle stream, std::uint32_t* dst) {
    auto& q = ninfer::sycl_detail::queue_from(stream);
    q.parallel_for(sycl::nd_range<1>(1, 1), [=](sycl::nd_item<1>) { dst[0] += 1U; });
}

void launch_append_digit(ninfer::GpuStreamHandle stream, std::uint32_t* values, std::uint32_t digit,
                         std::size_t groups) {
    auto& q = ninfer::sycl_detail::queue_from(stream);
    q.parallel_for(sycl::nd_range<1>(groups, 1), [=](sycl::nd_item<1> item) {
        const auto g = item.get_group_linear_id();
        if (g == 0) { values[0] = values[0] * 10U + digit; }
        sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            counter(values[1]);
        counter.fetch_add(1U);
    });
}

void launch_write_u32(ninfer::GpuStreamHandle stream, std::uint32_t* dst, std::uint32_t value) {
    auto& q = ninfer::sycl_detail::queue_from(stream);
    q.parallel_for(sycl::nd_range<1>(1, 1), [=](sycl::nd_item<1>) { dst[0] = value; });
}

int check_basic_upload_update_recover(ninfer::DeviceContext& device) {
    const auto exec_view = device.execution_view();
    ninfer::DeviceBuffer storage(device.device(), sizeof(std::uint32_t));
    ninfer::fill_bytes_async(storage.span(), 0x33, exec_view);
    device.synchronize();

    ninfer::DecodeGraphDefinition first;
    first.capture(device.stream(), [&] { ninfer::fill_bytes_async(storage.span(), 0x11, exec_view); });
    ninfer::DecodeGraphDefinition second;
    second.capture(device.stream(),
                   [&] { ninfer::fill_bytes_async(storage.span(), 0x22, exec_view); });

    int failures = 0;
    ninfer::DecodeGraphExecutable executable;
    executable.instantiate(first);
    executable.upload(device.stream());
    device.synchronize();
    failures += expect_u32(device, storage, 0, 0x33333333U, "initial graph upload");

    executable.launch(device.stream());
    device.synchronize();
    failures += expect_u32(device, storage, 0, 0x11111111U, "first graph launch");

    executable.update(second);
    executable.upload(device.stream());
    device.synchronize();
    failures += expect_u32(device, storage, 0, 0x11111111U, "updated graph upload");

    executable.launch(device.stream());
    device.synchronize();
    failures += expect_u32(device, storage, 0, 0x22222222U, "updated graph launch");

    // Empty graph capture and replay.
    ninfer::DecodeGraphDefinition empty_def;
    empty_def.capture(device.stream(), [] {});
    executable.instantiate(empty_def);
    executable.launch(device.stream());
    device.synchronize();
    failures += expect_u32(device, storage, 0, 0x22222222U, "empty graph preserves state");

    // Abandon capture on exception and verify clean recovery.
    try {
        ninfer::DecodeGraphDefinition abandoned;
        abandoned.capture(device.stream(), [&] {
            ninfer::fill_bytes_async(storage.span(), 0x44, exec_view);
            throw ninfer::DeviceAllocationError("startup test");
        });
        ++failures;
    } catch (const ninfer::DeviceAllocationError&) {}

    {
        ninfer::DecodeGraphDefinition recovered;
        recovered.capture(device.stream(),
                          [&] { ninfer::fill_bytes_async(storage.span(), 0x55, exec_view); });
        executable.instantiate(recovered);
    }
    // Definition destroyed before replay: executable must remain valid.
    executable.launch(device.stream());
    device.synchronize();
    failures += expect_u32(device, storage, 0, 0x55555555U,
                           "capture after failed preparation & post-def-reset replay");
    return failures;
}

int check_mutated_inputs_bit_exact(ninfer::DeviceContext& device) {
    constexpr std::size_t kElems = 512;
    const auto bytes             = kElems * sizeof(std::uint32_t);
    const auto exec_view         = device.execution_view();

    ninfer::PinnedHostBuffer h_in(bytes), h_out_graph(bytes), h_out_eager(bytes);
    ninfer::DeviceBuffer d_in(device.device(), bytes);
    ninfer::DeviceBuffer d_tmp(device.device(), bytes);
    ninfer::DeviceBuffer d_out(device.device(), bytes);

    auto* p_in  = static_cast<std::uint32_t*>(d_in.data());
    auto* p_tmp = static_cast<std::uint32_t*>(d_tmp.data());
    auto* p_out = static_cast<std::uint32_t*>(d_out.data());
    auto& q     = ninfer::sycl_detail::queue_from(exec_view);

    const auto body = [&](ninfer::MemorySpan h_dst) {
        ninfer::copy_bytes_async(d_in.span(), h_in.span(), exec_view);
        ninfer::fill_bytes_async(d_tmp.span(), 0, exec_view);
        q.parallel_for(sycl::nd_range<1>(kElems, 64), [=](sycl::nd_item<1> item) {
            const auto i = item.get_global_linear_id();
            p_tmp[i]     = (p_in[i] * 2654435761U) ^ (static_cast<std::uint32_t>(i) * 17U + 3U);
        });
        // Exercise 2D strided D2D kernel copy inside graph capture (used by DFlash2 QKV unpack).
        ninfer::copy_rows_async(d_out.span(), 16 * sizeof(std::uint32_t), d_tmp.span(),
                                16 * sizeof(std::uint32_t), 12 * sizeof(std::uint32_t), kElems / 16,
                                exec_view);
        q.parallel_for(sycl::nd_range<1>(kElems, 64), [=](sycl::nd_item<1> item) {
            const auto i = item.get_global_linear_id();
            p_out[i]     = p_out[i] + p_tmp[i] + 1U;
        });
        ninfer::copy_bytes_async(h_dst, d_out.span(), exec_view);
    };

    ninfer::DecodeGraphDefinition def;
    def.capture(device.stream(), [&] { body(h_out_graph.span()); });
    ninfer::DecodeGraphExecutable exec;
    exec.instantiate(def);

    int failures = 0;
    auto* in_u32 = static_cast<std::uint32_t*>(h_in.data());
    for (std::uint32_t round = 0; round < 8; ++round) {
        for (std::size_t i = 0; i < kElems; ++i) {
            in_u32[i] = round * 10007U + static_cast<std::uint32_t>(i * 31U + 5U);
        }
        ninfer::fill_bytes_async(d_out.span(), 0xaa, exec_view);
        device.synchronize();
        exec.launch(device.stream());
        device.synchronize();

        ninfer::fill_bytes_async(d_out.span(), 0xaa, exec_view);
        device.synchronize();
        body(h_out_eager.span());
        device.synchronize();

        if (std::memcmp(h_out_graph.data(), h_out_eager.data(), bytes) != 0) {
            std::cerr << "mutated input replay diverged from eager at round " << round << '\n';
            ++failures;
        }
    }
    return failures;
}

int check_external_event(ninfer::DeviceContext& device) {
    const auto exec_view = device.execution_view();
    ninfer::DeviceBuffer storage(device.device(), sizeof(std::uint32_t));
    ninfer::PinnedHostBuffer host(sizeof(std::uint32_t));
    ninfer::CudaCompletionEvent ready(device);
    ninfer::DecodeGraphDefinition definitions[2];
    for (int i = 0; i < 2; ++i) {
        definitions[i].capture(device.stream(), [&] {
            ninfer::fill_bytes_async(storage.span(), static_cast<std::uint8_t>(i + 1), exec_view);
            ninfer::copy_bytes_async(host.span(), storage.span(), exec_view);
            ready.record_external(device.stream());
            // Suffix overwrites source after the handoff event.
            ninfer::fill_bytes_async(storage.span(), 0xff, exec_view);
        });
    }
    ninfer::DecodeGraphExecutable executable;
    executable.instantiate(definitions[0]);
    int failures = 0;
    for (int iteration = 0; iteration < 32; ++iteration) {
        const auto value = static_cast<std::uint32_t>(iteration % 2 + 1) * 0x01010101U;
        executable.update(definitions[iteration % 2]);
        *static_cast<std::uint32_t*>(host.data()) = 0;
        executable.launch(device.stream());
        ready.synchronize();
        if (*static_cast<const std::uint32_t*>(host.data()) != value) {
            std::cerr << "external event exposed stale data after replay/update\n";
            ++failures;
        }
        device.synchronize();
        failures += expect_u32(device, storage, 0, 0xffffffffU, "graph suffix");
    }
    return failures;
}

int check_external_wait(ninfer::DeviceContext& device) {
    const auto exec_view = device.execution_view();
    ninfer::DeviceBuffer source(device.device(), sizeof(std::uint32_t));
    ninfer::DeviceBuffer destination(device.device(), sizeof(std::uint32_t));
    ninfer::CudaStream producer(device);
    const auto prod_view = device.execution_view(producer.stream());
    ninfer::CudaCompletionEvent ready(device);
    ready.record(producer.stream());
    ready.synchronize();

    ninfer::DecodeGraphDefinition definition;
    definition.capture(device.stream(), [&] {
        ready.wait_external(device.stream());
        ninfer::copy_bytes_async(destination.span(), source.span(), exec_view);
    });
    ninfer::DecodeGraphExecutable executable;
    executable.instantiate(definition);
    int failures = 0;
    for (int i = 0; i < 32; ++i) {
        ninfer::fill_bytes_async(source.span(), static_cast<std::uint8_t>(i + 1), prod_view);
        ready.record(producer.stream());
        executable.launch(device.stream());
        device.synchronize();
        failures += expect_u32(device, destination, 0, static_cast<std::uint32_t>(i + 1) * 0x01010101U,
                               "external producer generation during replay");
    }
    return failures;
}

int check_sections_and_child(ninfer::DeviceContext& device) {
    const auto exec_view = device.execution_view();
    ninfer::DeviceBuffer source(device.device(), 2 * sizeof(std::uint32_t));
    ninfer::DeviceBuffer destination(device.device(), 2 * sizeof(std::uint32_t));
    ninfer::PinnedHostBuffer readback_host(sizeof(std::uint32_t));
    auto* src_u32 = static_cast<std::uint32_t*>(source.data());

    ninfer::DecodeGraphDefinition children[2], parent;
    for (int i = 0; i < 2; ++i) {
        children[i].capture(device.stream(), [&] {
            ninfer::fill_bytes_async(source.span().subspan(0, sizeof(std::uint32_t)),
                                     static_cast<std::uint8_t>(i + 1), exec_view);
        });
    }

    ninfer::DecodeGraphChild child;
    ninfer::DecodeGraphSection optional_kernel, optional_readback, uncaptured_section;
    ninfer::DecodeGraphSection outer_nested, inner_nested;
    parent.capture(device.stream(), [&] {
        ninfer::fill_bytes_async(source.span(), 0xff, exec_view);
        child = children[0].append_to(device.stream());
        optional_kernel.capture(device.stream(), [&] {
            launch_write_u32(device.stream(), src_u32, 0x03030303U);
        });
        optional_readback.capture(device.stream(), [&] {
            ninfer::copy_bytes_async(readback_host.span(),
                                     source.span().subspan(0, sizeof(std::uint32_t)), exec_view);
        });
        outer_nested.capture(device.stream(), [&] {
            launch_write_u32(device.stream(), src_u32 + 1, 0x10U);
            inner_nested.capture(device.stream(), [&] {
                launch_add_one(device.stream(), src_u32 + 1);
            });
        });
        ninfer::copy_bytes_async(destination.span(), source.span(), exec_view);
    });

    ninfer::DecodeGraphExecutable executable;
    executable.instantiate(parent);
    // Uncaptured section toggling must be a valid no-op (mirrors Muse Glimmer readback_).
    uncaptured_section.set_enabled(executable, false);
    uncaptured_section.set_enabled(executable, true);

    int failures = 0;
    for (int i = 0; i < 8; ++i) {
        executable.update_child(child, children[i % 2]);
        const bool en_kernel   = (i / 2) % 2 == 0;
        const bool en_readback = (i % 2) == 0;
        const bool en_outer    = (i / 4) == 0;
        const bool en_inner    = (i % 3) != 0;
        optional_kernel.set_enabled(executable, en_kernel);
        optional_readback.set_enabled(executable, en_readback);
        outer_nested.set_enabled(executable, en_outer);
        inner_nested.set_enabled(executable, en_inner);

        *static_cast<std::uint32_t*>(readback_host.data()) = 0xdeadbeefU;
        executable.launch(device.stream());
        device.synchronize();

        const std::uint32_t expected_slot0 =
            static_cast<std::uint32_t>(en_kernel ? 3 : (i % 2 + 1)) * 0x01010101U;
        failures += expect_u32(device, destination, 0, expected_slot0,
                               "child update and optional kernel section");
        const std::uint32_t expected_host = en_readback ? expected_slot0 : 0xdeadbeefU;
        if (*static_cast<const std::uint32_t*>(readback_host.data()) != expected_host) {
            std::cerr << "optional memcpy readback section mismatch\n";
            ++failures;
        }
        const std::uint32_t expected_slot1 =
            !en_outer ? 0xffffffffU : (en_inner ? 0x11U : 0x10U);
        failures += expect_u32(device, destination, 1, expected_slot1, "nested sections");
    }

    // Verify try_update resets section enabled state and reset_enabled_cache syncs host cache.
    if (!executable.try_update(parent)) {
        std::cerr << "try_update(parent) unexpectedly returned false\n";
        ++failures;
    }
    optional_kernel.reset_enabled_cache();
    optional_readback.reset_enabled_cache();
    outer_nested.reset_enabled_cache();
    inner_nested.reset_enabled_cache();
    executable.launch(device.stream());
    device.synchronize();
    failures += expect_u32(device, destination, 0, 0x03030303U, "post try_update default enabled");
    failures += expect_u32(device, destination, 1, 0x11U, "post try_update nested default enabled");
    return failures;
}

int check_kernel_slice_and_patch(ninfer::DeviceContext& device, unsigned count) {
    const auto stream    = device.stream();
    const auto secondary = device.transfer_stream();
    const auto exec_view = device.execution_view();
    ninfer::DeviceBuffer storage(device.device(), 4 * sizeof(std::uint32_t));
    auto* values = static_cast<std::uint32_t*>(storage.data());

    ninfer::CudaCompletionEvent fork(device), join(device);
    ninfer::DecodeGraphKernelPatch patch;
    patch.capture(stream, [&] {
        for (unsigned i = 0; i < count; ++i) { launch_append_digit(stream, values, 7U + i, i + 2); }
    });

    ninfer::DecodeGraphKernelSlice slice;
    ninfer::DecodeGraphDefinition parent;
    parent.capture(stream, [&] {
        if (count > 1) {
            fork.record(stream);
            fork.wait(secondary);
            launch_add_one(secondary, values + 2);
            join.record(secondary);
            launch_add_one(stream, values + 3);
            join.wait(stream);
        }
        slice.capture(stream, [&] {
            for (unsigned i = 0; i < count; ++i) { launch_append_digit(stream, values, i + 1U, 1); }
        });
    });

    if (slice.size() != count || patch.params().size() != count) {
        std::cerr << "kernel chain length mismatch: slice=" << slice.size()
                  << " patch=" << patch.params().size() << " expected=" << count << '\n';
        return 1;
    }

    ninfer::DecodeGraphExecutable executable;
    executable.instantiate(parent);
    int failures = 0;
    for (bool updated : {false, true}) {
        ninfer::fill_bytes_async(storage.span(), 0, exec_view);
        if (updated) { executable.update_slice(slice, patch); }
        executable.launch(stream);
        device.synchronize();
        std::uint32_t digits = 0, blocks = 0;
        for (unsigned i = 0; i < count; ++i) {
            digits = digits * 10U + (updated ? 7U + i : i + 1U);
            blocks += updated ? (i + 2U) : 1U;
        }
        failures += expect_u32(device, storage, 0, digits, "patched launch order and scalar args");
        failures += expect_u32(device, storage, 1, blocks, "patched launch grid");
        if (count > 1) {
            failures += expect_u32(device, storage, 2, 1U, "secondary branch survives slice patch");
            failures += expect_u32(device, storage, 3, 1U, "primary branch survives slice patch");
        }
    }
    return failures;
}

int check_invalid_kernel_patch(ninfer::DeviceContext& device) {
    const auto stream    = device.stream();
    const auto exec_view = device.execution_view();
    ninfer::DeviceBuffer storage(device.device(), sizeof(std::uint32_t));
    auto* value = static_cast<std::uint32_t*>(storage.data());
    ninfer::DecodeGraphKernelPatch patch;
    patch.capture(stream, [&] { launch_add_one(stream, value); });
    for (const std::function<void()>& body : std::array<std::function<void()>, 2>{
             [] {}, [&] { ninfer::fill_bytes_async(storage.span(), 0, exec_view); }}) {
        try {
            patch.capture(stream, body);
        } catch (const std::logic_error&) {
            if (!patch.ready() && patch.params().empty()) { continue; }
        }
        std::cerr << "invalid kernel patch survived capture validation\n";
        return 1;
    }
    return 0;
}

int check_gated_slice_and_access_policy(ninfer::DeviceContext& device) {
    const auto stream    = device.stream();
    const auto exec_view = device.execution_view();
    ninfer::DeviceBuffer storage(device.device(), 4 * sizeof(std::uint32_t));
    auto* values = static_cast<std::uint32_t*>(storage.data());
    ninfer::fill_bytes_async(storage.span(), 0, exec_view);

    ninfer::DecodeGraphKernelPatch one, two;
    one.capture(stream, [&] { launch_append_digit(stream, values + 1, 3U, 2); });
    two.capture(stream, [&] { launch_append_digit(stream, values + 1, 5U, 4); });

    ninfer::DecodeGraphKernelSlice slice;
    ninfer::DecodeGraphSection optional_slice, optional_memset;
    ninfer::DecodeGraphAccessPolicyGroup policy_group;
    ninfer::DecodeGraphDefinition round;
    round.capture(stream, [&] {
        policy_group.capture(stream, [&] { launch_add_one(stream, values); });
        optional_slice.capture(stream, [&] {
            slice.capture(stream, [&] { launch_append_digit(stream, values + 1, 1U, 1); });
        });
        optional_memset.capture(stream, [&] {
            ninfer::fill_bytes_async(
                storage.span().subspan(3 * sizeof(std::uint32_t), sizeof(std::uint32_t)), 0x77,
                exec_view);
        });
    });

    ninfer::DecodeGraphExecutable graph;
    graph.instantiate(round);
    int failures = 0;
    if (policy_group.apply(round, graph, ninfer::AccessPolicyWindow{})) {
        std::cerr << "SYCL AccessPolicyGroup::apply unexpectedly returned true\n";
        ++failures;
    }
    for (unsigned i = 0; i < 4; ++i) {
        const bool active = (i == 0 || i == 3);
        optional_slice.set_enabled(graph, active);
        optional_memset.set_enabled(graph, i == 2);
        if (active) { graph.update_slice(slice, i ? two : one); }
        graph.launch(stream);
        device.synchronize();
        failures += expect_u32(device, storage, 0, i + 1U, "access policy group kernel");
        failures += expect_u32(device, storage, 1, i == 3 ? 35U : 3U, "gated slice scalar args");
        failures += expect_u32(device, storage, 2, i == 3 ? 6U : 2U, "gated slice grid");
        failures +=
            expect_u32(device, storage, 3, i >= 2 ? 0x77777777U : 0U, "optional memset section");
    }
    return failures;
}

int check_muse_glimmer_fused_round_topology(ninfer::DeviceContext& device) {
    // Mirrors Muse Glimmer 1.5's fused DFlash2 decode graph:
    //   ingress H2D -> draft_timer.start -> draft kernels -> draft_timer.stop ->
    //   section(draft_readback D2H) -> drafts_done.record_external -> verify_ids ->
    //   target_timer.start -> target kernels -> section(head) -> target_timer.stop ->
    //   section(decision + copy_result D2H).
    const auto stream    = device.stream();
    const auto exec_view = device.execution_view();
    auto& q              = ninfer::sycl_detail::queue_from(exec_view);

    ninfer::PinnedHostBuffer h_ingress(sizeof(std::uint32_t));
    ninfer::PinnedHostBuffer h_draft_out(sizeof(std::uint32_t));
    ninfer::PinnedHostBuffer h_result_out(sizeof(std::uint32_t));
    ninfer::DeviceBuffer d_state(device.device(), 4 * sizeof(std::uint32_t));
    auto* s = static_cast<std::uint32_t*>(d_state.data());

    ninfer::CudaEventTimer draft_timer(device), target_timer(device);
    ninfer::CudaCompletionEvent drafts_done(device);
    ninfer::DecodeGraphSection draft_readback, head, decision, unused_readback;

    ninfer::DecodeGraphDefinition def;
    def.capture(stream, [&] {
        ninfer::copy_bytes_async(d_state.span().subspan(0, sizeof(std::uint32_t)), h_ingress.span(),
                                 exec_view);
        draft_timer.start_external();
        q.parallel_for(sycl::nd_range<1>(1, 1), [=](sycl::nd_item<1>) { s[1] = s[0] * 3U + 1U; });
        draft_timer.record_stop_external();
        draft_readback.capture(stream, [&] {
            ninfer::copy_bytes_async(
                h_draft_out.span(),
                d_state.span().subspan(sizeof(std::uint32_t), sizeof(std::uint32_t)), exec_view);
        });
        drafts_done.record_external(stream);
        q.parallel_for(sycl::nd_range<1>(1, 1), [=](sycl::nd_item<1>) { s[2] = s[1] + 10U; });
        target_timer.start_external();
        q.parallel_for(sycl::nd_range<1>(1, 1), [=](sycl::nd_item<1>) { s[2] = s[2] * 2U; });
        head.capture(stream, [&] {
            q.parallel_for(sycl::nd_range<1>(1, 1), [=](sycl::nd_item<1>) { s[2] += 5U; });
        });
        target_timer.record_stop_external();
        decision.capture(stream, [&] {
            q.parallel_for(sycl::nd_range<1>(1, 1), [=](sycl::nd_item<1>) { s[3] = s[2] ^ 0x55U; });
            ninfer::copy_bytes_async(
                h_result_out.span(),
                d_state.span().subspan(3 * sizeof(std::uint32_t), sizeof(std::uint32_t)),
                exec_view);
        });
    });

    ninfer::DecodeGraphExecutable exec;
    exec.instantiate(def);
    exec.upload(stream);

    int failures = 0;
    for (int mask = 0; mask < 8; ++mask) {
        const bool en_draft_rb = (mask & 1) != 0;
        const bool en_head     = (mask & 2) != 0;
        const bool en_decision = (mask & 4) != 0;

        draft_readback.set_enabled(exec, en_draft_rb);
        head.set_enabled(exec, en_head);
        decision.set_enabled(exec, en_decision);
        unused_readback.set_enabled(exec, en_draft_rb);

        const std::uint32_t seed                            = 100U + static_cast<std::uint32_t>(mask);
        *static_cast<std::uint32_t*>(h_ingress.data())      = seed;
        *static_cast<std::uint32_t*>(h_draft_out.data())    = 0xbad00001U;
        *static_cast<std::uint32_t*>(h_result_out.data())   = 0xbad00002U;

        exec.launch(stream);
        drafts_done.synchronize();
        const std::uint32_t expected_draft = seed * 3U + 1U;
        const std::uint32_t got_draft = *static_cast<const std::uint32_t*>(h_draft_out.data());
        if (got_draft != (en_draft_rb ? expected_draft : 0xbad00001U)) {
            std::cerr << "fused round draft readback mismatch at mask=" << mask << '\n';
            ++failures;
        }

        device.synchronize();
        const std::uint32_t expected_target = (expected_draft + 10U) * 2U + (en_head ? 5U : 0U);
        const std::uint32_t expected_res    = en_decision ? (expected_target ^ 0x55U) : 0xbad00002U;
        const std::uint32_t got_res         = *static_cast<const std::uint32_t*>(h_result_out.data());
        if (got_res != expected_res) {
            std::cerr << "fused round decision mismatch at mask=" << mask << '\n';
            ++failures;
        }
        if (draft_timer.elapsed_ms() < 0.0f || target_timer.elapsed_ms() < 0.0f) {
            std::cerr << "fused round negative GPU timer delta at mask=" << mask << '\n';
            ++failures;
        }
    }
    return failures;
}

int check_400_launch_speedup_and_bit_exact(ninfer::DeviceContext& device) {
    constexpr int kLaunches = 400;
    constexpr std::size_t kElems = 256;
    const auto exec_view         = device.execution_view();
    auto& q                      = ninfer::sycl_detail::queue_from(exec_view);

    ninfer::DeviceBuffer d_buf(device.device(), kElems * sizeof(std::uint32_t));
    ninfer::PinnedHostBuffer h_eager(kElems * sizeof(std::uint32_t));
    ninfer::PinnedHostBuffer h_graph(kElems * sizeof(std::uint32_t));
    auto* ptr = static_cast<std::uint32_t*>(d_buf.data());

    const auto chain = [&] {
        for (int k = 0; k < kLaunches; ++k) {
            const std::uint32_t delta = static_cast<std::uint32_t>((k & 7) + 1);
            q.parallel_for(sycl::nd_range<1>(kElems, kElems), [=](sycl::nd_item<1> item) {
                const auto i = item.get_global_linear_id();
                ptr[i] += delta;
            });
        }
    };

    ninfer::DecodeGraphDefinition def;
    def.capture(device.stream(), chain);
    ninfer::DecodeGraphExecutable exec;
    exec.instantiate(def);
    exec.upload(device.stream());

    // Bit-exactness verification
    ninfer::fill_bytes_async(d_buf.span(), 0, exec_view);
    chain();
    ninfer::copy_bytes_async(h_eager.span(), d_buf.span(), exec_view);
    device.synchronize();

    ninfer::fill_bytes_async(d_buf.span(), 0, exec_view);
    exec.launch(device.stream());
    ninfer::copy_bytes_async(h_graph.span(), d_buf.span(), exec_view);
    device.synchronize();

    if (std::memcmp(h_eager.data(), h_graph.data(), kElems * sizeof(std::uint32_t)) != 0) {
        std::cerr << "400-launch graph replay diverged from eager\n";
        return 1;
    }

    // Warmup both paths so clocks are boosted.
    for (int w = 0; w < 10; ++w) {
        chain();
        device.synchronize();
        exec.launch(device.stream());
        device.synchronize();
    }

    constexpr int kRounds = 40;
    std::vector<double> eager_us, graph_us, graph_submit_us;
    eager_us.reserve(kRounds);
    graph_us.reserve(kRounds);
    graph_submit_us.reserve(kRounds);
    for (int r = 0; r < kRounds; ++r) {
        {
            const auto t0 = std::chrono::steady_clock::now();
            chain();
            device.synchronize();
            const auto t1 = std::chrono::steady_clock::now();
            eager_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        {
            const auto t0 = std::chrono::steady_clock::now();
            exec.launch(device.stream());
            const auto t1 = std::chrono::steady_clock::now();
            device.synchronize();
            const auto t2 = std::chrono::steady_clock::now();
            graph_submit_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            graph_us.push_back(std::chrono::duration<double, std::micro>(t2 - t0).count());
        }
    }
    std::sort(eager_us.begin(), eager_us.end());
    std::sort(graph_us.begin(), graph_us.end());
    std::sort(graph_submit_us.begin(), graph_submit_us.end());
    const double med_eager  = eager_us[kRounds / 2];
    const double med_graph  = graph_us[kRounds / 2];
    const double med_submit = graph_submit_us[kRounds / 2];
    const double speedup    = med_eager / std::max(med_graph, 1.0);
    std::printf("400-launch benchmark: eager_med=%.1f us, graph_med=%.1f us (submit=%.1f us), "
                "speedup=%.2fx\n",
                med_eager, med_graph, med_submit, speedup);
    if (med_graph >= med_eager) {
        std::cerr << "expected SYCL command-graph replay to beat eager submission over 400 launches\n";
        return 1;
    }
    return 0;
}

} // namespace

int main() {
    std::unique_ptr<ninfer::DeviceContext> ctx_owner;
    try {
        ctx_owner = std::make_unique<ninfer::DeviceContext>(0);
    } catch (const std::runtime_error& error) {
        if (std::string_view(error.what()).find("no SYCL GPU devices available") !=
            std::string_view::npos) {
            std::cout << "SKIP: no usable SYCL GPU device\n";
            return 77;
        }
        std::cerr << "DeviceContext(0) failed: " << error.what() << '\n';
        return 1;
    }

    try {
        auto& device = *ctx_owner;
        int failures = 0;
        failures += check_basic_upload_update_recover(device);
        failures += check_mutated_inputs_bit_exact(device);
        failures += check_external_event(device);
        failures += check_external_wait(device);
        failures += check_sections_and_child(device);
        failures += check_kernel_slice_and_patch(device, 1);
        failures += check_kernel_slice_and_patch(device, 3);
        failures += check_invalid_kernel_patch(device);
        failures += check_gated_slice_and_access_policy(device);
        failures += check_muse_glimmer_fused_round_topology(device);
        failures += check_400_launch_speedup_and_bit_exact(device);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "SYCL decode graph test failed: " << error.what() << '\n';
        return 1;
    }
}
