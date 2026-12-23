#include "core/decode_graph.h"

#include "core/device.h"
#include "core/sycl_interop.h"

#include <sycl/ext/oneapi/experimental/graph.hpp>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer {
namespace {

namespace syclex = sycl::ext::oneapi::experimental;

using ModifiableGraph = syclex::command_graph<syclex::graph_state::modifiable>;
using ExecutableGraph = syclex::command_graph<syclex::graph_state::executable>;

constexpr std::size_t kInvalidIndex = static_cast<std::size_t>(-1);

struct SyclGraphSegment {
    ModifiableGraph modifiable;
    mutable std::mutex cache_mutex;
    mutable std::shared_ptr<ExecutableGraph> cached_exec;

    explicit SyclGraphSegment(ModifiableGraph graph) : modifiable(std::move(graph)) {}

    std::shared_ptr<ExecutableGraph> get_executable() const {
        std::lock_guard<std::mutex> lock(cache_mutex);
        if (!cached_exec) {
            cached_exec = std::make_shared<ExecutableGraph>(modifiable.finalize());
        }
        return cached_exec;
    }
};

struct SyclGraphDefinition;

enum class StepKind : std::uint8_t {
    Segment,
    Child,
    Slice,
    ExternalEventRecord,
    ExternalEventWait,
    ExternalTimerStart,
    ExternalTimerStop,
};

struct SyclGraphStep {
    StepKind kind = StepKind::Segment;
    std::vector<std::size_t> sections;
    std::shared_ptr<SyclGraphSegment> segment;
    std::size_t slot_index                 = 0;
    SyclEventHandle* event_mut             = nullptr;
    const SyclEventHandle* event_const     = nullptr;
    SyclTimerHandle* timer                 = nullptr;
};

struct SyclGraphDefinition {
    std::vector<SyclGraphStep> steps;
    std::vector<std::shared_ptr<const SyclGraphDefinition>> children;
    std::vector<std::shared_ptr<SyclGraphSegment>> slices;
    std::size_t section_count = 0;
};

struct SyclGraphDefinitionBox {
    std::shared_ptr<SyclGraphDefinition> def;
};

struct SyclExecStep {
    StepKind kind = StepKind::Segment;
    std::vector<std::size_t> sections;
    std::shared_ptr<ExecutableGraph> exec;
    std::size_t slot_index             = 0;
    SyclEventHandle* event_mut         = nullptr;
    const SyclEventHandle* event_const = nullptr;
    SyclTimerHandle* timer             = nullptr;
};

struct SyclGraphExecutable {
    std::vector<SyclExecStep> steps;
    std::vector<std::shared_ptr<SyclGraphExecutable>> children;
    std::vector<std::shared_ptr<ExecutableGraph>> slices;
    std::vector<std::uint8_t> section_enabled;
};

struct SyclCaptureState {
    GpuStreamHandle stream = nullptr;
    sycl::context context;
    sycl::device device;
    std::unique_ptr<ModifiableGraph> open_graph;
    std::shared_ptr<SyclGraphDefinition> definition;
    std::vector<std::size_t> active_sections;
    bool recording      = false;
    bool in_kernel_slice = false;

    SyclCaptureState(GpuStreamHandle s, const sycl::context& ctx, const sycl::device& dev)
        : stream(s), context(ctx), device(dev),
          definition(std::make_shared<SyclGraphDefinition>()) {
        open_fresh_segment();
    }

    ~SyclCaptureState() { discard_open_segment_noexcept(); }

    void open_fresh_segment() {
        open_graph = std::make_unique<ModifiableGraph>(
            context, device, sycl::property_list{syclex::property::graph::no_cycle_check{}});
        open_graph->begin_recording(stream->queue);
        recording = true;
    }

    std::unique_ptr<ModifiableGraph> close_open_segment() {
        if (!recording || !open_graph) { return nullptr; }
        recording = false;
        auto closed = std::move(open_graph);
        closed->end_recording();
        return closed;
    }

    void flush_open_segment_and_reopen() {
        auto closed = close_open_segment();
        if (closed && !closed->empty()) {
            SyclGraphStep step;
            step.kind     = StepKind::Segment;
            step.sections = active_sections;
            step.segment  = std::make_shared<SyclGraphSegment>(std::move(*closed));
            definition->steps.push_back(std::move(step));
        }
        open_fresh_segment();
    }

    void discard_open_segment_noexcept() noexcept {
        if (!recording || !open_graph) { return; }
        recording = false;
        try {
            open_graph->end_recording();
        } catch (const std::exception& err) {
            std::fprintf(stderr, "SYCL graph capture discard failed: %s\n", err.what());
        } catch (...) {}
        open_graph.reset();
    }
};

// Keep a thread-local stack of active capture states so nested captures on distinct
// queues are found cleanly without exposing private DecodeGraphCapture fields.
thread_local std::vector<SyclCaptureState*> tls_capture_stack;

SyclCaptureState* lookup_active_capture(GpuStreamHandle stream) noexcept {
    if (stream == nullptr) { return nullptr; }
    for (auto it = tls_capture_stack.rbegin(); it != tls_capture_stack.rend(); ++it) {
        if (*it != nullptr && (*it)->stream == stream) { return *it; }
    }
    return nullptr;
}

SyclCaptureState& require_active_capture(GpuStreamHandle stream) {
    auto* state = lookup_active_capture(stream);
    if (state == nullptr) {
        throw std::logic_error("inline graph recording requires an active parent capture");
    }
    return *state;
}

[[noreturn]] void invalid_kernel_chain() {
    throw std::logic_error("graph kernel slice requires a non-empty single dependency chain");
}

std::size_t validate_kernel_chain(const ModifiableGraph& graph) {
    const auto nodes = graph.get_nodes();
    if (nodes.empty()) { invalid_kernel_chain(); }
    for (const auto& node : nodes) {
        if (node.get_type() != syclex::node_type::kernel) {
            throw std::logic_error("graph kernel slice requires ordinary kernel nodes");
        }
    }
    const auto roots = graph.get_root_nodes();
    if (roots.size() != 1) { invalid_kernel_chain(); }

    std::size_t visited             = 0;
    std::optional<syclex::node> cur = roots.front();
    while (cur.has_value()) {
        ++visited;
        const auto successors = cur->get_successors();
        if (successors.size() > 1) { invalid_kernel_chain(); }
        if (successors.empty()) {
            cur.reset();
        } else {
            cur.emplace(successors.front());
        }
        if (visited > nodes.size()) { invalid_kernel_chain(); }
    }
    if (visited != nodes.size()) { invalid_kernel_chain(); }
    return nodes.size();
}

std::shared_ptr<SyclGraphExecutable> build_executable(const SyclGraphDefinition& def) {
    auto exec = std::make_shared<SyclGraphExecutable>();
    exec->section_enabled.assign(def.section_count, 1U);

    exec->children.reserve(def.children.size());
    for (const auto& child_def : def.children) {
        exec->children.push_back(build_executable(*child_def));
    }

    exec->slices.reserve(def.slices.size());
    for (const auto& slice_seg : def.slices) {
        exec->slices.push_back(slice_seg->get_executable());
    }

    exec->steps.reserve(def.steps.size());
    for (const auto& step : def.steps) {
        SyclExecStep out;
        out.kind        = step.kind;
        out.sections    = step.sections;
        out.slot_index  = step.slot_index;
        out.event_mut   = step.event_mut;
        out.event_const = step.event_const;
        out.timer       = step.timer;
        if (step.kind == StepKind::Segment) {
            out.exec = step.segment->get_executable();
        }
        exec->steps.push_back(std::move(out));
    }
    return exec;
}

bool step_enabled(const SyclGraphExecutable& exec, const std::vector<std::size_t>& sections) noexcept {
    for (const auto sid : sections) {
        if (sid < exec.section_enabled.size() && exec.section_enabled[sid] == 0U) { return false; }
    }
    return true;
}

void launch_executable(const SyclGraphExecutable& exec, GpuStreamHandle stream) {
    auto& q = sycl_detail::queue_from(stream);
    for (const auto& step : exec.steps) {
        if (!step_enabled(exec, step.sections)) { continue; }
        switch (step.kind) {
        case StepKind::Segment:
            if (step.exec) { (void)q.ext_oneapi_graph(*step.exec); }
            break;
        case StepKind::Child:
            if (step.slot_index < exec.children.size() && exec.children[step.slot_index]) {
                launch_executable(*exec.children[step.slot_index], stream);
            }
            break;
        case StepKind::Slice:
            if (step.slot_index < exec.slices.size() && exec.slices[step.slot_index]) {
                (void)q.ext_oneapi_graph(*exec.slices[step.slot_index]);
            }
            break;
        case StepKind::ExternalEventRecord:
            sycl_detail::record_event_now(step.event_mut, stream);
            break;
        case StepKind::ExternalEventWait:
            sycl_detail::wait_event_now(step.event_const, stream);
            break;
        case StepKind::ExternalTimerStart:
            sycl_detail::timer_start_now(step.timer, stream);
            break;
        case StepKind::ExternalTimerStop:
            sycl_detail::timer_stop_now(step.timer, stream);
            break;
        }
    }
}

SyclGraphDefinitionBox* def_box(void* ptr) noexcept {
    return static_cast<SyclGraphDefinitionBox*>(ptr);
}

const SyclGraphDefinitionBox* def_box(const void* ptr) noexcept {
    return static_cast<const SyclGraphDefinitionBox*>(ptr);
}

SyclGraphExecutable* exec_ptr(void* ptr) noexcept {
    return static_cast<SyclGraphExecutable*>(ptr);
}

const SyclGraphExecutable* exec_ptr(const void* ptr) noexcept {
    return static_cast<const SyclGraphExecutable*>(ptr);
}

void* encode_child_slot(std::size_t slot) noexcept {
    return reinterpret_cast<void*>(static_cast<std::uintptr_t>(slot + 1U));
}

std::size_t decode_child_slot(void* handle) {
    const auto raw = reinterpret_cast<std::uintptr_t>(handle);
    if (raw == 0U) { throw std::logic_error("SYCL Graph child handle is empty"); }
    return static_cast<std::size_t>(raw - 1U);
}

} // namespace

namespace sycl_detail {

bool is_stream_capturing(GpuStreamHandle stream) noexcept {
    return lookup_active_capture(stream) != nullptr;
}

bool record_external_event_if_capturing(GpuStreamHandle stream, SyclEventHandle* event) {
    auto* state = lookup_active_capture(stream);
    if (state == nullptr) { return false; }
    if (state->in_kernel_slice) {
        throw std::logic_error("external event record is not allowed inside a kernel slice");
    }
    state->flush_open_segment_and_reopen();
    SyclGraphStep step;
    step.kind      = StepKind::ExternalEventRecord;
    step.sections  = state->active_sections;
    step.event_mut = event;
    state->definition->steps.push_back(std::move(step));
    return true;
}

bool wait_external_event_if_capturing(GpuStreamHandle stream, const SyclEventHandle* event) {
    auto* state = lookup_active_capture(stream);
    if (state == nullptr) { return false; }
    if (state->in_kernel_slice) {
        throw std::logic_error("external event wait is not allowed inside a kernel slice");
    }
    state->flush_open_segment_and_reopen();
    SyclGraphStep step;
    step.kind        = StepKind::ExternalEventWait;
    step.sections    = state->active_sections;
    step.event_const = event;
    state->definition->steps.push_back(std::move(step));
    return true;
}

bool record_external_timer_if_capturing(GpuStreamHandle stream, SyclTimerHandle* timer,
                                        bool is_start) {
    auto* state = lookup_active_capture(stream);
    if (state == nullptr) { return false; }
    if (state->in_kernel_slice) {
        throw std::logic_error("external timer is not allowed inside a kernel slice");
    }
    state->flush_open_segment_and_reopen();
    SyclGraphStep step;
    step.kind     = is_start ? StepKind::ExternalTimerStart : StepKind::ExternalTimerStop;
    step.sections = state->active_sections;
    step.timer    = timer;
    state->definition->steps.push_back(std::move(step));
    return true;
}

} // namespace sycl_detail

void DecodeGraphSection::begin(GpuStreamHandle stream) {
    auto& state = require_active_capture(stream);
    if (active_capture_ != nullptr) {
        throw std::logic_error("graph section is already recording");
    }
    if (state.in_kernel_slice) {
        throw std::logic_error("graph section cannot start inside a kernel slice");
    }
    state.flush_open_segment_and_reopen();
    section_id_ = state.definition->section_count++;
    state.active_sections.push_back(section_id_);
    active_capture_ = &state;
    enabled_        = true;
}

void DecodeGraphSection::end(GpuStreamHandle stream) {
    auto* expected = std::exchange(active_capture_, nullptr);
    auto& state    = require_active_capture(stream);
    if (expected != &state || state.active_sections.empty() ||
        state.active_sections.back() != section_id_) {
        throw std::logic_error("graph section must end in its matching parent capture");
    }
    state.flush_open_segment_and_reopen();
    state.active_sections.pop_back();
}

void DecodeGraphSection::capture(GpuStreamHandle stream, const std::function<void()>& body) {
    begin(stream);
    try {
        body();
    } catch (...) {
        if (active_capture_ != nullptr) {
            auto* state = static_cast<SyclCaptureState*>(std::exchange(active_capture_, nullptr));
            if (!state->active_sections.empty() && state->active_sections.back() == section_id_) {
                state->active_sections.pop_back();
            }
        }
        throw;
    }
    end(stream);
}

void DecodeGraphSection::set_enabled(const DecodeGraphExecutable& executable, bool enabled) {
    if (!executable.ready()) { throw std::logic_error("graph section has no executable"); }
    if (enabled == enabled_) { return; }
    if (section_id_ != kInvalidIndex) {
        auto* exec = exec_ptr(executable.exec_);
        if (section_id_ >= exec->section_enabled.size()) {
            throw std::logic_error("graph section does not belong to this executable");
        }
        exec->section_enabled[section_id_] = enabled ? 1U : 0U;
    }
    enabled_ = enabled;
}

DecodeGraphDefinition::~DecodeGraphDefinition() { reset(); }

DecodeGraphDefinition::DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept
    : graph_(std::exchange(other.graph_, nullptr)) {}

DecodeGraphDefinition& DecodeGraphDefinition::operator=(DecodeGraphDefinition&& other) noexcept {
    if (this != &other) {
        reset();
        graph_ = std::exchange(other.graph_, nullptr);
    }
    return *this;
}

void DecodeGraphDefinition::capture(GpuStreamHandle stream, const std::function<void()>& body) {
    reset();
    DecodeGraphCapture capture(stream);
    body();
    *this = capture.finish();
}

DecodeGraphChild DecodeGraphDefinition::append_to(GpuStreamHandle capturing_stream) const {
    auto* state = lookup_active_capture(capturing_stream);
    if (!ready() || state == nullptr) {
        throw std::logic_error("appending a child requires a definition and active capture");
    }
    if (state->in_kernel_slice) {
        throw std::logic_error("cannot append a child graph inside a kernel slice");
    }
    state->flush_open_segment_and_reopen();
    const std::size_t slot = state->definition->children.size();
    state->definition->children.push_back(def_box(graph_)->def);
    SyclGraphStep step;
    step.kind       = StepKind::Child;
    step.sections   = state->active_sections;
    step.slot_index = slot;
    state->definition->steps.push_back(std::move(step));

    DecodeGraphChild child;
    child.node = encode_child_slot(slot);
    return child;
}

bool DecodeGraphDefinition::ready() const noexcept { return graph_ != nullptr; }

void DecodeGraphDefinition::reset() noexcept {
    delete def_box(graph_);
    graph_ = nullptr;
}

void DecodeGraphAccessPolicyGroup::capture(GpuStreamHandle stream,
                                           const std::function<void()>& body) {
    (void)require_active_capture(stream);
    body();
}

bool DecodeGraphAccessPolicyGroup::apply(const DecodeGraphDefinition&, DecodeGraphExecutable&,
                                         const AccessPolicyWindow&) {
    return false;
}

GraphConditionalHandle create_graph_conditional_handle(GpuStreamHandle, unsigned int) {
    throw std::logic_error("device-side conditional graph handles are not supported on SYCL");
}

void append_graph_conditional_if(GpuStreamHandle, GraphConditionalHandle, std::function<void()>) {
    throw std::logic_error("device-side conditional graph nodes are not supported on SYCL");
}

void DecodeGraphKernelPatch::capture(GpuStreamHandle stream, const std::function<void()>& body) {
    reset();
    DecodeGraphDefinition definition;
    definition.capture(stream, body);
    const auto& def = *def_box(definition.graph_)->def;
    if (def.steps.size() != 1 || def.steps.front().kind != StepKind::Segment ||
        !def.steps.front().segment) {
        invalid_kernel_chain();
    }
    const std::size_t kernel_count = validate_kernel_chain(def.steps.front().segment->modifiable);
    definition_                    = std::move(definition);
    params_.resize(kernel_count);
}

void DecodeGraphKernelPatch::reset() noexcept {
    params_.clear();
    definition_.reset();
}

void DecodeGraphKernelSlice::begin(GpuStreamHandle stream) {
    if (capture_ != nullptr) {
        throw std::logic_error("a graph kernel slice is already recording");
    }
    auto& state = require_active_capture(stream);
    if (state.in_kernel_slice) {
        throw std::logic_error("nested graph kernel slices are not supported");
    }
    state.flush_open_segment_and_reopen();
    state.in_kernel_slice = true;
    nodes_.clear();
    slice_slot_ = kInvalidIndex;
    capture_    = &state;
}

void DecodeGraphKernelSlice::end(GpuStreamHandle stream) {
    auto* expected = static_cast<SyclCaptureState*>(std::exchange(capture_, nullptr));
    auto& state    = require_active_capture(stream);
    if (expected != &state || !state.in_kernel_slice) {
        throw std::logic_error("a graph kernel slice must end in its parent capture");
    }
    state.in_kernel_slice = false;
    auto closed           = state.close_open_segment();
    try {
        if (!closed) { invalid_kernel_chain(); }
        const std::size_t kernel_count = validate_kernel_chain(*closed);
        const std::size_t slot         = state.definition->slices.size();
        auto segment                   = std::make_shared<SyclGraphSegment>(std::move(*closed));
        state.definition->slices.push_back(segment);

        SyclGraphStep step;
        step.kind       = StepKind::Slice;
        step.sections   = state.active_sections;
        step.slot_index = slot;
        state.definition->steps.push_back(std::move(step));

        slice_slot_ = slot;
        nodes_.assign(kernel_count, nullptr);
    } catch (...) {
        state.open_fresh_segment();
        throw;
    }
    state.open_fresh_segment();
}

void DecodeGraphKernelSlice::capture(GpuStreamHandle stream, const std::function<void()>& body) {
    begin(stream);
    try {
        body();
    } catch (...) {
        if (auto* state = static_cast<SyclCaptureState*>(std::exchange(capture_, nullptr))) {
            state->in_kernel_slice = false;
        }
        nodes_.clear();
        slice_slot_ = kInvalidIndex;
        throw;
    }
    end(stream);
}

DecodeGraphCapture::DecodeGraphCapture(GpuStreamHandle stream) : stream_(stream) {
    if (stream == nullptr) { throw std::invalid_argument("SYCL queue handle is null"); }
    if (lookup_active_capture(stream) != nullptr ||
        stream->queue.ext_oneapi_get_state() == syclex::queue_state::recording) {
        throw std::logic_error("SYCL queue is already capturing a graph");
    }
    auto& q    = stream->queue;
    auto state = std::make_unique<SyclCaptureState>(stream, q.get_context(), q.get_device());
    state_     = state.release();
    tls_capture_stack.push_back(static_cast<SyclCaptureState*>(state_));
}

DecodeGraphCapture::~DecodeGraphCapture() {
    if (state_ != nullptr) {
        auto* st = static_cast<SyclCaptureState*>(std::exchange(state_, nullptr));
        stream_  = nullptr;
        if (!tls_capture_stack.empty() && tls_capture_stack.back() == st) {
            tls_capture_stack.pop_back();
        } else {
            std::erase(tls_capture_stack, st);
        }
        delete st;
    }
}

DecodeGraphDefinition DecodeGraphCapture::finish() {
    if (state_ == nullptr || stream_ == nullptr) {
        throw std::logic_error("SYCL Graph capture is already finished");
    }
    auto st = std::unique_ptr<SyclCaptureState>(
        static_cast<SyclCaptureState*>(std::exchange(state_, nullptr)));
    stream_ = nullptr;
    if (!tls_capture_stack.empty() && tls_capture_stack.back() == st.get()) {
        tls_capture_stack.pop_back();
    } else {
        std::erase(tls_capture_stack, st.get());
    }

    if (!st->active_sections.empty()) {
        throw std::logic_error("SYCL Graph capture finished with an unclosed section");
    }
    if (st->in_kernel_slice) {
        throw std::logic_error("SYCL Graph capture finished with an unclosed kernel slice");
    }

    auto closed = st->close_open_segment();
    if (closed && !closed->empty()) {
        SyclGraphStep step;
        step.kind    = StepKind::Segment;
        step.segment = std::make_shared<SyclGraphSegment>(std::move(*closed));
        st->definition->steps.push_back(std::move(step));
    }

    DecodeGraphDefinition definition;
    definition.graph_ = new SyclGraphDefinitionBox{std::move(st->definition)};
    return definition;
}

DecodeGraphExecutable::~DecodeGraphExecutable() { reset(); }

DecodeGraphExecutable::DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept
    : exec_(std::exchange(other.exec_, nullptr)) {}

DecodeGraphExecutable& DecodeGraphExecutable::operator=(DecodeGraphExecutable&& other) noexcept {
    if (this != &other) {
        reset();
        exec_ = std::exchange(other.exec_, nullptr);
    }
    return *this;
}

void DecodeGraphExecutable::instantiate(const DecodeGraphDefinition& definition) {
    if (!definition.ready()) {
        throw std::logic_error("cannot instantiate an empty SYCL Graph definition");
    }
    reset();
    try {
        auto built = build_executable(*def_box(definition.graph_)->def);
        exec_      = new SyclGraphExecutable(std::move(*built));
    } catch (const sycl::exception& err) {
        throw std::runtime_error(std::string("SYCL Graph instantiate failed: ") + err.what());
    }
}

void DecodeGraphExecutable::update(const DecodeGraphDefinition& definition) {
    if (!ready() || !definition.ready()) {
        throw std::logic_error("SYCL Graph update requires a definition and executable");
    }
    try {
        auto built       = build_executable(*def_box(definition.graph_)->def);
        *exec_ptr(exec_) = std::move(*built);
    } catch (const sycl::exception& err) {
        throw std::runtime_error(std::string("SYCL Graph executable update failed: ") + err.what());
    }
}

bool DecodeGraphExecutable::try_update(const DecodeGraphDefinition& definition) {
    if (!ready() || !definition.ready()) { return false; }
    try {
        auto built       = build_executable(*def_box(definition.graph_)->def);
        *exec_ptr(exec_) = std::move(*built);
        return true;
    } catch (...) { return false; }
}

void DecodeGraphExecutable::update_child(DecodeGraphChild child,
                                         const DecodeGraphDefinition& definition) {
    if (!ready() || child.node == nullptr || !definition.ready()) {
        throw std::logic_error("SYCL Graph child update requires a node and definition");
    }
    const std::size_t slot = decode_child_slot(child.node);
    auto* exec             = exec_ptr(exec_);
    if (slot >= exec->children.size()) {
        throw std::logic_error("SYCL Graph child node does not belong to this executable");
    }
    try {
        exec->children[slot] = build_executable(*def_box(definition.graph_)->def);
    } catch (const sycl::exception& err) {
        throw std::runtime_error(std::string("SYCL Graph child update failed: ") + err.what());
    }
}

void DecodeGraphExecutable::update_slice(const DecodeGraphKernelSlice& slice,
                                         const DecodeGraphKernelPatch& patch) {
    if (!ready() || !patch.ready() || slice.size() != patch.params().size() ||
        slice.slice_slot_ == kInvalidIndex) {
        throw std::logic_error("SYCL Graph kernel update requires a matching slice and patch");
    }
    auto* exec = exec_ptr(exec_);
    if (slice.slice_slot_ >= exec->slices.size()) {
        throw std::logic_error("SYCL Graph kernel slice does not belong to this executable");
    }
    const auto& patch_def = *def_box(patch.definition_.graph_)->def;
    if (patch_def.steps.size() != 1 || patch_def.steps.front().kind != StepKind::Segment ||
        !patch_def.steps.front().segment) {
        throw std::logic_error("SYCL Graph kernel patch is invalid");
    }
    try {
        exec->slices[slice.slice_slot_] = patch_def.steps.front().segment->get_executable();
    } catch (const sycl::exception& err) {
        throw std::runtime_error(std::string("SYCL Graph kernel slice update failed: ") +
                                 err.what());
    }
}

void DecodeGraphExecutable::upload(GpuStreamHandle stream) {
    if (!ready()) { throw std::logic_error("cannot upload an empty SYCL Graph executable"); }
    if (stream == nullptr) { throw std::invalid_argument("SYCL queue handle is null"); }
    // Level Zero command lists are finalized on the device during instantiate()/finalize().
}

void DecodeGraphExecutable::launch(GpuStreamHandle stream) {
    if (!ready()) { throw std::logic_error("cannot launch an empty SYCL Graph executable"); }
    if (stream == nullptr) { throw std::invalid_argument("SYCL queue handle is null"); }
    try {
        launch_executable(*exec_ptr(exec_), stream);
    } catch (const sycl::exception& err) {
        throw std::runtime_error(std::string("SYCL Graph launch failed: ") + err.what());
    }
}

bool DecodeGraphExecutable::ready() const noexcept { return exec_ != nullptr; }

void DecodeGraphExecutable::reset() noexcept {
    delete exec_ptr(exec_);
    exec_ = nullptr;
}

} // namespace ninfer
