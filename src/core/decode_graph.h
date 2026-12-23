#pragma once

#include "core/device.h"

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace ninfer {

#if NINFER_BACKEND_CUDA
using KernelNodeParams       = cudaKernelNodeParams;
using GraphConditionalHandle = cudaGraphConditionalHandle;
#elif NINFER_BACKEND_SYCL
struct KernelNodeParams {};
using GraphConditionalHandle = std::uint64_t;
#endif

// A child node belongs to its enclosing definition. Keep that definition alive while
// updating the executable instantiated from it.
struct DecodeGraphChild {
#if NINFER_BACKEND_CUDA
    cudaGraphNode_t node = nullptr;
#elif NINFER_BACKEND_SYCL
    void* node = nullptr;
#endif
};

class DecodeGraphExecutable;

// Inline kernel/copy/memset nodes in one parent capture. The enclosing definition and
// executable outlive the section; recapture the section when replacing that executable.
class DecodeGraphSection {
public:
    DecodeGraphSection()                                         = default;
    DecodeGraphSection(const DecodeGraphSection&)                = delete;
    DecodeGraphSection& operator=(const DecodeGraphSection&)     = delete;
    DecodeGraphSection(DecodeGraphSection&&) noexcept            = default;
    DecodeGraphSection& operator=(DecodeGraphSection&&) noexcept = default;

    void begin(GpuStreamHandle);
    void end(GpuStreamHandle);
    void capture(GpuStreamHandle, const std::function<void()>&);
    void set_enabled(const DecodeGraphExecutable&, bool);
    void reset_enabled_cache() noexcept { enabled_ = true; }

private:
#if NINFER_BACKEND_CUDA
    struct CooperativeKernel {
        cudaGraphNode_t node;
        cudaKernelNodeParams original;
    };

    std::vector<cudaGraphNode_t> nodes_;
    std::vector<CooperativeKernel> cooperative_;
#elif NINFER_BACKEND_SYCL
    std::size_t section_id_ = static_cast<std::size_t>(-1);
    void* active_capture_   = nullptr;
#endif
    bool enabled_ = true;
};

class DecodeGraphDefinition {
public:
    DecodeGraphDefinition() = default;
    ~DecodeGraphDefinition();

    DecodeGraphDefinition(const DecodeGraphDefinition&)            = delete;
    DecodeGraphDefinition& operator=(const DecodeGraphDefinition&) = delete;
    DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept;
    DecodeGraphDefinition& operator=(DecodeGraphDefinition&& other) noexcept;

    void capture(GpuStreamHandle stream, const std::function<void()>& body);
    [[nodiscard]] DecodeGraphChild append_to(GpuStreamHandle capturing_stream) const;
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;

private:
    friend class DecodeGraphCapture;
    friend class DecodeGraphExecutable;
    friend class DecodeGraphKernelPatch;
    friend class DecodeGraphAccessPolicyGroup;
#if NINFER_BACKEND_CUDA
    cudaGraph_t graph_ = nullptr;
#elif NINFER_BACKEND_SYCL
    void* graph_ = nullptr;
#endif
};

// Records kernel nodes inside one parent capture whose L2 accessPolicyWindow may be
// updated together when the active recurrent state address changes.
class DecodeGraphAccessPolicyGroup {
public:
    DecodeGraphAccessPolicyGroup()                                               = default;
    DecodeGraphAccessPolicyGroup(const DecodeGraphAccessPolicyGroup&)            = delete;
    DecodeGraphAccessPolicyGroup& operator=(const DecodeGraphAccessPolicyGroup&) = delete;
    DecodeGraphAccessPolicyGroup(DecodeGraphAccessPolicyGroup&&) noexcept        = default;
    DecodeGraphAccessPolicyGroup& operator=(DecodeGraphAccessPolicyGroup&&) noexcept = default;

    void capture(GpuStreamHandle, const std::function<void()>&);
    // Returns true if the executable was updated in place (caller must re-apply patched sites/sections).
    [[nodiscard]] bool apply(const DecodeGraphDefinition&, DecodeGraphExecutable&,
                             const AccessPolicyWindow&);
    [[nodiscard]] bool empty() const noexcept { return nodes_.empty(); }

private:
#if NINFER_BACKEND_CUDA
    std::vector<cudaGraphNode_t> nodes_;
    cudaAccessPolicyWindow installed_{
        nullptr, 0, 0.0F, cudaAccessPropertyNormal, cudaAccessPropertyNormal};
    bool update_supported_ = true;
#elif NINFER_BACKEND_SYCL
    std::vector<void*> nodes_;
#endif
};

// Create a conditional handle on the graph currently being captured on `stream`.
[[nodiscard]] GraphConditionalHandle
create_graph_conditional_handle(GpuStreamHandle stream, unsigned int default_value = 0);

// Append a conditional-if node to the active parent capture on `stream`. Its body is
// captured into the conditional node's child graph when the enclosing DecodeGraphCapture finishes.
void append_graph_conditional_if(GpuStreamHandle stream, GraphConditionalHandle handle,
                                 std::function<void()> body);

// Owns the captured nodes that back the parameter arrays.
class DecodeGraphKernelPatch {
public:
    void capture(GpuStreamHandle, const std::function<void()>&);

    [[nodiscard]] std::span<const KernelNodeParams> params() const noexcept { return params_; }

    [[nodiscard]] bool ready() const noexcept { return definition_.ready(); }

    void reset() noexcept;

private:
#if NINFER_BACKEND_SYCL
    friend class DecodeGraphExecutable;
#endif
    DecodeGraphDefinition definition_;
    std::vector<KernelNodeParams> params_;
};

// Handles into one parent definition. Keep that definition alive while patching its
// executable. Move a slice only after end() has finished recording it.
class DecodeGraphKernelSlice {
public:
    DecodeGraphKernelSlice()                                             = default;
    DecodeGraphKernelSlice(const DecodeGraphKernelSlice&)                = delete;
    DecodeGraphKernelSlice& operator=(const DecodeGraphKernelSlice&)     = delete;
    DecodeGraphKernelSlice(DecodeGraphKernelSlice&&) noexcept            = default;
    DecodeGraphKernelSlice& operator=(DecodeGraphKernelSlice&&) noexcept = default;

    void begin(GpuStreamHandle);
    void end(GpuStreamHandle);
    void capture(GpuStreamHandle, const std::function<void()>&);

    [[nodiscard]] std::size_t size() const noexcept { return nodes_.size(); }

    [[nodiscard]] bool empty() const noexcept { return nodes_.empty(); }

private:
    friend class DecodeGraphExecutable;
#if NINFER_BACKEND_CUDA
    cudaGraph_t capture_ = nullptr;
    std::vector<cudaGraphNode_t> before_, nodes_;
#elif NINFER_BACKEND_SYCL
    void* capture_          = nullptr;
    std::size_t slice_slot_ = static_cast<std::size_t>(-1);
    std::vector<void*> nodes_;
#endif
};

// An unfinished capture is discarded on scope exit. All participating streams must
// rejoin the origin before finish(); the definition owns the resulting graph.
class DecodeGraphCapture {
public:
    explicit DecodeGraphCapture(GpuStreamHandle stream);
    ~DecodeGraphCapture();
    DecodeGraphCapture(const DecodeGraphCapture&)            = delete;
    DecodeGraphCapture& operator=(const DecodeGraphCapture&) = delete;

    [[nodiscard]] DecodeGraphDefinition finish();

private:
    friend void append_graph_conditional_if(GpuStreamHandle, GraphConditionalHandle,
                                            std::function<void()>);
#if NINFER_BACKEND_CUDA
    struct PendingConditional {
        cudaGraph_t body_graph;
        std::function<void()> body;
    };

    cudaStream_t stream_;
    DecodeGraphCapture* previous_ = nullptr;
    std::vector<PendingConditional> pending_conditionals_;
#elif NINFER_BACKEND_SYCL
    GpuStreamHandle stream_ = nullptr;
    void* state_            = nullptr;
#endif
};

class DecodeGraphExecutable {
public:
    DecodeGraphExecutable() = default;
    ~DecodeGraphExecutable();

    DecodeGraphExecutable(const DecodeGraphExecutable&)            = delete;
    DecodeGraphExecutable& operator=(const DecodeGraphExecutable&) = delete;
    DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept;
    DecodeGraphExecutable& operator=(DecodeGraphExecutable&& other) noexcept;

    void instantiate(const DecodeGraphDefinition& definition);
    void update(const DecodeGraphDefinition& definition);
    [[nodiscard]] bool try_update(const DecodeGraphDefinition& definition);
    void update_child(DecodeGraphChild child, const DecodeGraphDefinition& definition);
    void update_slice(const DecodeGraphKernelSlice&, const DecodeGraphKernelPatch&);
    void upload(GpuStreamHandle stream);
    void launch(GpuStreamHandle stream);
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;

private:
    friend class DecodeGraphSection;
#if NINFER_BACKEND_CUDA
    cudaGraphExec_t exec_ = nullptr;
#elif NINFER_BACKEND_SYCL
    void* exec_ = nullptr;
#endif
};

} // namespace ninfer
