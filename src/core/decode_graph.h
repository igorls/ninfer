#pragma once

#include <cuda_runtime.h>

#include <functional>
#include <span>
#include <vector>

namespace ninfer {

// A child node belongs to its enclosing definition. Keep that definition alive while
// updating the executable instantiated from it.
struct DecodeGraphChild {
    cudaGraphNode_t node = nullptr;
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

    void begin(cudaStream_t);
    void end(cudaStream_t);
    void capture(cudaStream_t, const std::function<void()>&);
    void set_enabled(const DecodeGraphExecutable&, bool);
    void reset_enabled_cache() noexcept { enabled_ = true; }

private:
    struct CooperativeKernel {
        cudaGraphNode_t node;
        cudaKernelNodeParams original;
    };

    std::vector<cudaGraphNode_t> nodes_;
    std::vector<CooperativeKernel> cooperative_;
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

    void capture(cudaStream_t stream, const std::function<void()>& body);
    [[nodiscard]] DecodeGraphChild append_to(cudaStream_t capturing_stream) const;
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;

private:
    friend class DecodeGraphCapture;
    friend class DecodeGraphExecutable;
    friend class DecodeGraphKernelPatch;
    friend class DecodeGraphAccessPolicyGroup;
    cudaGraph_t graph_ = nullptr;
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

    void capture(cudaStream_t, const std::function<void()>&);
    // Returns true if the executable was updated in place (caller must re-apply patched sites/sections).
    [[nodiscard]] bool apply(const DecodeGraphDefinition&, DecodeGraphExecutable&,
                             const cudaAccessPolicyWindow&);
    [[nodiscard]] bool empty() const noexcept { return nodes_.empty(); }

private:
    std::vector<cudaGraphNode_t> nodes_;
    cudaAccessPolicyWindow installed_{
        nullptr, 0, 0.0F, cudaAccessPropertyNormal, cudaAccessPropertyNormal};
    bool update_supported_ = true;
};

// Create a cudaGraphCondTypeIf handle on the graph currently being captured on `stream`.
[[nodiscard]] cudaGraphConditionalHandle
create_graph_conditional_handle(cudaStream_t stream, unsigned int default_value = 0);

// Append a cudaGraphCondTypeIf node to the active parent capture on `stream`. Its body is
// captured into the conditional node's child graph when the enclosing DecodeGraphCapture finishes.
void append_graph_conditional_if(cudaStream_t stream, cudaGraphConditionalHandle handle,
                                 std::function<void()> body);

// Owns the captured nodes that back the parameter arrays.
class DecodeGraphKernelPatch {
public:
    void capture(cudaStream_t, const std::function<void()>&);

    [[nodiscard]] std::span<const cudaKernelNodeParams> params() const noexcept { return params_; }

    [[nodiscard]] bool ready() const noexcept { return definition_.ready(); }

    void reset() noexcept;

private:
    DecodeGraphDefinition definition_;
    std::vector<cudaKernelNodeParams> params_;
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

    void begin(cudaStream_t);
    void end(cudaStream_t);
    void capture(cudaStream_t, const std::function<void()>&);

    [[nodiscard]] std::size_t size() const noexcept { return nodes_.size(); }

    [[nodiscard]] bool empty() const noexcept { return nodes_.empty(); }

private:
    friend class DecodeGraphExecutable;
    cudaGraph_t capture_ = nullptr;
    std::vector<cudaGraphNode_t> before_, nodes_;
};

// An unfinished capture is discarded on scope exit. All participating streams must
// rejoin the origin before finish(); the definition owns the resulting graph.
class DecodeGraphCapture {
public:
    explicit DecodeGraphCapture(cudaStream_t stream);
    ~DecodeGraphCapture();
    DecodeGraphCapture(const DecodeGraphCapture&)            = delete;
    DecodeGraphCapture& operator=(const DecodeGraphCapture&) = delete;

    [[nodiscard]] DecodeGraphDefinition finish();

private:
    friend void append_graph_conditional_if(cudaStream_t, cudaGraphConditionalHandle,
                                            std::function<void()>);
    struct PendingConditional {
        cudaGraph_t body_graph;
        std::function<void()> body;
    };

    cudaStream_t stream_;
    DecodeGraphCapture* previous_ = nullptr;
    std::vector<PendingConditional> pending_conditionals_;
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
    void upload(cudaStream_t stream);
    void launch(cudaStream_t stream);
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;

private:
    friend class DecodeGraphSection;
    cudaGraphExec_t exec_ = nullptr;
};

} // namespace ninfer
