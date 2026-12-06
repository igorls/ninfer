#include "ops/gated_residual/mix/fp8/operands.h"
#include "ops/common/host/operands.h"
#include "core/platform.h"
#include <array>
#include <stdexcept>

namespace ninfer::ops::detail::hc::mix::fp8 {
#if !NINFER_TARGET_RTX5090
void launch(Geometry, Weights, const Tensor&, Tensor&, Tensor*, Scratch, Plan, CudaExecutionView) {
    throw std::invalid_argument("hc_mix FP8: unsupported backend");
}

Plan plan(LinearPolicy, LinearPolicy, int) { return {}; }

int up_token_tile(UpSchedule) { return 0; }

Layout layout(Geometry, int, Plan, bool) { return {}; }

std::size_t fused_h2048_capacity(LinearPolicy, LinearPolicy, bool, int, int) {
    throw std::invalid_argument("hc_combine_norm_mix FP8: unsupported backend");
}

void launch_fused_h2048(Weights, hc::Operands, Tensor&, Tensor*, MemoryArena&, CudaExecutionView) {
    throw std::invalid_argument("hc_combine_norm_mix FP8: unsupported backend");
}
#endif
namespace {
constexpr const char* kOp = "hc_mix FP8";

void require(bool x, const char* why) {
    if (!x) throw std::invalid_argument(std::string(kOp) + ": " + why);
}

Geometry profile(LinearProfile d, LinearProfile u, const LinearProfile* j, int first, int last) {
    require(NINFER_TARGET_RTX5090, "unsupported backend");
    require(first > 0 && last >= first, "invalid column interval");
    Geometry g{};
    if (d.n == kH5120.rank && d.k == kH5120.total())
        g = kH5120;
    else if (d.n == kH2048.rank && d.k == kH2048.total())
        g = kH2048;
    else
        throw std::invalid_argument(std::string(kOp) + ": unsupported geometry, format or policy");
    const auto fp = [](LinearProfile p, int n, int k) {
        return p.qtype == QType::FP8_E4M3FN_ROW_BF16 && p.layout == QuantLayout::RowScale &&
               p.n == n && p.k == k &&
               (p.policy == LinearPolicy::A16Only || p.policy == LinearPolicy::AllowA8);
    };
    require(fp(d, g.rank, g.total()) && fp(u, g.total(), g.rank),
            "unsupported geometry, format or policy");
    if (j)
        require(j->qtype == QType::BF16 && j->layout == QuantLayout::Contiguous &&
                    j->n == kStreams && j->k == g.total() && j->policy == LinearPolicy::A16Only,
                "invalid injection profile");
    return g;
}

LinearProfile injection_profile(const Weight& j) {
    return {j.qtype, j.n, j.k, LinearPolicy::A16Only, j.layout};
}

std::array<common::operand::Range, 7> inputs(Geometry g, Weights w, const Tensor& z) {
    const int total = g.total();
    std::array<common::operand::Range, 7> a{};
    a[0]  = common::operand::range(z.data, z.bytes(), kOp);
    int i = 1;
    for (const auto* p : {&w.down, &w.up}) {
        const auto m = common::validate_fp8_weight(p->weight, kOp);
        a[i++]       = common::operand::range(p->weight.qdata, m.code_plane_bytes, kOp);
        a[i++]       = common::operand::range(p->weight.scales, m.scale_plane_bytes, kOp);
    }
    if (w.injection) {
        const auto& j = *w.injection;
        require(j.ndim == 2 && j.shape[0] == kStreams && j.shape[1] == total && j.shape[2] == 1 &&
                    j.shape[3] == 1 && j.padded_shape[0] == kStreams &&
                    j.padded_shape[1] == total && j.padded_shape[2] == 1 &&
                    j.padded_shape[3] == 1 && !j.qhigh && !j.scales && !j.high_plane_bytes &&
                    !j.group_size && !j.group &&
                    j.payload_bytes >= std::uint64_t(kStreams) * total * 2,
                "invalid compact BF16 injection");
        require(common::operand::aligned(j.qdata, 16), "injection alignment");
        a[i] = common::operand::range(j.qdata, std::uint64_t(kStreams) * total * 2, kOp);
    }
    return a;
}

common::operand::Range tensor(const Tensor& t, DType type, int n, int s, int m, Device dev) {
    common::operand::device(t.device, dev, kOp, "tensor");
    require(t.dtype == type && t.ne[0] == n && t.ne[1] == s && t.ne[2] == m && t.ne[3] == 1 &&
                t.is_contiguous() && common::operand::aligned(t.data, 16),
            "invalid tensor shape, dtype, strides or alignment");
    return common::operand::range(t.data, t.bytes(), kOp);
}

std::size_t capacity(LinearProfile d, LinearProfile u, const LinearProfile* j, int first,
                     int last) {
    const auto g = profile(d, u, j, first, last);
    auto bytes   = layout(g, last, plan(d.policy, u.policy, last), j != nullptr).bytes;
    for (const int boundary : {kDownVectorColumns, kSmallColumns})
        if (first <= boundary && last > boundary)
            bytes = std::max(
                bytes, layout(g, boundary, plan(d.policy, u.policy, boundary), j != nullptr).bytes);
    return bytes;
}

void execute(Weights w, const Tensor& z, MemoryArena& arena, Tensor& out, Tensor* j,
             CudaExecutionView e) {
    const auto jp = w.injection ? injection_profile(*w.injection) : LinearProfile{};
    const int m   = z.ne[2];
    const auto g =
        profile(linear_profile(w.down), linear_profile(w.up), w.injection ? &jp : nullptr, m, m);
    common::operand::device(arena.device(), e.device(), kOp, "workspace");
    for (const auto* p : {&w.down.weight, &w.up.weight, w.injection})
        if (p) common::operand::device(p->device, e.device(), kOp, "weight");
    (void)tensor(z, DType::BF16, g.width, kStreams, m, e.device());
    const auto x   = tensor(out, DType::BF16, g.width, m, 1, e.device());
    const auto ins = inputs(g, w, z);
    for (auto r : ins) common::operand::disjoint(x, r, kOp);
    common::operand::Range jr{};
    if (j) {
        jr = tensor(*j, DType::FP32, kStreams, m, 1, e.device());
        common::operand::disjoint(x, jr, kOp);
        for (auto r : ins) common::operand::disjoint(jr, r, kOp);
    }
    const auto p    = plan(w.down.policy, w.up.policy, m);
    const auto l    = layout(g, m, p, w.injection != nullptr);
    auto scope      = arena.scope();
    auto mem        = arena.alloc_bytes(l.bytes, 256);
    const auto work = common::operand::range(mem.data, mem.bytes, kOp);
    for (auto r : ins) common::operand::disjoint(work, r, kOp);
    common::operand::disjoint(work, x, kOp);
    common::operand::disjoint(work, jr, kOp);
    Scratch s{static_cast<__nv_bfloat16*>(l.u.bind(mem).data), {}};
    if (l.codes.bytes) {
        s.encoded.codes  = static_cast<std::uint8_t*>(l.codes.bind(mem).data);
        s.encoded.scales = static_cast<float*>(l.scales.bind(mem).data);
    }
    if (l.partials.bytes) s.encoded.partials = static_cast<float*>(l.partials.bind(mem).data);
    launch(g, w, z, out, j, s, p, e);
}

std::size_t fused_capacity(LinearProfile d, LinearProfile u, const LinearProfile* j, int first,
                           int last) {
    const auto g = profile(d, u, j, first, last);
    if (g == kH2048) return fused_h2048_capacity(d.policy, u.policy, j != nullptr, first, last);
    LayoutBuilder b;
    (void)b.add(common::operand::bytes(std::uint64_t(g.total()) * last, 2, "hc_combine_norm_mix"),
                256, "HC z");
    (void)b.add(capacity(d, u, j, first, last), 256, "HC mix");
    return b.finish(1);
}

void execute_fused(const Tensor& residual, const Tensor& block, const Tensor* prev_inj,
                   const Tensor& norm_weight, float eps, Weights w, MemoryArena& arena,
                   Tensor& updated, Tensor& out, Tensor* next_inj, CudaExecutionView e) {
    const auto form = prev_inj ? hc::Form::CombineNorm : hc::Form::AddNorm;
    auto o          = hc::validate(form, residual, &block, prev_inj, &norm_weight, eps, &updated,
                                   nullptr, e, "hc_combine_norm_mix");
    const auto jp   = w.injection ? injection_profile(*w.injection) : LinearProfile{};
    const auto g = profile(linear_profile(w.down), linear_profile(w.up), w.injection ? &jp : nullptr,
                           o.columns, o.columns);
    require(o.width == g.width, "width mismatch between residual and FP8 mix weights");
    common::operand::device(arena.device(), e.device(), kOp, "workspace");
    for (const auto* p : {&w.down.weight, &w.up.weight, w.injection})
        if (p) common::operand::device(p->device, e.device(), kOp, "weight");
    const auto x   = tensor(out, DType::BF16, g.width, o.columns, 1, e.device());
    const auto upd = common::operand::range(updated.data, updated.bytes(), kOp);
    const auto ins = inputs(g, w, updated);
    // ins[0] is updated; verify output/weight/residual disjointness cleanly.
    for (const auto* t :
         {&residual, &block, prev_inj, &norm_weight, static_cast<const Tensor*>(&updated)}) {
        if (!t) continue;
        const auto r = common::operand::range(t->data, t->bytes(), kOp);
        common::operand::disjoint(x, r, kOp);
    }
    for (std::size_t idx = 1; idx < ins.size(); ++idx) {
        common::operand::disjoint(x, ins[idx], kOp);
        common::operand::disjoint(upd, ins[idx], kOp);
    }
    common::operand::Range jr{};
    if (next_inj) {
        jr = tensor(*next_inj, DType::FP32, kStreams, o.columns, 1, e.device());
        common::operand::disjoint(x, jr, kOp);
        for (const auto* t :
             {&residual, &block, prev_inj, &norm_weight, static_cast<const Tensor*>(&updated)}) {
            if (!t) continue;
            common::operand::disjoint(jr, common::operand::range(t->data, t->bytes(), kOp), kOp);
        }
        for (std::size_t idx = 1; idx < ins.size(); ++idx) common::operand::disjoint(jr, ins[idx], kOp);
    }
    const auto need = fused_capacity(linear_profile(w.down), linear_profile(w.up),
                                     w.injection ? &jp : nullptr, o.columns, o.columns);
    auto scope      = arena.scope();
    auto storage    = arena.alloc_bytes(need, 256);
    const auto work = common::operand::range(storage.data, storage.bytes, kOp);
    common::operand::disjoint(work, x, kOp);
    common::operand::disjoint(work, jr, kOp);
    for (const auto* t :
         {&residual, &block, prev_inj, &norm_weight, static_cast<const Tensor*>(&updated)}) {
        if (!t) continue;
        common::operand::disjoint(work, common::operand::range(t->data, t->bytes(), kOp), kOp);
    }
    for (std::size_t idx = 1; idx < ins.size(); ++idx) common::operand::disjoint(work, ins[idx], kOp);

    MemoryArena local(storage);
    if (g == kH2048) {
        launch_fused_h2048(w, o, out, next_inj, local, e);
        return;
    }
    auto z       = local.alloc(DType::BF16, {g.width, kStreams, o.columns}, 256);
    o.normalized = z.data;
    hc::launch_norm_combine(form, o, e);
    const auto p = plan(w.down.policy, w.up.policy, o.columns);
    const auto l = layout(g, o.columns, p, w.injection != nullptr);
    auto mem     = local.alloc_bytes(l.bytes, 256);
    Scratch s{static_cast<__nv_bfloat16*>(l.u.bind(mem).data), {}};
    if (l.codes.bytes) {
        s.encoded.codes  = static_cast<std::uint8_t*>(l.codes.bind(mem).data);
        s.encoded.scales = static_cast<float*>(l.scales.bind(mem).data);
    }
    if (l.partials.bytes) s.encoded.partials = static_cast<float*>(l.partials.bind(mem).data);
    launch(g, w, z, out, next_inj, s, p, e);
}
} // namespace
} // namespace ninfer::ops::detail::hc::mix::fp8

namespace ninfer::ops {
namespace f = detail::hc::mix::fp8;

void hc_mix(const Tensor& z, const HcFp8MixWeights& w, MemoryArena& a, Tensor& x, Tensor& j,
            CudaExecutionView e) {
    f::execute({w.down, w.up, &w.injection}, z, a, x, &j, e);
}

void hc_mix(const Tensor& z, const HcFp8FinalMixWeights& w, MemoryArena& a, Tensor& x,
            CudaExecutionView e) {
    f::execute({w.down, w.up, nullptr}, z, a, x, nullptr, e);
}

std::size_t hc_mix_workspace_capacity_bytes(const HcFp8MixProfile& p, int first, int last) {
    return f::capacity(p.down, p.up, &p.injection, first, last);
}

std::size_t hc_mix_workspace_capacity_bytes(const HcFp8FinalMixProfile& p, int first, int last) {
    return f::capacity(p.down, p.up, nullptr, first, last);
}

std::size_t hc_mix_workspace_capacity_bytes(const HcFp8MixWeights& w, int first, int last) {
    return hc_mix_workspace_capacity_bytes(HcFp8MixProfile{linear_profile(w.down),
                                                           linear_profile(w.up),
                                                           f::injection_profile(w.injection)},
                                           first, last);
}

std::size_t hc_mix_workspace_capacity_bytes(const HcFp8FinalMixWeights& w, int first, int last) {
    return hc_mix_workspace_capacity_bytes(
        HcFp8FinalMixProfile{linear_profile(w.down), linear_profile(w.up)}, first, last);
}

void hc_combine_norm_mix(const Tensor& residual, const Tensor& block_output,
                         const Tensor& previous_injection, const Tensor& next_norm_weight,
                         float epsilon, const HcFp8MixWeights& weights, MemoryArena& workspace,
                         Tensor& updated_residual, Tensor& block_input, Tensor& next_injection,
                         CudaExecutionView execution) {
    f::execute_fused(residual, block_output, &previous_injection, next_norm_weight, epsilon,
                     {weights.down, weights.up, &weights.injection}, workspace, updated_residual,
                     block_input, &next_injection, execution);
}

void hc_combine_norm_mix(const Tensor& residual, const Tensor& block_output,
                         const Tensor& next_norm_weight, float epsilon,
                         const HcFp8MixWeights& weights, MemoryArena& workspace,
                         Tensor& updated_residual, Tensor& block_input, Tensor& next_injection,
                         CudaExecutionView execution) {
    f::execute_fused(residual, block_output, nullptr, next_norm_weight, epsilon,
                     {weights.down, weights.up, &weights.injection}, workspace, updated_residual,
                     block_input, &next_injection, execution);
}

void hc_combine_norm_mix(const Tensor& residual, const Tensor& block_output,
                         const Tensor& previous_injection, const Tensor& next_norm_weight,
                         float epsilon, const HcFp8FinalMixWeights& weights, MemoryArena& workspace,
                         Tensor& updated_residual, Tensor& sample_hidden,
                         CudaExecutionView execution) {
    f::execute_fused(residual, block_output, &previous_injection, next_norm_weight, epsilon,
                     {weights.down, weights.up, nullptr}, workspace, updated_residual,
                     sample_hidden, nullptr, execution);
}

void hc_combine_norm_mix(const Tensor& residual, const Tensor& block_output,
                         const Tensor& next_norm_weight, float epsilon,
                         const HcFp8FinalMixWeights& weights, MemoryArena& workspace,
                         Tensor& updated_residual, Tensor& sample_hidden,
                         CudaExecutionView execution) {
    f::execute_fused(residual, block_output, nullptr, next_norm_weight, epsilon,
                     {weights.down, weights.up, nullptr}, workspace, updated_residual,
                     sample_hidden, nullptr, execution);
}

std::size_t hc_combine_norm_mix_workspace_capacity_bytes(const HcFp8MixProfile& p, int first,
                                                         int last) {
    return f::fused_capacity(p.down, p.up, &p.injection, first, last);
}

std::size_t hc_combine_norm_mix_workspace_capacity_bytes(const HcFp8FinalMixProfile& p, int first,
                                                         int last) {
    return f::fused_capacity(p.down, p.up, nullptr, first, last);
}

std::size_t hc_combine_norm_mix_workspace_capacity_bytes(const HcFp8MixWeights& w, int first,
                                                         int last) {
    return hc_combine_norm_mix_workspace_capacity_bytes(
        HcFp8MixProfile{linear_profile(w.down), linear_profile(w.up),
                        f::injection_profile(w.injection)},
        first, last);
}

std::size_t hc_combine_norm_mix_workspace_capacity_bytes(const HcFp8FinalMixWeights& w, int first,
                                                         int last) {
    return hc_combine_norm_mix_workspace_capacity_bytes(
        HcFp8FinalMixProfile{linear_profile(w.down), linear_profile(w.up)}, first, last);
}
} // namespace ninfer::ops
