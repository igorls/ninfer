#include "core/decode_graph.h"
#include "core/device.h"
#include "core/record_view.h"
#include "cuda_fixture.h"
#include "ninfer/ops/ple.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;

constexpr int kStreams = 4;
constexpr int kHistory = 9;

double sigmoid_f64(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double silu_f64(double x) { return x * sigmoid_f64(x); }

struct OracleResult {
    std::vector<double> updated;
    std::vector<double> normalized;
    std::vector<std::uint16_t> after_history_bits;
    std::vector<std::uint16_t> records_bits;
};

OracleResult run_oracle(int H, int T, int B, const std::vector<int>& valid,
                        const std::vector<float>& key, const std::vector<float>& val,
                        const std::vector<float>& res, const std::vector<float>& nk,
                        const std::vector<float>& nq, const std::vector<float>& nc,
                        const std::vector<float>& kern, const std::vector<float>& hist,
                        const std::vector<float>& next_nw, float eps, float next_eps,
                        bool with_norm, bool update_state) {
    const int D = H * kStreams;
    OracleResult out;
    out.updated.assign(std::size_t(D) * T * B, 0.0);
    out.normalized.assign(std::size_t(D) * T * B, 0.0);
    out.after_history_bits.resize(std::size_t(D) * kHistory * B);
    out.records_bits.assign(std::size_t(D) * T * B, 0);

    for (int b = 0; b < B; ++b) {
        const int n_valid = valid[b];
        std::vector<std::uint16_t> n_stream(std::size_t(D) * T, 0);
        std::vector<std::uint16_t> u_stream(std::size_t(D) * T, 0);

        for (int t = 0; t < n_valid; ++t) {
            for (int s = 0; s < kStreams; ++s) {
                double kk = 0.0, qq = 0.0, dot = 0.0;
                for (int d = 0; d < H; ++d) {
                    const std::size_t col_idx = (std::size_t(b) * T + t) * D + s * H + d;
                    const double kv           = double(key[col_idx]);
                    const double qv           = double(res[col_idx]);
                    kk += kv * kv;
                    qq += qv * qv;
                    dot += kv * (1.0 + double(nk[s * H + d])) * qv * (1.0 + double(nq[s * H + d]));
                }
                const double score = dot / std::sqrt(kk / double(H) + double(eps)) /
                                     std::sqrt(qq / double(H) + double(eps)) / std::sqrt(double(H));
                const double sign = (score > 0.0) ? 1.0 : ((score < 0.0) ? -1.0 : 0.0);
                const double g    = sigmoid_f64(sign * std::sqrt(std::max(std::abs(score), 1e-6)));

                double uu = 0.0;
                for (int d = 0; d < H; ++d) {
                    const double v = double(val[(std::size_t(b) * T + t) * H + d]);
                    const std::uint16_t ub = f32_to_bf16(static_cast<float>(g * v));
                    u_stream[std::size_t(t) * D + s * H + d] = ub;
                    const double uf                          = double(bf16_to_f32(ub));
                    uu += uf * uf;
                }
                const double inv_u = 1.0 / std::sqrt(uu / double(H) + double(eps));
                for (int d = 0; d < H; ++d) {
                    const double uf = double(bf16_to_f32(u_stream[std::size_t(t) * D + s * H + d]));
                    const std::uint16_t nb =
                        f32_to_bf16(static_cast<float>(uf * inv_u * (1.0 + double(nc[s * H + d]))));
                    n_stream[std::size_t(t) * D + s * H + d]                = nb;
                    out.records_bits[(std::size_t(b) * T + t) * D + s * H + d] = nb;
                }
            }
        }

        for (int t = 0; t < n_valid; ++t) {
            for (int s = 0; s < kStreams; ++s) {
                std::vector<double> y_bf(H);
                double y_sq = 0.0;
                for (int d = 0; d < H; ++d) {
                    const int c = s * H + d;
                    double conv = 0.0;
                    for (int tap = 0; tap < 4; ++tap) {
                        const int pos = t - kHistory + tap * 3;
                        double nv     = 0.0;
                        if (pos < 0) {
                            nv = double(
                                hist[(std::size_t(b) * kHistory + (pos + kHistory)) * D + c]);
                        } else {
                            nv = double(bf16_to_f32(n_stream[std::size_t(pos) * D + c]));
                        }
                        conv += double(kern[std::size_t(tap) * D + c]) * nv;
                    }
                    const std::size_t col_idx = (std::size_t(b) * T + t) * D + c;
                    const double y = double(res[col_idx]) +
                                     double(bf16_to_f32(u_stream[std::size_t(t) * D + c])) +
                                     silu_f64(conv);
                    out.updated[col_idx] = y;
                    const double yr      = double(bf16_to_f32(f32_to_bf16(static_cast<float>(y))));
                    y_bf[d]              = yr;
                    y_sq += yr * yr;
                }
                if (with_norm) {
                    const double inv_y = 1.0 / std::sqrt(y_sq / double(H) + double(next_eps));
                    for (int d = 0; d < H; ++d) {
                        const std::size_t col_idx = (std::size_t(b) * T + t) * D + s * H + d;
                        out.normalized[col_idx] =
                            y_bf[d] * inv_y * (1.0 + double(next_nw[s * H + d]));
                    }
                }
            }
        }

        if (update_state) {
            for (int j = 0; j < kHistory; ++j) {
                const int k = n_valid - kHistory + j;
                for (int c = 0; c < D; ++c) {
                    std::uint16_t word;
                    if (k < 0) {
                        word = f32_to_bf16(
                            hist[(std::size_t(b) * kHistory + (k + kHistory)) * D + c]);
                    } else {
                        word = n_stream[std::size_t(k) * D + c];
                    }
                    out.after_history_bits[(std::size_t(b) * kHistory + j) * D + c] = word;
                }
            }
        }
    }
    return out;
}

int run_case(int H, int T, int B, bool with_norm, bool update_state, bool in_place, bool graph) {
    auto exec      = cuda_environment().context.execution_view();
    const int D    = H * kStreams;
    const float eps = 1e-6F, next_eps = 1e-5F;

    std::vector<int> valid(B);
    for (int b = 0; b < B; ++b) {
        valid[b] = (B > 1 && b == B - 1 && T > 1) ? std::max(0, T - 1) : T;
    }

    std::vector<float> key(std::size_t(D) * T * B), val(std::size_t(H) * T * B),
        res(std::size_t(D) * T * B), nk(D), nq(D), nc(D), kern(std::size_t(D) * 4),
        hist(std::size_t(D) * kHistory * B), next_nw(D);
    fill_uniform(key, 11u + T * 3u + B * 5u, -1.5F, 1.5F);
    fill_uniform(val, 23u + T * 7u, -1.5F, 1.5F);
    fill_uniform(res, 37u + B * 11u, -2.0F, 2.0F);
    fill_uniform(nk, 41u, -0.3F, 0.3F);
    fill_uniform(nq, 53u, -0.3F, 0.3F);
    fill_uniform(nc, 67u, -0.3F, 0.3F);
    fill_uniform(kern, 79u, -0.5F, 0.5F);
    fill_uniform(hist, 89u + T, -1.0F, 1.0F);
    fill_uniform(next_nw, 97u, -0.4F, 0.4F);
    for (auto* v : {&key, &val, &res, &nk, &nq, &nc, &kern, &hist, &next_nw}) round_to_bf16(*v);

    const auto ref = run_oracle(H, T, B, valid, key, val, res, nk, nq, nc, kern, hist, next_nw, eps,
                                next_eps, with_norm, update_state);

    auto mk_buf = [&](const std::vector<float>& f) {
        auto bits = bf16_words(f);
        GuardedDeviceBuffer buf(bits.size() * 2);
        buf.copy_from_host(bits.data(), bits.size() * 2);
        return buf;
    };
    auto d_key  = mk_buf(key);
    auto d_val  = mk_buf(val);
    auto d_res  = mk_buf(res);
    auto d_nk   = mk_buf(nk);
    auto d_nq   = mk_buf(nq);
    auto d_nc   = mk_buf(nc);
    auto d_kern = mk_buf(kern);
    auto d_hist = mk_buf(hist);
    auto d_nw   = mk_buf(next_nw);

    GuardedDeviceBuffer d_upd(res.size() * 2);
    GuardedDeviceBuffer d_norm(res.size() * 2);
    GuardedDeviceBuffer d_rec(res.size() * 2);
    GuardedDeviceBuffer d_after(hist.size() * 2);
    d_upd.fill(0x55);
    d_norm.fill(0x55);
    d_rec.fill(0);
    d_after.fill(0x55);

    DeviceBuffer d_valid(exec.device(), B * sizeof(std::int32_t));
    DeviceBuffer d_rec_off(exec.device(), B * sizeof(std::int32_t));
    DeviceBuffer d_hist_off(exec.device(), B * sizeof(std::int64_t));
    d_valid.copy_from_host(valid.data(), B * sizeof(std::int32_t));
    std::vector<std::int32_t> zeros(B, 0);
    d_rec_off.copy_from_host(zeros.data(), B * sizeof(std::int32_t));
    std::vector<std::int64_t> byte_offs(B);
    const std::size_t slot_bytes = std::size_t(D) * kHistory * 2;
    for (int b = 0; b < B; ++b) byte_offs[b] = std::int64_t(b) * std::int64_t(slot_bytes);
    d_hist_off.copy_from_host(byte_offs.data(), B * sizeof(std::int64_t));

    const Tensor t_offsets(d_hist_off.data(), exec.device(), DType::I64, {B});
    const StateFieldView before_field{
        {d_hist.span(), t_offsets},
        {{{0, slot_bytes, 4}, DType::BF16, {D, kHistory, 1, 1}}, 1, slot_bytes}};
    const StateFieldView after_field{
        {(in_place ? d_hist.span() : d_after.span()), t_offsets},
        {{{0, slot_bytes, 4}, DType::BF16, {D, kHistory, 1, 1}}, 1, slot_bytes}};
    const ops::ConstPleConvStateView before{ops::PleConvStateView{before_field}};
    const ops::PleConvStateView after_view{after_field};

    const std::size_t ws_bytes =
        ops::ple_gate_conv_add_workspace_capacity_bytes(H, T, B, update_state);
    if (T <= 8 && T * B <= 64 && ws_bytes != 0) {
        std::cerr << "Expected zero workspace for cluster-fused PLE T=" << T << " B=" << B << "\n";
        return 1;
    }
    GuardedDeviceBuffer d_ws(std::max<std::size_t>(ws_bytes, 256));
    MemoryArena arena(d_ws.span());

    ops::PleProjectionView proj{Tensor(d_key.data(), exec.device(), DType::BF16, {H, kStreams, T, B}),
                                Tensor(d_val.data(), exec.device(), DType::BF16, {H, T, B})};
    Tensor t_res(d_res.data(), exec.device(), DType::BF16, {H, kStreams, T, B});
    ops::PleGateParameters params{Tensor(d_nk.data(), exec.device(), DType::BF16, {H, kStreams}),
                                  Tensor(d_nq.data(), exec.device(), DType::BF16, {H, kStreams}),
                                  Tensor(d_nc.data(), exec.device(), DType::BF16, {H, kStreams}),
                                  eps};
    Tensor t_kern(d_kern.data(), exec.device(), DType::BF16, {D, 4});
    ops::PleBatchView batch{Tensor(d_valid.data(), exec.device(), DType::I32, {B})};
    Tensor t_upd(in_place ? d_res.data() : d_upd.data(), exec.device(), DType::BF16,
                 {H, kStreams, T, B});
    ops::PleConvNormOutput norm_out{Tensor(d_nw.data(), exec.device(), DType::BF16, {H, kStreams}),
                                    next_eps,
                                    Tensor(d_norm.data(), exec.device(), DType::BF16,
                                           {H, kStreams, T, B})};

    std::variant<ops::PleConvRecordWindowView, ops::PleConvStateUpdate> dest =
        update_state ? std::variant<ops::PleConvRecordWindowView, ops::PleConvStateUpdate>{
                           ops::PleConvStateUpdate{after_view, Tensor{}}}
                     : std::variant<ops::PleConvRecordWindowView, ops::PleConvStateUpdate>{
                           ops::PleConvRecordWindowView{
                               Tensor(d_rec.data(), exec.device(), DType::BF16, {D, T, B}),
                               Tensor(d_rec_off.data(), exec.device(), DType::I32, {B})}};

    auto invoke = [&] {
        ops::ple_gate_conv_add(proj, t_res, params, t_kern, batch, before, dest, t_upd,
                               with_norm ? &norm_out : nullptr, arena, exec);
    };
    if (graph) {
        DecodeGraphDefinition def;
        DecodeGraphExecutable g;
        def.capture(exec.stream(), invoke);
        g.instantiate(def);
        g.launch(exec.stream());
    } else {
        invoke();
    }
    cuda_synchronize(exec.stream());

    int failed = 0;
    const std::string tag = "ple_gate_conv_add H=" + std::to_string(H) + " T=" + std::to_string(T) +
                            " B=" + std::to_string(B) + (with_norm ? " norm" : "") +
                            (update_state ? " state" : " rec") + (in_place ? " inplace" : "") +
                            (graph ? " graph" : "");

    const ReductionCriterion crit{1.0 / 128.0, 1.0 / 128.0, 2.0 / 128.0};
    auto got_upd = from_device_bf16(in_place ? d_res.data() : d_upd.data(), ref.updated.size());
    failed += verify_reduction(tag + " updated", got_upd, ref.updated, crit);

    if (with_norm) {
        auto got_norm = from_device_bf16(d_norm.data(), ref.normalized.size());
        failed += verify_reduction(tag + " normalized", got_norm, ref.normalized, crit);
    }
    if (update_state) {
        auto got_after = from_device_bf16(in_place ? d_hist.data() : d_after.data(),
                                          ref.after_history_bits.size());
        std::vector<double> ref_after = decode_bf16_words(ref.after_history_bits);
        failed += verify_reduction(tag + " after_history", got_after, ref_after, crit);
    } else {
        auto got_rec = from_device_bf16(d_rec.data(), ref.records_bits.size());
        std::vector<double> ref_rec = decode_bf16_words(ref.records_bits);
        failed += verify_reduction(tag + " records", got_rec, ref_rec, crit);
    }
    return failed;
}

} // namespace

int main() {
    try {
        int failed = 0;
        // Cluster-fused Blackwell DSMEM paths (T=1, 2, 3, 4, 7, 8 across B=1, 2, 8).
        for (int H : {2048, 2560}) {
            failed += run_case(H, 1, 1, true, true, true, true);
            failed += run_case(H, 1, 8, true, true, false, true);
            failed += run_case(H, 3, 1, true, false, true, true);
            failed += run_case(H, 3, 8, true, false, false, false);
            failed += run_case(H, 4, 2, false, true, true, false);
            failed += run_case(H, 7, 1, true, true, false, false);
            failed += run_case(H, 8, 8, true, false, true, true);
            // Non-cluster fallback path (T=12 > 8).
            failed += run_case(H, 12, 2, true, true, false, false);
        }
        if (failed != 0) {
            std::cerr << "ple_gate_conv_add test failed with " << failed << " errors\n";
            return 1;
        }
        std::cout << "ple_gate_conv_add Blackwell DSMEM cluster oracle tests PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Unhandled exception: " << e.what() << "\n";
        return 1;
    }
}
