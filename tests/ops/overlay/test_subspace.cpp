#include "ninfer/ops/overlay.h"

#include "cuda_fixture.h"
#include "ops/op_tester.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr PointwiseCriterion bf16_subspace_criterion() {
    return {/*absolute*/ 1.5e-2, /*relative*/ 8.0e-3};
}

std::vector<std::uint16_t> encode_bf16(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) bits[i] = f32_to_bf16(values[i]);
    return bits;
}

// Construct orthonormal columns Q_col[k * hidden + i] via Modified Gram-Schmidt in FP64.
std::vector<float> make_orthonormal_q(int hidden, int rank, std::uint32_t seed) {
    std::vector<float> raw(static_cast<std::size_t>(rank) * hidden);
    fill_uniform(raw, seed, -1.0F, 1.0F);
    std::vector<double> q(raw.begin(), raw.end());
    for (int k = 0; k < rank; ++k) {
        double* col = q.data() + static_cast<std::size_t>(k) * hidden;
        for (int p = 0; p < k; ++p) {
            const double* prev = q.data() + static_cast<std::size_t>(p) * hidden;
            double dot         = 0.0;
            for (int i = 0; i < hidden; ++i) dot += col[i] * prev[i];
            for (int i = 0; i < hidden; ++i) col[i] -= dot * prev[i];
        }
        double norm2 = 0.0;
        for (int i = 0; i < hidden; ++i) norm2 += col[i] * col[i];
        const double inv = 1.0 / std::sqrt(norm2);
        for (int i = 0; i < hidden; ++i) col[i] *= inv;
    }
    std::vector<float> out(q.size());
    for (std::size_t i = 0; i < q.size(); ++i) out[i] = static_cast<float>(q[i]);
    return out;
}

// Independent FP64 oracle for one column of y:
//   y' = d_eff * (y - scale * sum_k w[k] * <Q_k, y> * Q_k), d_eff = 1 + scale * (d - 1)
std::vector<double> project_column_fp64(const float* y_col, int hidden, int rank,
                                        const float* q_cols, const float* w, const float* d,
                                        float scale) {
    std::vector<double> out(hidden);
    for (int i = 0; i < hidden; ++i) out[i] = static_cast<double>(y_col[i]);
    if (w && rank > 0 && scale != 0.0F) {
        std::vector<double> coeffs(rank, 0.0);
        for (int k = 0; k < rank; ++k) {
            const float* qk = q_cols + static_cast<std::size_t>(k) * hidden;
            double dot      = 0.0;
            for (int i = 0; i < hidden; ++i) dot += static_cast<double>(qk[i]) * out[i];
            coeffs[k] = static_cast<double>(scale) * static_cast<double>(w[k]) * dot;
        }
        for (int i = 0; i < hidden; ++i) {
            double v = out[i];
            for (int k = 0; k < rank; ++k) {
                v -= coeffs[k] * static_cast<double>(q_cols[static_cast<std::size_t>(k) * hidden + i]);
            }
            out[i] = v;
        }
    }
    if (d && scale != 0.0F) {
        for (int i = 0; i < hidden; ++i) {
            const double d_eff = 1.0 + static_cast<double>(scale) * (static_cast<double>(d[i]) - 1.0);
            out[i] *= d_eff;
        }
    }
    return out;
}

int test_mixed_batch_dense_and_ragged() {
    int failures        = 0;
    auto& env           = cuda_environment();
    const auto exec     = env.default_execution;
    constexpr int H     = 2048;
    constexpr int B     = 4;
    constexpr int T     = 2;
    constexpr int M     = B * T;
    constexpr int R0    = 4;
    constexpr int R1    = 16;
    constexpr int Layer = 20;

    const auto q0 = make_orthonormal_q(H, R0, 101);
    const auto q1 = make_orthonormal_q(H, R1, 202);
    std::vector<float> d_attn0(H), d_shared1(H);
    fill_uniform(d_attn0, 303, 0.96F, 1.04F);
    fill_uniform(d_shared1, 404, 0.95F, 1.03F);
    std::vector<std::uint8_t> mask1(256, 0);
    for (int e = 0; e < 192; ++e) mask1[e] = 1;

    GuardedDeviceBuffer dev_q0(q0.size() * sizeof(float));
    GuardedDeviceBuffer dev_q1(q1.size() * sizeof(float));
    GuardedDeviceBuffer dev_da0(d_attn0.size() * sizeof(float));
    GuardedDeviceBuffer dev_ds1(d_shared1.size() * sizeof(float));
    GuardedDeviceBuffer dev_m1(mask1.size());
    dev_q0.copy_from_host(q0.data(), dev_q0.bytes());
    dev_q1.copy_from_host(q1.data(), dev_q1.bytes());
    dev_da0.copy_from_host(d_attn0.data(), dev_da0.bytes());
    dev_ds1.copy_from_host(d_shared1.data(), dev_ds1.bytes());
    dev_m1.copy_from_host(mask1.data(), dev_m1.bytes());

    std::vector<ops::SubspaceOverlayDeviceSlot> slots(ops::kMaxOverlaySlots);
    // Slot 0: unmasked (v03c-like), rank 4, attn row norm scale, distinct w_attn/w_shared/w_routed
    slots[0].active       = 1;
    slots[0].hidden_size  = H;
    slots[0].num_layers   = 40;
    slots[0].num_experts  = 256;
    slots[0].has_any_mask = 0;
    auto& l0              = slots[0].layers[Layer];
    l0.q_cols             = static_cast<const float*>(dev_q0.data());
    l0.attn_row_norm_scale = static_cast<const float*>(dev_da0.data());
    l0.rank               = R0;
    l0.has_attn           = 1;
    l0.has_shared         = 1;
    l0.has_routed         = 1;
    l0.has_mask           = 0;
    for (int k = 0; k < R0; ++k) {
        l0.w_attn[k]       = 1.05F - 0.15F * k;
        l0.w_shared_mlp[k] = 1.10F - 0.18F * k;
        l0.w_routed_mlp[k] = 0.80F - 0.12F * k;
    }

    // Slot 1: masked (v04e-like), rank 16, shared row norm scale, has_mask = 1
    slots[1].active       = 1;
    slots[1].hidden_size  = H;
    slots[1].num_layers   = 40;
    slots[1].num_experts  = 256;
    slots[1].has_any_mask = 1;
    auto& l1              = slots[1].layers[Layer];
    l1.q_cols             = static_cast<const float*>(dev_q1.data());
    l1.shared_mlp_row_norm_scale = static_cast<const float*>(dev_ds1.data());
    l1.routed_expert_mask = static_cast<const std::uint8_t*>(dev_m1.data());
    l1.rank               = R1;
    l1.has_attn           = 1;
    l1.has_shared         = 1;
    l1.has_routed         = 1;
    l1.has_mask           = 1;
    for (int k = 0; k < R1; ++k) {
        l1.w_attn[k]       = 0.90F / (1.0F + 0.2F * k);
        l1.w_shared_mlp[k] = 1.20F / (1.0F + 0.15F * k);
        l1.w_routed_mlp[k] = 0.95F / (1.0F + 0.25F * k);
    }

    GuardedDeviceBuffer dev_slots(slots.size() * sizeof(ops::SubspaceOverlayDeviceSlot));
    dev_slots.copy_from_host(slots.data(), dev_slots.bytes());

    // Mixed batch:
    //   row 0: Stock (-1)
    //   row 1: Slot 0 @ scale 1.0
    //   row 2: Slot 1 @ scale 0.65
    //   row 3: Slot 0 @ scale 0.0 (must be bit-exact Stock!)
    std::array<ops::RowOverlayBinding, B> bindings{};
    bindings[0] = {.subspace_slot = -1, .subspace_scale = 0.0F};
    bindings[1] = {.subspace_slot = 0, .subspace_scale = 1.0F};
    bindings[2] = {.subspace_slot = 1, .subspace_scale = 0.65F};
    bindings[3] = {.subspace_slot = 0, .subspace_scale = 0.0F};
    GuardedDeviceBuffer dev_bindings(bindings.size() * sizeof(ops::RowOverlayBinding));
    dev_bindings.copy_from_host(bindings.data(), dev_bindings.bytes());

    // 1. In-place AttnOut (dense [T, B]).
    std::vector<float> y_host(std::size_t(H) * M);
    fill_uniform(y_host, 505, -4.0F, 4.0F);
    round_to_bf16(y_host);
    const auto y_bits = encode_bf16(y_host);
    GuardedDeviceBuffer dev_y(y_bits.size() * sizeof(std::uint16_t));
    dev_y.copy_from_host(y_bits.data(), dev_y.bytes());
    Tensor y_tensor(dev_y.span(), DType::BF16, {H, M});

    ops::subspace_project(y_tensor, nullptr, ops::SubspaceTarget::AttnOut, Layer,
                          static_cast<const ops::SubspaceOverlayDeviceSlot*>(dev_slots.data()),
                          static_cast<const ops::RowOverlayBinding*>(dev_bindings.data()), T,
                          nullptr, exec);
    cuda_synchronize();

    const auto got_bits = from_device<std::uint16_t>(dev_y.data(), y_bits.size());
    const auto got_f32  = from_device_bf16(dev_y.data(), y_bits.size());
    for (int col = 0; col < M; ++col) {
        const int row = col / T;
        const std::size_t off = std::size_t(col) * H;
        if (row == 0 || row == 3) {
            std::vector<std::uint16_t> got_col(got_bits.begin() + off, got_bits.begin() + off + H);
            std::vector<std::uint16_t> exp_col(y_bits.begin() + off, y_bits.begin() + off + H);
            failures += verify_exact("subspace AttnOut stock bit-exact", got_col, exp_col);
        } else {
            const auto& sl = slots[bindings[row].subspace_slot];
            const auto& ld = sl.layers[Layer];
            const float* q = (bindings[row].subspace_slot == 0) ? q0.data() : q1.data();
            const float* d = (bindings[row].subspace_slot == 0) ? d_attn0.data() : nullptr;
            const auto exp = project_column_fp64(y_host.data() + off, H, ld.rank, q, ld.w_attn, d,
                                                 bindings[row].subspace_scale);
            std::vector<double> got_col(got_f32.begin() + off, got_f32.begin() + off + H);
            failures += verify_pointwise("subspace AttnOut active", got_col, exp,
                                         bf16_subspace_criterion());
        }
    }

    // 2. Three-pass MoE composition (SharedMlp in-place -> RoutedMlp accumulate -> RoutedMlpUnmasked accumulate)
    //    using ragged token_to_row mapping.
    const std::vector<std::int32_t> tok2row{0, 1, 2, 2, 3, 1, 0, 2};
    GuardedDeviceBuffer dev_t2r(tok2row.size() * sizeof(std::int32_t));
    dev_t2r.copy_from_host(tok2row.data(), dev_t2r.bytes());

    std::vector<float> sh(std::size_t(H) * M), r1(std::size_t(H) * M), r0(std::size_t(H) * M);
    fill_uniform(sh, 606, -3.0F, 3.0F);
    fill_uniform(r1, 707, -3.0F, 3.0F);
    fill_uniform(r0, 808, -3.0F, 3.0F);
    round_to_bf16(sh);
    round_to_bf16(r1);
    round_to_bf16(r0);
    const auto sh_bits = encode_bf16(sh);
    const auto r1_bits = encode_bf16(r1);
    const auto r0_bits = encode_bf16(r0);
    GuardedDeviceBuffer dev_acc(sh_bits.size() * 2);
    GuardedDeviceBuffer dev_r1(r1_bits.size() * 2);
    GuardedDeviceBuffer dev_r0(r0_bits.size() * 2);
    dev_acc.copy_from_host(sh_bits.data(), dev_acc.bytes());
    dev_r1.copy_from_host(r1_bits.data(), dev_r1.bytes());
    dev_r0.copy_from_host(r0_bits.data(), dev_r0.bytes());

    Tensor t_acc(dev_acc.span(), DType::BF16, {H, M});
    Tensor t_r1(dev_r1.span(), DType::BF16, {H, M});
    Tensor t_r0(dev_r0.span(), DType::BF16, {H, M});

    const auto* d_sl = static_cast<const ops::SubspaceOverlayDeviceSlot*>(dev_slots.data());
    const auto* d_bd = static_cast<const ops::RowOverlayBinding*>(dev_bindings.data());
    const auto* d_tr = static_cast<const std::int32_t*>(dev_t2r.data());

    ops::subspace_project(t_acc, nullptr, ops::SubspaceTarget::SharedMlp, Layer, d_sl, d_bd, 0,
                          d_tr, exec);
    ops::subspace_project(t_r1, &t_acc, ops::SubspaceTarget::RoutedMlp, Layer, d_sl, d_bd, 0, d_tr,
                          exec);
    ops::subspace_project(t_r0, &t_acc, ops::SubspaceTarget::RoutedMlpUnmasked, Layer, d_sl, d_bd,
                          0, d_tr, exec);
    cuda_synchronize();

    const auto moe_got = from_device_bf16(dev_acc.data(), sh_bits.size());
    for (int col = 0; col < M; ++col) {
        const int row         = tok2row[col];
        const std::size_t off = std::size_t(col) * H;
        std::vector<double> exp(H, 0.0);
        if (row == 0 || row == 3) {
            for (int i = 0; i < H; ++i)
                exp[i] = double(sh[off + i]) + double(r1[off + i]) + double(r0[off + i]);
        } else if (row == 1) {
            // Slot 0 (unmasked): shared uses w_shared, BOTH r1 and r0 use w_routed!
            const auto es = project_column_fp64(sh.data() + off, H, R0, q0.data(), l0.w_shared_mlp,
                                                nullptr, 1.0F);
            const auto e1 = project_column_fp64(r1.data() + off, H, R0, q0.data(), l0.w_routed_mlp,
                                                nullptr, 1.0F);
            const auto e0 = project_column_fp64(r0.data() + off, H, R0, q0.data(), l0.w_routed_mlp,
                                                nullptr, 1.0F);
            for (int i = 0; i < H; ++i) exp[i] = es[i] + e1[i] + e0[i];
        } else {
            // Slot 1 (masked): shared uses w_shared + d_shared1, r1 uses w_routed, r0 is UNPROJECTED!
            const auto es = project_column_fp64(sh.data() + off, H, R1, q1.data(), l1.w_shared_mlp,
                                                d_shared1.data(), 0.65F);
            const auto e1 = project_column_fp64(r1.data() + off, H, R1, q1.data(), l1.w_routed_mlp,
                                                nullptr, 0.65F);
            for (int i = 0; i < H; ++i) exp[i] = es[i] + e1[i] + double(r0[off + i]);
        }
        std::vector<double> got_col(moe_got.begin() + off, moe_got.begin() + off + H);
        failures += verify_pointwise("subspace 3-pass MoE ragged", got_col, exp,
                                     PointwiseCriterion{3.0e-2, 1.2e-2});
    }

    // 2b. Single-pass fused L2-resident subspace_project_moe_combine against the same FP64 oracle
    // (exercises both H=2048 rank<=4 register-cached fast path on slot 0 and rank=16 general path
    // on slot 1, plus Stock and scale=0 rows).
    GuardedDeviceBuffer dev_sh_orig(sh_bits.size() * 2);
    GuardedDeviceBuffer dev_r1_orig(r1_bits.size() * 2);
    GuardedDeviceBuffer dev_r0_orig(r0_bits.size() * 2);
    GuardedDeviceBuffer dev_comb_out(sh_bits.size() * 2);
    dev_sh_orig.copy_from_host(sh_bits.data(), dev_sh_orig.bytes());
    dev_r1_orig.copy_from_host(r1_bits.data(), dev_r1_orig.bytes());
    dev_r0_orig.copy_from_host(r0_bits.data(), dev_r0_orig.bytes());
    const Tensor t_sh_orig(dev_sh_orig.span(), DType::BF16, {H, M});
    const Tensor t_r1_orig(dev_r1_orig.span(), DType::BF16, {H, M});
    const Tensor t_r0_orig(dev_r0_orig.span(), DType::BF16, {H, M});
    Tensor t_comb_out(dev_comb_out.span(), DType::BF16, {H, M});
    ops::subspace_project_moe_combine(t_sh_orig, t_r1_orig, t_r0_orig, t_comb_out, Layer, d_sl,
                                      d_bd, 0, d_tr, exec);
    cuda_synchronize();
    const auto comb_got = from_device_bf16(dev_comb_out.data(), sh_bits.size());
    for (int col = 0; col < M; ++col) {
        const int row         = tok2row[col];
        const std::size_t off = std::size_t(col) * H;
        std::vector<double> exp(H, 0.0);
        if (row == 0 || row == 3) {
            for (int i = 0; i < H; ++i)
                exp[i] = double(sh[off + i]) + double(r1[off + i]) + double(r0[off + i]);
        } else if (row == 1) {
            const auto es = project_column_fp64(sh.data() + off, H, R0, q0.data(), l0.w_shared_mlp,
                                                nullptr, 1.0F);
            const auto e1 = project_column_fp64(r1.data() + off, H, R0, q0.data(), l0.w_routed_mlp,
                                                nullptr, 1.0F);
            const auto e0 = project_column_fp64(r0.data() + off, H, R0, q0.data(), l0.w_routed_mlp,
                                                nullptr, 1.0F);
            for (int i = 0; i < H; ++i) exp[i] = es[i] + e1[i] + e0[i];
        } else {
            const auto es = project_column_fp64(sh.data() + off, H, R1, q1.data(), l1.w_shared_mlp,
                                                d_shared1.data(), 0.65F);
            const auto e1 = project_column_fp64(r1.data() + off, H, R1, q1.data(), l1.w_routed_mlp,
                                                nullptr, 0.65F);
            for (int i = 0; i < H; ++i) exp[i] = es[i] + e1[i] + double(r0[off + i]);
        }
        std::vector<double> got_col(comb_got.begin() + off, comb_got.begin() + off + H);
        failures += verify_pointwise("subspace_project_moe_combine ragged", got_col, exp,
                                     PointwiseCriterion{2.5e-2, 1.0e-2});
    }
    failures += dev_sh_orig.verify_guards("sh_orig") + dev_r1_orig.verify_guards("r1_orig") +
                dev_r0_orig.verify_guards("r0_orig") + dev_comb_out.verify_guards("comb_out");

    // 3. prepare_active_expert_masks: row 2 has custom mask at Layer, all 1s elsewhere.
    GuardedDeviceBuffer dev_active_masks(std::size_t(40) * 256 * sizeof(std::int32_t));
    ops::prepare_active_expert_masks(d_sl, d_bd, B, 40, 256,
                                     static_cast<std::int32_t*>(dev_active_masks.data()), exec);
    cuda_synchronize();
    const auto got_masks = from_device<std::int32_t>(dev_active_masks.data(), 40 * 256);
    std::vector<std::int32_t> exp_masks(40 * 256, 1);
    for (int e = 0; e < 256; ++e) exp_masks[Layer * 256 + e] = mask1[e] ? 1 : 0;
    failures += verify_exact("prepare_active_expert_masks custom", got_masks, exp_masks);

    // 4. Guards & immutability.
    failures += dev_q0.verify_guards("q0") + dev_q1.verify_guards("q1") +
                dev_da0.verify_guards("da0") + dev_ds1.verify_guards("ds1") +
                dev_m1.verify_guards("m1") + dev_slots.verify_guards("slots") +
                dev_bindings.verify_guards("bindings") + dev_y.verify_guards("y") +
                dev_acc.verify_guards("acc") + dev_r1.verify_guards("r1") +
                dev_r0.verify_guards("r0") + dev_active_masks.verify_guards("active_masks");
    return failures;
}

} // namespace

int main() {
    const int failures = test_mixed_batch_dense_and_ragged();
    if (failures != 0) {
        std::cerr << "ninfer_subspace_overlay_test FAILED (" << failures << " failures)\n";
        return 1;
    }
    std::cout << "ninfer_subspace_overlay_test PASSED\n";
    return 0;
}
