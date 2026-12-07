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

// Independent FP64 oracle for one column of lora_residual_add:
//   x = fp64(input_col)
//   if norm_input: x /= sqrt(dot(x, x) + 1e-6)
//   z[k] = act(dot(A[k, :], x) + (bias ? bias[k] : 0))
//   out = fp64(output_col) + scale * sum_k z[k] * B_col[k, :]
std::vector<double> lora_column_fp64(const float* in_col, const float* out_col, int hidden,
                                     int rank, const float* a_rows, const float* b_cols,
                                     const float* bias, ops::LoraActivation act, bool norm_input,
                                     float scale) {
    std::vector<double> out(hidden);
    for (int i = 0; i < hidden; ++i) out[i] = static_cast<double>(out_col[i]);
    if (rank <= 0 || scale == 0.0F || !a_rows || !b_cols) return out;

    std::vector<double> x(hidden);
    double norm2 = 0.0;
    for (int i = 0; i < hidden; ++i) {
        x[i] = static_cast<double>(in_col[i]);
        norm2 += x[i] * x[i];
    }
    if (norm_input) {
        const double inv = 1.0 / std::sqrt(norm2 + 1.0e-6);
        for (int i = 0; i < hidden; ++i) x[i] *= inv;
    }

    std::vector<double> z(rank, 0.0);
    for (int k = 0; k < rank; ++k) {
        const float* ak = a_rows + static_cast<std::size_t>(k) * hidden;
        double dot      = bias ? static_cast<double>(bias[k]) : 0.0;
        for (int i = 0; i < hidden; ++i) dot += static_cast<double>(ak[i]) * x[i];
        if (act == ops::LoraActivation::Relu) {
            z[k] = dot > 0.0 ? dot : 0.0;
        } else if (act == ops::LoraActivation::Silu) {
            z[k] = dot / (1.0 + std::exp(-dot));
        } else {
            z[k] = dot;
        }
    }

    for (int i = 0; i < hidden; ++i) {
        double delta = 0.0;
        for (int k = 0; k < rank; ++k) {
            delta += z[k] * static_cast<double>(b_cols[static_cast<std::size_t>(k) * hidden + i]);
        }
        out[i] += static_cast<double>(scale) * delta;
    }
    return out;
}

int test_lora_residual_add_for_hidden(int H) {
    int failures          = 0;
    auto& env             = cuda_environment();
    const auto exec       = env.default_execution;
    constexpr int B       = 5;
    constexpr int T       = 2;
    constexpr int M       = B * T;
    constexpr int Layer   = 15;
    constexpr int R_attn0 = 4;
    constexpr int R_mlp0  = 64;
    constexpr int R_attn1 = 1;
    constexpr int R_mlp1  = 256; // exercises kMaxLoraRank
    constexpr int R_dead2 = 16;

    const auto make_mat = [](int rows, int cols, std::uint32_t seed, float lo, float hi) {
        std::vector<float> v(static_cast<std::size_t>(rows) * cols);
        fill_uniform(v, seed, lo, hi);
        return v;
    };
    const float inv_s = 1.0F / std::sqrt(static_cast<float>(H));
    const auto a_attn0 = make_mat(R_attn0, H, 1001 + H, -inv_s, inv_s);
    const auto b_attn0 = make_mat(R_attn0, H, 1002 + H, -0.25F, 0.25F);
    const auto a_mlp0  = make_mat(R_mlp0, H, 1003 + H, -0.5F, 0.5F);
    const auto b_mlp0  = make_mat(R_mlp0, H, 1004 + H, -0.15F, 0.15F);
    std::vector<float> bias_mlp0(R_mlp0);
    fill_uniform(bias_mlp0, 1005 + H, -0.35F, 0.25F); // mixed positive/negative for sparse ReLU

    const auto a_attn1 = make_mat(R_attn1, H, 1006 + H, -0.6F, 0.6F);
    const auto b_attn1 = make_mat(R_attn1, H, 1007 + H, -0.4F, 0.4F);
    std::vector<float> bias_attn1(R_attn1, 0.125F);
    const auto a_mlp1 = make_mat(R_mlp1, H, 1008 + H, -inv_s * 0.5F, inv_s * 0.5F);
    const auto b_mlp1 = make_mat(R_mlp1, H, 1009 + H, -0.05F, 0.05F);

    const auto a_dead2 = make_mat(R_dead2, H, 1010 + H, -0.2F, 0.2F);
    const auto b_dead2 = make_mat(R_dead2, H, 1011 + H, -0.5F, 0.5F);
    std::vector<float> bias_dead2(R_dead2, -100.0F); // forces all ReLU outputs to exact 0

    GuardedDeviceBuffer dev_aa0(a_attn0.size() * sizeof(float));
    GuardedDeviceBuffer dev_ba0(b_attn0.size() * sizeof(float));
    GuardedDeviceBuffer dev_am0(a_mlp0.size() * sizeof(float));
    GuardedDeviceBuffer dev_bm0(b_mlp0.size() * sizeof(float));
    GuardedDeviceBuffer dev_biasm0(bias_mlp0.size() * sizeof(float));
    GuardedDeviceBuffer dev_aa1(a_attn1.size() * sizeof(float));
    GuardedDeviceBuffer dev_ba1(b_attn1.size() * sizeof(float));
    GuardedDeviceBuffer dev_biasa1(bias_attn1.size() * sizeof(float));
    GuardedDeviceBuffer dev_am1(a_mlp1.size() * sizeof(float));
    GuardedDeviceBuffer dev_bm1(b_mlp1.size() * sizeof(float));
    GuardedDeviceBuffer dev_ad2(a_dead2.size() * sizeof(float));
    GuardedDeviceBuffer dev_bd2(b_dead2.size() * sizeof(float));
    GuardedDeviceBuffer dev_biasd2(bias_dead2.size() * sizeof(float));

    dev_aa0.copy_from_host(a_attn0.data(), dev_aa0.bytes());
    dev_ba0.copy_from_host(b_attn0.data(), dev_ba0.bytes());
    dev_am0.copy_from_host(a_mlp0.data(), dev_am0.bytes());
    dev_bm0.copy_from_host(b_mlp0.data(), dev_bm0.bytes());
    dev_biasm0.copy_from_host(bias_mlp0.data(), dev_biasm0.bytes());
    dev_aa1.copy_from_host(a_attn1.data(), dev_aa1.bytes());
    dev_ba1.copy_from_host(b_attn1.data(), dev_ba1.bytes());
    dev_biasa1.copy_from_host(bias_attn1.data(), dev_biasa1.bytes());
    dev_am1.copy_from_host(a_mlp1.data(), dev_am1.bytes());
    dev_bm1.copy_from_host(b_mlp1.data(), dev_bm1.bytes());
    dev_ad2.copy_from_host(a_dead2.data(), dev_ad2.bytes());
    dev_bd2.copy_from_host(b_dead2.data(), dev_bd2.bytes());
    dev_biasd2.copy_from_host(bias_dead2.data(), dev_biasd2.bytes());

    std::vector<ops::LoraOverlayDeviceSlot> slots(ops::kMaxOverlaySlots);
    slots[0].active      = 1;
    slots[0].hidden_size = static_cast<std::uint32_t>(H);
    slots[0].num_layers  = 40;
    slots[0].layers[Layer].attn_in_out = {
        static_cast<const float*>(dev_aa0.data()),
        static_cast<const float*>(dev_ba0.data()),
        nullptr,
        R_attn0,
        static_cast<std::uint8_t>(ops::LoraActivation::None),
        0,
    };
    slots[0].layers[Layer].mlp_in_out = {
        static_cast<const float*>(dev_am0.data()),
        static_cast<const float*>(dev_bm0.data()),
        static_cast<const float*>(dev_biasm0.data()),
        R_mlp0,
        static_cast<std::uint8_t>(ops::LoraActivation::Relu),
        1,
    };

    slots[1].active      = 1;
    slots[1].hidden_size = static_cast<std::uint32_t>(H);
    slots[1].num_layers  = 40;
    slots[1].layers[Layer].attn_in_out = {
        static_cast<const float*>(dev_aa1.data()),
        static_cast<const float*>(dev_ba1.data()),
        static_cast<const float*>(dev_biasa1.data()),
        R_attn1,
        static_cast<std::uint8_t>(ops::LoraActivation::Silu),
        1,
    };
    slots[1].layers[Layer].mlp_in_out = {
        static_cast<const float*>(dev_am1.data()),
        static_cast<const float*>(dev_bm1.data()),
        nullptr,
        R_mlp1,
        static_cast<std::uint8_t>(ops::LoraActivation::None),
        0,
    };

    slots[2].active      = 1;
    slots[2].hidden_size = static_cast<std::uint32_t>(H);
    slots[2].num_layers  = 40;
    slots[2].layers[Layer].mlp_in_out = {
        static_cast<const float*>(dev_ad2.data()),
        static_cast<const float*>(dev_bd2.data()),
        static_cast<const float*>(dev_biasd2.data()),
        R_dead2,
        static_cast<std::uint8_t>(ops::LoraActivation::Relu),
        1,
    };

    std::vector<ops::RowOverlayBinding> bindings(B);
    bindings[0] = {}; // Stock
    bindings[1] = {-1, 0.0F, 0, 1.0F, -1, 0.0F, 0, 0};
    bindings[2] = {-1, 0.0F, 1, 0.75F, -1, 0.0F, 0, 0};
    bindings[3] = {-1, 0.0F, 0, 0.0F, -1, 0.0F, 0, 0}; // scale == 0 => bit-exact Stock
    bindings[4] = {-1, 0.0F, 2, 1.0F, -1, 0.0F, 0, 0}; // dead-ReLU => bit-exact Stock

    GuardedDeviceBuffer dev_slots(slots.size() * sizeof(ops::LoraOverlayDeviceSlot));
    GuardedDeviceBuffer dev_bindings(bindings.size() * sizeof(ops::RowOverlayBinding));
    dev_slots.copy_from_host(slots.data(), dev_slots.bytes());
    dev_bindings.copy_from_host(bindings.data(), dev_bindings.bytes());
    const auto* d_sl = static_cast<const ops::LoraOverlayDeviceSlot*>(dev_slots.data());
    const auto* d_bd = static_cast<const ops::RowOverlayBinding*>(dev_bindings.data());

    std::vector<float> x_raw(std::size_t(H) * M), y_raw(std::size_t(H) * M);
    fill_uniform(x_raw, 2001 + H, -2.5F, 2.5F);
    fill_uniform(y_raw, 2002 + H, -1.5F, 1.5F);
    const auto x_bits = encode_bf16(x_raw);
    const auto y_bits = encode_bf16(y_raw);
    std::vector<float> x_f(x_bits.size()), y_f(y_bits.size());
    for (std::size_t i = 0; i < x_bits.size(); ++i) {
        x_f[i] = bf16_to_f32(x_bits[i]);
        y_f[i] = bf16_to_f32(y_bits[i]);
    }

    GuardedDeviceBuffer dev_x(x_bits.size() * 2);
    GuardedDeviceBuffer dev_y(y_bits.size() * 2);
    dev_x.copy_from_host(x_bits.data(), dev_x.bytes());
    const Tensor t_x(dev_x.span(), DType::BF16, {H, M});
    Tensor t_y(dev_y.span(), DType::BF16, {H, M});

    const std::string tag = "lora_residual_add H=" + std::to_string(H);

    // 1. Uniform [T, B] AttnInOut
    dev_y.copy_from_host(y_bits.data(), dev_y.bytes());
    ops::lora_residual_add(t_x, t_y, ops::LoraTarget::AttnInOut, Layer, d_sl, d_bd, T, nullptr,
                           exec);
    cuda_synchronize();
    auto got_bits = from_device<std::uint16_t>(dev_y.data(), y_bits.size());
    auto got_f    = from_device_bf16(dev_y.data(), y_bits.size());
    for (int col = 0; col < M; ++col) {
        const int row         = col / T;
        const std::size_t off = std::size_t(col) * H;
        if (row == 0 || row == 3 || row == 4) {
            std::vector<std::uint16_t> g(got_bits.begin() + off, got_bits.begin() + off + H);
            std::vector<std::uint16_t> e(y_bits.begin() + off, y_bits.begin() + off + H);
            failures += verify_exact((tag + " AttnInOut bit-exact untouched").c_str(), g, e);
        } else {
            const auto exp =
                (row == 1)
                    ? lora_column_fp64(x_f.data() + off, y_f.data() + off, H, R_attn0,
                                       a_attn0.data(), b_attn0.data(), nullptr,
                                       ops::LoraActivation::None, false, 1.0F)
                    : lora_column_fp64(x_f.data() + off, y_f.data() + off, H, R_attn1,
                                       a_attn1.data(), b_attn1.data(), bias_attn1.data(),
                                       ops::LoraActivation::Silu, true, 0.75F);
            std::vector<double> got_col(got_f.begin() + off, got_f.begin() + off + H);
            failures += verify_pointwise(tag + " AttnInOut", got_col, exp,
                                         PointwiseCriterion{2.0e-2, 1.0e-2});
        }
    }

    // 2. Ragged token_to_row MlpInOut (exercises ReLU+norm+bias, rank=256, and dead-ReLU exact 0)
    const std::vector<std::int32_t> tok2row{4, 1, 2, 0, 1, 3, 2, 4, 0, 1};
    GuardedDeviceBuffer dev_tr(tok2row.size() * sizeof(std::int32_t));
    dev_tr.copy_from_host(tok2row.data(), dev_tr.bytes());
    const auto* d_tr = static_cast<const std::int32_t*>(dev_tr.data());

    dev_y.copy_from_host(y_bits.data(), dev_y.bytes());
    ops::lora_residual_add(t_x, t_y, ops::LoraTarget::MlpInOut, Layer, d_sl, d_bd, 0, d_tr, exec);
    cuda_synchronize();
    got_bits = from_device<std::uint16_t>(dev_y.data(), y_bits.size());
    got_f    = from_device_bf16(dev_y.data(), y_bits.size());
    for (int col = 0; col < M; ++col) {
        const int row         = tok2row[col];
        const std::size_t off = std::size_t(col) * H;
        if (row == 0 || row == 3 || row == 4) {
            std::vector<std::uint16_t> g(got_bits.begin() + off, got_bits.begin() + off + H);
            std::vector<std::uint16_t> e(y_bits.begin() + off, y_bits.begin() + off + H);
            failures += verify_exact((tag + " MlpInOut bit-exact untouched/dead-ReLU").c_str(), g, e);
        } else {
            const auto exp =
                (row == 1)
                    ? lora_column_fp64(x_f.data() + off, y_f.data() + off, H, R_mlp0, a_mlp0.data(),
                                       b_mlp0.data(), bias_mlp0.data(), ops::LoraActivation::Relu,
                                       true, 1.0F)
                    : lora_column_fp64(x_f.data() + off, y_f.data() + off, H, R_mlp1, a_mlp1.data(),
                                       b_mlp1.data(), nullptr, ops::LoraActivation::None, false,
                                       0.75F);
            std::vector<double> got_col(got_f.begin() + off, got_f.begin() + off + H);
            failures += verify_pointwise(tag + " MlpInOut ragged", got_col, exp,
                                         PointwiseCriterion{2.5e-2, 1.0e-2});
        }
    }

    // 3. Untouched layer must leave output bit-exact and input completely unmodified.
    dev_y.copy_from_host(y_bits.data(), dev_y.bytes());
    ops::lora_residual_add(t_x, t_y, ops::LoraTarget::MlpInOut, Layer + 1, d_sl, d_bd, T, nullptr,
                           exec);
    cuda_synchronize();
    const auto got_untouched = from_device<std::uint16_t>(dev_y.data(), y_bits.size());
    const auto got_x_after   = from_device<std::uint16_t>(dev_x.data(), x_bits.size());
    failures += verify_exact((tag + " untouched layer bit-exact").c_str(), got_untouched, y_bits);
    failures += verify_exact((tag + " input immutable").c_str(), got_x_after, x_bits);

    failures += dev_aa0.verify_guards("aa0") + dev_ba0.verify_guards("ba0") +
                dev_am0.verify_guards("am0") + dev_bm0.verify_guards("bm0") +
                dev_biasm0.verify_guards("biasm0") + dev_aa1.verify_guards("aa1") +
                dev_ba1.verify_guards("ba1") + dev_biasa1.verify_guards("biasa1") +
                dev_am1.verify_guards("am1") + dev_bm1.verify_guards("bm1") +
                dev_ad2.verify_guards("ad2") + dev_bd2.verify_guards("bd2") +
                dev_biasd2.verify_guards("biasd2") + dev_slots.verify_guards("lora_slots") +
                dev_bindings.verify_guards("lora_bindings") + dev_x.verify_guards("lora_x") +
                dev_y.verify_guards("lora_y") + dev_tr.verify_guards("lora_tr");
    return failures;
}

} // namespace

int main() {
    int failures = test_mixed_batch_dense_and_ragged();
    failures += test_lora_residual_add_for_hidden(2048); // fast register-cached path
    failures += test_lora_residual_add_for_hidden(256);  // general H % 8 == 0 path
    if (failures != 0) {
        std::cerr << "ninfer_subspace_overlay_test FAILED (" << failures << " failures)\n";
        return 1;
    }
    std::cout << "ninfer_subspace_overlay_test PASSED\n";
    return 0;
}
