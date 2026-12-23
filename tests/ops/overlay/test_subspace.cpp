#include "ninfer/ops/overlay.h"
#include "ninfer/ops/residual_add_rmsnorm.h"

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
#if NINFER_ENABLE_QWEN4_EXP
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
        nullptr,
        H,
        H,
        R_attn0,
        static_cast<std::uint8_t>(ops::LoraActivation::None),
        0,
    };
    slots[0].layers[Layer].mlp_in_out = {
        static_cast<const float*>(dev_am0.data()),
        static_cast<const float*>(dev_bm0.data()),
        static_cast<const float*>(dev_biasm0.data()),
        nullptr,
        H,
        H,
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
        nullptr,
        H,
        H,
        R_attn1,
        static_cast<std::uint8_t>(ops::LoraActivation::Silu),
        1,
    };
    slots[1].layers[Layer].mlp_in_out = {
        static_cast<const float*>(dev_am1.data()),
        static_cast<const float*>(dev_bm1.data()),
        nullptr,
        nullptr,
        H,
        H,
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
        nullptr,
        H,
        H,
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

// Independent FP64 oracle for rectangular dense LoRA + optional MPOA row_norm_scale:
//   y' = d_eff * (y + scale * (B @ act(A @ norm?(x) + bias)))
std::vector<double> lora_rect_column_fp64(const double* x_in, const float* out_col, int in_dim,
                                          int out_dim, int rank, const float* a_rows,
                                          const float* b_cols, const float* bias,
                                          const float* row_norm_scale, ops::LoraActivation act,
                                          bool norm_input, float scale) {
    std::vector<double> out(out_dim);
    for (int i = 0; i < out_dim; ++i) out[i] = static_cast<double>(out_col[i]);
    if (scale == 0.0F) return out;

    if (rank > 0 && a_rows && b_cols) {
        std::vector<double> x(in_dim);
        double norm2 = 0.0;
        for (int j = 0; j < in_dim; ++j) {
            x[j] = x_in[j];
            norm2 += x[j] * x[j];
        }
        if (norm_input) {
            const double inv = 1.0 / std::sqrt(norm2 + 1.0e-6);
            for (int j = 0; j < in_dim; ++j) x[j] *= inv;
        }
        std::vector<double> z(rank, 0.0);
        for (int k = 0; k < rank; ++k) {
            const float* ak = a_rows + static_cast<std::size_t>(k) * in_dim;
            double dot      = bias ? static_cast<double>(bias[k]) : 0.0;
            for (int j = 0; j < in_dim; ++j) dot += static_cast<double>(ak[j]) * x[j];
            if (act == ops::LoraActivation::Relu) {
                z[k] = dot > 0.0 ? dot : 0.0;
            } else if (act == ops::LoraActivation::Silu) {
                z[k] = dot / (1.0 + std::exp(-dot));
            } else {
                z[k] = dot;
            }
        }
        for (int i = 0; i < out_dim; ++i) {
            double delta = 0.0;
            for (int k = 0; k < rank; ++k) {
                delta += z[k] * static_cast<double>(b_cols[static_cast<std::size_t>(k) * out_dim + i]);
            }
            out[i] += static_cast<double>(scale) * delta;
        }
    }
    if (row_norm_scale) {
        for (int i = 0; i < out_dim; ++i) {
            const double d_eff = 1.0 + static_cast<double>(scale) *
                                           (static_cast<double>(row_norm_scale[i]) - 1.0);
            out[i] *= d_eff;
        }
    }
    return out;
}

int test_lora_attn_out_projection(int in_dim, int out_dim) {
    int failures        = 0;
    auto& env           = cuda_environment();
    const auto exec     = env.default_execution;
    constexpr int B     = 4;
    constexpr int T     = 2;
    constexpr int M     = B * T;
    constexpr int Layer = 11;
    constexpr int R0    = 4;
    constexpr int R1    = 12;

    const float inv_s = 1.0F / std::sqrt(static_cast<float>(in_dim));
    std::vector<float> a0(std::size_t(R0) * in_dim), b0(std::size_t(R0) * out_dim);
    std::vector<float> d0(out_dim);
    std::vector<float> a1(std::size_t(R1) * in_dim), b1(std::size_t(R1) * out_dim);
    std::vector<float> bias1(R1, -100.0F); // dead ReLU, but row_norm_scale MUST still apply!
    std::vector<float> d1(out_dim);
    fill_uniform(a0, 3001 + in_dim, -inv_s, inv_s);
    fill_uniform(b0, 3002 + in_dim, -0.3F, 0.3F);
    fill_uniform(d0, 3003 + in_dim, 0.96F, 1.06F);
    fill_uniform(a1, 3004 + in_dim, -inv_s, inv_s);
    fill_uniform(b1, 3005 + in_dim, -0.3F, 0.3F);
    fill_uniform(d1, 3006 + in_dim, 0.92F, 1.08F);

    GuardedDeviceBuffer dev_a0(a0.size() * 4), dev_b0(b0.size() * 4), dev_d0(d0.size() * 4);
    GuardedDeviceBuffer dev_a1(a1.size() * 4), dev_b1(b1.size() * 4), dev_bias1(bias1.size() * 4),
        dev_d1(d1.size() * 4);
    dev_a0.copy_from_host(a0.data(), dev_a0.bytes());
    dev_b0.copy_from_host(b0.data(), dev_b0.bytes());
    dev_d0.copy_from_host(d0.data(), dev_d0.bytes());
    dev_a1.copy_from_host(a1.data(), dev_a1.bytes());
    dev_b1.copy_from_host(b1.data(), dev_b1.bytes());
    dev_bias1.copy_from_host(bias1.data(), dev_bias1.bytes());
    dev_d1.copy_from_host(d1.data(), dev_d1.bytes());

    std::vector<ops::LoraOverlayDeviceSlot> slots(ops::kMaxOverlaySlots);
    slots[0].active      = 1;
    slots[0].hidden_size = static_cast<std::uint32_t>(out_dim);
    slots[0].num_layers  = 40;
    slots[0].layers[Layer].attn_out = {
        static_cast<const float*>(dev_a0.data()),
        static_cast<const float*>(dev_b0.data()),
        nullptr,
        static_cast<const float*>(dev_d0.data()),
        in_dim,
        out_dim,
        R0,
        static_cast<std::uint8_t>(ops::LoraActivation::None),
        0,
    };
    slots[1].active      = 1;
    slots[1].hidden_size = static_cast<std::uint32_t>(out_dim);
    slots[1].num_layers  = 40;
    slots[1].layers[Layer].attn_out = {
        static_cast<const float*>(dev_a1.data()),
        static_cast<const float*>(dev_b1.data()),
        static_cast<const float*>(dev_bias1.data()),
        static_cast<const float*>(dev_d1.data()),
        in_dim,
        out_dim,
        R1,
        static_cast<std::uint8_t>(ops::LoraActivation::Relu),
        0,
    };

    std::vector<ops::RowOverlayBinding> bindings(B);
    bindings[0] = {};                                   // Stock
    bindings[1] = {-1, 0.0F, 0, 1.0F, -1, 0.0F, 0, 0};  // full MPOA + LoRA
    bindings[2] = {-1, 0.0F, 1, 0.65F, -1, 0.0F, 0, 0}; // dead ReLU + MPOA scaling only
    bindings[3] = {-1, 0.0F, 0, 0.0F, -1, 0.0F, 0, 0};  // scale=0 bit-exact

    GuardedDeviceBuffer dev_slots(slots.size() * sizeof(ops::LoraOverlayDeviceSlot));
    GuardedDeviceBuffer dev_bindings(bindings.size() * sizeof(ops::RowOverlayBinding));
    dev_slots.copy_from_host(slots.data(), dev_slots.bytes());
    dev_bindings.copy_from_host(bindings.data(), dev_bindings.bytes());

    std::vector<float> x_raw(std::size_t(in_dim) * M), y_raw(std::size_t(out_dim) * M);
    fill_uniform(x_raw, 3101 + in_dim, -2.0F, 2.0F);
    fill_uniform(y_raw, 3102 + in_dim, -1.5F, 1.5F);
    const auto x_bits = encode_bf16(x_raw);
    const auto y_bits = encode_bf16(y_raw);
    std::vector<double> x_d(x_bits.size());
    std::vector<float> y_f(y_bits.size());
    for (std::size_t i = 0; i < x_bits.size(); ++i) x_d[i] = static_cast<double>(bf16_to_f32(x_bits[i]));
    for (std::size_t i = 0; i < y_bits.size(); ++i) y_f[i] = bf16_to_f32(y_bits[i]);

    GuardedDeviceBuffer dev_x(x_bits.size() * 2), dev_y(y_bits.size() * 2);
    dev_x.copy_from_host(x_bits.data(), dev_x.bytes());
    dev_y.copy_from_host(y_bits.data(), dev_y.bytes());
    const Tensor t_x(dev_x.span(), DType::BF16, {in_dim, M});
    Tensor t_y(dev_y.span(), DType::BF16, {out_dim, M});

    ops::lora_residual_add(t_x, t_y, ops::LoraTarget::AttnOut, Layer,
                           static_cast<const ops::LoraOverlayDeviceSlot*>(dev_slots.data()),
                           static_cast<const ops::RowOverlayBinding*>(dev_bindings.data()), T,
                           nullptr, exec);
    cuda_synchronize();

    const auto got_bits = from_device<std::uint16_t>(dev_y.data(), y_bits.size());
    const auto got_f    = from_device_bf16(dev_y.data(), y_bits.size());
    const std::string tag =
        "lora_attn_out " + std::to_string(in_dim) + "->" + std::to_string(out_dim);
    for (int col = 0; col < M; ++col) {
        const int row          = col / T;
        const std::size_t xoff = std::size_t(col) * in_dim;
        const std::size_t yoff = std::size_t(col) * out_dim;
        if (row == 0 || row == 3) {
            std::vector<std::uint16_t> g(got_bits.begin() + yoff, got_bits.begin() + yoff + out_dim);
            std::vector<std::uint16_t> e(y_bits.begin() + yoff, y_bits.begin() + yoff + out_dim);
            failures += verify_exact((tag + " untouched bit-exact").c_str(), g, e);
        } else {
            const auto exp =
                (row == 1)
                    ? lora_rect_column_fp64(x_d.data() + xoff, y_f.data() + yoff, in_dim, out_dim,
                                            R0, a0.data(), b0.data(), nullptr, d0.data(),
                                            ops::LoraActivation::None, false, 1.0F)
                    : lora_rect_column_fp64(x_d.data() + xoff, y_f.data() + yoff, in_dim, out_dim,
                                            R1, a1.data(), b1.data(), bias1.data(), d1.data(),
                                            ops::LoraActivation::Relu, false, 0.65F);
            std::vector<double> got_col(got_f.begin() + yoff, got_f.begin() + yoff + out_dim);
            failures += verify_pointwise(tag, got_col, exp, PointwiseCriterion{2.0e-2, 1.0e-2});
        }
    }
    failures += dev_a0.verify_guards("ao_a0") + dev_b0.verify_guards("ao_b0") +
                dev_d0.verify_guards("ao_d0") + dev_a1.verify_guards("ao_a1") +
                dev_b1.verify_guards("ao_b1") + dev_bias1.verify_guards("ao_bias1") +
                dev_d1.verify_guards("ao_d1") + dev_slots.verify_guards("ao_slots") +
                dev_bindings.verify_guards("ao_bindings") + dev_x.verify_guards("ao_x") +
                dev_y.verify_guards("ao_y");
    return failures;
}

int test_lora_gdn_attn_out(int head_dim, int num_heads, int out_dim) {
    int failures        = 0;
    auto& env           = cuda_environment();
    const auto exec     = env.default_execution;
    const int in_dim    = head_dim * num_heads;
    constexpr int B     = 4;
    constexpr int T     = 2;
    constexpr int M     = B * T;
    constexpr int Layer = 10;
    constexpr int R     = 4;
    constexpr float Eps = 1.0e-6F;

    const float inv_s = 1.0F / std::sqrt(static_cast<float>(in_dim));
    std::vector<float> a(std::size_t(R) * in_dim), b(std::size_t(R) * out_dim), d_norm(out_dim);
    fill_uniform(a, 4001 + head_dim, -inv_s, inv_s);
    fill_uniform(b, 4002 + head_dim, -0.35F, 0.35F);
    fill_uniform(d_norm, 4003 + head_dim, 0.95F, 1.07F);

    GuardedDeviceBuffer dev_a(a.size() * 4), dev_b(b.size() * 4), dev_d(d_norm.size() * 4);
    dev_a.copy_from_host(a.data(), dev_a.bytes());
    dev_b.copy_from_host(b.data(), dev_b.bytes());
    dev_d.copy_from_host(d_norm.data(), dev_d.bytes());

    std::vector<ops::LoraOverlayDeviceSlot> slots(ops::kMaxOverlaySlots);
    slots[0].active      = 1;
    slots[0].hidden_size = static_cast<std::uint32_t>(out_dim);
    slots[0].num_layers  = 40;
    slots[0].layers[Layer].attn_out = {
        static_cast<const float*>(dev_a.data()),
        static_cast<const float*>(dev_b.data()),
        nullptr,
        static_cast<const float*>(dev_d.data()),
        in_dim,
        out_dim,
        R,
        static_cast<std::uint8_t>(ops::LoraActivation::None),
        0,
    };

    std::vector<ops::RowOverlayBinding> bindings(B);
    bindings[0] = {};
    bindings[1] = {-1, 0.0F, 0, 1.0F, -1, 0.0F, 0, 0};
    bindings[2] = {-1, 0.0F, 0, 0.4F, -1, 0.0F, 0, 0};
    bindings[3] = {-1, 0.0F, 0, 0.0F, -1, 0.0F, 0, 0};

    GuardedDeviceBuffer dev_slots(slots.size() * sizeof(ops::LoraOverlayDeviceSlot));
    GuardedDeviceBuffer dev_bindings(bindings.size() * sizeof(ops::RowOverlayBinding));
    dev_slots.copy_from_host(slots.data(), dev_slots.bytes());
    dev_bindings.copy_from_host(bindings.data(), dev_bindings.bytes());

    std::vector<float> rec_raw(std::size_t(in_dim) * M), z_raw(std::size_t(in_dim) * M),
        nw_raw(head_dim), y_raw(std::size_t(out_dim) * M);
    fill_uniform(rec_raw, 4101 + head_dim, -2.5F, 2.5F);
    fill_uniform(z_raw, 4102 + head_dim, -3.0F, 3.0F);
    fill_uniform(nw_raw, 4103 + head_dim, 0.5F, 1.8F);
    fill_uniform(y_raw, 4104 + head_dim, -1.5F, 1.5F);

    const auto rec_bits = encode_bf16(rec_raw);
    const auto z_bits   = encode_bf16(z_raw);
    const auto nw_bits  = encode_bf16(nw_raw);
    const auto y_bits   = encode_bf16(y_raw);

    GuardedDeviceBuffer dev_rec(rec_bits.size() * 2), dev_z(z_bits.size() * 2),
        dev_nw(nw_bits.size() * 2), dev_y(y_bits.size() * 2);
    dev_rec.copy_from_host(rec_bits.data(), dev_rec.bytes());
    dev_z.copy_from_host(z_bits.data(), dev_z.bytes());
    dev_nw.copy_from_host(nw_bits.data(), dev_nw.bytes());
    dev_y.copy_from_host(y_bits.data(), dev_y.bytes());

    const Tensor t_rec(dev_rec.span(), DType::BF16, {head_dim, num_heads, M});
    const Tensor t_nw(dev_nw.span(), DType::BF16, {head_dim});
    const Tensor t_z(dev_z.span(), DType::BF16, {head_dim, num_heads, M});
    Tensor t_y(dev_y.span(), DType::BF16, {out_dim, M});

    ops::lora_gdn_attn_out_add(t_rec, t_nw, t_z, Eps, t_y, Layer,
                               static_cast<const ops::LoraOverlayDeviceSlot*>(dev_slots.data()),
                               static_cast<const ops::RowOverlayBinding*>(dev_bindings.data()), T,
                               nullptr, exec);
    cuda_synchronize();

    const auto got_bits = from_device<std::uint16_t>(dev_y.data(), y_bits.size());
    const auto got_f    = from_device_bf16(dev_y.data(), y_bits.size());
    const std::string tag =
        "lora_gdn_attn_out D=" + std::to_string(head_dim) + " H=" + std::to_string(num_heads);

    for (int col = 0; col < M; ++col) {
        const int row          = col / T;
        const std::size_t yoff = std::size_t(col) * out_dim;
        if (row == 0 || row == 3) {
            std::vector<std::uint16_t> g(got_bits.begin() + yoff, got_bits.begin() + yoff + out_dim);
            std::vector<std::uint16_t> e(y_bits.begin() + yoff, y_bits.begin() + yoff + out_dim);
            failures += verify_exact((tag + " untouched bit-exact").c_str(), g, e);
            continue;
        }
        // Independent FP64 oracle for gated RMSNorm -> LoRA + MPOA
        std::vector<double> x_gated(in_dim);
        for (int h = 0; h < num_heads; ++h) {
            double sq = 0.0;
            for (int d = 0; d < head_dim; ++d) {
                const double rv =
                    static_cast<double>(bf16_to_f32(rec_bits[std::size_t(col) * in_dim + h * head_dim + d]));
                sq += rv * rv;
            }
            const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(head_dim) + Eps);
            for (int d = 0; d < head_dim; ++d) {
                const std::size_t idx = std::size_t(col) * in_dim + h * head_dim + d;
                const double rv       = static_cast<double>(bf16_to_f32(rec_bits[idx]));
                const double zv       = static_cast<double>(bf16_to_f32(z_bits[idx]));
                const double nw       = static_cast<double>(bf16_to_f32(nw_bits[d]));
                x_gated[h * head_dim + d] = rv * inv_rms * nw * (1.0 / (1.0 + std::exp(-zv)));
            }
        }
        std::vector<float> y_col_f(out_dim);
        for (int i = 0; i < out_dim; ++i) y_col_f[i] = bf16_to_f32(y_bits[yoff + i]);
        const auto exp = lora_rect_column_fp64(x_gated.data(), y_col_f.data(), in_dim, out_dim, R,
                                               a.data(), b.data(), nullptr, d_norm.data(),
                                               ops::LoraActivation::None, false,
                                               bindings[row].lora_scale);
        std::vector<double> got_col(got_f.begin() + yoff, got_f.begin() + yoff + out_dim);
        failures += verify_pointwise(tag, got_col, exp, PointwiseCriterion{2.0e-2, 1.0e-2});
    }
    failures += dev_a.verify_guards("gdn_a") + dev_b.verify_guards("gdn_b") +
                dev_d.verify_guards("gdn_d") + dev_slots.verify_guards("gdn_slots") +
                dev_bindings.verify_guards("gdn_bindings") + dev_rec.verify_guards("gdn_rec") +
                dev_z.verify_guards("gdn_z") + dev_nw.verify_guards("gdn_nw") +
                dev_y.verify_guards("gdn_y");
    return failures;
}

// Host exact NVFP4 E2M1 + E4M3 decoder for independent FP64 oracle verification.
double decode_e2m1_nibble_fp64(std::uint8_t nib) {
    static constexpr double kMag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double m                  = kMag[nib & 7U];
    return (nib & 8U) ? -m : m;
}

double decode_e4m3_fp64(std::uint8_t bits) {
    const int sign = (bits >> 7) & 1;
    const int exp  = (bits >> 3) & 0xF;
    const int man  = bits & 0x7;
    if (exp == 15 && man == 7) return 0.0; // NaN not produced here
    double val = 0.0;
    if (exp == 0) {
        val = std::ldexp(static_cast<double>(man) / 8.0, -6);
    } else {
        val = std::ldexp(1.0 + static_cast<double>(man) / 8.0, exp - 7);
    }
    return sign ? -val : val;
}

int test_lora_moe_down_combine(int H, int I, int E, int K) {
    int failures        = 0;
    auto& env           = cuda_environment();
    const auto exec     = env.default_execution;
    constexpr int B     = 4;
    constexpr int T     = 2;
    constexpr int M     = B * T;
    constexpr int Layer = 20;
    constexpr int R_sh  = 4;
    constexpr int R_rt  = 4;
    const int E_sel     = std::max(2, E / 2);

    const float inv_i = 1.0F / std::sqrt(static_cast<float>(I));
    std::vector<float> a_sh(std::size_t(R_sh) * I), b_sh(std::size_t(R_sh) * H), d_sh(H);
    std::vector<float> a_rt(std::size_t(E_sel) * R_rt * I), b_rt(std::size_t(R_rt) * H);
    fill_uniform(a_sh, 5001 + H, -inv_i, inv_i);
    fill_uniform(b_sh, 5002 + H, -0.3F, 0.3F);
    fill_uniform(d_sh, 5003 + H, 0.94F, 1.06F);
    fill_uniform(a_rt, 5004 + H, -inv_i, inv_i);
    fill_uniform(b_rt, 5005 + H, -0.25F, 0.25F);

    std::vector<std::int16_t> lut(E, static_cast<std::int16_t>(-1));
    for (int s = 0; s < E_sel; ++s) {
        lut[(s * 2) % E] = static_cast<std::int16_t>(s);
    }

    GuardedDeviceBuffer dev_ash(a_sh.size() * 4), dev_bsh(b_sh.size() * 4), dev_dsh(d_sh.size() * 4);
    GuardedDeviceBuffer dev_art(a_rt.size() * 4), dev_brt(b_rt.size() * 4),
        dev_lut(lut.size() * sizeof(std::int16_t));
    dev_ash.copy_from_host(a_sh.data(), dev_ash.bytes());
    dev_bsh.copy_from_host(b_sh.data(), dev_bsh.bytes());
    dev_dsh.copy_from_host(d_sh.data(), dev_dsh.bytes());
    dev_art.copy_from_host(a_rt.data(), dev_art.bytes());
    dev_brt.copy_from_host(b_rt.data(), dev_brt.bytes());
    dev_lut.copy_from_host(lut.data(), dev_lut.bytes());

    std::vector<ops::LoraOverlayDeviceSlot> slots(ops::kMaxOverlaySlots);
    // Slot 0: with shared row_norm_scale + routed_mlp_down
    slots[0].active      = 1;
    slots[0].hidden_size = static_cast<std::uint32_t>(H);
    slots[0].num_layers  = 40;
    slots[0].num_experts = static_cast<std::uint32_t>(E);
    slots[0].layers[Layer].shared_mlp_down = {
        static_cast<const float*>(dev_ash.data()),
        static_cast<const float*>(dev_bsh.data()),
        nullptr,
        static_cast<const float*>(dev_dsh.data()),
        I,
        H,
        R_sh,
        static_cast<std::uint8_t>(ops::LoraActivation::None),
        0,
    };
    slots[0].layers[Layer].routed_mlp_down = {
        static_cast<const float*>(dev_art.data()),
        static_cast<const float*>(dev_brt.data()),
        static_cast<const std::int16_t*>(dev_lut.data()),
        I,
        H,
        R_rt,
        E_sel,
        static_cast<std::uint32_t>(E),
        0,
    };
    // Slot 1: NO row_norm_scale (for InPlaceAdd testing)
    slots[1]                                              = slots[0];
    slots[1].layers[Layer].shared_mlp_down.row_norm_scale = nullptr;

    std::vector<ops::RowOverlayBinding> bindings(B);
    bindings[0] = {};                                   // Stock
    bindings[1] = {-1, 0.0F, 0, 1.0F, -1, 0.0F, 0, 0};  // full scale + row_norm
    bindings[2] = {-1, 0.0F, 1, 0.55F, -1, 0.0F, 0, 0}; // partial scale, no row_norm
    bindings[3] = {-1, 0.0F, 0, 0.0F, -1, 0.0F, 0, 0};  // scale=0 bit-exact

    GuardedDeviceBuffer dev_slots(slots.size() * sizeof(ops::LoraOverlayDeviceSlot));
    GuardedDeviceBuffer dev_bindings(bindings.size() * sizeof(ops::RowOverlayBinding));
    dev_slots.copy_from_host(slots.data(), dev_slots.bytes());
    dev_bindings.copy_from_host(bindings.data(), dev_bindings.bytes());
    const auto* d_sl = static_cast<const ops::LoraOverlayDeviceSlot*>(dev_slots.data());
    const auto* d_bd = static_cast<const ops::RowOverlayBinding*>(dev_bindings.data());

    // Routes (include hits, misses, and -1 inactive entry), shared beta (include 0.0f invalid col).
    std::vector<std::int32_t> route_ids(std::size_t(M) * K);
    std::vector<float> route_coeffs(std::size_t(M) * K);
    std::vector<std::int32_t> packed_inv(std::size_t(M) * K);
    std::vector<float> shared_beta(M);
    fill_uniform(route_coeffs, 5101 + H, 0.05F, 0.35F);
    fill_uniform(shared_beta, 5102 + H, 0.2F, 0.9F);
    shared_beta[M - 1] = 0.0F; // test zero beta gate
    for (int m = 0; m < M; ++m) {
        for (int j = 0; j < K; ++j) {
            const int a = m * K + j;
            route_ids[a] = (m == 1 && j == K - 1) ? -1 : ((m * 7 + j * 3) % E);
            // Permute packed slots deterministically to test packed_inverse lookup
            packed_inv[a] = (route_ids[a] < 0) ? -1 : ((M * K - 1) - a);
        }
    }

    // Shared activations: both F32TokenMajor and 2-plane Bf16Split2
    std::vector<float> h_sh_f32(std::size_t(M) * I);
    fill_uniform(h_sh_f32, 5201 + H, -2.5F, 2.5F);
    std::vector<std::uint16_t> h_sh_split2(std::size_t(2 * M) * I);
    std::vector<double> h_sh_split2_d(std::size_t(M) * I);
    for (std::size_t idx = 0; idx < h_sh_f32.size(); ++idx) {
        const std::uint16_t hi_b = encode_bf16({h_sh_f32[idx]})[0];
        const float hi_f         = bf16_to_f32(hi_b);
        const std::uint16_t lo_b = encode_bf16({h_sh_f32[idx] - hi_f})[0];
        h_sh_split2[idx]                     = hi_b;
        h_sh_split2[std::size_t(M) * I + idx] = lo_b;
        h_sh_split2_d[idx] = static_cast<double>(hi_f) + static_cast<double>(bf16_to_f32(lo_b));
    }

    // Routed activations: F32 and packed NVFP4 (stored codes + E4M3 scales + down_divisor)
    const int A_cnt = M * K;
    std::vector<float> h_rt_f32(std::size_t(A_cnt) * I);
    fill_uniform(h_rt_f32, 5202 + H, -2.0F, 2.0F);
    std::vector<std::uint8_t> h_rt_codes(std::size_t(A_cnt) * (I / 2));
    std::vector<std::uint8_t> h_rt_scales(std::size_t(A_cnt) * (I / 16));
    constexpr float kDownDiv = 0.73F;
    std::vector<double> h_rt_nvfp4_d(std::size_t(A_cnt) * I);
    for (int r = 0; r < A_cnt; ++r) {
        for (int g = 0; g < I / 16; ++g) {
            // Deterministic valid nonnegative E4M3 scales (including a zero-scale group test)
            const std::uint8_t sc = (r == 2 && g == 0) ? 0U : static_cast<std::uint8_t>(0x38U + ((r + g) % 16));
            h_rt_scales[std::size_t(r) * (I / 16) + g] = sc;
            const double scale_d = (sc == 0) ? 0.0 : (decode_e4m3_fp64(sc) / static_cast<double>(kDownDiv));
            for (int p = 0; p < 8; ++p) {
                const std::uint8_t lo = static_cast<std::uint8_t>((r * 5 + g * 3 + p) & 0xFU);
                const std::uint8_t hi = static_cast<std::uint8_t>((r * 7 + g * 2 + p + 1) & 0xFU);
                const std::uint8_t byte = static_cast<std::uint8_t>(lo | (hi << 4));
                h_rt_codes[std::size_t(r) * (I / 2) + g * 8 + p] = byte;
                h_rt_nvfp4_d[std::size_t(r) * I + g * 16 + 2 * p]     = decode_e2m1_nibble_fp64(lo) * scale_d;
                h_rt_nvfp4_d[std::size_t(r) * I + g * 16 + 2 * p + 1] = decode_e2m1_nibble_fp64(hi) * scale_d;
            }
        }
    }

    // Base shared/routed BF16 buffers
    std::vector<float> y_sh_raw(std::size_t(M) * H), y_rt_raw(std::size_t(M) * H);
    fill_uniform(y_sh_raw, 5301 + H, -1.5F, 1.5F);
    fill_uniform(y_rt_raw, 5302 + H, -1.5F, 1.5F);
    const auto y_sh_bits = encode_bf16(y_sh_raw);
    const auto y_rt_bits = encode_bf16(y_rt_raw);

    GuardedDeviceBuffer dev_rids(route_ids.size() * 4), dev_rcoeffs(route_coeffs.size() * 4),
        dev_pinv(packed_inv.size() * 4), dev_beta(shared_beta.size() * 4);
    GuardedDeviceBuffer dev_hsh_f32(h_sh_f32.size() * 4), dev_hsh_s2(h_sh_split2.size() * 2);
    GuardedDeviceBuffer dev_hrt_f32(h_rt_f32.size() * 4), dev_hrt_codes(h_rt_codes.size()),
        dev_hrt_scales(h_rt_scales.size());
    GuardedDeviceBuffer dev_ysh(y_sh_bits.size() * 2), dev_yrt(y_rt_bits.size() * 2),
        dev_yout(y_sh_bits.size() * 2);

    dev_rids.copy_from_host(route_ids.data(), dev_rids.bytes());
    dev_rcoeffs.copy_from_host(route_coeffs.data(), dev_rcoeffs.bytes());
    dev_pinv.copy_from_host(packed_inv.data(), dev_pinv.bytes());
    dev_beta.copy_from_host(shared_beta.data(), dev_beta.bytes());
    dev_hsh_f32.copy_from_host(h_sh_f32.data(), dev_hsh_f32.bytes());
    dev_hsh_s2.copy_from_host(h_sh_split2.data(), dev_hsh_s2.bytes());
    dev_hrt_f32.copy_from_host(h_rt_f32.data(), dev_hrt_f32.bytes());
    dev_hrt_codes.copy_from_host(h_rt_codes.data(), dev_hrt_codes.bytes());
    dev_hrt_scales.copy_from_host(h_rt_scales.data(), dev_hrt_scales.bytes());

    auto eval_expected = [&](int col, bool use_split2_sh, bool use_nvfp4_rt, bool is_packed_rt,
                             std::vector<double>& out_sh, std::vector<double>& out_rt) {
        const int row          = col / T;
        const auto& bd         = bindings[row];
        const std::size_t yoff = std::size_t(col) * H;
        out_sh.resize(H);
        out_rt.resize(H);
        for (int i = 0; i < H; ++i) {
            out_sh[i] = static_cast<double>(bf16_to_f32(y_sh_bits[yoff + i]));
            out_rt[i] = static_cast<double>(bf16_to_f32(y_rt_bits[yoff + i]));
        }
        if (bd.lora_slot < 0 || bd.lora_scale == 0.0F) return;
        const double sc = static_cast<double>(bd.lora_scale);
        const bool has_norm = (bd.lora_slot == 0);
        // Shared delta
        const double bt = static_cast<double>(shared_beta[col]);
        if (bt != 0.0) {
            std::vector<double> zsh(R_sh, 0.0);
            for (int k = 0; k < R_sh; ++k) {
                double dot = 0.0;
                for (int j = 0; j < I; ++j) {
                    const double hv = use_split2_sh
                                          ? h_sh_split2_d[std::size_t(col) * I + j]
                                          : static_cast<double>(h_sh_f32[std::size_t(col) * I + j]);
                    dot += static_cast<double>(a_sh[std::size_t(k) * I + j]) * hv;
                }
                zsh[k] = bt * dot;
            }
            for (int i = 0; i < H; ++i) {
                double d = 0.0;
                for (int k = 0; k < R_sh; ++k) {
                    d += zsh[k] * static_cast<double>(b_sh[std::size_t(k) * H + i]);
                }
                out_sh[i] += sc * d;
            }
        }
        if (has_norm) {
            for (int i = 0; i < H; ++i) {
                out_sh[i] *= (1.0 + sc * (static_cast<double>(d_sh[i]) - 1.0));
            }
        }
        // Routed delta
        std::vector<double> zrt(R_rt, 0.0);
        for (int j = 0; j < K; ++j) {
            const int a = col * K + j;
            const int e = route_ids[a];
            if (e < 0 || e >= E) continue;
            const int eslot = lut[e];
            if (eslot < 0) continue;
            const int src = is_packed_rt ? packed_inv[a] : a;
            if (src < 0) continue;
            const double coeff = static_cast<double>(route_coeffs[a]);
            for (int k = 0; k < R_rt; ++k) {
                double dot = 0.0;
                for (int q = 0; q < I; ++q) {
                    const double hv =
                        use_nvfp4_rt
                            ? h_rt_nvfp4_d[std::size_t(src) * I + q]
                            : static_cast<double>(h_rt_f32[std::size_t(src) * I + q]);
                    dot += static_cast<double>(a_rt[(std::size_t(eslot) * R_rt + k) * I + q]) * hv;
                }
                zrt[k] += coeff * dot;
            }
        }
        for (int i = 0; i < H; ++i) {
            double d = 0.0;
            for (int k = 0; k < R_rt; ++k) {
                d += zrt[k] * static_cast<double>(b_rt[std::size_t(k) * H + i]);
            }
            out_rt[i] += sc * d;
        }
    };

    const std::string tag = "lora_moe_down H=" + std::to_string(H) + " I=" + std::to_string(I);

    // Case A: Split2Combine with F32TokenMajor shared + Nvfp4TokenMajor routed (Regime 2 A4)
    {
        dev_ysh.copy_from_host(y_sh_bits.data(), dev_ysh.bytes());
        dev_yrt.copy_from_host(y_rt_bits.data(), dev_yrt.bytes());
        Tensor t_sh(dev_ysh.span(), DType::BF16, {H, M});
        Tensor t_rt(dev_yrt.span(), DType::BF16, {H, M});
        Tensor t_out(dev_yout.span(), DType::BF16, {H, M});
        ops::LoraMoeIntermediates inter{};
        inter.shared_format       = ops::LoraMoeActivationFormat::F32TokenMajor;
        inter.shared_act          = dev_hsh_f32.data();
        inter.shared_beta         = static_cast<const float*>(dev_beta.data());
        inter.routed_format       = ops::LoraMoeActivationFormat::Nvfp4TokenMajor;
        inter.routed_act          = dev_hrt_codes.data();
        inter.routed_scales       = static_cast<const std::uint8_t*>(dev_hrt_scales.data());
        inter.route_ids           = static_cast<const std::int32_t*>(dev_rids.data());
        inter.route_coeffs        = static_cast<const float*>(dev_rcoeffs.data());
        inter.routed_down_divisor = kDownDiv;
        inter.intermediate_dim    = I;
        inter.top_k               = K;
        ops::lora_moe_down_combine(&t_sh, &t_rt, &t_out, ops::LoraMoeOutputMode::Split2Combine,
                                   inter, Layer, d_sl, d_bd, T, nullptr, 0, exec);
        cuda_synchronize();
        const auto got_f = from_device_bf16(dev_yout.data(), y_sh_bits.size());
        for (int col = 0; col < M; ++col) {
            std::vector<double> esh, ert;
            eval_expected(col, false, true, false, esh, ert);
            std::vector<double> exp(H);
            for (int i = 0; i < H; ++i) exp[i] = esh[i] + ert[i];
            std::vector<double> got_col(got_f.begin() + std::size_t(col) * H,
                                        got_f.begin() + std::size_t(col + 1) * H);
            failures += verify_pointwise(tag + " Split2Combine Nvfp4TokenMajor", got_col, exp,
                                         PointwiseCriterion{2.5e-2, 1.0e-2});
        }
    }

    // Case B: Split3Patch with Bf16Split2 shared + Nvfp4Packed routed (Regime 3 A4) + bit-exact Stock
    {
        dev_ysh.copy_from_host(y_sh_bits.data(), dev_ysh.bytes());
        dev_yrt.copy_from_host(y_rt_bits.data(), dev_yrt.bytes());
        Tensor t_sh(dev_ysh.span(), DType::BF16, {H, M});
        Tensor t_rt(dev_yrt.span(), DType::BF16, {H, M});
        ops::LoraMoeIntermediates inter{};
        inter.shared_format       = ops::LoraMoeActivationFormat::Bf16Split2;
        inter.shared_act          = dev_hsh_s2.data();
        inter.shared_beta         = static_cast<const float*>(dev_beta.data());
        inter.routed_format       = ops::LoraMoeActivationFormat::Nvfp4Packed;
        inter.routed_act          = dev_hrt_codes.data();
        inter.routed_scales       = static_cast<const std::uint8_t*>(dev_hrt_scales.data());
        inter.route_ids           = static_cast<const std::int32_t*>(dev_rids.data());
        inter.route_coeffs        = static_cast<const float*>(dev_rcoeffs.data());
        inter.packed_inverse      = static_cast<const std::int32_t*>(dev_pinv.data());
        inter.routed_down_divisor = kDownDiv;
        inter.intermediate_dim    = I;
        inter.top_k               = K;
        ops::lora_moe_down_combine(&t_sh, &t_rt, nullptr, ops::LoraMoeOutputMode::Split3Patch,
                                   inter, Layer, d_sl, d_bd, T, nullptr, 0, exec);
        cuda_synchronize();
        const auto got_sh_bits = from_device<std::uint16_t>(dev_ysh.data(), y_sh_bits.size());
        const auto got_rt_bits = from_device<std::uint16_t>(dev_yrt.data(), y_rt_bits.size());
        const auto got_sh_f    = from_device_bf16(dev_ysh.data(), y_sh_bits.size());
        const auto got_rt_f    = from_device_bf16(dev_yrt.data(), y_rt_bits.size());
        for (int col = 0; col < M; ++col) {
            const int row          = col / T;
            const std::size_t yoff = std::size_t(col) * H;
            if (row == 0 || row == 3) {
                std::vector<std::uint16_t> gs(got_sh_bits.begin() + yoff, got_sh_bits.begin() + yoff + H);
                std::vector<std::uint16_t> es(y_sh_bits.begin() + yoff, y_sh_bits.begin() + yoff + H);
                std::vector<std::uint16_t> gr(got_rt_bits.begin() + yoff, got_rt_bits.begin() + yoff + H);
                std::vector<std::uint16_t> er(y_rt_bits.begin() + yoff, y_rt_bits.begin() + yoff + H);
                failures += verify_exact((tag + " Split3Patch sh bit-exact").c_str(), gs, es);
                failures += verify_exact((tag + " Split3Patch rt bit-exact").c_str(), gr, er);
            } else {
                std::vector<double> esh, ert;
                eval_expected(col, true, true, true, esh, ert);
                std::vector<double> gsh(got_sh_f.begin() + yoff, got_sh_f.begin() + yoff + H);
                std::vector<double> grt(got_rt_f.begin() + yoff, got_rt_f.begin() + yoff + H);
                failures += verify_pointwise(tag + " Split3Patch sh", gsh, esh,
                                             PointwiseCriterion{2.0e-2, 1.0e-2});
                failures += verify_pointwise(tag + " Split3Patch rt", grt, ert,
                                             PointwiseCriterion{2.0e-2, 1.0e-2});
            }
        }
    }

    // Case C: InPlaceAdd with F32Packed routed + F32TokenMajor shared on slot 1 (no row_norm_scale)
    {
        std::vector<ops::RowOverlayBinding> b_in(B);
        b_in[0] = {};
        b_in[1] = {-1, 0.0F, 1, 0.85F, -1, 0.0F, 0, 0};
        b_in[2] = {-1, 0.0F, 1, 0.55F, -1, 0.0F, 0, 0};
        b_in[3] = {-1, 0.0F, 1, 0.0F, -1, 0.0F, 0, 0};
        bindings = b_in;
        dev_bindings.copy_from_host(b_in.data(), dev_bindings.bytes());
        dev_yout.copy_from_host(y_sh_bits.data(), dev_yout.bytes());
        Tensor t_out(dev_yout.span(), DType::BF16, {H, M});
        ops::LoraMoeIntermediates inter{};
        inter.shared_format    = ops::LoraMoeActivationFormat::F32TokenMajor;
        inter.shared_act       = dev_hsh_f32.data();
        inter.shared_beta      = static_cast<const float*>(dev_beta.data());
        inter.routed_format    = ops::LoraMoeActivationFormat::F32Packed;
        inter.routed_act       = dev_hrt_f32.data();
        inter.route_ids        = static_cast<const std::int32_t*>(dev_rids.data());
        inter.route_coeffs     = static_cast<const float*>(dev_rcoeffs.data());
        inter.packed_inverse   = static_cast<const std::int32_t*>(dev_pinv.data());
        inter.intermediate_dim = I;
        inter.top_k            = K;
        ops::lora_moe_down_combine(nullptr, nullptr, &t_out, ops::LoraMoeOutputMode::InPlaceAdd,
                                   inter, Layer, d_sl, d_bd, T, nullptr, 0, exec);
        cuda_synchronize();
        const auto got_bits = from_device<std::uint16_t>(dev_yout.data(), y_sh_bits.size());
        const auto got_f    = from_device_bf16(dev_yout.data(), y_sh_bits.size());
        for (int col = 0; col < M; ++col) {
            const int row          = col / T;
            const std::size_t yoff = std::size_t(col) * H;
            if (row == 0 || row == 3) {
                std::vector<std::uint16_t> g(got_bits.begin() + yoff, got_bits.begin() + yoff + H);
                std::vector<std::uint16_t> e(y_sh_bits.begin() + yoff, y_sh_bits.begin() + yoff + H);
                failures += verify_exact((tag + " InPlaceAdd bit-exact").c_str(), g, e);
            } else {
                std::vector<double> esh, ert;
                eval_expected(col, false, false, true, esh, ert);
                std::vector<double> exp(H);
                for (int i = 0; i < H; ++i) {
                    exp[i] = esh[i] + (ert[i] - static_cast<double>(bf16_to_f32(y_rt_bits[yoff + i])));
                }
                std::vector<double> got_col(got_f.begin() + yoff, got_f.begin() + yoff + H);
                failures += verify_pointwise(tag + " InPlaceAdd F32Packed", got_col, exp,
                                             PointwiseCriterion{2.0e-2, 1.0e-2});
            }
        }
    }

    failures += dev_ash.verify_guards("m_ash") + dev_bsh.verify_guards("m_bsh") +
                dev_dsh.verify_guards("m_dsh") + dev_art.verify_guards("m_art") +
                dev_brt.verify_guards("m_brt") + dev_lut.verify_guards("m_lut") +
                dev_slots.verify_guards("m_slots") + dev_bindings.verify_guards("m_bindings") +
                dev_rids.verify_guards("m_rids") + dev_rcoeffs.verify_guards("m_rcoeffs") +
                dev_pinv.verify_guards("m_pinv") + dev_beta.verify_guards("m_beta") +
                dev_hsh_f32.verify_guards("m_hsh32") + dev_hsh_s2.verify_guards("m_hshs2") +
                dev_hrt_f32.verify_guards("m_hrt32") + dev_hrt_codes.verify_guards("m_hrtc") +
                dev_hrt_scales.verify_guards("m_hrts") + dev_ysh.verify_guards("m_ysh") +
                dev_yrt.verify_guards("m_yrt") + dev_yout.verify_guards("m_yout");
    return failures;
}

#endif // NINFER_ENABLE_QWEN4_EXP

int test_h6656_subspace_paths() {
    int failures    = 0;
    auto& env       = cuda_environment();
    const auto exec = env.default_execution;
    constexpr int H = 6656;
    constexpr int B = 4;
    constexpr int T = 2;
    constexpr int M = B * T;
    constexpr int Layer = 14;

    const auto q_r3 = make_orthonormal_q(H, 3, 1401);
    const auto q_r8 = make_orthonormal_q(H, 8, 1402);
    std::vector<float> d_scale(H);
    fill_uniform(d_scale, 1403, 0.96F, 1.04F);

    GuardedDeviceBuffer dev_q3(q_r3.size() * sizeof(float));
    GuardedDeviceBuffer dev_q8(q_r8.size() * sizeof(float));
    GuardedDeviceBuffer dev_d(d_scale.size() * sizeof(float));
    dev_q3.copy_from_host(q_r3.data(), dev_q3.bytes());
    dev_q8.copy_from_host(q_r8.data(), dev_q8.bytes());
    dev_d.copy_from_host(d_scale.data(), dev_d.bytes());

    std::vector<ops::SubspaceOverlayDeviceSlot> slots(ops::kMaxOverlaySlots);
    // Slot 0: :unbound shape (H=6656, rank=3, d_ptr=nullptr)
    slots[0].active      = 1;
    slots[0].hidden_size = H;
    slots[0].num_layers  = 52;
    slots[0].num_experts = 0;
    auto& s0             = slots[0].layers[Layer];
    s0.q_cols            = static_cast<const float*>(dev_q3.data());
    s0.rank              = 3;
    s0.has_attn          = 1;
    s0.has_shared        = 1;
    s0.has_routed        = 1;
    for (int k = 0; k < 3; ++k) {
        s0.w_attn[k]       = 1.05F - 0.17F * k;
        s0.w_shared_mlp[k] = 0.95F - 0.13F * k;
        s0.w_routed_mlp[k] = 0.85F - 0.11F * k;
    }

    // Slot 1: rank=3 with non-null d_ptr (row_norm_scale)
    slots[1].active      = 1;
    slots[1].hidden_size = H;
    slots[1].num_layers  = 52;
    auto& s1             = slots[1].layers[Layer];
    s1.q_cols            = static_cast<const float*>(dev_q3.data());
    s1.attn_row_norm_scale = static_cast<const float*>(dev_d.data());
    s1.shared_mlp_row_norm_scale = static_cast<const float*>(dev_d.data());
    s1.rank              = 3;
    s1.has_attn          = 1;
    s1.has_shared        = 1;
    s1.has_routed        = 1;
    for (int k = 0; k < 3; ++k) {
        s1.w_attn[k]       = 0.90F - 0.10F * k;
        s1.w_shared_mlp[k] = 1.15F - 0.20F * k;
        s1.w_routed_mlp[k] = 0.75F + 0.05F * k;
    }

    // Slot 2: rank=8 (5..16 L2-re-read path)
    slots[2].active      = 1;
    slots[2].hidden_size = H;
    slots[2].num_layers  = 52;
    auto& s2             = slots[2].layers[Layer];
    s2.q_cols            = static_cast<const float*>(dev_q8.data());
    s2.rank              = 8;
    s2.has_attn          = 1;
    s2.has_shared        = 1;
    for (int k = 0; k < 8; ++k) {
        s2.w_attn[k]       = 1.0F / (1.0F + 0.2F * k);
        s2.w_shared_mlp[k] = 0.9F / (1.0F + 0.15F * k);
    }

    GuardedDeviceBuffer dev_slots(slots.size() * sizeof(ops::SubspaceOverlayDeviceSlot));
    dev_slots.copy_from_host(slots.data(), dev_slots.bytes());

    std::array<ops::RowOverlayBinding, B> bindings{};
    bindings[0] = {.subspace_slot = -1, .subspace_scale = 0.0F};
    bindings[1] = {.subspace_slot = 0, .subspace_scale = 1.0F};
    bindings[2] = {.subspace_slot = 1, .subspace_scale = 0.65F};
    bindings[3] = {.subspace_slot = 0, .subspace_scale = 0.0F};
    GuardedDeviceBuffer dev_bindings(bindings.size() * sizeof(ops::RowOverlayBinding));
    dev_bindings.copy_from_host(bindings.data(), dev_bindings.bytes());

    const auto* d_sl = static_cast<const ops::SubspaceOverlayDeviceSlot*>(dev_slots.data());
    const auto* d_bd = static_cast<const ops::RowOverlayBinding*>(dev_bindings.data());

    std::vector<float> y_host(std::size_t(H) * M);
    fill_uniform(y_host, 1410, -4.0F, 4.0F);
    round_to_bf16(y_host);
    const auto y_bits = encode_bf16(y_host);
    GuardedDeviceBuffer dev_y(y_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer dev_acc(y_bits.size() * sizeof(std::uint16_t));
    Tensor t_y(dev_y.span(), DType::BF16, {H, M});
    Tensor t_acc(dev_acc.span(), DType::BF16, {H, M});

    // 1. Dense [T=2, B=4] AttnOut (rank=3 d_ptr=nullptr + rank=3 d_ptr!=nullptr + stock/scale=0)
    dev_y.copy_from_host(y_bits.data(), dev_y.bytes());
    ops::subspace_project(t_y, nullptr, ops::SubspaceTarget::AttnOut, Layer, d_sl, d_bd, T,
                          nullptr, exec);
    cuda_synchronize();
    {
        const auto got_bits = from_device<std::uint16_t>(dev_y.data(), y_bits.size());
        const auto got_f32  = from_device_bf16(dev_y.data(), y_bits.size());
        for (int col = 0; col < M; ++col) {
            const int row         = col / T;
            const std::size_t off = std::size_t(col) * H;
            if (row == 0 || row == 3) {
                std::vector<std::uint16_t> g(got_bits.begin() + off, got_bits.begin() + off + H);
                std::vector<std::uint16_t> e(y_bits.begin() + off, y_bits.begin() + off + H);
                failures += verify_exact("h6656 AttnOut stock/scale0 bit-exact", g, e);
            } else {
                const int slot_id = bindings[row].subspace_slot;
                const auto& ld    = slots[slot_id].layers[Layer];
                const float* d    = (slot_id == 1) ? d_scale.data() : nullptr;
                const auto exp    = project_column_fp64(y_host.data() + off, H, 3, q_r3.data(),
                                                        ld.w_attn, d, bindings[row].subspace_scale);
                std::vector<double> got_col(got_f32.begin() + off, got_f32.begin() + off + H);
                failures += verify_pointwise("h6656 AttnOut active", got_col, exp,
                                             bf16_subspace_criterion());
            }
        }
    }

    // 2. Ragged token_to_row SharedMlp in-place + RoutedMlp accumulate
    const std::vector<std::int32_t> tok2row{0, 1, 2, 1, 3, 2, 0, 1};
    GuardedDeviceBuffer dev_t2r(tok2row.size() * sizeof(std::int32_t));
    dev_t2r.copy_from_host(tok2row.data(), dev_t2r.bytes());
    const auto* d_tr = static_cast<const std::int32_t*>(dev_t2r.data());

    std::vector<float> acc_host(std::size_t(H) * M);
    fill_uniform(acc_host, 1411, -3.0F, 3.0F);
    round_to_bf16(acc_host);
    const auto acc_bits = encode_bf16(acc_host);

    dev_acc.copy_from_host(acc_bits.data(), dev_acc.bytes());
    dev_y.copy_from_host(y_bits.data(), dev_y.bytes());
    ops::subspace_project(t_acc, nullptr, ops::SubspaceTarget::SharedMlp, Layer, d_sl, d_bd, 0,
                          d_tr, exec);
    ops::subspace_project(t_y, &t_acc, ops::SubspaceTarget::RoutedMlp, Layer, d_sl, d_bd, 0, d_tr,
                          exec);
    cuda_synchronize();
    {
        const auto got_f32 = from_device_bf16(dev_acc.data(), acc_bits.size());
        for (int col = 0; col < M; ++col) {
            const int row         = tok2row[col];
            const std::size_t off = std::size_t(col) * H;
            std::vector<double> exp(H, 0.0);
            if (row == 0 || row == 3) {
                for (int i = 0; i < H; ++i)
                    exp[i] = static_cast<double>(acc_host[off + i]) + static_cast<double>(y_host[off + i]);
            } else {
                const int slot_id = bindings[row].subspace_slot;
                const auto& ld    = slots[slot_id].layers[Layer];
                const float* d    = (slot_id == 1) ? d_scale.data() : nullptr;
                const auto es     = project_column_fp64(acc_host.data() + off, H, 3, q_r3.data(),
                                                        ld.w_shared_mlp, d,
                                                        bindings[row].subspace_scale);
                const auto er     = project_column_fp64(y_host.data() + off, H, 3, q_r3.data(),
                                                        ld.w_routed_mlp, nullptr,
                                                        bindings[row].subspace_scale);
                for (int i = 0; i < H; ++i) exp[i] = es[i] + er[i];
            }
            std::vector<double> got_col(got_f32.begin() + off, got_f32.begin() + off + H);
            failures += verify_pointwise("h6656 ragged Shared+Routed", got_col, exp,
                                         PointwiseCriterion{2.5e-2, 1.0e-2});
        }
    }

    // 3. Fixed-rank paths (rank=1, 2, 4) and rank=8 (5..16 L2-re-read path) at H=6656
    for (int rank : {1, 2, 4, 8}) {
        auto sl_copy             = slots;
        auto& ld                 = sl_copy[2].layers[Layer];
        ld.rank                  = rank;
        ld.q_cols                = static_cast<const float*>(dev_q8.data());
        ld.has_attn              = 1;
        for (int k = 0; k < rank; ++k) ld.w_attn[k] = 1.0F / (1.0F + 0.2F * k);
        dev_slots.copy_from_host(sl_copy.data(), dev_slots.bytes());

        std::array<ops::RowOverlayBinding, B> bd_r{};
        bd_r[0] = {.subspace_slot = 2, .subspace_scale = 1.0F};
        bd_r[1] = {.subspace_slot = 2, .subspace_scale = 0.75F};
        bd_r[2] = {.subspace_slot = -1, .subspace_scale = 0.0F};
        bd_r[3] = {.subspace_slot = 2, .subspace_scale = 0.0F};
        dev_bindings.copy_from_host(bd_r.data(), dev_bindings.bytes());
        dev_y.copy_from_host(y_bits.data(), dev_y.bytes());

        ops::subspace_project(t_y, nullptr, ops::SubspaceTarget::AttnOut, Layer, d_sl, d_bd, T,
                              nullptr, exec);
        cuda_synchronize();
        const auto got_bits = from_device<std::uint16_t>(dev_y.data(), y_bits.size());
        const auto got_f32  = from_device_bf16(dev_y.data(), y_bits.size());
        for (int col = 0; col < M; ++col) {
            const int row         = col / T;
            const std::size_t off = std::size_t(col) * H;
            const std::string lbl = "h6656 rank=" + std::to_string(rank);
            if (row == 2 || row == 3) {
                std::vector<std::uint16_t> g(got_bits.begin() + off, got_bits.begin() + off + H);
                std::vector<std::uint16_t> e(y_bits.begin() + off, y_bits.begin() + off + H);
                failures += verify_exact((lbl + " exact").c_str(), g, e);
            } else {
                const auto exp = project_column_fp64(y_host.data() + off, H, rank, q_r8.data(),
                                                     ld.w_attn, nullptr, bd_r[row].subspace_scale);
                std::vector<double> got_col(got_f32.begin() + off, got_f32.begin() + off + H);
                failures += verify_pointwise(lbl, got_col, exp, bf16_subspace_criterion());
            }
        }
    }

    failures += dev_q3.verify_guards("h6656_q3") + dev_q8.verify_guards("h6656_q8") +
                dev_d.verify_guards("h6656_d") + dev_slots.verify_guards("h6656_slots") +
                dev_bindings.verify_guards("h6656_bindings") + dev_t2r.verify_guards("h6656_t2r") +
                dev_y.verify_guards("h6656_y") + dev_acc.verify_guards("h6656_acc");
    return failures;
}

int test_h6656_fused_post_residual_subspace() {
    int failures    = 0;
    auto& env       = cuda_environment();
    const auto exec = env.default_execution;
    constexpr int H = 6656;
    constexpr int Layer = 14;

    const auto q_r3 = make_orthonormal_q(H, 3, 1501);
    std::vector<float> d_scale(H);
    fill_uniform(d_scale, 1502, 0.96F, 1.04F);
    GuardedDeviceBuffer dev_q3(q_r3.size() * sizeof(float));
    GuardedDeviceBuffer dev_d(d_scale.size() * sizeof(float));
    dev_q3.copy_from_host(q_r3.data(), dev_q3.bytes());
    dev_d.copy_from_host(d_scale.data(), dev_d.bytes());

    std::vector<ops::SubspaceOverlayDeviceSlot> slots(ops::kMaxOverlaySlots);
    slots[0].active      = 1;
    slots[0].hidden_size = H;
    slots[0].num_layers  = 52;
    auto& s0             = slots[0].layers[Layer];
    s0.q_cols            = static_cast<const float*>(dev_q3.data());
    s0.rank              = 3;
    s0.has_attn          = 1;
    s0.has_shared        = 1;
    for (int k = 0; k < 3; ++k) {
        s0.w_attn[k]       = 1.05F - 0.17F * k;
        s0.w_shared_mlp[k] = 0.95F - 0.13F * k;
    }
    slots[1] = slots[0];
    slots[1].layers[Layer].attn_row_norm_scale = static_cast<const float*>(dev_d.data());
    slots[1].layers[Layer].shared_mlp_row_norm_scale = static_cast<const float*>(dev_d.data());
    GuardedDeviceBuffer dev_slots(slots.size() * sizeof(ops::SubspaceOverlayDeviceSlot));
    dev_slots.copy_from_host(slots.data(), dev_slots.bytes());

    std::vector<float> pw(H), nw(H);
    fill_uniform(pw, 1503, 0.8F, 1.2F);
    fill_uniform(nw, 1504, 0.8F, 1.2F);
    round_to_bf16(pw);
    round_to_bf16(nw);
    const auto pw_bits = encode_bf16(pw);
    const auto nw_bits = encode_bf16(nw);
    GuardedDeviceBuffer dev_pw(pw_bits.size() * 2), dev_nw(nw_bits.size() * 2);
    dev_pw.copy_from_host(pw_bits.data(), dev_pw.bytes());
    dev_nw.copy_from_host(nw_bits.data(), dev_nw.bytes());
    Tensor t_pw(dev_pw.span(), DType::BF16, {H});
    Tensor t_nw(dev_nw.span(), DType::BF16, {H});

    // Chunk invariance check: col 0 at T=1 vs T=8 vs T=257 must be bit-exact.
    constexpr int maxT = 257;
    std::vector<float> res_h(std::size_t(H) * maxT), br_h(std::size_t(H) * maxT);
    fill_uniform(res_h, 1505, -2.0F, 2.0F);
    fill_uniform(br_h, 1506, -2.0F, 2.0F);
    round_to_bf16(res_h);
    round_to_bf16(br_h);
    const auto res_bits = encode_bf16(res_h);
    const auto br_bits  = encode_bf16(br_h);
    GuardedDeviceBuffer dev_res(res_bits.size() * 2), dev_br(br_bits.size() * 2),
        dev_norm(res_bits.size() * 2);
    GuardedDeviceBuffer dev_res_ref(res_bits.size() * 2), dev_br_ref(br_bits.size() * 2),
        dev_norm_ref(res_bits.size() * 2);
    std::array<ops::RowOverlayBinding, 4> bd{};
    bd[0] = {.subspace_slot = 0, .subspace_scale = 1.0F};
    bd[1] = {.subspace_slot = 1, .subspace_scale = 0.65F};
    bd[2] = {.subspace_slot = -1, .subspace_scale = 0.0F};
    bd[3] = {.subspace_slot = 0, .subspace_scale = 0.0F};
    GuardedDeviceBuffer dev_bd(bd.size() * sizeof(ops::RowOverlayBinding));
    dev_bd.copy_from_host(bd.data(), dev_bd.bytes());

    // Independent FP64 oracle for post_rmsnorm(subspace_project(branch)) + residual -> next_rmsnorm,
    // preserving all three public BF16 semantic boundaries.
    const auto fused_post_oracle = [&](const float* res_col, const float* br_col, int row,
                                       ops::SubspaceTarget tgt, bool post_off, bool next_off,
                                       std::vector<double>& exp_res,
                                       std::vector<double>& exp_norm) {
        const auto& b = bd[row];
        std::vector<double> proj(H);
        if (b.subspace_slot >= 0 && b.subspace_scale != 0.0F) {
            const auto& ld = slots[b.subspace_slot].layers[Layer];
            const float* w = (tgt == ops::SubspaceTarget::AttnOut) ? ld.w_attn : ld.w_shared_mlp;
            const float* d_dev = (tgt == ops::SubspaceTarget::AttnOut)
                                     ? ld.attn_row_norm_scale
                                     : ld.shared_mlp_row_norm_scale;
            const float* d = d_dev ? d_scale.data() : nullptr;
            const auto p   = project_column_fp64(br_col, H, ld.rank, q_r3.data(), w, d,
                                                 b.subspace_scale);
            for (int i = 0; i < H; ++i) proj[i] = bf16_to_f32(f32_to_bf16(static_cast<float>(p[i])));
        } else {
            for (int i = 0; i < H; ++i) proj[i] = static_cast<double>(br_col[i]);
        }
        double s1 = 0.0;
        for (int i = 0; i < H; ++i) s1 += proj[i] * proj[i];
        const double inv1 = 1.0 / std::sqrt(s1 / double(H) + 1e-5);
        std::vector<double> rnew(H);
        double s2 = 0.0;
        for (int i = 0; i < H; ++i) {
            const double g1 = post_off ? (double(pw[i]) + 1.0) : double(pw[i]);
            const double n1 = bf16_to_f32(f32_to_bf16(static_cast<float>(proj[i] * inv1 * g1)));
            const double rn = bf16_to_f32(f32_to_bf16(static_cast<float>(double(res_col[i]) + n1)));
            rnew[i]         = rn;
            exp_res[i]      = rn;
            s2 += rn * rn;
        }
        const double inv2 = 1.0 / std::sqrt(s2 / double(H) + 1e-5);
        for (int i = 0; i < H; ++i) {
            const double g2 = next_off ? (double(nw[i]) + 1.0) : double(nw[i]);
            exp_norm[i]     = bf16_to_f32(f32_to_bf16(static_cast<float>(rnew[i] * inv2 * g2)));
        }
    };

    const auto* d_sl = static_cast<const ops::SubspaceOverlayDeviceSlot*>(dev_slots.data());
    const auto* d_bd = static_cast<const ops::RowOverlayBinding*>(dev_bd.data());
    std::vector<std::uint16_t> col0_res, col0_norm;
    for (int t : {1, 8, 257}) {
        const std::size_t elems = std::size_t(H) * t;
        dev_res.copy_from_host(res_bits.data(), elems * 2);
        dev_br.copy_from_host(br_bits.data(), elems * 2);
        Tensor tr(dev_res.span(), DType::BF16, {H, t});
        Tensor tb(dev_br.span(), DType::BF16, {H, t});
        Tensor tn(dev_norm.span(), DType::BF16, {H, t});
#if NINFER_BACKEND_CUDA
        dev_res_ref.copy_from_host(res_bits.data(), elems * 2);
        dev_br_ref.copy_from_host(br_bits.data(), elems * 2);
        Tensor trr(dev_res_ref.span(), DType::BF16, {H, t});
        Tensor tbr(dev_br_ref.span(), DType::BF16, {H, t});
        Tensor tnr(dev_norm_ref.span(), DType::BF16, {H, t});
        ops::subspace_project(tbr, nullptr, ops::SubspaceTarget::AttnOut, Layer, d_sl, d_bd, t,
                              nullptr, exec);
        ops::post_rmsnorm_residual_add_rmsnorm(trr, tbr, t_pw, 1e-5F, true, t_nw, 1e-5F, true, trr,
                                               tnr, exec);
#endif
        ops::post_rmsnorm_residual_add_rmsnorm_subspace(
            tr, tb, t_pw, 1e-5F, true, t_nw, 1e-5F, true, tr, tn, ops::SubspaceTarget::AttnOut,
            Layer, d_sl, d_bd, t, nullptr, exec);
        cuda_synchronize();
        const auto br_after = from_device<std::uint16_t>(dev_br.data(), elems);
        std::vector<std::uint16_t> br_exp(br_bits.begin(), br_bits.begin() + elems);
        failures += verify_exact("fused_post branch immutable", br_after, br_exp);
        const auto rf   = from_device<std::uint16_t>(dev_res.data(), elems);
        const auto nf   = from_device<std::uint16_t>(dev_norm.data(), elems);
        const auto rf_f = from_device_bf16(dev_res.data(), elems);
        const auto nf_f = from_device_bf16(dev_norm.data(), elems);
        std::vector<double> rfg_d(rf_f.begin(), rf_f.end()), nfg_d(nf_f.begin(), nf_f.end());
#if NINFER_BACKEND_CUDA
        const auto rrf = from_device_bf16(dev_res_ref.data(), elems);
        const auto nrf = from_device_bf16(dev_norm_ref.data(), elems);
        std::vector<double> rref_d(rrf.begin(), rrf.end()), nref_d(nrf.begin(), nrf.end());
        failures += verify_pointwise("fused_post res equiv", rfg_d, rref_d, bf16_subspace_criterion());
        failures += verify_pointwise("fused_post norm equiv", nfg_d, nref_d, bf16_subspace_criterion());
#else
        std::vector<double> rref_d(elems), nref_d(elems), col_r(H), col_n(H);
        for (int col = 0; col < t; ++col) {
            const std::size_t off = std::size_t(col) * H;
            fused_post_oracle(res_h.data() + off, br_h.data() + off, col / t,
                              ops::SubspaceTarget::AttnOut, true, true, col_r, col_n);
            std::copy(col_r.begin(), col_r.end(), rref_d.begin() + off);
            std::copy(col_n.begin(), col_n.end(), nref_d.begin() + off);
        }
        failures += verify_pointwise("fused_post res fp64 oracle", rfg_d, rref_d, bf16_subspace_criterion());
        failures += verify_pointwise("fused_post norm fp64 oracle", nfg_d, nref_d, bf16_subspace_criterion());
#endif
        std::vector<std::uint16_t> c0r(rf.begin(), rf.begin() + H);
        std::vector<std::uint16_t> c0n(nf.begin(), nf.begin() + H);
        if (col0_res.empty()) {
            col0_res  = std::move(c0r);
            col0_norm = std::move(c0n);
        } else {
            failures += verify_exact("fused_post col0 res invariance", c0r, col0_res);
            failures += verify_exact("fused_post col0 norm invariance", c0n, col0_norm);
        }
    }

    // Ragged batch (slot 0, slot 1 w/ d_ptr, stock -1, scale=0) + SharedMlp NextOff=false
    const std::vector<std::int32_t> tok2row{0, 1, 2, 3, 1, 0, 2, 1};
    GuardedDeviceBuffer dev_t2r(tok2row.size() * 4);
    dev_t2r.copy_from_host(tok2row.data(), dev_t2r.bytes());
    const auto* d_tr = static_cast<const std::int32_t*>(dev_t2r.data());
    {
        constexpr int M = 8;
        const std::size_t elems = std::size_t(H) * M;
        dev_res.copy_from_host(res_bits.data(), elems * 2);
        dev_br.copy_from_host(br_bits.data(), elems * 2);
        Tensor tr(dev_res.span(), DType::BF16, {H, M}), tb(dev_br.span(), DType::BF16, {H, M}),
            tn(dev_norm.span(), DType::BF16, {H, M});
#if NINFER_BACKEND_CUDA
        dev_res_ref.copy_from_host(res_bits.data(), elems * 2);
        dev_br_ref.copy_from_host(br_bits.data(), elems * 2);
        Tensor trr(dev_res_ref.span(), DType::BF16, {H, M}),
            tbr(dev_br_ref.span(), DType::BF16, {H, M}),
            tnr(dev_norm_ref.span(), DType::BF16, {H, M});
        ops::subspace_project(tbr, nullptr, ops::SubspaceTarget::SharedMlp, Layer, d_sl, d_bd, 0,
                              d_tr, exec);
        ops::post_rmsnorm_residual_add_rmsnorm(trr, tbr, t_pw, 1e-5F, true, t_nw, 1e-5F, false, trr,
                                               tnr, exec);
#endif
        ops::post_rmsnorm_residual_add_rmsnorm_subspace(
            tr, tb, t_pw, 1e-5F, true, t_nw, 1e-5F, false, tr, tn, ops::SubspaceTarget::SharedMlp,
            Layer, d_sl, d_bd, 0, d_tr, exec);
        cuda_synchronize();
        const auto rf = from_device_bf16(dev_res.data(), elems);
        const auto nf = from_device_bf16(dev_norm.data(), elems);
#if NINFER_BACKEND_CUDA
        const auto rrf = from_device_bf16(dev_res_ref.data(), elems);
        const auto nrf = from_device_bf16(dev_norm_ref.data(), elems);
        failures += verify_pointwise("fused_post ragged res",
                                     std::vector<double>(rf.begin(), rf.end()),
                                     std::vector<double>(rrf.begin(), rrf.end()),
                                     bf16_subspace_criterion());
        failures += verify_pointwise("fused_post ragged norm",
                                     std::vector<double>(nf.begin(), nf.end()),
                                     std::vector<double>(nrf.begin(), nrf.end()),
                                     bf16_subspace_criterion());
#else
        std::vector<double> rref_d(elems), nref_d(elems), col_r(H), col_n(H);
        for (int col = 0; col < M; ++col) {
            const std::size_t off = std::size_t(col) * H;
            fused_post_oracle(res_h.data() + off, br_h.data() + off, tok2row[col],
                              ops::SubspaceTarget::SharedMlp, true, false, col_r, col_n);
            std::copy(col_r.begin(), col_r.end(), rref_d.begin() + off);
            std::copy(col_n.begin(), col_n.end(), nref_d.begin() + off);
        }
        failures += verify_pointwise("fused_post ragged res fp64 oracle",
                                     std::vector<double>(rf.begin(), rf.end()), rref_d,
                                     bf16_subspace_criterion());
        failures += verify_pointwise("fused_post ragged norm fp64 oracle",
                                     std::vector<double>(nf.begin(), nf.end()), nref_d,
                                     bf16_subspace_criterion());
#endif
    }
    failures += dev_q3.verify_guards("fp_q3") + dev_d.verify_guards("fp_d") +
                dev_slots.verify_guards("fp_slots") + dev_pw.verify_guards("fp_pw") +
                dev_nw.verify_guards("fp_nw") + dev_res.verify_guards("fp_res") +
                dev_br.verify_guards("fp_br") + dev_norm.verify_guards("fp_norm") +
                dev_bd.verify_guards("fp_bd") + dev_t2r.verify_guards("fp_t2r");
    return failures;
}

} // namespace

int main() {
    int failures = test_mixed_batch_dense_and_ragged();
    failures += test_h6656_subspace_paths();
    failures += test_h6656_fused_post_residual_subspace();
#if NINFER_ENABLE_QWEN4_EXP
    failures += test_lora_residual_add_for_hidden(2048); // fast register-cached path
    failures += test_lora_residual_add_for_hidden(256);  // general H % 8 == 0 path
    failures += test_lora_attn_out_projection(4096, 2048); // QSA AttnOut fast path + MPOA
    failures += test_lora_attn_out_projection(128, 64);    // rectangular general path + MPOA
    failures += test_lora_gdn_attn_out(128, 32, 2048);     // Qwen4 GDN quarter-warp fast path
    failures += test_lora_gdn_attn_out(32, 4, 64);         // GDN general path
    failures += test_lora_moe_down_combine(2048, 512, 256, 8); // Qwen4 MoE fast path (all formats)
    failures += test_lora_moe_down_combine(128, 64, 16, 4);    // MoE general path
#endif
    if (failures != 0) {
        std::cerr << "ninfer_subspace_overlay_test FAILED (" << failures << " failures)\n";
        return 1;
    }
    std::cout << "ninfer_subspace_overlay_test PASSED\n";
    return 0;
}
