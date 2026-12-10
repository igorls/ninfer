#include "core/buffer.h"
#include "ninfer/ops/moe.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::test::moe_block_scaled {
namespace {
// Routed-expert geometry <hidden, intermediate, experts, top_k>; the shared expert uses the same
// hidden/intermediate extents. 2560 is the established regression guard; 2048 is Qwen4-35B-A3B.
struct Geometry {
    int hidden, intermediate, experts, top_k;
};
constexpr Geometry kGeometries[]{{2560, 640, 512, 10}, {2048, 512, 256, 8}};

std::string geometry_name(const Geometry& g) {
    return "h" + std::to_string(g.hidden) + "_i" + std::to_string(g.intermediate) + "_e" +
           std::to_string(g.experts) + "_k" + std::to_string(g.top_k);
}

// Spread: (t*13 + j*31) mod E, near-uniform per-expert load. HotMix: the first top_k/2 slots of
// every token come from a hot pool of top_k experts (about tokens/2 rows each) and the remaining
// slots are spread over the other experts, so one launch mixes heavily and lightly loaded groups.
// Graph replay 1 of either pattern routes every token to experts 0..top_k-1 (maximal skew).
enum class Routing { Spread, HotMix };

// Two activation quantizations with a nonlinear product between them. The FP64 oracle
// retains the original BF16 input and decoded weights; no private quantization is imitated.
constexpr ReductionCriterion kA4{0.25, 1e-7, 0.35};
constexpr ReductionCriterion kA8{0.08, 1e-7, 0.12};
constexpr ReductionCriterion kA16{0.012, 1e-6, 0.008};
// Same BF16/FP32 routing budget as the integer MoE suite; probabilities have unit scale.
constexpr ReductionCriterion kRoute{3e-5, 5e-6, 0};

ops::MoeProfile make_profile(const Geometry& g, bool fp8, bool a16_only = false,
                             QType shared_qtype = QType::BF16) {
    const int H = g.hidden, I = g.intermediate;
    const auto type   = fp8 ? QType::FP8_E4M3FN_BLOCK128X128_BF16 : QType::NVFP4;
    const auto layout = fp8 ? QuantLayout::BlockScaleM128K128 : QuantLayout::BlockScaleK16M128x4;
    const auto policy = fp8 ? ops::LinearPolicy::AllowA8
                            : (a16_only ? ops::LinearPolicy::A16Only : ops::LinearPolicy::AllowA4);
    const auto shared_layout =
        shared_qtype == QType::FP8_E4M3FN_ROW_BF16   ? QuantLayout::RowScale
        : shared_qtype == QType::FP8_E4M3FN_ROW_FP32 ? QuantLayout::RowScaleFp32
                                                     : QuantLayout::Contiguous;
    return {{{H, I, type, type, layout, layout, policy, policy}, g.experts, g.top_k},
            {H, I, shared_qtype, shared_qtype, shared_layout, shared_layout}};
}

Weight dense(const DeviceBuffer& buffer, int rows, int columns) {
    Weight w;
    w.device  = buffer.device();
    w.payload = w.qdata = buffer.data();
    w.payload_bytes     = buffer.size();
    w.qtype             = QType::BF16;
    w.layout            = QuantLayout::Contiguous;
    w.ndim              = 2;
    w.n = w.shape[0] = w.padded_shape[0] = rows;
    w.k = w.shape[1] = w.padded_shape[1] = columns;
    return w;
}

Weight fp8_row_weight(const DeviceBuffer& buffer, int rows, int columns, QType qtype) {
    const bool fp32_scale          = qtype == QType::FP8_E4M3FN_ROW_FP32;
    const std::uint64_t code_bytes = static_cast<std::uint64_t>(rows) * columns;
    const std::uint64_t scale_off  = (code_bytes + 255) & ~std::uint64_t(255);
    const std::uint64_t word       = fp32_scale ? 4 : 2;
    const std::uint64_t scale_bytes = static_cast<std::uint64_t>(rows) * word;
    Weight w;
    w.device            = buffer.device();
    w.payload           = buffer.data();
    w.payload_bytes     = buffer.size();
    w.qdata             = buffer.data();
    w.scales            = static_cast<const std::byte*>(buffer.data()) + scale_off;
    w.qtype             = qtype;
    w.layout            = fp32_scale ? QuantLayout::RowScaleFp32 : QuantLayout::RowScale;
    w.scale_dtype       = fp32_scale ? DType::FP32 : DType::BF16;
    w.group_size        = static_cast<std::uint32_t>(columns);
    w.group             = columns;
    w.ndim              = 2;
    w.n = w.shape[0] = w.padded_shape[0] = rows;
    w.k = w.shape[1] = w.padded_shape[1] = columns;
    w.scale_ne[0] = rows;
    w.scale_ne[1] = w.scale_ne[2] = w.scale_ne[3] = 1;
    w.scale_nb[0]                                 = static_cast<std::int64_t>(word);
    w.scale_nb[1] = w.scale_nb[2] = w.scale_nb[3] = static_cast<std::int64_t>(scale_bytes);
    return w;
}

std::pair<DeviceBuffer, std::vector<float>> make_fp8_row_shared(int rows, int cols, unsigned seed,
                                                                float scale_base, QType qtype) {
    const bool fp32_scale          = qtype == QType::FP8_E4M3FN_ROW_FP32;
    const std::size_t code_bytes   = static_cast<std::size_t>(rows) * cols;
    const std::size_t scale_off    = (code_bytes + 255) & ~std::size_t(255);
    const std::size_t word         = fp32_scale ? 4 : 2;
    const std::size_t total_bytes  = scale_off + static_cast<std::size_t>(rows) * word;
    std::vector<std::uint8_t> payload(total_bytes, 0);
    std::vector<float> decoded(code_bytes);
    parallel_elements(code_bytes, [&](std::size_t b) {
        unsigned code = quantized_weight::detail::mix64(b + seed) & 255u;
        if ((code & 127u) == 127u) --code;
        payload[b] = static_cast<std::uint8_t>(code);
    });
    std::vector<float> row_scales(rows);
    for (int r = 0; r < rows; ++r) {
        const float raw = scale_base * (1.0F + float((r * 5 + seed) % 13) * 0.125F);
        if (fp32_scale) {
            row_scales[r] = raw;
            std::memcpy(payload.data() + scale_off + std::size_t(r) * 4, &raw, 4);
        } else {
            const std::uint16_t bits = f32_to_bf16(raw);
            row_scales[r]            = quantized_weight::detail::bf16_to_f32(bits);
            quantized_weight::detail::store_u16_le(payload, scale_off + std::size_t(r) * 2, bits);
        }
    }
    parallel_rows(rows, code_bytes, [&](int first, int last) {
        for (int r = first; r < last; ++r) {
            const float sc = row_scales[r];
            for (int c = 0; c < cols; ++c) {
                const std::size_t idx = std::size_t(r) * cols + c;
                decoded[idx]          = quantized_weight::detail::decode_e4m3fn(payload[idx]) * sc;
            }
        }
    });
    DeviceBuffer buf(cuda_environment().context.device(), payload.size());
    buf.copy_from_host(payload.data(), payload.size());
    return {std::move(buf), std::move(decoded)};
}

struct Matrix {
    int n, k, experts;
    bool fp8;
    std::size_t code_bytes, scale_bytes;
    std::vector<std::vector<std::uint8_t>> payload;
    std::vector<std::vector<float>> decoded;
    DeviceBuffer data, offsets, divisors;
    std::vector<float> dw;
    std::size_t stride, scale_offset;

    // zero_first_scale_block stores a zero FP8 scale for the first 128-row block (gate rows).
    Matrix(int rows, int columns, unsigned seed, bool is_fp8, int expert_count,
           bool zero_first_scale_block)
        : n(rows), k(columns), experts(expert_count), fp8(is_fp8),
          offsets(cuda_environment().context.device(), std::size_t(expert_count) * 8),
          divisors(cuda_environment().context.device(),
                   is_fp8 ? 0 : std::size_t(expert_count) * 4) {
        const int E = experts;
        for (int slot = 0; slot < 2; ++slot) {
            std::vector<std::uint8_t> bytes;
            std::vector<float> values(std::size_t(n) * k);
            if (fp8) {
                code_bytes   = std::size_t(n) * k;
                scale_bytes  = std::size_t(n / 128) * (k / 128) * 2;
                scale_offset = code_bytes;
                bytes.resize(code_bytes + scale_bytes);
                parallel_elements(code_bytes, [&](std::size_t b) {
                    unsigned code =
                        quantized_weight::detail::mix64(b + seed + slot * 998123ULL) & 255;
                    if ((code & 127) == 127) { --code; }
                    bytes[b] = code;
                });
                for (int nr = 0; nr < n / 128; ++nr) {
                    for (int kc = 0; kc < k / 128; ++kc) {
                        const int index = nr * (k / 128) + kc;
                        const float scale =
                            (zero_first_scale_block && nr == 0)
                                ? 0
                                : (1 + (nr * 3 + kc * 7 + seed + slot) % 13) * 0.0000083F;
                        quantized_weight::detail::store_u16_le(bytes, scale_offset + index * 2,
                                                               f32_to_bf16(scale));
                    }
                }
                parallel_rows(n, values.size(), [&](int first, int last) {
                    for (int r = first; r < last; ++r) {
                        for (int c = 0; c < k; ++c) {
                            const auto index = std::size_t(r) * k + c;
                            const auto scale = quantized_weight::detail::load_u16_le(
                                bytes, scale_offset + ((r / 128) * (k / 128) + c / 128) * 2);
                            values[index] = quantized_weight::detail::decode_e4m3fn(bytes[index]) *
                                            quantized_weight::detail::bf16_to_f32(scale);
                        }
                    }
                });
            } else {
                auto p = quantized_weight::make_patterned_weight(
                    QType::NVFP4, n, k, seed + slot, {.weight_scale = 1, .input_scale = 1});
                parallel_elements(p.code_plane_bytes, [&](std::size_t b) {
                    p.payload[b] =
                        quantized_weight::detail::mix64(b + seed + slot * 998123ULL) & 255;
                });
                code_bytes   = p.code_plane_bytes;
                scale_bytes  = p.scale_plane_bytes;
                scale_offset = p.scale_plane_offset;
                parallel_rows(n, values.size(), [&](int first, int last) {
                    for (int r = first; r < last; ++r) {
                        for (int c = 0; c < k; ++c) {
                            values[std::size_t(r) * k + c] =
                                quantized_weight::logical_weight_fp64(p, r, c);
                        }
                    }
                });
                bytes = std::move(p.payload);
            }
            payload.push_back(std::move(bytes));
            decoded.push_back(std::move(values));
        }
        stride = (payload[0].size() + 255) / 256 * 256;
        data   = DeviceBuffer(cuda_environment().context.device(), 2 * stride);
        for (int slot = 0; slot < 2; ++slot) {
            data.copy_from_host(payload[slot].data(), payload[slot].size(), slot * stride);
        }
        dw.resize(E);
        for (int e = 0; e < E; ++e) {
            dw[e] = fp8 ? 1.0F : (seed == 101 ? 6.0F : 3.0F) + (e % 8) * 0.5F;
        }
        if (!fp8) { divisors.copy_from_host(dw.data(), divisors.size()); }
        publish({}, ops::ExpertSubsetKind::All, false);
    }

    void publish(std::span<const int> mask, ops::ExpertSubsetKind kind, bool flip) {
        const int E = experts;
        std::vector<std::uint64_t> indices(E, UINT64_MAX);
        for (int e = 0; e < E; ++e) {
            if (kind == ops::ExpertSubsetKind::All ||
                (kind == ops::ExpertSubsetKind::MaskOnes && mask[e]) ||
                (kind == ops::ExpertSubsetKind::MaskZeros && !mask[e])) {
                indices[e] = ((e & 1) ^ int(flip)) * stride;
            }
        }
        offsets.copy_from_host(indices.data(), offsets.size());
    }

    ExpertMatrixDeviceView view() const {
        ExpertMatrixDeviceView result;
        result.codes               = static_cast<const std::byte*>(data.data());
        result.scales              = result.codes + scale_offset;
        result.offsets             = static_cast<const std::uint64_t*>(offsets.data());
        result.indexed_storage     = data.span();
        result.matrix_scales       = static_cast<const float*>(divisors.data());
        result.matrix_scale_stride = fp8 ? 0 : 1;
        return result;
    }
};

std::vector<float> random_values(std::size_t count, unsigned seed, float limit) {
    std::vector<float> result(count);
    fill_uniform(result, seed, -limit, limit);
    round_to_bf16(result);
    return result;
}

std::vector<double> ffn(const Geometry& g, std::span<const float> x, const std::vector<float>& gu,
                        const std::vector<float>& down, float gu_divisor, float down_divisor) {
    const int H = g.hidden, I = g.intermediate;
    std::vector<double> h(I), out(H);
    for (int row = 0; row < I; ++row) {
        double gate = 0, up = 0;
        for (int k = 0; k < H; ++k) {
            gate += double(x[k]) * gu[std::size_t(row) * H + k] / gu_divisor;
            up += double(x[k]) * gu[std::size_t(row + I) * H + k] / gu_divisor;
        }
        h[row] = gate / (1 + std::exp(-gate)) * up;
    }
    for (int row = 0; row < H; ++row) {
        for (int k = 0; k < I; ++k) {
            out[row] += h[k] * down[std::size_t(row) * I + k] / down_divisor;
        }
    }
    return out;
}

struct Fixture {
    const Geometry g;
    const bool fp8;
    const bool a16_only;
    const QType shared_qtype;
    const std::string name;
    const ops::MoeProfile profile;
    Matrix gu, down;
    std::vector<std::vector<float>> x;
    std::vector<float> control, shared_gu, shared_down;
    DeviceBuffer control_d, shared_gu_d, shared_down_d;
    ops::MoeWeights weights;
    std::map<std::tuple<int, int, bool>, std::vector<double>> cache;
    std::vector<std::vector<double>> shared_values;
    std::array<std::vector<double>, 3> logits;
    // The M=1 complete-route output of token 0 for each replay; wider runs compare against it.
    std::array<std::vector<std::uint8_t>, 4> single_token_rows;
    std::array<std::vector<std::uint8_t>, 4> wide_rows;

    Fixture(const Geometry& geometry, bool is_fp8, bool is_a16_only = false,
            QType shared_type = QType::BF16)
        : g(geometry), fp8(is_fp8), a16_only(is_a16_only), shared_qtype(shared_type),
          name(geometry_name(geometry) + (is_fp8 ? " fp8" : (is_a16_only ? " nvfp4_a16" : " nvfp4")) +
               (shared_type == QType::FP8_E4M3FN_ROW_BF16   ? "_shfp8bf16"
                : shared_type == QType::FP8_E4M3FN_ROW_FP32 ? "_shfp8fp32"
                                                            : "")),
          profile(make_profile(geometry, is_fp8, is_a16_only, shared_type)),
          gu(2 * geometry.intermediate, geometry.hidden, 101, is_fp8, geometry.experts, true),
          down(geometry.hidden, geometry.intermediate, 211, is_fp8, geometry.experts, false),
          control(random_values(std::size_t(geometry.experts + 1) * geometry.hidden, 303, .0004F)) {
        const int H = g.hidden, I = g.intermediate, E = g.experts;
        // Case-generator preconditions: one distinct control coordinate per score row, whole
        // 128x128 FP8 scale blocks, and a duplicate-free hot pool for Routing::HotMix.
        if (E + 33 > H || H % 128 || I % 128 || 2 * g.top_k > E)
            throw std::invalid_argument("unsupported test geometry " + geometry_name(g));
        if (shared_qtype == QType::BF16) {
            shared_gu = random_values(std::size_t(2 * I) * H, 404, .012F);
            shared_down = random_values(std::size_t(H) * I, 505, .025F);
            shared_gu_d = to_device_bf16(shared_gu);
            shared_down_d = to_device_bf16(shared_down);
        } else {
            auto [gu_buf, gu_dec] = make_fp8_row_shared(2 * I, H, 404, 0.000045F, shared_qtype);
            auto [dn_buf, dn_dec] = make_fp8_row_shared(H, I, 505, 0.000090F, shared_qtype);
            shared_gu_d   = std::move(gu_buf);
            shared_gu     = std::move(gu_dec);
            shared_down_d = std::move(dn_buf);
            shared_down   = std::move(dn_dec);
        }
        for (int p = 0; p < 3; ++p) {
            x.push_back(random_values(H, 1701 + p, .7F));
            if (p == 2) {
                std::mt19937 generator(1703);
                std::normal_distribution<float> normal(0, 1);
                for (auto& value : x.back()) {
                    value = std::clamp(normal(generator), -3.25F, 3.25F);
                }
                round_to_bf16(x.back());
            }
            for (int k = 0; k < (fp8 ? 128 : 32); ++k) { x.back()[k] = 0; }
            // Deliberate zero groups and a last-K coordinate expose stage/scale-tail errors.
            x.back()[H - 1] = p == 2 ? 3.5F : .875F;
            shared_values.push_back(ffn(g, x.back(), shared_gu, shared_down, 1, 1));
        }
        for (int e = 0; e <= E; ++e) { control[std::size_t(e) * H + e + 32] = 2; }
        // The highest two rows are identical dense projections: lower ID must win ties.
        control[std::size_t(E - 2) * H + E - 2 + 32] = 0;
        control[std::size_t(E - 2) * H + H - 1]      = 2;
        std::copy_n(control.begin() + std::size_t(E - 2) * H, H,
                    control.begin() + std::size_t(E - 1) * H);
        for (int p = 0; p < 3; ++p) {
            logits[p].resize(E + 1);
            for (int e = 0; e <= E; ++e) {
                for (int k = 0; k < H; ++k) {
                    logits[p][e] += double(control[std::size_t(e) * H + k]) * x[p][k];
                }
            }
        }
        control_d = to_device_bf16(control);
        const Weight sh_gu_w = shared_qtype == QType::BF16
                                   ? dense(shared_gu_d, 2 * I, H)
                                   : fp8_row_weight(shared_gu_d, 2 * I, H, shared_qtype);
        const Weight sh_dn_w = shared_qtype == QType::BF16
                                   ? dense(shared_down_d, H, I)
                                   : fp8_row_weight(shared_down_d, H, I, shared_qtype);
        weights   = {
            dense(control_d, E + 1, H),
            {{gu.view(), down.view(), std::uint32_t(E), control_d.device()},
             (fp8 || a16_only)
                 ? ops::ExpertActivationCalibration{}
                 : ops::ExpertActivationCalibration{ops::ActivationCalibrationView::broadcast(
                                                        ops::ActivationScaleOperation::Divide,
                                                        719.7991333F),
                                                    ops::ActivationCalibrationView::broadcast(
                                                        ops::ActivationScaleOperation::Divide,
                                                        313.927002F)}},
            {{sh_gu_w}, {sh_dn_w}}};
    }

    const std::vector<double>& expert(int p, int e, bool flip) {
        auto key   = std::tuple{p, e % 8, flip};
        auto found = cache.find(key);
        if (found != cache.end()) { return found->second; }
        const int slot = (e & 1) ^ int(flip);
        return cache
            .emplace(key,
                     ffn(g, x[p], gu.decoded[slot], down.decoded[slot], gu.dw[e], down.dw[e]))
            .first->second;
    }

    void publish(std::span<const int> mask, ops::ExpertSubsetKind kind, bool flip) {
        gu.publish(mask, kind, flip);
        down.publish(mask, kind, flip);
    }
};

int run(Fixture& f, CudaExecutionView execution, int tokens, ops::ExpertSubsetKind kind,
        bool shared, bool complete, DType dtype, ops::MoeEpilogue mode, bool graph,
        bool padded = false, Routing routing = Routing::Spread) {
    const auto& profile = f.profile;
    const int H = f.g.hidden, E = f.g.experts, TopK = f.g.top_k;
    std::vector<float> x(std::size_t(tokens) * H), residual = random_values(x.size(), 906, .002F);
    std::vector<int> ids(tokens * TopK), mask(E);
    std::vector<float> alpha(ids.size()), beta(tokens);
    for (int e = 0; e < E; ++e) { mask[e] = e % 3 != 0; }
    auto dx = to_device_bf16(x), di = to_device(ids), da = to_device(alpha), db = to_device(beta),
         dm = to_device(mask);
    Tensor input(dx.span(), DType::BF16, {H, tokens}),
        shared_tensor(db.span(), DType::FP32, {tokens});
    ops::ExpertRoutes routes{Tensor(di.span(), DType::I32, {TopK, tokens}),
                             Tensor(da.span(), DType::FP32, {TopK, tokens})};
    ops::ExpertSubset subset{kind, Tensor(dm.span(), DType::I32, {E})};
    const std::size_t bytes =
        complete
            ? ops::topk_softmax_swiglu_moe_workspace_capacity_bytes(profile, kind, mode, tokens, tokens)
        : shared ? ops::routed_swiglu_workspace_capacity_bytes(profile.routed, profile.shared, kind,
                                                               dtype, mode, tokens, tokens)
                 : ops::routed_swiglu_workspace_capacity_bytes(profile.routed, kind, dtype, mode,
                                                               tokens, tokens);
    GuardedDeviceBuffer scratch(bytes), result(x.size() * (dtype == DType::BF16 ? 2 : 4));
    GuardedDeviceBuffer observed(std::size_t(TopK) * tokens * sizeof(std::int32_t));
    Tensor selected(observed.span(), DType::I32, {TopK, tokens});
    MemoryArena arena(scratch.span());
    Tensor output(result.span(), dtype, {H, tokens});
    std::vector<int> columns(padded ? tokens / 2 : 0);
    DeviceBuffer valid(execution.device(), columns.size() * sizeof(int));
    const ops::MoeTokenValidity validity{
        padded ? Tensor(valid.span(), DType::I32, {int(columns.size())}) : Tensor{}, 2};
    auto invoke = [&] {
        if (complete) {
            ops::topk_softmax_swiglu_moe(input, profile, f.weights, subset, mode, output, validity,
                                         arena, execution, {}, &selected);
        } else {
            const auto experts =
                kind == ops::ExpertSubsetKind::None ? ops::CudaSwiGLUExperts{} : f.weights.routed;
            const auto selection =
                kind == ops::ExpertSubsetKind::None ? ops::ExpertRoutes{} : routes;
            if (shared) {
                ops::routed_swiglu(input, profile.routed, experts, selection, subset,
                                   {f.weights.shared, shared_tensor}, mode, output, arena,
                                   execution);
            } else {
                ops::routed_swiglu(input, profile.routed, experts, selection, subset, mode, output,
                                   arena, execution);
            }
        }
    };
    cudaGraph_t captured       = nullptr;
    cudaGraphExec_t executable = nullptr;
    if (graph) {
        cuda_check(cudaStreamBeginCapture(execution.stream(), cudaStreamCaptureModeGlobal),
                   "capture");
        invoke();
        cuda_check(cudaStreamEndCapture(execution.stream(), &captured), "end capture");
        cuda_check(cudaGraphInstantiate(&executable, captured, nullptr, nullptr, 0), "instantiate");
    }
    int failures = 0;
    const bool masked =
        kind == ops::ExpertSubsetKind::MaskOnes || kind == ops::ExpertSubsetKind::MaskZeros;
    const int replays = graph ? (masked ? 4 : 3) : 1;
    for (int replay = 0; replay < replays; ++replay) {
        for (std::size_t row = 0; row < columns.size(); ++row) columns[row] = (row + replay) % 3;
        if (padded) valid.copy_from_host(columns.data(), valid.size());
        const bool flip = replay == 2 && f.weights.routed.bank.gate_up.offsets != nullptr;
        for (int e = 0; e < E; ++e) {
            mask[e] = replay == 3 ? int(kind == ops::ExpertSubsetKind::MaskZeros)
                                  : int((e + replay) % 3 != 0);
        }
        f.publish(mask, complete ? ops::ExpertSubsetKind::All : kind, flip);
        std::vector<double> ref(x.size());
        std::array<std::vector<int>, 3> orders;
        if (complete) {
            for (int p = 0; p < 3; ++p) {
                auto& order = orders[p];
                order.resize(E);
                std::iota(order.begin(), order.end(), 0);
                std::stable_sort(order.begin(), order.end(),
                                 [&](int a, int b) { return f.logits[p][a] > f.logits[p][b]; });
            }
        }

        struct TokenReference {
            std::vector<double> coefficients;
            std::vector<const std::vector<double>*> experts;
            double shared_coefficient = 0;
        };

        std::vector<TokenReference> tokens_ref(
            tokens, TokenReference{std::vector<double>(TopK),
                                   std::vector<const std::vector<double>*>(TopK, nullptr), 0});
        for (int t = 0; t < tokens; ++t) {
            const int p = (t + replay) % 3;
            if (padded && t % 2 >= columns[t / 2]) {
                for (int j = 0; j < TopK; ++j) {
                    ids[t * TopK + j]   = -1;
                    alpha[t * TopK + j] = 0;
                }
                beta[t] = 0;
                continue;
            }
            const auto& order  = orders[p];
            const auto& logits = f.logits[p];
            auto& record       = tokens_ref[t];
            auto& coefficients = record.coefficients;
            double total = 0;
            for (int j = 0; j < TopK; ++j) {
                const int e = complete       ? order[j]
                              : replay == 1  ? j
                              : routing == Routing::HotMix
                                  ? (j < TopK / 2 ? (t + j) % TopK
                                                  : TopK + (t * 13 + j * 31) % (E - TopK))
                                  : (t * 13 + j * 31) % E;
                for (int previous = 0; previous < j; ++previous)
                    if (ids[t * TopK + previous] == e)
                        throw std::logic_error("duplicate generated top-k ID");
                ids[t * TopK + j] = e;
                alpha[t * TopK + j] = .025F + j * .007F;
                coefficients[j] =
                    complete ? std::exp(logits[e] - logits[order[0]]) : alpha[t * TopK + j];
                total += coefficients[j];
            }
            beta[t]                         = .25F + p * .125F;
            record.shared_coefficient       = complete ? 1 / (1 + std::exp(-logits[E])) : beta[t];
            for (int j = 0; j < TopK; ++j) {
                if (complete) { coefficients[j] /= total; }
                const int e        = ids[t * TopK + j];
                const bool include = complete || kind == ops::ExpertSubsetKind::All ||
                                     (kind == ops::ExpertSubsetKind::MaskOnes && mask[e]) ||
                                     (kind == ops::ExpertSubsetKind::MaskZeros && !mask[e]);
                if (include) record.experts[j] = &f.expert(p, e, flip);
            }
        }
        parallel_rows(tokens, std::uint64_t(tokens) * H * TopK, [&](int first, int last) {
            for (int t = first; t < last; ++t) {
                const int p       = (t + replay) % 3;
                const auto offset = std::size_t(t) * H;
                std::copy(f.x[p].begin(), f.x[p].end(), x.begin() + offset);
                const bool live = !padded || t % 2 < columns[t / 2];
                if (!live) {
                    if (mode == ops::MoeEpilogue::AddResidual)
                        std::copy_n(residual.begin() + offset, H, ref.begin() + offset);
                    continue;
                }
                const auto& record = tokens_ref[t];
                for (int j = 0; j < TopK; ++j)
                    if (const auto* value = record.experts[j])
                        for (int h = 0; h < H; ++h)
                            ref[offset + h] += record.coefficients[j] * (*value)[h];
                for (int h = 0; h < H; ++h) {
                    if (shared)
                        ref[offset + h] += record.shared_coefficient * f.shared_values[p][h];
                    if (mode == ops::MoeEpilogue::AddResidual)
                        ref[offset + h] += residual[offset + h];
                }
            }
        });
        auto bits = bf16_words(x);
        dx.copy_from_host(bits.data(), dx.size());
        di.copy_from_host(ids.data(), di.size());
        da.copy_from_host(alpha.data(), da.size());
        db.copy_from_host(beta.data(), db.size());
        dm.copy_from_host(mask.data(), dm.size());
        if (mode == ops::MoeEpilogue::AddResidual) {
            std::transform(residual.begin(), residual.end(), bits.begin(), f32_to_bf16);
            result.copy_from_host(bits.data(), bits.size() * 2);
        }
        if (graph) {
            cuda_check(cudaGraphLaunch(executable, execution.stream()), "replay");
        } else {
            invoke();
        }
        cuda_synchronize(execution.stream());
        std::vector<double> actual;
        if (dtype == DType::BF16) {
            actual = from_device_bf16(output.data, x.size());
        } else {
            const auto values = from_device<float>(output.data, x.size());
            actual.assign(values.begin(), values.end());
        }
        if (padded)
            for (int t = 0; t < tokens; ++t) {
                if (t % 2 < columns[t / 2]) continue;
                for (int h = 0; h < H; ++h) {
                    const auto i        = std::size_t(t) * H + h;
                    const auto expected = mode == ops::MoeEpilogue::AddResidual
                                              ? double(bf16_to_f32(f32_to_bf16(residual[i])))
                                              : 0;
                    if (actual[i] != expected) ++failures;
                }
            }
        const std::string label =
            f.name + (complete ? " complete" : " routed") + " M=" + std::to_string(tokens) +
            " subset=" + std::to_string(int(kind)) + " shared=" + std::to_string(shared) +
            " mode=" + (mode == ops::MoeEpilogue::AddResidual ? "residual" : "write") +
            " out=" + (dtype == DType::BF16 ? "bf16" : "fp32") + " graph=" + std::to_string(graph) +
            " padded=" + std::to_string(padded) +
            " routing=" + (routing == Routing::HotMix ? "hotmix" : "spread") +
            " replay=" + std::to_string(replay);
        const bool uncalibrated_a4 =
            !f.fp8 && !f.a16_only &&
            f.weights.routed.activation_calibration.gate_up.scalar_divisor() == 1.0F &&
            f.weights.routed.activation_calibration.down.scalar_divisor() == 1.0F;
        const bool a16_route =
            kind == ops::ExpertSubsetKind::None ||
            (!f.fp8 &&
             (f.a16_only ||
              (f.g.hidden == 2048 ? (tokens == 1 || (uncalibrated_a4 && tokens <= 48))
                                  : tokens <= 48))) ||
            (f.fp8 && tokens <= 2);
        failures += verify_reduction(label, actual, ref,
                                     a16_route ? kA16 : (f.fp8 ? kA8 : kA4));
        failures +=
            scratch.verify_guards(label + " scratch") + result.verify_guards(label + " output");
        failures += observed.verify_guards(label + " observed routes");
        if (complete)
            failures += verify_exact((label + " routed IDs").c_str(), from_device<int>(selected.data, ids.size()), ids);
        if (arena.used() || arena.peak_used() != bytes) {
            std::cerr << label << ": workspace query differs from execution\n";
            ++failures;
        }
        // Scheduling expert jobs must not make an identical prefill change its output, at the
        // narrow tiles and at the widths a prefill chunk launches.
        // Routed FP32 and complete BF16 outputs use their actual public cast boundary.
        if (!f.fp8 && (tokens == 24 || tokens == 64 || tokens == 129 || tokens >= 2048) &&
            kind == ops::ExpertSubsetKind::All && mode == ops::MoeEpilogue::Write) {
            const auto expected = from_device<std::uint8_t>(output.data, output.bytes());
            for (int repeat = 0; repeat < 3; ++repeat) {
                if (graph)
                    cuda_check(cudaGraphLaunch(executable, execution.stream()), "repeat replay");
                else
                    invoke();
                cuda_synchronize(execution.stream());
                failures += verify_exact((label + " identical prefill").c_str(),
                                         from_device<std::uint8_t>(output.data, output.bytes()), expected);
            }
        }
        // A row keeps its single-token arithmetic through the vector limit on H=2560: batch width
        // selects a different kernel, and must not change that row's public output.
        if (!f.fp8 && f.g.hidden == 2560 && !padded && complete && shared &&
            kind == ops::ExpertSubsetKind::All && mode == ops::MoeEpilogue::Write && tokens <= 48) {
            const auto row = from_device<std::uint8_t>(output.data, output.bytes() / tokens);
            auto& single   = f.single_token_rows[replay];
            if (tokens == 1)
                single = row;
            else
                failures += verify_exact((label + " single-token parity").c_str(), row, single);
        }
        // Above the small-width routes the prefill chunk selects the launch width. Tile widths
        // and grouping follow it; a row's public output must not, or chunking changes scores.
        const int wide_parity_min = f.g.hidden == 2048 ? (uncalibrated_a4 ? 49 : 24) : 400;
        if (!f.fp8 && !padded && complete && shared && kind == ops::ExpertSubsetKind::All &&
            mode == ops::MoeEpilogue::Write && dtype == DType::BF16 && tokens >= wide_parity_min) {
            const auto row = from_device<std::uint8_t>(output.data, output.bytes() / tokens);
            auto& wide     = f.wide_rows[replay];
            if (wide.empty())
                wide = row;
            else
                failures += verify_exact((label + " wide-row parity").c_str(), row, wide);
        }
    }
    if (graph) {
        cuda_check(cudaGraphExecDestroy(executable), "destroy exec");
        cuda_check(cudaGraphDestroy(captured), "destroy graph");
    }
    return failures;
}

int route_cases(Fixture& f, CudaExecutionView execution) {
    const int H = f.g.hidden, E = f.g.experts, TopK = f.g.top_k;
    int failures = 0;
    for (int m : {1, 2, 4, 8, 16, 32, 33, 47, 48, 49, 4097}) {
        std::vector<float> input(std::size_t(m) * H);
        for (int t = 0; t < m; ++t) {
            std::copy(f.x[t % 3].begin(), f.x[t % 3].end(), input.begin() + std::size_t(t) * H);
        }
        auto dx = to_device_bf16(input);
        GuardedDeviceBuffer ids(std::size_t(m) * TopK * 4), alpha(std::size_t(m) * TopK * 4),
            beta(m * 4);
        GuardedDeviceBuffer scratch(
            ops::topk_softmax_route_workspace_capacity_bytes({H, E, TopK}, m, m));
        MemoryArena arena(scratch.span());
        Tensor x(dx.span(), DType::BF16, {H, m}), shared(beta.span(), DType::FP32, {m});
        ops::ExpertRoutes routes{Tensor(ids.span(), DType::I32, {TopK, m}),
                                 Tensor(alpha.span(), DType::FP32, {TopK, m})};
        int pattern_offset = 0;
        if (m == 33) {
            cudaGraph_t graph;
            cudaGraphExec_t executable;
            cuda_check(cudaStreamBeginCapture(execution.stream(), cudaStreamCaptureModeGlobal),
                       "capture route");
            ops::topk_softmax_route(x, {H, E, TopK}, f.weights.control, routes, shared, {}, arena,
                                    execution);
            cuda_check(cudaStreamEndCapture(execution.stream(), &graph), "end route capture");
            cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
                       "instantiate route");
            pattern_offset = 1;
            std::vector<std::uint16_t> changed(input.size());
            for (int t = 0; t < m; ++t) {
                const auto& values = f.x[(t + pattern_offset) % 3];
                std::transform(values.begin(), values.end(), changed.begin() + std::size_t(t) * H,
                               f32_to_bf16);
            }
            dx.copy_from_host(changed.data(), dx.size());
            cuda_check(cudaGraphLaunch(executable, execution.stream()), "replay route");
            cuda_synchronize(execution.stream());
            cuda_check(cudaGraphExecDestroy(executable), "destroy route exec");
            cuda_check(cudaGraphDestroy(graph), "destroy route graph");
        } else {
            ops::topk_softmax_route(x, {H, E, TopK}, f.weights.control, routes, shared, {}, arena,
                                    execution);
            cuda_synchronize(execution.stream());
        }
        const auto actual_ids   = from_device<int>(routes.ids.data, m * TopK);
        const auto actual_alpha = from_device<float>(routes.coefficients.data, m * TopK);
        const auto actual_beta  = from_device<float>(shared.data, m);
        // The H2560 router keeps one algorithm through M=48, so each column must reproduce its
        // M=1 bits. The H2048 router (shared with the groupwise-int formats) switches
        // algorithms at M=2 and M=33; its columns are held to the FP64 oracle below instead.
        if (m <= 48 && H == 2560) {
            GuardedDeviceBuffer one_ids(TopK * 4), one_alpha(TopK * 4), one_beta(4);
            ops::ExpertRoutes one_routes{Tensor(one_ids.span(), DType::I32, {TopK, 1}),
                                          Tensor(one_alpha.span(), DType::FP32, {TopK, 1})};
            Tensor one_shared(one_beta.span(), DType::FP32, {1});
            for (int column = 0; column < std::min(m, 3); ++column) {
                ops::topk_softmax_route(x.slice(1, column, 1), {H, E, TopK}, f.weights.control,
                                        one_routes, one_shared, {}, arena, execution);
                cuda_synchronize(execution.stream());
                const auto reference_ids = from_device<int>(one_routes.ids.data, TopK);
                const auto reference_alpha = from_device<float>(one_routes.coefficients.data, TopK);
                const auto reference_beta = from_device<float>(one_shared.data, 1);
                for (int t = column; t < m; t += 3) {
                    const auto label =
                        geometry_name(f.g) + " route column invariance M=" + std::to_string(m);
                    failures += verify_exact(label.c_str(),
                        std::vector<int>(actual_ids.begin() + t * TopK,
                                         actual_ids.begin() + (t + 1) * TopK), reference_ids);
                    failures += verify_exact(label.c_str(),
                        std::vector<float>(actual_alpha.begin() + t * TopK,
                                           actual_alpha.begin() + (t + 1) * TopK), reference_alpha);
                    failures += verify_exact(label.c_str(), std::vector<float>{actual_beta[t]},
                                              reference_beta);
                }
            }
        }
        std::vector<double> expected_alpha(m * TopK), expected_beta(m);
        for (int t = 0; t < m; ++t) {
            const int p        = (t + pattern_offset) % 3;
            const auto& scores = f.logits[p];
            std::vector<int> order(E);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(),
                             [&](int a, int b) { return scores[a] > scores[b]; });
            double total = 0;
            for (int j = 0; j < TopK; ++j) {
                total += std::exp(scores[order[j]] - scores[order[0]]);
            }
            for (int j = 0; j < TopK; ++j) {
                if (actual_ids[t * TopK + j] != order[j]) {
                    std::cerr << geometry_name(f.g) << " route M=" << m << " token=" << t
                              << " rank=" << j
                              << ": ID mismatch\n";
                    ++failures;
                }
                expected_alpha[t * TopK + j] =
                    std::exp(scores[order[j]] - scores[order[0]]) / total;
            }
            expected_beta[t] = 1 / (1 + std::exp(-scores[E]));
        }
        const auto label = geometry_name(f.g) + " route M=" + std::to_string(m);
        failures += verify_reduction(label + " alpha",
                                     std::vector<double>(actual_alpha.begin(), actual_alpha.end()),
                                     expected_alpha, kRoute);
        failures += verify_reduction(label + " beta",
                                     std::vector<double>(actual_beta.begin(), actual_beta.end()),
                                     expected_beta, kRoute);
        failures += ids.verify_guards(label) + alpha.verify_guards(label) +
                    beta.verify_guards(label) + scratch.verify_guards(label);
    }
    return failures;
}

// 20x bit-exact repeatability + FP64 oracle across all 8 scan warps (e = 0..255) with
// warp-distinct expert weights, covering group_small_h2048 (M=50), wide_route_select_and_group
// (M=50 complete), and count_tiles+scan_tiles (M=157, 615) callers of publish_groups.
int repeatability_cases(Fixture& f, CudaExecutionView execution) {
    const int H = f.g.hidden, E = f.g.experts, TopK = f.g.top_k;
    constexpr int kRepeats = 20;
    std::vector<float> repeat_dw(E);
    for (int e = 0; e < E; ++e) {
        repeat_dw[e] = f.down.dw[e] * (1.0F + static_cast<float>(e / 32) * 0.25F);
    }
    DeviceBuffer repeat_divisors(execution.device(), repeat_dw.size() * sizeof(float));
    repeat_divisors.copy_from_host(repeat_dw.data(), repeat_divisors.size());
    const float* const saved_down_scales = f.weights.routed.bank.down.matrix_scales;
    struct RestoreScales {
        const float*& slot;
        const float* saved;
        ~RestoreScales() { slot = saved; }
    } restore{f.weights.routed.bank.down.matrix_scales, saved_down_scales};
    f.weights.routed.bank.down.matrix_scales = static_cast<const float*>(repeat_divisors.data());

    // Pre-populate cached FP64 expert outputs before parallel_rows reads f.expert().
    for (int p = 0; p < 3; ++p) {
        for (int e = 0; e < 8; ++e) { (void)f.expert(p, e, false); }
    }

    int failures = 0;
    const auto criterion = f.a16_only ? kA16 : kA4;
    for (int tokens : {50, 157, 615}) {
        std::vector<float> x(std::size_t(tokens) * H);
        std::vector<int> ids(tokens * TopK);
        std::vector<float> alpha(ids.size()), beta(tokens);
        std::vector<double> ref(x.size(), 0.0);
        for (int t = 0; t < tokens; ++t) {
            const int p = t % 3;
            for (int j = 0; j < TopK; ++j) {
                const int e         = j * 32 + ((t * 7 + j * 5) % 32);
                ids[t * TopK + j]   = e;
                alpha[t * TopK + j] = 0.025F + j * 0.007F;
            }
            beta[t] = 0.25F + p * 0.125F;
        }
        parallel_rows(tokens, std::uint64_t(tokens) * H * TopK, [&](int first, int last) {
            for (int t = first; t < last; ++t) {
                const int p       = t % 3;
                const auto offset = std::size_t(t) * H;
                std::copy(f.x[p].begin(), f.x[p].end(), x.begin() + offset);
                for (int j = 0; j < TopK; ++j) {
                    const int e        = ids[t * TopK + j];
                    const double scale = double(alpha[t * TopK + j]) /
                                         (1.0 + 0.25 * static_cast<double>(e / 32));
                    const auto& value = f.expert(p, e, false);
                    for (int h = 0; h < H; ++h) ref[offset + h] += scale * value[h];
                }
                for (int h = 0; h < H; ++h) {
                    ref[offset + h] += double(beta[t]) * f.shared_values[p][h];
                }
            }
        });
        auto dx = to_device_bf16(x), di = to_device(ids), da = to_device(alpha),
             db = to_device(beta);
        Tensor input(dx.span(), DType::BF16, {H, tokens}),
            shared_tensor(db.span(), DType::FP32, {tokens});
        ops::ExpertRoutes routes{Tensor(di.span(), DType::I32, {TopK, tokens}),
                                 Tensor(da.span(), DType::FP32, {TopK, tokens})};
        ops::ExpertSubset subset{ops::ExpertSubsetKind::All, Tensor{}};
        const std::size_t bytes = ops::routed_swiglu_workspace_capacity_bytes(
            f.profile.routed, f.profile.shared, ops::ExpertSubsetKind::All, DType::BF16,
            ops::MoeEpilogue::Write, tokens, tokens);
        GuardedDeviceBuffer scratch(bytes), result(x.size() * 2);
        MemoryArena arena(scratch.span());
        Tensor output(result.span(), DType::BF16, {H, tokens});
        const std::string label = f.name + " all_warps_repeat M=" + std::to_string(tokens);
        std::vector<std::uint8_t> baseline;
        for (int repeat = 0; repeat < kRepeats; ++repeat) {
            scratch.fill(static_cast<std::uint8_t>(0x5a ^ repeat));
            result.fill(static_cast<std::uint8_t>(0xa5 ^ repeat));
            ops::routed_swiglu(input, f.profile.routed, f.weights.routed, routes, subset,
                               {f.weights.shared, shared_tensor}, ops::MoeEpilogue::Write, output,
                               arena, execution);
            cuda_synchronize(execution.stream());
            const auto raw = from_device<std::uint8_t>(output.data, output.bytes());
            if (repeat == 0) {
                baseline = raw;
                failures += verify_reduction(label + " oracle",
                                             from_device_bf16(output.data, x.size()), ref,
                                             criterion);
            } else {
                const int diff = verify_exact((label + " iter=" + std::to_string(repeat)).c_str(),
                                              raw, baseline);
                failures += diff;
                if (diff) break;
            }
            failures += scratch.verify_guards(label) + result.verify_guards(label);
        }
    }

    // Also exercise the cluster select+group path (wide_route_select_and_group) at M=50.
    {
        constexpr int tokens = 50;
        std::vector<float> x(std::size_t(tokens) * H);
        std::vector<double> ref(x.size(), 0.0);
        std::array<std::vector<int>, 3> orders;
        for (int p = 0; p < 3; ++p) {
            orders[p].resize(E);
            std::iota(orders[p].begin(), orders[p].end(), 0);
            std::stable_sort(orders[p].begin(), orders[p].end(),
                             [&](int a, int b) { return f.logits[p][a] > f.logits[p][b]; });
        }
        parallel_rows(tokens, std::uint64_t(tokens) * H * TopK, [&](int first, int last) {
            for (int t = first; t < last; ++t) {
                const int p       = t % 3;
                const auto offset = std::size_t(t) * H;
                std::copy(f.x[p].begin(), f.x[p].end(), x.begin() + offset);
                double total = 0.0;
                std::vector<double> coeff(TopK);
                for (int j = 0; j < TopK; ++j) {
                    coeff[j] = std::exp(f.logits[p][orders[p][j]] - f.logits[p][orders[p][0]]);
                    total += coeff[j];
                }
                for (int j = 0; j < TopK; ++j) {
                    const int e        = orders[p][j];
                    const double scale = (coeff[j] / total) /
                                         (1.0 + 0.25 * static_cast<double>(e / 32));
                    const auto& value = f.expert(p, e, false);
                    for (int h = 0; h < H; ++h) ref[offset + h] += scale * value[h];
                }
                const double shared_coeff = 1.0 / (1.0 + std::exp(-f.logits[p][E]));
                for (int h = 0; h < H; ++h) {
                    ref[offset + h] += shared_coeff * f.shared_values[p][h];
                }
            }
        });
        auto dx = to_device_bf16(x);
        Tensor input(dx.span(), DType::BF16, {H, tokens});
        ops::ExpertSubset subset{ops::ExpertSubsetKind::All, Tensor{}};
        const std::size_t bytes = ops::topk_softmax_swiglu_moe_workspace_capacity_bytes(
            f.profile, ops::ExpertSubsetKind::All, ops::MoeEpilogue::Write, tokens, tokens);
        GuardedDeviceBuffer scratch(bytes), result(x.size() * 2);
        MemoryArena arena(scratch.span());
        Tensor output(result.span(), DType::BF16, {H, tokens});
        const std::string label = f.name + " cluster_repeat M=50";
        std::vector<std::uint8_t> baseline;
        for (int repeat = 0; repeat < kRepeats; ++repeat) {
            scratch.fill(static_cast<std::uint8_t>(0x3c ^ repeat));
            result.fill(static_cast<std::uint8_t>(0xc3 ^ repeat));
            ops::topk_softmax_swiglu_moe(input, f.profile, f.weights, subset,
                                         ops::MoeEpilogue::Write, output, {}, arena, execution);
            cuda_synchronize(execution.stream());
            const auto raw = from_device<std::uint8_t>(output.data, output.bytes());
            if (repeat == 0) {
                baseline = raw;
                failures += verify_reduction(label + " oracle",
                                             from_device_bf16(output.data, x.size()), ref,
                                             criterion);
            } else {
                const int diff = verify_exact((label + " iter=" + std::to_string(repeat)).c_str(),
                                              raw, baseline);
                failures += diff;
                if (diff) break;
            }
            failures += scratch.verify_guards(label) + result.verify_guards(label);
        }
    }
    return failures;
}

int affine_cases(Fixture& f, CudaExecutionView execution) {
    const int E = f.g.experts;
    auto gu_codes    = DeviceBuffer(execution.device(), E * f.gu.code_bytes);
    auto gu_scales   = DeviceBuffer(execution.device(), E * f.gu.scale_bytes);
    auto down_codes  = DeviceBuffer(execution.device(), E * f.down.code_bytes);
    auto down_scales = DeviceBuffer(execution.device(), E * f.down.scale_bytes);
    const auto copy  = [&](Matrix& from, DeviceBuffer& codes, DeviceBuffer& scales) {
        const auto cb = from.code_bytes, sb = from.scale_bytes;
        for (int e = 0; e < E; ++e) {
            const auto* source =
                static_cast<const std::byte*>(from.data.data()) + (e & 1) * from.stride;
            cuda_check(cudaMemcpyAsync(static_cast<std::byte*>(codes.data()) + e * cb, source, cb,
                                        cudaMemcpyDeviceToDevice, execution.stream()),
                        "affine codes");
            cuda_check(cudaMemcpyAsync(static_cast<std::byte*>(scales.data()) + e * sb,
                                        source + from.scale_offset, sb, cudaMemcpyDeviceToDevice,
                                        execution.stream()),
                        "affine scales");
        }
        auto view            = from.view();
        view.offsets         = nullptr;
        view.indexed_storage = {};
        view.codes           = static_cast<const std::byte*>(codes.data());
        view.scales          = static_cast<const std::byte*>(scales.data());
        view.code_stride     = cb;
        view.scale_stride    = sb;
        view.physical_count  = static_cast<std::uint32_t>(E);
        return view;
    };
    auto saved                    = f.weights.routed.bank;
    f.weights.routed.bank.gate_up = copy(f.gu, gu_codes, gu_scales);
    f.weights.routed.bank.down    = copy(f.down, down_codes, down_scales);
    cuda_synchronize(execution.stream());
    int failures = 0;
    for (int m : {1, 129}) {
        failures += run(f, execution, m, ops::ExpertSubsetKind::All, false, false, DType::FP32,
                        ops::MoeEpilogue::Write, false);
    }
    if (!f.fp8 && f.g.hidden == 2048) {
        // Exercise affine bank (TMA Regime 3 + Regime 1/2) across all target batch widths,
        // including B=1 decode (T=1), MTP verify (T=3,4,8), small batch (T=16), B=8 MTP-2 (T=24),
        // B=8 DFlash2 (T=64), and prefill TMA tile widths (T=128, 129, 400, 1024).
        f.wide_rows = {};
        for (int m : {512, 2048, 4096}) {
            failures += run(f, execution, m, ops::ExpertSubsetKind::All, true, true, DType::BF16,
                            ops::MoeEpilogue::Write, false);
        }
        for (int m : {1, 3, 4, 8, 16, 17, 24, 50, 64, 128, 129, 400, 1024, 2048, 4096}) {
            failures += run(f, execution, m, ops::ExpertSubsetKind::All, true, true, DType::BF16,
                            ops::MoeEpilogue::Write, true);
        }
#if NINFER_TARGET_RTX5090
        if (!f.a16_only && f.shared_qtype == QType::BF16) {
            for (int m : {2048, 4096}) {
                std::vector<float> x(std::size_t(m) * f.g.hidden, 0.25F);
                auto dx = to_device_bf16(x);
                Tensor input(dx.span(), DType::BF16, {f.g.hidden, m});
                ops::ExpertSubset subset{ops::ExpertSubsetKind::All, Tensor{}};
                const std::size_t bytes = ops::topk_softmax_swiglu_moe_workspace_capacity_bytes(
                    f.profile, ops::ExpertSubsetKind::All, ops::MoeEpilogue::Write, m, m);
                GuardedDeviceBuffer scratch(bytes), result(x.size() * 2);
                MemoryArena arena(scratch.span());
                Tensor output(result.span(), DType::BF16, {f.g.hidden, m});
                cudaGraph_t graph = nullptr;
                cuda_check(cudaStreamBeginCapture(execution.stream(),
                                                  cudaStreamCaptureModeThreadLocal),
                           "moe capture begin");
                ops::topk_softmax_swiglu_moe(input, f.profile, f.weights, subset,
                                             ops::MoeEpilogue::Write, output, {}, arena, execution);
                cuda_check(cudaStreamEndCapture(execution.stream(), &graph), "moe capture end");
                std::size_t num_nodes = 0;
                cuda_check(cudaGraphGetNodes(graph, nullptr, &num_nodes), "moe graph node count");
                std::vector<cudaGraphNode_t> nodes(num_nodes);
                cuda_check(cudaGraphGetNodes(graph, nodes.data(), &num_nodes), "moe graph nodes");
                std::size_t kernel_nodes = 0;
                for (cudaGraphNode_t node : nodes) {
                    cudaGraphNodeType type = cudaGraphNodeTypeEmpty;
                    cuda_check(cudaGraphNodeGetType(node, &type), "moe node type");
                    if (type == cudaGraphNodeTypeKernel) ++kernel_nodes;
                }
                cuda_check(cudaGraphDestroy(graph), "moe graph destroy");
                if (kernel_nodes != 7) {
                    std::cerr << f.name << " affine M=" << m << " expected 7 kernel nodes, got "
                              << kernel_nodes << "\n";
                    ++failures;
                }
            }
        }
#endif
        for (int m : {1, 3, 8, 16, 17, 24, 50, 64}) {
            failures += run(f, execution, m, ops::ExpertSubsetKind::All, true, true, DType::BF16,
                            ops::MoeEpilogue::AddResidual, true);
            failures += run(f, execution, m, ops::ExpertSubsetKind::All, false, false, DType::FP32,
                            ops::MoeEpilogue::Write, false, false, Routing::HotMix);
        }
        for (auto subset : {ops::ExpertSubsetKind::MaskOnes, ops::ExpertSubsetKind::MaskZeros}) {
            failures += run(f, execution, 8, subset, true, false, DType::BF16,
                            ops::MoeEpilogue::AddResidual, true);
            failures += run(f, execution, 24, subset, false, false, DType::FP32,
                            ops::MoeEpilogue::Write, true);
        }
        failures += run(f, execution, 16, ops::ExpertSubsetKind::All, true, true, DType::BF16,
                        ops::MoeEpilogue::AddResidual, true, true);
        failures += run(f, execution, 24, ops::ExpertSubsetKind::All, true, true, DType::BF16,
                        ops::MoeEpilogue::Write, true, true);
        // Uncalibrated AllowA4 (unit divisor = 1.0, matching standard NVFP4 artifacts):
        // stays exact A16 through T<=48 and switches to TMA W4A4 at T>=49.
        if (!f.a16_only) {
            auto saved_cal = f.weights.routed.activation_calibration;
            f.weights.routed.activation_calibration = {
                ops::ActivationCalibrationView::broadcast(ops::ActivationScaleOperation::Divide,
                                                          1.0F),
                ops::ActivationCalibrationView::broadcast(ops::ActivationScaleOperation::Divide,
                                                          1.0F)};
            f.wide_rows = {};
            for (int m : {1, 3, 8, 16, 24, 48, 49, 64}) {
                failures += run(f, execution, m, ops::ExpertSubsetKind::All, true, true,
                                DType::BF16, ops::MoeEpilogue::Write, false);
            }
            f.weights.routed.activation_calibration = saved_cal;
        }
        if (f.shared_qtype == QType::BF16) {
            failures += repeatability_cases(f, execution);
        }
        f.wide_rows = {};
    }
    f.weights.routed.bank = saved;
    return failures;
}

int split3_cases(Fixture& f, CudaExecutionView execution) {
    const int H = f.g.hidden, E = f.g.experts, TopK = f.g.top_k;
    int failures = 0;
    if (!ops::topk_softmax_swiglu_moe_supports_split3(f.profile)) {
        std::cerr << f.name << " split3: expected topk_softmax_swiglu_moe_supports_split3 == true\n";
        return 1;
    }
    const auto routed_criterion = f.a16_only ? kA16 : kA4;
    const auto shared_criterion = kA16;

    std::array<std::vector<int>, 3> orders;
    for (int p = 0; p < 3; ++p) {
        auto& order = orders[p];
        order.resize(E);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return f.logits[p][a] > f.logits[p][b]; });
        for (int j = 0; j < TopK; ++j) (void)f.expert(p, order[j], false);
    }

    auto run_one = [&](int tokens, bool graph, bool padded) {
        std::vector<float> x(std::size_t(tokens) * H);
        std::vector<int> mask(E, 1);
        std::vector<int> columns(padded ? (tokens + 1) / 2 : 0, 2);

        auto dx = to_device_bf16(x);
        auto dm = to_device(mask);
        DeviceBuffer valid(execution.device(), columns.size() * sizeof(int));
        const std::size_t scratch_bytes = ops::topk_softmax_swiglu_moe_workspace_capacity_bytes(
            f.profile, ops::ExpertSubsetKind::All, ops::MoeEpilogue::Write, tokens, tokens);
        GuardedDeviceBuffer scratch(scratch_bytes);
        GuardedDeviceBuffer out_sh(x.size() * 2);
        GuardedDeviceBuffer out_r1(x.size() * 2);
        GuardedDeviceBuffer out_r0(x.size() * 2);
        MemoryArena arena(scratch.span());
        Tensor input(dx.span(), DType::BF16, {H, tokens});
        Tensor mask_t(dm.span(), DType::I32, {E});
        ops::MoeSplit3Outputs split_out{
            Tensor(out_sh.span(), DType::BF16, {H, tokens}),
            Tensor(out_r1.span(), DType::BF16, {H, tokens}),
            Tensor(out_r0.span(), DType::BF16, {H, tokens}),
        };
        ops::MoeTokenValidity validity{
            padded ? Tensor(valid.span(), DType::I32, {static_cast<int>(columns.size())}) : Tensor{},
            padded ? 2 : 1};

        auto invoke = [&] {
            ops::topk_softmax_swiglu_moe_split3(input, f.profile, f.weights, mask_t, split_out,
                                                validity, arena, execution);
        };

        cudaGraph_t captured       = nullptr;
        cudaGraphExec_t executable = nullptr;
        if (graph) {
            cuda_check(cudaStreamBeginCapture(execution.stream(), cudaStreamCaptureModeGlobal),
                       "split3 capture");
            invoke();
            cuda_check(cudaStreamEndCapture(execution.stream(), &captured), "split3 end capture");
            cuda_check(cudaGraphInstantiate(&executable, captured, nullptr, nullptr, 0),
                       "split3 instantiate");
        }

        const int replays = graph ? 3 : 1;
        for (int replay = 0; replay < replays; ++replay) {
            if (padded) {
                for (std::size_t row = 0; row < columns.size(); ++row)
                    columns[row] = static_cast<int>((row + replay) % 3);
                valid.copy_from_host(columns.data(), valid.size());
            }
            for (int e = 0; e < E; ++e) {
                mask[e] = replay == 0 ? int((e % 3) != 0) : (replay == 1 ? 1 : 0);
            }
            f.publish(mask, ops::ExpertSubsetKind::All, false);
            dm.copy_from_host(mask.data(), dm.size());

            std::vector<double> ref_sh(x.size(), 0.0);
            std::vector<double> ref_r1(x.size(), 0.0);
            std::vector<double> ref_r0(x.size(), 0.0);
            parallel_rows(tokens, std::uint64_t(tokens) * H * TopK, [&](int first, int last) {
                for (int t = first; t < last; ++t) {
                    const int p       = (t + replay) % 3;
                    const auto offset = std::size_t(t) * H;
                    std::copy(f.x[p].begin(), f.x[p].end(), x.begin() + offset);
                    const bool live = !padded || (t % 2) < columns[t / 2];
                    if (!live) continue;
                    const auto& order  = orders[p];
                    const auto& logits = f.logits[p];
                    double total       = 0.0;
                    double coeffs[16]{};
                    for (int j = 0; j < TopK; ++j) {
                        coeffs[j] = std::exp(logits[order[j]] - logits[order[0]]);
                        total += coeffs[j];
                    }
                    const double beta = 1.0 / (1.0 + std::exp(-logits[E]));
                    for (int h = 0; h < H; ++h) {
                        ref_sh[offset + h] = beta * f.shared_values[p][h];
                    }
                    for (int j = 0; j < TopK; ++j) {
                        const int e       = order[j];
                        const double w    = coeffs[j] / total;
                        const auto& value = f.expert(p, e, false);
                        auto& dst         = mask[e] ? ref_r1 : ref_r0;
                        for (int h = 0; h < H; ++h) dst[offset + h] += w * value[h];
                    }
                }
            });
            auto x_bf16 = bf16_words(x);
            dx.copy_from_host(x_bf16.data(), dx.size());
            scratch.fill(static_cast<std::uint8_t>(0x5a ^ replay));
            out_sh.fill(static_cast<std::uint8_t>(0xa5 ^ replay));
            out_r1.fill(static_cast<std::uint8_t>(0xa5 ^ replay));
            out_r0.fill(static_cast<std::uint8_t>(0xa5 ^ replay));
            if (graph) {
                cuda_check(cudaGraphLaunch(executable, execution.stream()), "split3 launch");
            } else {
                invoke();
            }
            cuda_synchronize(execution.stream());

            const std::string label = f.name + " split3 M=" + std::to_string(tokens) +
                                      (graph ? " graph" : " eager") + (padded ? " padded" : "") +
                                      " replay=" + std::to_string(replay);
            const auto got_sh = from_device_bf16(split_out.shared.data, x.size());
            const auto got_r1 = from_device_bf16(split_out.routed_ones.data, x.size());
            const auto got_r0 = from_device_bf16(split_out.routed_zeros.data, x.size());
            failures += verify_reduction(label + " shared", got_sh, ref_sh, shared_criterion);
            failures += verify_reduction(label + " ones", got_r1, ref_r1, routed_criterion);
            failures += verify_reduction(label + " zeros", got_r0, ref_r0, routed_criterion);
            if (padded) {
                for (int t = 0; t < tokens; ++t) {
                    if ((t % 2) < columns[t / 2]) continue;
                    const auto offset = std::size_t(t) * H;
                    for (int h = 0; h < H; ++h) {
                        if (got_sh[offset + h] != 0.0 || got_r1[offset + h] != 0.0 ||
                            got_r0[offset + h] != 0.0) {
                            std::cerr << label << ": dead token " << t << " non-zero\n";
                            ++failures;
                            break;
                        }
                    }
                }
            }
            failures += scratch.verify_guards(label) + out_sh.verify_guards(label) +
                        out_r1.verify_guards(label) + out_r0.verify_guards(label);
        }
        if (executable) cuda_check(cudaGraphExecDestroy(executable), "split3 destroy exec");
        if (captured) cuda_check(cudaGraphDestroy(captured), "split3 destroy graph");
    };

    for (int m : {1, 8, 24}) run_one(m, true, false);
    run_one(8, true, true);
    for (int m : {16, 64, 129}) run_one(m, false, false);
    return failures;
}

} // namespace
} // namespace ninfer::test::moe_block_scaled

int main(int argc, char** argv) {
    using namespace ninfer;
    using namespace ninfer::test;
    using namespace ninfer::test::moe_block_scaled;
    std::string format_filter;
    int hidden_filter = 0;
    bool usage_error  = false;
    for (int i = 1; i < argc && !usage_error; ++i) {
        const std::string arg = argv[i];
        if ((arg == "fp8" || arg == "nvfp4") && format_filter.empty()) {
            format_filter = arg;
        } else if (arg == "--geometry" && i + 1 < argc && !hidden_filter) {
            const std::string value = argv[++i];
            hidden_filter = value == "2560" ? 2560 : value == "2048" ? 2048 : 0;
            usage_error   = !hidden_filter;
        } else {
            usage_error = true;
        }
    }
    if (usage_error) {
        std::cerr << "usage: ninfer_moe_block_scaled_test [nvfp4|fp8] [--geometry 2560|2048]\n"
                     "  --geometry 2560: <hidden 2560, intermediate 640, experts 512, top_k 10>\n"
                     "  --geometry 2048: <hidden 2048, intermediate 512, experts 256, top_k 8>\n"
                     "  default: both formats at both geometries\n";
        return 1;
    }
    if (cuda_unavailable()) { return 77; }
    try {
        cudaStream_t stream;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        const auto execution = cuda_environment().context.execution_view(stream);
        int total_failures   = 0;
        for (const auto& geometry : kGeometries)
        for (bool fp8 : {false, true}) {
            if (hidden_filter && geometry.hidden != hidden_filter) { continue; }
            if (!format_filter.empty() && format_filter != (fp8 ? "fp8" : "nvfp4")) { continue; }
            const std::string name = geometry_name(geometry) + (fp8 ? " fp8" : " nvfp4");
            int failures           = 0;
            // A rejected or throwing geometry/format is counted and reported; the others still run.
            try {
                Fixture fixture(geometry, fp8);
                failures += affine_cases(fixture, execution);
                if (!fp8) { failures += route_cases(fixture, execution); }
                using ops::ExpertSubsetKind;
                using ops::MoeEpilogue;
                // Width-2 token validity: dead complete tokens write zero or keep the residual
                // bits; dead routed tokens carry -1 IDs and contribute nothing.
                for (auto mode : {MoeEpilogue::Write, MoeEpilogue::AddResidual}) {
                    failures += run(fixture, execution, 18, ExpertSubsetKind::All, true, true,
                                    DType::BF16, mode, true, true);
                }
                for (int m : {2, 130}) {
                    failures += run(fixture, execution, m, ExpertSubsetKind::MaskZeros, false,
                                    false, DType::FP32, MoeEpilogue::Write, true, true);
                }
                for (int m : {1,   2,   3,   4,   7,   8,   9,   15,  16,  17,   18,   24,   31,
                              32,  33,  34,  47,  48,  49,  63,  64,  65,  66,  127, 128,  129,
                              130, 255, 256, 257, 258, 511, 512, 513, 1024, 3583, 3584, 3585,
                              4097}) {
                    failures += run(fixture, execution, m, ExpertSubsetKind::All, false, false,
                                    DType::FP32, MoeEpilogue::Write, false);
                }
                for (auto subset : {ExpertSubsetKind::None, ExpertSubsetKind::MaskOnes,
                                    ExpertSubsetKind::MaskZeros}) {
                    failures += run(fixture, execution, 17, subset, true, false, DType::BF16,
                                    MoeEpilogue::AddResidual, true);
                }
                for (auto subset : {ExpertSubsetKind::MaskOnes, ExpertSubsetKind::MaskZeros}) {
                    failures += run(fixture, execution, 129, subset, false, false, DType::FP32,
                                    MoeEpilogue::Write, true);
                    failures += run(fixture, execution, 1, subset, true, false, DType::BF16,
                                    MoeEpilogue::AddResidual, true);
                }
                failures += run(fixture, execution, 1, ExpertSubsetKind::None, true, false,
                                DType::FP32, MoeEpilogue::Write, true);
                for (int m : {1, 65}) {
                    failures += run(fixture, execution, m, ExpertSubsetKind::None, false, false,
                                    DType::FP32, MoeEpilogue::Write, true);
                }
                failures += run(fixture, execution, 2048, ExpertSubsetKind::None, true, false,
                                DType::FP32, MoeEpilogue::Write, false);
                if (fp8) {
                    failures += run(fixture, execution, 2, ExpertSubsetKind::MaskZeros, true,
                                    false, DType::BF16, MoeEpilogue::AddResidual, true);
                }
                for (int m : {1, 2, 3, 4, 7, 8, 9, 16, 24, 47, 48, 49, 64, 65, 400, 1024, 2047,
                              2048, 4096}) {
                    failures += run(fixture, execution, m, ExpertSubsetKind::All, true, true,
                                    DType::BF16, MoeEpilogue::Write, true);
                }
                for (int m : {1, 8, 24}) {
                    failures += run(fixture, execution, m, ExpertSubsetKind::All, true, true,
                                    DType::BF16, MoeEpilogue::AddResidual, true);
                }
                if (!fp8)
                    failures += run(fixture, execution, 129, ExpertSubsetKind::All, true, true,
                                    DType::BF16, MoeEpilogue::Write, true);
                // Mixed hot/spread per-expert load across the routed allocation boundaries of
                // both formats. Spread (above) is near-uniform; complete routes concentrate every
                // token on one of three top-k sets; graph replay 1 sends every token to experts
                // 0..top_k-1.
                for (int m : {2, 17, 33, 49, 65, 129, 257, 1024, 3585}) {
                    failures += run(fixture, execution, m, ExpertSubsetKind::All, false, false,
                                    DType::FP32, MoeEpilogue::Write, false, false,
                                    Routing::HotMix);
                }
                failures += run(fixture, execution, 129, ExpertSubsetKind::MaskOnes, true, false,
                                DType::BF16, MoeEpilogue::AddResidual, false, false,
                                Routing::HotMix);
                if (!fp8 && geometry.hidden == 2048) {
                    failures += split3_cases(fixture, execution);
                } else if (ops::topk_softmax_swiglu_moe_supports_split3(fixture.profile)) {
                    std::cerr << name << ": unexpected split3 support\n";
                    ++failures;
                }
            } catch (const std::exception& e) {
                std::cerr << name << ": " << e.what() << '\n';
                ++failures;
                // A throw inside graph capture must not leave the shared stream capturing.
                cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(stream, &capture) == cudaSuccess &&
                    capture != cudaStreamCaptureStatusNone) {
                    cudaGraph_t abandoned = nullptr;
                    (void)cudaStreamEndCapture(stream, &abandoned);
                    if (abandoned) (void)cudaGraphDestroy(abandoned);
                }
                (void)cudaGetLastError();
            }
            std::cout << (failures ? "FAIL " : "OK ") << name << " block-scaled MoE contracts ("
                      << failures << " failures)\n";
            total_failures += failures;
            if (!fp8 && geometry.hidden == 2048) {
                int a16_failures = 0;
                const std::string a16_name = geometry_name(geometry) + " nvfp4_a16";
                try {
                    Fixture a16_fixture(geometry, false, true);
                    a16_failures += affine_cases(a16_fixture, execution);
                    using ops::ExpertSubsetKind;
                    using ops::MoeEpilogue;
                    for (int m : {1, 3, 4, 8, 16, 17, 24, 64, 129}) {
                        a16_failures += run(a16_fixture, execution, m, ExpertSubsetKind::All, true,
                                            true, DType::BF16, MoeEpilogue::Write, true);
                        a16_failures += run(a16_fixture, execution, m, ExpertSubsetKind::All, false,
                                            false, DType::FP32, MoeEpilogue::Write, false);
                    }
                    for (int m : {1, 3, 8, 16, 24}) {
                        a16_failures += run(a16_fixture, execution, m, ExpertSubsetKind::All, true,
                                            true, DType::BF16, MoeEpilogue::AddResidual, true);
                    }
                    for (auto subset : {ExpertSubsetKind::None, ExpertSubsetKind::MaskOnes,
                                        ExpertSubsetKind::MaskZeros}) {
                        a16_failures += run(a16_fixture, execution, 8, subset, true, false,
                                            DType::BF16, MoeEpilogue::AddResidual, true);
                        a16_failures += run(a16_fixture, execution, 24, subset, true, false,
                                            DType::BF16, MoeEpilogue::Write, true);
                    }
                    a16_failures += split3_cases(a16_fixture, execution);
                } catch (const std::exception& e) {
                    std::cerr << a16_name << ": " << e.what() << '\n';
                    ++a16_failures;
                }
                std::cout << (a16_failures ? "FAIL " : "OK ") << a16_name
                          << " block-scaled MoE contracts (" << a16_failures << " failures)\n";
                total_failures += a16_failures;

                // FP8 row-scaled shared expert (Turbo artifact: FP8_E4M3FN_ROW_BF16 & ROW_FP32)
                // across all 3 regimes, affine TMA + async FP8 wide_shared_mma, wide-row parity,
                // identical prefill, shared-only (Subset::None), and AddResidual.
                for (QType sh_type : {QType::FP8_E4M3FN_ROW_BF16, QType::FP8_E4M3FN_ROW_FP32}) {
                    int sh_failures = 0;
                    const std::string sh_name =
                        geometry_name(geometry) + " nvfp4" +
                        (sh_type == QType::FP8_E4M3FN_ROW_BF16 ? "_shfp8bf16" : "_shfp8fp32");
                    try {
                        Fixture sh_fixture(geometry, false, false, sh_type);
                        sh_failures += affine_cases(sh_fixture, execution);
                        using ops::ExpertSubsetKind;
                        using ops::MoeEpilogue;
                        for (int m : {1, 8, 24, 64, 129}) {
                            sh_failures += run(sh_fixture, execution, m, ExpertSubsetKind::None,
                                               true, false, DType::BF16, MoeEpilogue::Write, true);
                            sh_failures += run(sh_fixture, execution, m, ExpertSubsetKind::None,
                                               true, false, DType::BF16, MoeEpilogue::AddResidual,
                                               false);
                        }
                        sh_failures += split3_cases(sh_fixture, execution);
                    } catch (const std::exception& e) {
                        std::cerr << sh_name << ": " << e.what() << '\n';
                        ++sh_failures;
                    }
                    std::cout << (sh_failures ? "FAIL " : "OK ") << sh_name
                              << " block-scaled MoE contracts (" << sh_failures << " failures)\n";
                    total_failures += sh_failures;
                }
            }
        }
        cuda_check(cudaStreamDestroy(stream), "destroy stream");
        std::cout << (total_failures ? "FAIL" : "OK") << " block-scaled MoE contracts\n";
        return total_failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
