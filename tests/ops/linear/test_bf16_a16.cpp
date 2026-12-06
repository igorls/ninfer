#include "core/weight.h"
#include "core/platform.h"
#include "core/decode_graph.h"
#include "cuda_fixture.h"
#include "core/buffer.h"
#include "ninfer/ops/linear.h"

#include "ops/direct_bf16_weight.h"
#include "ops/op_tester.h"
#include "ops/linear/linear_test_common.h"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <limits>
#include <set>
#include <cstdint>
#include <iostream>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::direct_bf16_weight;

std::vector<std::uint16_t> make_bf16_activation(std::int32_t hidden, std::int32_t tokens,
                                                std::uint32_t) {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(hidden) * tokens);
    for (std::int32_t token = 0; token < tokens; ++token) {
        for (std::int32_t column = 0; column < hidden; ++column) {
            const int centered = ((column * 29 + token * 71 + 17) & 0xff) - 128;
            result[static_cast<std::size_t>(token) * hidden + column] =
                f32_to_bf16(static_cast<float>(centered) * (1.0F / 512.0F));
        }
    }
    return result;
}

std::vector<std::int32_t> sampled_rows(std::int32_t rows) {
    auto result = linear_common::sampled_indices(rows);
    if (rows == 14336) {
        result.insert(result.end(), {1023, 6143, 6144, 7167, 7168, 13311, 13312});
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

std::vector<std::int32_t> sampled_tokens(std::int32_t tokens) {
    if (tokens <= 32) return linear_common::all_indices(tokens);
    std::vector<std::int32_t> result{0, 1, tokens / 2, tokens - 2, tokens - 1};
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

ninfer::test::linear::ShapeCase
bf16_fixture(std::int32_t n, std::int32_t k, std::uint32_t seed,
             ninfer::test::linear::Comparison comparison,
             std::span<const ninfer::test::linear::Invocation> calls) {
    ninfer::test::linear::ShapeCase shape{n, k, seed, comparison, true, calls};
    shape.activation_generator   = make_bf16_activation;
    shape.row_sampler            = sampled_rows;
    shape.column_sampler         = sampled_tokens;
    shape.verify_each_invocation = true;
    return shape;
}

int run_bf16_projection(std::int32_t n, std::int32_t k, std::uint32_t seed) {
    using namespace ninfer::test::linear;
    // These geometries keep their original activation recipe, weight seeds, and coordinates:
    // T=1 checks every row; larger T checks the established row/token samples.
    const std::array full{Invocation{1}};
    int failures = run_shape("BF16_A16 Linear", ActivationCompute::A16, make_bf16_weight,
                             bf16_fixture(n, k, seed, Comparison::Full, full));
    std::vector<Invocation> calls;
    for (int tokens = 2; tokens <= 33; ++tokens) calls.push_back({tokens});
    for (int tokens :
         {63, 64, 65, 66, 95, 96, 97, 98, 127, 128, 129, 130, 191, 192, 193, 194, 1024, 1536}) {
        calls.push_back({tokens});
    }
    for (int tokens : {3, 7, 13, 19, 23, 25, 29, 33, 64, 65, 97, 129, 193}) {
        // The original graph cases also made an eager call before capture.
        calls.push_back({tokens});
        calls.push_back({tokens, CallForm::Policy, ops::LinearPolicy::A16Only, true});
    }
    return failures + run_shape("BF16_A16 Linear", ActivationCompute::A16, make_bf16_weight,
                                bf16_fixture(n, k, seed, Comparison::Sampled, calls));
}

int run_selector_linear() {
    using namespace ninfer::test::linear;
    std::vector<Invocation> calls;
    for (int tokens = 1; tokens <= 120; ++tokens) calls.push_back({tokens});
    for (int tokens : {121, 127, 128,  129,  159,  160,  161,  162,  256,  639,  640,
                       641, 642, 1023, 1024, 1025, 1026, 1279, 1280, 1281, 1282, 2048}) {
        calls.push_back({tokens});
    }
    for (int tokens : {1,   7,   8,   15,  16,  63,  64,  65,   76,   77,   80,   81,
                       119, 120, 129, 160, 161, 640, 641, 1024, 1025, 1280, 1281, 2048}) {
        calls.push_back({tokens, CallForm::Policy, ops::LinearPolicy::A16Only, true});
    }
    return run_shape("BF16 selector", ActivationCompute::A16, make_bf16_weight,
                     bf16_fixture(256, 5120, 419U, Comparison::Full, calls));
}

enum class ColumnDomain { Text, RawPatch, Merger };

struct Geometry {
    int n, k;
    std::initializer_list<int> boundaries;
    ColumnDomain domain = ColumnDomain::Text;
};

constexpr std::array kNewGeometries{
    Geometry{48, 2560, {1, 8, 12, 16, 128}},
    Geometry{96, 2560, {1, 4, 16, 128, 512}},
    Geometry{1664, 2560, {1, 16, 48, 64, 96, 128, 512}},
    Geometry{324, 10240, {1, 8, 48, 96, 128, 512}},
    Geometry{320, 10240, {1, 8, 48, 96, 128, 512}},
    Geometry{10240, 320, {1, 16, 48, 64, 128}},
    Geometry{12800, 2560, {1, 8, 16, 32, 48, 64, 96, 128, 512}},
    Geometry{248320, 2560, {1, 8, 16, 32, 64, 96}},
    Geometry{13952, 2560, {1, 8, 16, 32, 48, 64, 96, 128, 512}},
    Geometry{2560, 6144, {1, 8, 16, 32, 64, 96, 128, 512}},
    Geometry{2560, 2560, {1, 8, 32, 48, 64, 96, 128, 512, 2048}},
    Geometry{1152, 1536, {8, 16, 32, 64, 128, 256, 512, 1024, 2048}, ColumnDomain::RawPatch},
    Geometry{3456, 1152, {4, 16, 96, 128, 256, 512, 1024}, ColumnDomain::RawPatch},
    Geometry{1152, 1152, {4, 16, 32, 40, 64, 128, 256, 512, 1024, 2048}, ColumnDomain::RawPatch},
    Geometry{4304, 1152, {32, 96, 128, 256, 512, 1024, 2048}, ColumnDomain::RawPatch},
    Geometry{1152, 4304, {16, 32, 40, 64, 116, 128, 256, 512, 1024, 2048}, ColumnDomain::RawPatch},
    Geometry{4608, 4608, {1, 2, 3, 4, 16, 32, 64, 96, 128, 256, 512}, ColumnDomain::Merger},
    Geometry{2560, 4608, {1, 2, 8, 24, 64, 96, 128, 256, 512}, ColumnDomain::Merger},
};

ninfer::test::quantized_weight::PackedWeight cancellation_weight(int n, int k, std::uint32_t seed) {
    auto result = ninfer::test::linear::make_bf16_weight(n, k, seed);
    for (int row = 0; row < n; ++row) {
        for (int column = 0; column < k; column += 2) {
            const auto offset = (static_cast<std::size_t>(row) * k + column) * 2;
            auto value =
                ninfer::test::quantized_weight::detail::load_u16_le(result.payload, offset);
            if (column == k - 2 && (value & 0x7fff) == 0) value = 0x3d80;
            ninfer::test::quantized_weight::detail::store_u16_le(result.payload, offset, value);
            ninfer::test::quantized_weight::detail::store_u16_le(result.payload, offset + 2, value);
        }
    }
    return result;
}

int run_new_bf16_geometry(const Geometry& shape) {
    using namespace ninfer::test::linear;
    const bool raw    = shape.domain == ColumnDomain::RawPatch;
    const bool text   = shape.domain == ColumnDomain::Text;
    const int step    = raw ? 4 : 1;
    const int maximum = raw ? 131072 : text ? std::numeric_limits<int>::max() : 32768;
    const bool wide   = shape.n == 2560 && shape.k == 2560;
    int failures      = 0;
    for (const auto policy :
         {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8, ops::LinearPolicy::AllowA4}) {
        if (ops::linear_workspace_capacity_bytes(QType::BF16, shape.n, shape.k, policy, step,
                                                 maximum) != 0) {
            std::cerr << "BF16: expected zero workspace across the admitted column domain\n";
            ++failures;
        }
        std::vector<std::pair<int, int>> invalid{{0, step}, {-1, step}, {8, 4}};
        if (!text) invalid.push_back({step, maximum + step});
        if (raw) invalid.insert(invalid.end(), {{1, 4}, {4, 5}, {3, 8}});
        for (auto [lo, hi] : invalid) {
            try {
                (void)ops::linear_workspace_capacity_bytes(QType::BF16, shape.n, shape.k, policy,
                                                           lo, hi);
                std::cerr << "BF16: accepted an invalid column domain\n";
                ++failures;
            } catch (const std::invalid_argument&) {}
        }
        if (!text) {
            for (auto [lo, hi] :
                 {std::pair{step, 128}, std::pair{512, 1024}, std::pair{maximum - step, maximum}}) {
                const auto capacity = ops::linear_workspace_capacity_bytes(QType::BF16, shape.n,
                                                                           shape.k, policy, lo, hi);
                for (int t = lo; t <= hi; t += step) {
                    if (ops::linear_workspace_capacity_bytes(QType::BF16, shape.n, shape.k, policy,
                                                             t, t) > capacity) {
                        std::cerr << "BF16: insufficient vision workspace envelope\n";
                        ++failures;
                    }
                }
            }
        }
    }
    if (text) failures += verify_workspace_envelopes(QType::BF16, shape.n, shape.k);
    if (raw) {
        DeviceWeight weight(make_patterned(shape.n, shape.k, 503U));
        DeviceBuffer input(ninfer::test::cuda_environment().context.device(),
                           static_cast<std::size_t>(shape.k) * 8 * 2);
        DeviceBuffer output(ninfer::test::cuda_environment().context.device(),
                            static_cast<std::size_t>(shape.n) * 8 * 2);
        ninfer::DeviceBuffer scratch_storage(ninfer::test::cuda_environment().context.device(),
                                             256);
        MemoryArena scratch(scratch_storage.span());
        for (int t : {1, 3, 5, 7}) {
            Tensor x(input.span(), DType::BF16, {shape.k, t});
            Tensor y(output.span(), DType::BF16, {shape.n, t});
            for (bool convenience : {false, true}) {
                try {
                    if (convenience)
                        ops::linear(x, weight.view(), y,
                                    ninfer::test::cuda_environment().default_execution);
                    else
                        ops::linear(x, weight.view(), y, ops::LinearPolicy::A16Only, scratch,
                                    ninfer::test::cuda_environment().default_execution);
                    std::cerr << "BF16: accepted an invalid raw-patch extent\n";
                    ++failures;
                } catch (const std::invalid_argument&) {}
            }
        }
    }
    std::set<int> points;
    if (shape.n <= 640 || raw) {
        for (int t = step; t <= 128; t += step) points.insert(t);
    } else {
        for (int t : {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128})
            points.insert(t);
    }
    points.insert({raw ? 132 : 129, 256, 512, 1024});
    if (!raw) points.insert(1025);
    if (raw || wide) points.insert({2048, 4096});
    if (!text) points.insert({maximum - step, maximum});
    for (int end : shape.boundaries)
        for (int t : {end - step, end, end + step})
            if (t >= step && t <= maximum && t % step == 0) points.insert(t);
    std::vector<Invocation> calls;
    for (int t : points) calls.push_back({t});
    std::set<int> anchors{step, 4, 8, 128, 512, 1024};
    if (!text) anchors.insert(256);
    if (raw || wide) anchors.insert({2048, 4096});
    for (int t : anchors) {
        calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
        calls.push_back({t, CallForm::A16Convenience});
    }
    for (int end : shape.boundaries) {
        for (int t : {end, end + step})
            if (t >= step && t <= maximum && t % step == 0)
                calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
        if (end >= step && end % step == 0) calls.push_back({end, CallForm::A16Convenience});
    }
    calls.push_back({raw ? 20 : 17, CallForm::Policy, ops::LinearPolicy::AllowA8});
    calls.push_back({64, CallForm::Policy, ops::LinearPolicy::AllowA4});
    const std::uint32_t seed = static_cast<std::uint32_t>(shape.n + shape.k + 431);
    failures += run_shape("BF16_A16", ActivationCompute::A16, make_bf16_weight,
                          {shape.n, shape.k, seed,
                           shape.n <= 640 ? Comparison::Full : Comparison::Sampled, true, calls});
    if (shape.n > 640) {
        std::set<int> full_points{step, 4, 8};
        std::vector<Invocation> full;
        for (int t : full_points) full.push_back({t});
        failures += run_shape("BF16_A16 full", ActivationCompute::A16, make_bf16_weight,
                              {shape.n, shape.k, seed + 1, Comparison::Full, true, full});
    }
    if (shape.n <= 640 || shape.k == 320 || shape.k % 64 != 0) {
        std::set<int> tail_points{step, 4, 8, 128};
        std::vector<Invocation> tail;
        for (int t : tail_points) tail.push_back({t});
        tail.push_back({128, CallForm::Policy, ops::LinearPolicy::A16Only, true});
        failures += run_shape("BF16_A16 K tail", ActivationCompute::A16, make_bf16_weight,
                              {shape.n, shape.k, seed + 2,
                               shape.n <= 640 ? Comparison::Full : Comparison::Sampled, true, tail,
                               ActivationPattern::KTail});
    }
    if (shape.n <= 96) {
        const std::array cancel{Invocation{1}, Invocation{4}, Invocation{8}, Invocation{128},
                                Invocation{8, CallForm::Policy, ops::LinearPolicy::A16Only, true}};
        failures += run_shape("BF16_A16 cancellation", ActivationCompute::A16, cancellation_weight,
                              {shape.n, shape.k, seed + 3, Comparison::Full, true, cancel,
                               ActivationPattern::Cancellation});
    }
    return failures;
}

#if NINFER_TARGET_RTX5090
// RTX 5090 BF16 projection geometries. Each geometry checks every output row at T=1 and the
// sampled oracle on both sides of each route boundary, eagerly and through Graph replay.
struct InklingGeometry {
    int n, k;
    std::initializer_list<int> boundaries;
};

constexpr std::array kInklingGeometries{
    InklingGeometry{3072, 1024, {2, 17, 49, 81, 145, 193, 337, 449, 561, 673, 785, 897, 1121, 1345,
                                 1569, 1793, 1921, 2017, 2241}},
    InklingGeometry{1024, 1024,
                    {2, 113, 321, 641, 801, 1009, 1177, 1345, 1681, 2017, 2353, 2689, 3361, 4033}},
    InklingGeometry{4096, 1024,
                    {2, 48, 64, 97, 161, 241, 321, 401, 481, 561, 641, 801, 961, 1041, 1457, 1601}},
    InklingGeometry{1024, 4096, {2, 35, 73, 129, 257, 481, 641, 801, 1009, 1177, 1345, 1601, 2017,
                                 2353, 2689, 3361, 4033}},
    InklingGeometry{32, 2304, {1, 8, 64, 256, 512, 2048}},
    InklingGeometry{1024, 2304, {2, 25, 81, 145, 321, 481, 641, 913, 1281, 1681, 1921, 2353, 2561,
                                 3361, 3841}},
    InklingGeometry{768, 2304, {2, 25, 49, 81, 225, 385, 641, 897, 1121, 1345, 1793, 2241, 2689,
                                3137, 3585}},
    InklingGeometry{8576, 2304, {1, 16, 64, 96, 128, 160, 240, 320, 336, 400, 512}},
    InklingGeometry{6528, 2304, {16, 48, 96, 144, 192, 240, 288, 336, 432, 512}},
    InklingGeometry{5120, 2304, {16, 32, 64, 128, 192, 256, 384}},
    InklingGeometry{2048, 2304, {16, 48, 72, 160, 320, 480, 640, 800, 1040, 2112}},
    InklingGeometry{18432, 2304, {16, 64, 96, 128, 144, 160, 384}},
    InklingGeometry{2304, 3072, {1, 8, 16, 24, 64, 72, 128, 192, 256, 384, 576, 768, 1152, 1280}},
    InklingGeometry{200064, 2304, {1, 8, 16, 32, 64, 128, 640}},
    InklingGeometry{2304, 9216, {1, 16, 32, 64, 72, 80, 96, 192, 256, 384, 576, 768, 1152, 1280,
                                 1728, 3072}},
    InklingGeometry{1024, 1200, {1, 24, 128, 320, 480, 640, 800, 1344, 1600, 2352}},
    InklingGeometry{4096, 4096, {1, 32, 64, 96, 128, 160, 240, 280, 320, 400, 560, 640, 800, 1040,
                                 1344, 1600, 3920}},
    InklingGeometry{2304, 4096,
                    {1, 24, 48, 64, 128, 192, 256, 320, 448, 576, 896, 1152, 2632}},
    InklingGeometry{10240, 2048,
                    {1, 3, 4, 7, 8, 16, 17, 24, 32, 33, 48, 49, 64, 65, 96, 97, 128, 129, 192, 193}},
    InklingGeometry{2048, 4096, {1, 32, 33, 128, 129}},
    InklingGeometry{2048, 4608, {1, 2, 3, 8, 9, 24, 25, 64, 65, 96, 97, 128, 129, 256, 257, 512, 513}},
    InklingGeometry{2048, 2048, {1, 32, 33, 128, 129}},
};

int inkling_bf16_operands(int n, int k, std::uint32_t seed) {
    constexpr auto policy = ops::LinearPolicy::A16Only;
    int failures          = 0;
    if (ops::linear_workspace_capacity_bytes(QType::BF16, n, k, policy, 1,
                                             std::numeric_limits<int>::max()) != 0) {
        std::cerr << "BF16: expected zero workspace for N=" << n << '\n';
        ++failures;
    }
    const auto rejects = [&](const auto& operation) {
        try {
            operation();
            std::cerr << "BF16: accepted invalid operands for N=" << n << '\n';
            ++failures;
        } catch (const std::invalid_argument&) {}
    };
    rejects([&] { (void)ops::linear_workspace_capacity_bytes(QType::BF16, n, k, policy, 0, 1); });
    rejects([&] { (void)ops::linear_workspace_capacity_bytes(QType::BF16, n, k, policy, 2, 1); });
    const auto& env = ninfer::test::cuda_environment();
    DeviceWeight weight(make_patterned(n, k, seed));
    DeviceBuffer input(env.context.device(), static_cast<std::size_t>(k) * 2);
    DeviceBuffer output(env.context.device(), static_cast<std::size_t>(n) * 2);
    const Tensor x(input.span(), DType::BF16, {k, 1});
    Tensor y(output.span(), DType::BF16, {n, 1});
    auto invalid  = x;
    invalid.dtype = DType::FP16;
    rejects([&] { ops::linear(invalid, weight.view(), y, env.default_execution); });
    invalid       = x;
    invalid.ne[1] = 0;
    rejects([&] { ops::linear(invalid, weight.view(), y, env.default_execution); });
    invalid = x;
    invalid.ne[0] -= 8;
    rejects([&] { ops::linear(invalid, weight.view(), y, env.default_execution); });
    return failures;
}

int run_inkling_bf16_projection(const InklingGeometry& shape) {
    using namespace ninfer::test::linear;
    const int n           = shape.n, k = shape.k;
    const auto seed       = static_cast<std::uint32_t>(n + k + 503);
    constexpr auto policy = ops::LinearPolicy::A16Only;
    const std::array full{Invocation{1}, Invocation{1, CallForm::Policy, policy, true}};
    int failures = run_shape("BF16_A16", ActivationCompute::A16, make_bf16_weight,
                             {n, k, seed, Comparison::Full, true, full});
    std::set<int> tokens{4, 8, 17, 128, 256, 512, 1023, 1024, 1025, 2048, 4096, 4097};
    for (int boundary : shape.boundaries)
        for (int t : {boundary - 1, boundary, boundary + 1})
            if (t > 1) tokens.insert(t);
    std::vector<Invocation> calls;
    for (int t : tokens) {
        calls.push_back({t});
        calls.push_back({t, CallForm::Policy, policy, true});
    }
    calls.push_back({8, CallForm::A16Convenience});
    failures += run_shape("BF16_A16", ActivationCompute::A16, make_bf16_weight,
                          {n, k, seed, Comparison::Sampled, true, calls});
    return failures + inkling_bf16_operands(n, k, seed);
}

// Vision patch projection [1024,1200]: K is not a multiple of 64. The exact recipe exercises all
// 48 residual K values with sums that are exact multiples of 2^-12 before the final BF16 rounding.
int run_inkling_patch_tail(std::initializer_list<int> boundaries) {
    using namespace ninfer::test::linear;
    constexpr int n = 1024, k = 1200;
    constexpr std::uint32_t seed = n + k + 505;
    constexpr auto policy        = ops::LinearPolicy::A16Only;
    std::set<int> tokens{1, 4, 8, 128, 1024, 4097};
    for (const int end : boundaries) tokens.insert(end + 1);
    std::vector<Invocation> tail;
    for (const int t : tokens) {
        tail.push_back({t});
        tail.push_back({t, CallForm::Policy, policy, true});
    }
    int failures = run_shape("BF16_A16 K tail", ActivationCompute::A16, make_bf16_weight,
                             {n, k, seed, Comparison::Sampled, true, tail, ActivationPattern::KTail});

    const DeviceWeight weight(make_patterned(n, k, seed));
    DeviceContext context;
    const auto execution = context.execution_view();
    constexpr int period = 3;
    std::vector<std::array<std::uint16_t, k>> input_rows(period);
    std::vector<std::array<std::uint16_t, n>> expected(period);
    for (int i = 0; i < period; ++i) {
        input_rows[i].fill(0);
        std::array<float, k> activation{};
        for (int col = k - k % 64; col < k; ++col) {
            activation[col]    = static_cast<float>((col + i) % period - 1) * 0.25F;
            input_rows[i][col] = f32_to_bf16(activation[col]);
        }
        for (int row = 0; row < n; ++row) {
            const double reference = dot_fp64(weight.host, row, activation);
            expected[i][row]       = f32_to_bf16(static_cast<float>(reference));
        }
    }
    for (const int t : tokens) {
        std::vector<std::uint16_t> input(static_cast<std::size_t>(k) * t);
        for (int column = 0; column < t; ++column)
            std::copy(input_rows[column % period].begin(), input_rows[column % period].end(),
                      input.begin() + static_cast<std::size_t>(column) * k);
        DeviceBuffer dx(execution.device(), input.size() * sizeof(std::uint16_t));
        std::vector<std::uint16_t> actual(static_cast<std::size_t>(n) * t);
        DeviceBuffer dy(execution.device(), actual.size() * sizeof(std::uint16_t));
        dx.copy_from_host(input.data(), dx.size());
        ninfer::test::cuda_synchronize();
        const Tensor x(dx.span(), DType::BF16, {k, t});
        Tensor y(dy.span(), DType::BF16, {n, t});
        DecodeGraphDefinition definition;
        definition.capture(execution.stream(),
                           [&] { ops::linear(x, weight.view(), y, execution); });
        DecodeGraphExecutable graph;
        graph.instantiate(definition);
        graph.launch(execution.stream());
        ninfer::test::cuda_synchronize(execution.stream());
        dy.copy_to_host(actual.data(), dy.size());
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const auto reference = expected[(i / n) % period][i % n];
            // Product sums that cancel to zero may have either signed zero.
            if (bf16_to_f32(actual[i]) == bf16_to_f32(reference)) continue;
            std::cerr << "BF16 [1024,1200] T=" << t << ": rounded FP64 mismatch at token "
                      << i / n << ", row " << i % n << '\n';
            ++failures;
            break;
        }
    }
    return failures;
}
#endif

int run_bf16(int selected_n = 0, int selected_k = 0) {
    int failures = 0;
    bool found   = selected_n == 0;

    struct ProjectionFixture {
        std::int32_t n, k;
        std::uint32_t seed;
    };

    for (const auto shape :
         {ProjectionFixture{14336, 5120, 401U}, ProjectionFixture{5120, 6144, 409U}, ProjectionFixture{248320, 5120, 431U}}) {
        if (selected_n && (shape.n != selected_n || shape.k != selected_k)) continue;
        found = true;
        failures += run_bf16_projection(shape.n, shape.k, shape.seed);
    }
    if (selected_n == 0 || (selected_n == 256 && selected_k == 5120)) {
        found = true;
        failures += run_selector_linear();
    }
    for (const auto& shape : kNewGeometries) {
        if (selected_n && (shape.n != selected_n || shape.k != selected_k)) continue;
        found = true;
        failures += run_new_bf16_geometry(shape);
    }
    for (const ProjectionFixture shape :
         {ProjectionFixture{640, 2560, 433U}, ProjectionFixture{2560, 2560, 439U},
          ProjectionFixture{10240, 2560, 443U}, ProjectionFixture{13312, 2560, 449U},
          ProjectionFixture{248320, 2560, 457U}, ProjectionFixture{248320, 2048, 463U},
          ProjectionFixture{2560, 6144, 461U}}) {
        if (selected_n && (shape.n != selected_n || shape.k != selected_k)) continue;
        found = true;
        using namespace ninfer::test::linear;
        std::vector<Invocation> calls;
        for (int tokens : {1, 2, 3, 4, 5, 8, 15, 16, 17, 24, 31, 32, 33, 47, 48, 49,
                           63, 64, 65, 95, 96, 97, 127, 128, 129, 191, 192, 193,
                           511, 512, 513, 640, 641, 1024, 1536, 2048, 2049})
            calls.push_back({tokens});
        for (int tokens : {1, 3, 4, 8, 16, 17, 24, 33, 48, 49, 64, 65, 129, 513})
            calls.push_back({tokens, CallForm::Policy, ops::LinearPolicy::A16Only, true});
        failures += run_shape("BF16 Flash-Next Linear", ActivationCompute::A16, make_bf16_weight,
                              bf16_fixture(shape.n, shape.k, shape.seed, Comparison::Sampled, calls));
    }
#if NINFER_TARGET_RTX5090
    for (const auto& shape : kInklingGeometries) {
        if (selected_n && (shape.n != selected_n || shape.k != selected_k)) continue;
        found = true;
        failures += run_inkling_bf16_projection(shape);
        if (shape.n == 1024 && shape.k == 1200) failures += run_inkling_patch_tail(shape.boundaries);
    }
#endif
    if (!found) throw std::invalid_argument("BF16 test: unknown geometry");
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    return ninfer::test::linear_common::run_test_main("BF16_A16 Linear", [&] {
        int n = 0, k = 0;
        if (argc == 4 && std::string_view(argv[1]) == "--shape") {
            n = std::stoi(argv[2]);
            k = std::stoi(argv[3]);
            if (n <= 0 || k <= 0) throw std::invalid_argument("BF16 test: positive N/K required");
        } else if (argc != 1) {
            throw std::invalid_argument("usage: ninfer_linear_bf16_a16_test [--shape N K]");
        }
        return run_bf16(n, k);
    });
}
