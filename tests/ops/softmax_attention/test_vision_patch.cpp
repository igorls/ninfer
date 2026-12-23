#include "core/buffer.h"
#include "core/device.h"
#include "ninfer/ops/vision_patch.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;

namespace {

using Word = std::uint16_t;

Word f32_to_bf16(float f) {
    const auto u = std::bit_cast<std::uint32_t>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<Word>((u >> 16) | 0x0040u);
    return static_cast<Word>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float bf16_to_f32(Word w) { return std::bit_cast<float>(static_cast<std::uint32_t>(w) << 16); }

std::vector<Word> random_bf16(std::size_t count, std::uint32_t seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<Word> out(count);
    for (auto& w : out) w = f32_to_bf16(dist(gen));
    return out;
}

template <typename T>
DeviceBuffer upload(Device device, const std::vector<T>& host) {
    DeviceBuffer buf(device, host.size() * sizeof(T));
    buf.copy_from_host(host.data(), buf.size());
    return buf;
}

void exercise_vision_patch(DeviceContext& ctx, int n, std::uint32_t seed) {
    constexpr int h = 1536;
    const auto packed = random_bf16(static_cast<std::size_t>(3 * h) * n, seed);
    std::array<std::vector<Word>, 3> bias, observed;
    std::array<DeviceBuffer, 3> db, dout;
    std::vector<int> pos;
    std::vector<int> index;
    pos.reserve(static_cast<std::size_t>(2) * n);
    index.reserve(static_cast<std::size_t>(n));
    for (int t = 0; t < n; ++t) {
        pos.push_back((t * 7) % 120 + 1);
        pos.push_back((t * 11) % 108 + 1);
        index.push_back((t * 7 + 3) % n);
    }

    auto dx = upload(ctx.device(), packed);
    auto dp = upload(ctx.device(), pos);
    auto di = upload(ctx.device(), index);
    for (int i = 0; i < 3; ++i) {
        bias[i] = random_bf16(h, seed + 100 + i);
        db[i]   = upload(ctx.device(), bias[i]);
        observed[i].resize(static_cast<std::size_t>(h) * n);
        dout[i] = DeviceBuffer(ctx.device(), static_cast<std::size_t>(h) * n * sizeof(Word));
    }

    Tensor x(dx.span(), DType::BF16, {3 * h, n});
    Tensor positions(dp.span(), DType::I32, {2, n});
    Tensor qb(db[0].span(), DType::BF16, {h});
    Tensor kb(db[1].span(), DType::BF16, {h});
    Tensor vb(db[2].span(), DType::BF16, {h});
    Tensor q(dout[0].span(), DType::BF16, {96, 16, n});
    Tensor k(dout[1].span(), DType::BF16, {96, 16, n});
    Tensor v(dout[2].span(), DType::BF16, {96, 16, n});

    ops::vision_qkv_bias_rope(x, qb, kb, vb, positions, q, k, v, ctx.execution_view());

    DeviceBuffer merged(ctx.device(), static_cast<std::size_t>(h) * n * sizeof(Word));
    Tensor patches(dout[2].span(), DType::BF16, {h, n});
    Tensor rows(di.span(), DType::I32, {4, n / 4});
    Tensor output(merged.span(), DType::BF16, {h * 4, n / 4});
    ops::vision_pixel_shuffle(patches, rows, output, ctx.execution_view());
    ctx.synchronize();

    for (int i = 0; i < 3; ++i) {
        dout[i].copy_to_host(observed[i].data(), dout[i].size());
    }
    std::vector<Word> result(static_cast<std::size_t>(h) * n);
    merged.copy_to_host(result.data(), merged.size());

    double error2 = 0.0, ref2 = 0.0, worst = 0.0;
    for (int t = 0; t < n; ++t) {
        for (int c = 0; c < h; ++c) {
            const auto biased = [&](int plane, int channel) -> Word {
                return f32_to_bf16(
                    bf16_to_f32(packed[(static_cast<std::size_t>(3 * t + plane)) * h + channel]) +
                    bf16_to_f32(bias[plane][channel]));
            };
            const int f         = c % 48;
            const double angle  = pos[t * 2 + f / 24] * std::pow(10000.0, -double(f % 24) / 24.0);
            const double cosine = bf16_to_f32(f32_to_bf16(static_cast<float>(std::cos(angle))));
            const double sine   = bf16_to_f32(f32_to_bf16(static_cast<float>(std::sin(angle))));
            for (int plane = 0; plane < 2; ++plane) {
                const double rotated = (c % 96 < 48) ? -bf16_to_f32(biased(plane, c + 48))
                                                     : bf16_to_f32(biased(plane, c - 48));
                const double ref  = cosine * bf16_to_f32(biased(plane, c)) + sine * rotated;
                const double got  = bf16_to_f32(observed[plane][static_cast<std::size_t>(t) * h + c]);
                const double diff = got - ref;
                worst             = std::max(worst, std::abs(diff));
                error2 += diff * diff;
                ref2 += ref * ref;
            }
            if (observed[2][static_cast<std::size_t>(t) * h + c] != biased(2, c)) {
                throw std::runtime_error("vision_qkv_bias_rope: value bias mismatch");
            }
            const std::size_t dst_idx = (static_cast<std::size_t>(t / 4) * h + c) * 4 + (t % 4);
            const std::size_t src_idx = static_cast<std::size_t>(index[t]) * h + c;
            if (result[dst_idx] != observed[2][src_idx]) {
                throw std::runtime_error("vision_pixel_shuffle: exact word mismatch");
            }
        }
    }
    const double rel_l2 = std::sqrt(error2 / std::max(ref2, 1e-30));
    std::cout << "vision_patch n=" << n << " max_abs=" << worst << " rel_l2=" << rel_l2 << '\n';
    if (!(rel_l2 < 0.003)) {
        throw std::runtime_error("vision_qkv_bias_rope: relative L2 exceeds 0.003");
    }
}

void exercise_validation(DeviceContext& ctx) {
    DeviceBuffer buf(ctx.device(), 4608 * 4 * sizeof(Word));
    Tensor bad_patches(buf.span().subspan(0, 1536 * 4 * sizeof(Word)), DType::BF16, {1536, 4});
    Tensor bad_rows(buf.span().subspan(0, 16), DType::I32, {4, 1});
    Tensor bad_out(buf.span().subspan(0, 6144 * sizeof(Word)), DType::BF16, {6144, 1});
    bool threw = false;
    try {
        ops::vision_pixel_shuffle(bad_patches, bad_rows, bad_out, ctx.execution_view());
    } catch (const std::invalid_argument&) { threw = true; }
    if (!threw) {
        throw std::runtime_error("vision_pixel_shuffle failed to reject overlapping operands");
    }
}

} // namespace

int main() {
    try {
        DeviceContext ctx;
        exercise_vision_patch(ctx, 4, 501u);
        exercise_vision_patch(ctx, 20, 511u);
        exercise_vision_patch(ctx, 256, 521u);
        exercise_vision_patch(ctx, 1024, 531u);
        exercise_validation(ctx);
        std::cout << "vision_patch: PASS\n";
        return 0;
    } catch (const std::exception& err) {
        std::cerr << err.what() << '\n';
        return 1;
    }
}
