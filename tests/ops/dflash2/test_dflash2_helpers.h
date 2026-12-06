#pragma once

#include "core/arena.h"
#include "core/buffer.h"
#include "core/cyclic_kv_cache.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "cuda_fixture.h"
#include "ops/op_tester.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace ninfer::test::dflash2_test {

inline DeviceBuffer alloc_dev(std::size_t bytes) {
    return DeviceBuffer(cuda_environment().context.device(), bytes);
}

inline float bf16_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
inline __nv_bfloat16 f32_to_bf16(float v) { return __float2bfloat16_rn(v); }
inline float fp16_to_f32(__half v) { return __half2float(v); }
inline __half f32_to_fp16(float v) { return __float2half_rn(v); }

inline float decode_fp8_e4m3(std::uint8_t bits) {
    __nv_fp8_e4m3 v;
    v.__x = bits;
    return static_cast<float>(v);
}

inline std::uint8_t encode_fp8_e4m3(float x) {
    __nv_fp8_e4m3 v(x);
    return v.__x;
}

inline std::vector<__nv_bfloat16> random_bf16(std::size_t n, std::uint64_t seed,
                                              float scale = 0.5f) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<__nv_bfloat16> out(n);
    for (std::size_t i = 0; i < n; ++i) out[i] = f32_to_bf16(dist(rng));
    return out;
}

inline std::vector<float> random_f32(std::size_t n, std::uint64_t seed, float scale = 1.0f) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) out[i] = dist(rng);
    return out;
}

struct EncodedWeight {
    DeviceBuffer buffer;
    Weight weight{};
    std::vector<double> decoded; // Independent FP64 decoded represented matrix [rows, cols]
};

inline EncodedWeight make_bf16_weight(int rows, int cols, std::uint64_t seed, float scale = 0.25f) {
    auto host = random_bf16(std::size_t(rows) * cols, seed, scale);
    EncodedWeight out{};
    out.buffer = to_device<__nv_bfloat16>(host);
    out.decoded.resize(host.size());
    for (std::size_t i = 0; i < host.size(); ++i) out.decoded[i] = double(bf16_to_f32(host[i]));

    Weight& w         = out.weight;
    w.device          = cuda_environment().default_execution.device();
    w.payload         = out.buffer.data();
    w.payload_bytes   = out.buffer.size();
    w.qtype           = QType::BF16;
    w.ndim            = 2;
    w.shape[0]        = rows;
    w.shape[1]        = cols;
    w.padded_shape[0] = rows;
    w.padded_shape[1] = cols;
    w.qdata           = out.buffer.data();
    w.n               = rows;
    w.k               = cols;
    w.layout          = QuantLayout::Contiguous;
    return out;
}

inline EncodedWeight make_q8_weight(int rows, int cols, std::uint64_t seed, float scale = 0.25f) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    const int groups         = cols / 32;
    const std::size_t qbytes = std::size_t(rows) * cols;
    const std::size_t sbytes = std::size_t(rows) * groups * sizeof(__half);
    const std::size_t q_aligned = (qbytes + 15) & ~std::size_t(15);

    std::vector<std::uint8_t> raw(q_aligned + sbytes, 0);
    auto* codes  = reinterpret_cast<std::int8_t*>(raw.data());
    auto* scales = reinterpret_cast<__half*>(raw.data() + q_aligned);

    EncodedWeight out{};
    out.decoded.resize(std::size_t(rows) * cols);

    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < groups; ++g) {
            float vals[32];
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                vals[j] = dist(rng);
                amax    = std::max(amax, std::fabs(vals[j]));
            }
            const __half hs = f32_to_fp16(amax > 0.0f ? (amax / 127.0f) : 1.0f);
            const float fs  = fp16_to_f32(hs);
            scales[std::size_t(r) * groups + g] = hs;
            for (int j = 0; j < 32; ++j) {
                const int q =
                    std::clamp(static_cast<int>(std::lrintf(vals[j] / (fs > 0.0f ? fs : 1.0f))),
                               -127, 127);
                codes[std::size_t(r) * cols + g * 32 + j] = static_cast<std::int8_t>(q);
                out.decoded[std::size_t(r) * cols + g * 32 + j] = double(q) * double(fs);
            }
        }
    }

    out.buffer = to_device<std::uint8_t>(raw);
    Weight& w         = out.weight;
    w.device          = cuda_environment().default_execution.device();
    w.payload         = out.buffer.data();
    w.payload_bytes   = out.buffer.size();
    w.qtype           = QType::Q8_G32_FP16;
    w.group_size      = 32;
    w.group           = 32;
    w.ndim            = 2;
    w.shape[0]        = rows;
    w.shape[1]        = cols;
    w.padded_shape[0] = rows;
    w.padded_shape[1] = cols;
    w.qdata           = out.buffer.data();
    w.scales          = static_cast<const std::uint8_t*>(out.buffer.data()) + q_aligned;
    w.n               = rows;
    w.k               = cols;
    w.layout          = QuantLayout::RowSplit;
    w.scale_dtype     = DType::FP16;
    return out;
}

inline EncodedWeight make_fp8_weight(int rows, int cols, std::uint64_t seed, bool fp32_scales,
                                     float scale = 0.25f) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    const std::size_t qbytes    = std::size_t(rows) * cols;
    const std::size_t q_aligned = (qbytes + 15) & ~std::size_t(15);
    const std::size_t sbytes    = std::size_t(rows) * (fp32_scales ? sizeof(float) : sizeof(__nv_bfloat16));
    std::vector<std::uint8_t> raw(q_aligned + sbytes, 0);
    auto* codes = raw.data();

    EncodedWeight out{};
    out.decoded.resize(std::size_t(rows) * cols);

    for (int r = 0; r < rows; ++r) {
        std::vector<float> row_vals(cols);
        float amax = 0.0f;
        for (int c = 0; c < cols; ++c) {
            row_vals[c] = dist(rng);
            amax        = std::max(amax, std::fabs(row_vals[c]));
        }
        const float raw_scale = amax > 0.0f ? (amax / 448.0f) : 1.0f;
        float stored_scale    = raw_scale;
        if (fp32_scales) {
            reinterpret_cast<float*>(raw.data() + q_aligned)[r] = raw_scale;
        } else {
            const __nv_bfloat16 bs = f32_to_bf16(raw_scale);
            reinterpret_cast<__nv_bfloat16*>(raw.data() + q_aligned)[r] = bs;
            stored_scale = bf16_to_f32(bs);
        }
        for (int c = 0; c < cols; ++c) {
            const std::uint8_t code = encode_fp8_e4m3(row_vals[c] / (stored_scale > 0.0f ? stored_scale : 1.0f));
            codes[std::size_t(r) * cols + c] = code;
            out.decoded[std::size_t(r) * cols + c] =
                double(decode_fp8_e4m3(code)) * double(stored_scale);
        }
    }

    out.buffer = to_device<std::uint8_t>(raw);
    Weight& w         = out.weight;
    w.device          = cuda_environment().default_execution.device();
    w.payload         = out.buffer.data();
    w.payload_bytes   = out.buffer.size();
    w.qtype           = fp32_scales ? QType::FP8_E4M3FN_ROW_FP32 : QType::FP8_E4M3FN_ROW_BF16;
    w.ndim            = 2;
    w.shape[0]        = rows;
    w.shape[1]        = cols;
    w.padded_shape[0] = rows;
    w.padded_shape[1] = cols;
    w.qdata           = out.buffer.data();
    w.scales          = static_cast<const std::uint8_t*>(out.buffer.data()) + q_aligned;
    w.n               = rows;
    w.k               = cols;
    w.layout          = fp32_scales ? QuantLayout::RowScaleFp32 : QuantLayout::RowScale;
    w.scale_dtype     = fp32_scales ? DType::FP32 : DType::BF16;
    return out;
}

inline int check_close_bf16(const std::string& label, const std::vector<__nv_bfloat16>& got,
                            const std::vector<double>& ref, double atol, double rtol) {
    if (got.size() != ref.size()) {
        std::cerr << label << ": size mismatch " << got.size() << " vs " << ref.size() << '\n';
        return 1;
    }
    double max_abs = 0.0;
    double max_rel = 0.0;
    int bad        = 0;
    std::size_t worst_idx = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g   = double(bf16_to_f32(got[i]));
        const double r   = ref[i];
        const double err = std::fabs(g - r);
        const double tol = atol + rtol * std::fabs(r);
        if (err > max_abs) {
            max_abs   = err;
            worst_idx = i;
        }
        const double rel = err / std::max(std::fabs(r), 1e-6);
        max_rel          = std::max(max_rel, rel);
        if (!std::isfinite(g) || err > tol) ++bad;
    }
    if (bad > 0) {
        std::cerr << "FAIL " << label << ": bad=" << bad << "/" << got.size()
                  << " max_abs=" << max_abs << " max_rel=" << max_rel << " worst[" << worst_idx
                  << "] got=" << bf16_to_f32(got[worst_idx]) << " ref=" << ref[worst_idx] << '\n';
        return 1;
    }
    return 0;
}

inline int check_close_f32(const std::string& label, const std::vector<float>& got,
                           const std::vector<double>& ref, double atol, double rtol) {
    if (got.size() != ref.size()) {
        std::cerr << label << ": size mismatch\n";
        return 1;
    }
    double max_abs = 0.0;
    int bad        = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g   = double(got[i]);
        const double r   = ref[i];
        const double err = std::fabs(g - r);
        max_abs          = std::max(max_abs, err);
        if (!std::isfinite(g) || err > atol + rtol * std::fabs(r)) ++bad;
    }
    if (bad > 0) {
        std::cerr << "FAIL " << label << ": bad=" << bad << "/" << got.size()
                  << " max_abs=" << max_abs << '\n';
        return 1;
    }
    return 0;
}

// Captures `fn(exec)` on a fresh non-blocking stream and replays it once.
template <class Fn>
void capture_and_replay(Fn&& fn) {
    const auto& env = cuda_environment();
    CudaStream stream(env.context);
    auto exec = env.context.execution_view(stream.stream());
    cudaGraph_t graph         = nullptr;
    cudaGraphExec_t instance  = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream.stream(), cudaStreamCaptureModeRelaxed));
    fn(exec);
    CUDA_CHECK(cudaStreamEndCapture(stream.stream(), &graph));
    CUDA_CHECK(cudaGraphInstantiate(&instance, graph, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(instance, stream.stream()));
    CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
    CUDA_CHECK(cudaGraphExecDestroy(instance));
    CUDA_CHECK(cudaGraphDestroy(graph));
}

} // namespace ninfer::test::dflash2_test
