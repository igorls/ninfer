#pragma once

#include "core/platform.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>

namespace ninfer::bench {

// Tensor references are dense rates with explicit input/accumulator precision.
// Nominal and measured reference provenance is recorded in bench/README.md.
// Unestablished references remain absent, including any metrics derived from them.
struct Roofline {
    const char* target;
    double memory_gbs;
    double sustained_read_gbs = std::numeric_limits<double>::quiet_NaN();
    double fp32_f32_tflops    = std::numeric_limits<double>::quiet_NaN();
    double bf16_f32_tflops    = std::numeric_limits<double>::quiet_NaN();
    double fp8_f16_tflops     = std::numeric_limits<double>::quiet_NaN();
    double fp8_f32_tflops     = std::numeric_limits<double>::quiet_NaN();
    double mxfp8_f32_tflops   = std::numeric_limits<double>::quiet_NaN();
    double nvfp4_f32_tflops   = std::numeric_limits<double>::quiet_NaN();
};

#if NINFER_TARGET_RTX5090
inline constexpr Roofline kRoofline{
    .target             = "rtx5090",
    .memory_gbs         = 1792.0,
    .sustained_read_gbs = 1674.5,
    .bf16_f32_tflops    = 209.5,
    .fp8_f16_tflops     = 838.0,
    .fp8_f32_tflops     = 419.0,
    .mxfp8_f32_tflops   = 838.0,
    .nvfp4_f32_tflops   = 1676.0,
};
#elif NINFER_TARGET_SPARK
// Register-resident MMA and streaming-read calibration on GB10, 2026-10-09.
inline constexpr Roofline kRoofline{
    .target             = "dgx_spark",
    .memory_gbs         = 273.0,
    .sustained_read_gbs = 257.42,
    // 2026-11-04: 256-FFMA loop body, 16 independent FP32 accumulators;
    // 256 threads, 3/4/6/12 CTAs per SM all sustain 30.15 TF/s.
    .fp32_f32_tflops  = 30.153148,
    .bf16_f32_tflops  = 125.89,
    .fp8_f16_tflops   = 250.80,
    .fp8_f32_tflops   = 249.75,
    .mxfp8_f32_tflops = 249.52,
    .nvfp4_f32_tflops = 499.02,
};
#elif NINFER_TARGET_ARC_B70
// Intel Arc Pro B70 (Xe2-HPG / BMG-G31, 32 GiB GDDR6, 256-bit @ 19 Gbps = 608 GB/s nominal).
// Streaming-read (512 MiB cold uint4) and register-resident BF16->FP32 XMX (8x16x16 SG16)
// calibration on Arc Pro B70 (Level Zero 1.15.39183+4, icx 2026.1.1), 2026-12-22:
// 3-run median 602.80 GB/s (range 601.54-603.16) and 183.18 TF/s (range 183.16-183.18).
// Unmeasured fields remain NaN until calibrated on hardware.
inline constexpr Roofline kRoofline{
    .target             = "arc_b70",
    .memory_gbs         = 608.0,
    .sustained_read_gbs = 602.80,
    .fp32_f32_tflops    = std::numeric_limits<double>::quiet_NaN(),
    .bf16_f32_tflops    = 183.18,
    .fp8_f16_tflops     = std::numeric_limits<double>::quiet_NaN(),
    .fp8_f32_tflops     = std::numeric_limits<double>::quiet_NaN(),
    .mxfp8_f32_tflops   = std::numeric_limits<double>::quiet_NaN(),
    .nvfp4_f32_tflops   = std::numeric_limits<double>::quiet_NaN(),
};
#endif

// Console uses "-"; CSV callers pass "" so absent references stay empty fields.
inline std::string format_metric(double value, int precision = 2, const char* absent = "-") {
    if (!std::isfinite(value)) return absent;
    char text[64];
    std::snprintf(text, sizeof(text), "%.*f", precision, value);
    return text;
}

} // namespace ninfer::bench
